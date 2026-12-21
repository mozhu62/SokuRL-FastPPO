"""Worker 持续发布观测，执行端只领取最新可用结果。"""
from collections import OrderedDict
import queue
import time

from .batched_inference import BatchedInferenceProxy
from .continuous_slots import publish_frame, consume_result


class ContinuousInferenceProxy(BatchedInferenceProxy):
    continuous = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contexts = OrderedDict()
        self.suspended = False
        self.discard_before = 0
        self.last_consumed = 0
        self.last_progress = time.monotonic()
        self.published_key = None
        with self.slot["lock"]:
            self.slot["stream_meta"][0] = 1

    def invalidate(self):
        self.generation += 1
        self.result_context = None
        self.contexts.clear()
        self.published_key = None
        self.discard_before = self.last_consumed = 0
        self.last_progress = time.monotonic()
        with self.slot["lock"]:
            self.slot["stream_meta"][1] = 0
            self.slot["stream_meta"][2] = self.generation
            self.slot["stream_meta"][4:6].zero_()
            self.slot["result_length"].zero_()

    def reset(self):
        suspended = self.suspended
        super().reset()
        self.suspended = suspended

    def resume_version(self):
        self.reset()
        self.suspended = False

    def suspend(self):
        self.reset()
        self.suspended = True

    def discard_results(self):
        with self.slot["lock"]:
            self.discard_before = int(self.slot["stream_meta"][4])

    def publish_context(self, context):
        if self.suspended or not self.rows:
            return
        key = self.rows[-1]
        if key == self.published_key:
            return
        observation = self.pending_observations[-1]
        sequence = publish_frame(self.slot, observation, key, self.generation, self.version, self.size)
        self.contexts[sequence] = context
        while len(self.contexts) > self.size * 2:
            self.contexts.popitem(last=False)
        self.pending_observations.clear()
        self.published_key = key
        self.diagnostics.count("published_frames")
        self.diagnostics.state(published_sequence=sequence)
        if not self.ready:
            self.last_progress = time.monotonic()

    def forward(self, context=None):
        now = time.perf_counter()
        previous = getattr(self, "last_poll_at", None)
        if previous is not None:
            self.diagnostics.observe(result_poll_interval_ms=(now - previous) * 1000)
        self.last_poll_at = now
        try:
            failure = self.response.get_nowait()
        except queue.Empty:
            failure = None
        if failure is not None:
            raise RuntimeError(failure.get("error", "连续推理收到非预期队列消息"))
        received = consume_result(self.slot, self.diagnostics)
        if received is None:
            if self.ready and not self.suspended and time.monotonic() - self.last_progress > 30:
                raise RuntimeError("中央连续推理30秒未产生可用结果")
            return None
        result, memory, logits, value = received
        if result["env_id"] != self.env_id:
            raise RuntimeError("连续推理响应环境不匹配")
        if result["generation"] != self.generation or result["version"] != self.version:
            self.diagnostics.count("discard_invalidated_response")
            return None
        sequence = result["request_id"]
        if sequence not in self.contexts or sequence <= self.last_consumed:
            self.diagnostics.count("discard_missing_context")
            return None
        selected = self.contexts[sequence]
        self.last_consumed = sequence
        self.last_progress = time.monotonic()
        for previous in list(self.contexts):
            if previous <= sequence:
                del self.contexts[previous]
        if selected is not None and sequence <= self.discard_before:
            self.diagnostics.count("discard_invalidated_response")
            return None
        if selected is not None:
            payload = selected[1]
            key = (int(payload.gameProcessId), int(payload.currentRound), int(payload.battleFrame))
            if tuple(result["frame_key"]) != key:
                raise RuntimeError("连续推理响应观测帧不匹配")
        self.result_context = selected
        self.last_memory, self.last_logits, self.last_value = memory, logits, value
        self.request_id = sequence
        self.last_batch_size = result["batch_size"]
        self.last_backend = result["backend"]
        self.last_schedule = result["schedule"]
        self.diagnostics.count("responses")
        self.diagnostics.observe(**result["timings"], batch_size=result["batch_size"],
                                 consumed_frames=result["consumed_frames"],
                                 roundtrip_ms=(time.perf_counter() - result["published_at"]) * 1000,
                                 result_age_ms=(time.perf_counter() - result["completed_at"]) * 1000)
        self.diagnostics.state(schedule=self.last_schedule, result_sequence=sequence)
        return logits, value

    def policy_memory(self):
        if self.last_memory is None:
            raise ValueError("中央连续推理尚未返回历史")
        return self.last_memory.clone()[None]
