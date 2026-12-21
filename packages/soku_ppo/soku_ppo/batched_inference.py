from __future__ import annotations

import queue
import time
from collections import deque

import torch

from .models import ActorCritic, device_for
from .parallel_rollout import unpack
from .batched_tcn import BatchedStreamingTCN
from .batched_actor_graph import BatchedActorGraph
from .independent_buffers import IndependentObservationBuffers
from .live_diagnostics import LiveDiagnostics
from .inference_slots import publish_observations, claim_observations
from .inference_schedule import InferenceSchedule
from .continuous_slots import claim_frames, publish_result


def _stack(observations: list[dict], device: torch.device) -> dict:
    return {name: torch.stack([torch.as_tensor(row[name]) for row in observations]).to(device)
            for name in observations[0]}


def run_inference_server(config: dict, package: dict, requests, responses, commands, acknowledgements, ready, stop, slots) -> None:
    try:
        _serve(config, package, requests, responses, commands, acknowledgements, ready, stop, slots)
    except BaseException as error:
        message = f"{type(error).__name__}: {error}"
        acknowledgements.put({"error": message})
        for channel in responses:
            channel.put({"error": message})
        stop.set()
        raise


def _serve(config, package, requests, responses, commands, acknowledgements, ready, stop, slots):
    """集中持有唯一GPU模型；每个env的TCN记忆严格隔离，仅合并同批矩阵计算。"""
    torch.set_num_threads(int(config["actor"].get("torch_threads", 1)))
    device = device_for(config["actor"]["device"])
    model = ActorCritic(package["spec"]).to(device).eval()
    model.load_state_dict(package["weights"], strict=True)
    actor_graph = BatchedActorGraph(model, device, config["actor"].get("tcn_cuda_graph", True), env_count=len(slots))
    observation_buffers = IndependentObservationBuffers(model, device, env_count=len(slots))
    temporal_engine = BatchedStreamingTCN(model.actor.tcn, device,
                                         config["actor"].get("tcn_cuda_graph", True),
                                         config["actor"].get("amp", False), env_count=len(slots))
    memories = {i: model.initial_memory(1, device).squeeze(0) for i in range(len(slots))}
    pending = {i: [] for i in range(len(slots))}
    version = int(package["policy_version"])
    schedule = InferenceSchedule(config["actor"], len(slots))
    stream_generations = {}
    print(f"中央推理调度={schedule.mode} target_hz={schedule.hz:g} target_batch={len(slots)}", flush=True)
    ready.set()
    try:
        while not stop.is_set():
            try:
                command = commands.get_nowait()
            except queue.Empty:
                command = None
            if command:
                if command["kind"] == "weights":
                    model.load_state_dict(unpack(command["payload"])["weights"], strict=True)
                    version = int(command["version"])
                    temporal_engine.reset()
                    stream_generations.clear()
                    for env_id in memories:
                        memories[env_id] = model.initial_memory(1, device).squeeze(0)
                        pending[env_id].clear()
                    acknowledgements.put({"version": version})
                continue
            try:
                continuous = any(int(slot["stream_meta"][0]) for slot in slots)
                if continuous:
                    received_at, schedule_info = schedule.pulse(stop)
                    messages = []
                    for env_id, slot in enumerate(slots):
                        message = claim_frames(slot, env_id, version, stream_generations.get(env_id), model.context_frames)
                        if message is not None:
                            messages.append(message)
                            stream_generations[env_id] = message["generation"]
                    available = [message["env_id"] for message in messages]
                    schedule_info.update(valid_envs=available,
                                         missing_envs=sorted(set(range(len(slots))) - set(available)))
                else:
                    messages, received_at, schedule_info = schedule.collect(requests, stop)
            except queue.Empty:
                continue
            if stop.is_set():
                break
            forwards = []
            reset_after_forward = set()
            decode_start = time.perf_counter()
            for message in messages:
                env_id = message["env_id"]
                if message["kind"] == "reset":
                    if any(row["env_id"] == env_id for row in forwards):
                        # 回合结束可能追上尚未领取的请求：先回执释放槽，再清理该侧缓存。
                        reset_after_forward.add(env_id)
                        continue
                    temporal_engine.reset(env_id)
                    memories[env_id] = model.initial_memory(1, device).squeeze(0)
                    pending[env_id].clear()
                elif message["kind"] == "forward":
                    if not 0 <= env_id < len(slots) or not 1 <= message["length"] <= model.context_frames:
                        raise ValueError("中央推理共享槽编号或帧数越界")
                    if message["version"] != version:
                        raise RuntimeError("收到旧策略版本的推理请求，拒绝混用缓存")
                    rows = message.pop("stream_rows") if continuous else claim_observations(slots[env_id], message)
                    if message.get("reseed"):
                        temporal_engine.reset(env_id)
                        memories[env_id] = model.initial_memory(1, device).squeeze(0)
                        pending[env_id].clear()
                    pending[env_id].extend(rows)
                    forwards.append(message)
            if not forwards:
                continue
            compute_start = time.perf_counter()
            # CUDA Event 仅计量当前流区间；不把 Python 的异步提交耗时冒充 GPU 耗时。
            gpu_start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
            gpu_end = torch.cuda.Event(enable_timing=True) if gpu_start is not None else None
            if gpu_start is not None:
                gpu_start.record()
            # 每个时钟点每侧领取一个连续帧段；连续模式的发布与结果消费互不等待。
            current, before, env_ids = [], [], []
            with torch.inference_mode():
                history_rows, history_owners = [], []
                for message in forwards:
                    env_id = message["env_id"]
                    rows = pending[env_id]
                    for observation in rows:
                        history_rows.append(observation)
                        history_owners.append(env_id)
                encoded_history: dict[int, list[torch.Tensor]] = {i: [] for i in range(len(slots))}
                current_rows = [pending[message["env_id"]][-1] for message in forwards
                                if pending[message["env_id"]]]
                if not history_rows:
                    raise ValueError("中央推理没有待编码的真实历史")
                # 历史状态与各环境的当前物体按 dtype 一起上传，不逐字段提交小拷贝。
                obs = observation_buffers.upload(observation_buffers.pack(history_rows, current_rows))
                # 历史只编码状态；物体集合只在最新决策帧进入物体编码器，与 BC 相同。
                encoded = actor_graph.encode(obs)
                if encoded.shape != (len(history_rows), 228):
                    raise ValueError("中央推理状态特征形状错误")
                encoded_valid = torch.isfinite(encoded).all()
                for owner, state in zip(history_owners, encoded.unbind(0)):
                    encoded_history[owner].append(state)
                for message in forwards:
                    env_id = message["env_id"]
                    rows = pending[env_id]
                    if not rows:
                        responses[env_id].put({"error": "中央推理没有待处理帧"})
                        continue
                    # 积压中间帧只推进真实历史，和BC/IQL“只对最新帧决策”一致。
                    if len(encoded_history[env_id]) > 1:
                        history, valid = model._unpack(memories[env_id][None])
                        added = torch.stack(encoded_history[env_id][:-1])[None]
                        width = model.context_frames - 1
                        memories[env_id] = model._pack(
                            torch.cat((history, added), 1)[:, -width:],
                            torch.cat((valid, torch.ones(added.shape[:2], dtype=torch.bool, device=device)), 1)[:, -width:],
                        )[0]
                    env_ids.append(env_id)
                    current.append(rows[-1])
                    before.append(memories[env_id])
                    pending[env_id] = []
                if not current:
                    continue
                memory = torch.stack(before)
                temporal, paths = temporal_engine.forward({
                    env_id: torch.stack(encoded_history[env_id]) for env_id in env_ids
                })
                state = torch.stack([encoded_history[env_id][-1] for env_id in env_ids])
                logits, values = actor_graph.head(obs, state, torch.stack([temporal[i] for i in env_ids]))
                history, valid = model._unpack(memory)
                next_memory = model._pack(torch.cat((history[:, 1:], state[:, None]), 1),
                    torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), 1))
                if gpu_end is not None:
                    gpu_end.record()
                # 既有响应需要 CPU 拷贝并同步；在这次同步后读取 Event，不额外全局 synchronize。
                cpu_start = time.perf_counter()
                # 结果、PPO 前导历史和有效标记只回传一次；完成同步后才能复用锁页输入。
                packet = torch.cat((logits.reshape(-1), values.reshape(-1), memory.reshape(-1),
                                    encoded_valid.reshape(1).to(logits.dtype))).cpu()
                logits_end, values_end = logits.numel(), logits.numel() + values.numel()
                cpu_logits = packet[:logits_end].view_as(logits)
                cpu_values = packet[logits_end:values_end].view_as(values)
                cpu_memory = packet[values_end:-1].view_as(memory)
                if not bool(packet[-1]) or not torch.isfinite(cpu_logits).all() or not torch.isfinite(cpu_values).all():
                    raise ValueError("中央推理状态或输出包含 NaN/Inf，禁止发送控制动作")
                cpu_done = time.perf_counter()
                gpu_ms = gpu_start.elapsed_time(gpu_end) if gpu_start is not None else None
                request_by_env = {row["env_id"]: row for row in forwards}
                for index, env_id in enumerate(env_ids):
                    memories[env_id] = next_memory[index].detach()
                    result = {
                        "env_id": env_id,
                        "frame_key": request_by_env[env_id]["frame_key"],
                        "generation": request_by_env[env_id]["generation"],
                        "consumed_frames": request_by_env[env_id]["length"],
                        "version": version,
                        "tcn_segments": temporal_engine.last_segments,
                        "schedule": schedule_info,
                        "request_id": request_by_env[env_id]["request_id"],
                        "published_at": request_by_env[env_id]["sent_at"],
                        "completed_at": time.perf_counter(),
                        "timings": {"queue_and_batch_ms": (decode_start - request_by_env[env_id]["sent_at"]) * 1000,
                                    "batch_wait_ms": (decode_start - received_at) * 1000,
                                    "decode_ms": (compute_start - decode_start) * 1000,
                                    "compute_wall_ms": (cpu_done - compute_start) * 1000,
                                    "d2h_wait_ms": (cpu_done - cpu_start) * 1000,
                                    **({"cuda_stream_ms": gpu_ms} if gpu_ms is not None else {})},
                        "batch_size": len(env_ids),
                        "backend": "central_continuous_batch" if continuous else ("central_fixed_batch" if schedule.mode == "fixed" else paths[env_id]),
                        "tcn_backend": paths[env_id],
                    }
                    if continuous:
                        publish_result(slots[env_id], result, cpu_memory[index], cpu_logits[index], cpu_values[index])
                    else:
                        with slots[env_id]["lock"]:
                            slots[env_id]["memory"].copy_(cpu_memory[index])
                            slots[env_id]["logits"].copy_(cpu_logits[index])
                            slots[env_id]["value"].copy_(cpu_values[index])
                        responses[env_id].put(result)
                for env_id in reset_after_forward:
                    temporal_engine.reset(env_id)
                    memories[env_id] = model.initial_memory(1, device).squeeze(0)
                    pending[env_id].clear()
    except BaseException as error:
        raise


class BatchedInferenceProxy:
    def __init__(self, env_id: int, context_frames: int, requests, response, version: int, slot, asynchronous=False):
        self.env_id, self.size = env_id, context_frames
        self.requests, self.response = requests, response
        self.version = version
        self.slot = slot
        self.rows = deque(maxlen=context_frames)
        self.pending_observations = deque(maxlen=context_frames)
        self.last_memory = None
        self.last_logits = None
        self.last_value = None
        self.last_backend = "central_dynamic_batch"
        self.last_batch_size = 0
        self.server_state_active = False
        self.reseed = False
        self.diagnostics = LiveDiagnostics()
        self.request_id = 0
        self.last_schedule = {}
        self.asynchronous = asynchronous
        self.inflight = None
        self.generation = 0
        self.result_context = None
        self.inflight_rows = []
        self.inflight_reseed = False

    def invalidate(self):
        # 保留在途槽直到回执到达，禁止新请求覆盖 GPU 尚未读取的输入。
        self.generation += 1
        self.result_context = None

    def reset(self) -> None:
        self.invalidate()
        self.diagnostics.count("history_resets")
        self.rows.clear()
        self.pending_observations.clear()
        self.last_memory = None
        self.last_logits = None
        self.last_value = None
        self.last_batch_size = 0
        self.last_schedule = {}
        self.reseed = False
        # 首次成功forward前中央端没有本环境状态；预热丢帧时不能用无意义reset淹没IPC队列。
        if self.server_state_active or self.inflight is not None:
            self.requests.put({"kind": "reset", "env_id": self.env_id})
            self.server_state_active = False

    def append(self, payload, observation: dict) -> None:
        key = (int(payload.gameProcessId), int(payload.currentRound), int(payload.battleFrame))
        if self.rows and key == self.rows[-1]:
            return
        if self.rows and (key[:2] != self.rows[-1][:2] or key[2] != self.rows[-1][2] + 1):
            self.diagnostics.count("frame_discontinuities")
            self.diagnostics.state(last_discontinuity={"previous": self.rows[-1], "current": key})
            self.reset()
        self.rows.append(key)
        self.diagnostics.state(history_frames=len(self.rows), required_frames=self.size, frame_key=key)
        # LiveObservation 每帧都会创建新Tensor，保留只读引用即可；逐字段clone会阻塞四路帧队列。
        # 超出完整感受野时重新播种；不能跳过中间帧却继续沿用旧卷积缓存。
        if len(self.pending_observations) == self.size:
            self.reseed = True
        self.pending_observations.append({k: torch.as_tensor(v).detach().cpu() for k, v in observation.items()})

    @property
    def ready(self) -> bool:
        return len(self.rows) == self.size

    def forward(self, context=None):
        if self.inflight is not None:
            if self.asynchronous and context is not None:
                self._refresh(context)
            return self._receive()
        started_at = time.perf_counter()
        if not self.pending_observations:
            if self.asynchronous:
                return None
            if self.last_logits is None:
                raise RuntimeError("中央推理请求没有新增游戏帧")
            return self.last_logits, self.last_value
        if not self.ready:
            raise ValueError(f"TCN 连续历史不足 {self.size} 帧")
        rows = list(self.pending_observations)
        self.request_id += 1
        self.diagnostics.count("requests")
        self.diagnostics.observe(new_frames=len(rows))
        self.diagnostics.state(request_id=self.request_id, request_pending=True)
        # 张量只写固定共享槽，通知队列不再承载 torch.save 的大字节串。
        publish_observations(self.slot, rows, self.rows[-1], self.reseed)
        self.inflight_rows = rows
        self.inflight_reseed = self.reseed
        self.pending_observations.clear()
        sent_at = time.perf_counter()
        self.diagnostics.observe(encode_ms=(sent_at - started_at) * 1000, tensor_queue_bytes=0)
        self.requests.put({"kind": "forward", "env_id": self.env_id, "length": len(rows),
                           "version": self.version, "reseed": self.reseed,
                           "frame_key": self.rows[-1], "generation": self.generation,
                           "request_id": self.request_id, "sent_at": sent_at})
        self.reseed = False
        self.inflight = (started_at, sent_at, self.generation, self.version, context)
        return self._receive()

    def _refresh(self, context):
        started, sent, generation, version, old_context = self.inflight
        if generation != self.generation or version != self.version or old_context is None:
            return
        if not self.pending_observations:
            return
        rows = self.inflight_rows + list(self.pending_observations)
        reseed = self.inflight_reseed or self.reseed or len(rows) > self.size
        rows = rows[-self.size:]
        if publish_observations(self.slot, rows, self.rows[-1], reseed, refresh=True):
            # 只有中央尚未领取的请求允许刷新；上下文与输入在同一 Worker 顺序提交。
            self.inflight_rows = rows
            self.inflight_reseed = reseed
            self.pending_observations.clear()
            self.reseed = False
            self.inflight = (started, sent, generation, version, context)
            self.diagnostics.count("mailbox_refreshes")

    def _receive(self):
        started_at, sent_at, generation, version, context = self.inflight
        try:
            payload = self.response.get_nowait() if self.asynchronous else self.response.get(timeout=30)
        except queue.Empty as error:
            if self.asynchronous and time.perf_counter() - sent_at < 30:
                return None
            self.diagnostics.count("timeouts")
            raise RuntimeError("中央GPU推理30秒未响应") from error
        self.inflight = None
        self.inflight_rows = []
        returned_at = time.perf_counter()
        result = payload
        self.diagnostics.observe(roundtrip_ms=(time.perf_counter() - started_at) * 1000,
                                 response_wait_ms=(returned_at - sent_at) * 1000,
                                 response_decode_ms=(time.perf_counter() - returned_at) * 1000,
                                 response_tensor_queue_bytes=0)
        self.diagnostics.state(request_pending=False)
        if "error" in result:
            raise RuntimeError(result["error"])
        if result["version"] != version:
            raise RuntimeError("中央推理策略版本不一致")
        if result["request_id"] != self.request_id:
            raise RuntimeError("中央推理响应请求编号不匹配")
        if result["env_id"] != self.env_id or result["generation"] != generation:
            raise RuntimeError("中央推理响应环境或历史代次不匹配")
        if generation != self.generation or version != self.version:
            self.diagnostics.count("discard_invalidated_response")
            return None
        self.result_context = context
        if context is not None:
            payload = context[1]
            expected_key = (int(payload.gameProcessId), int(payload.currentRound), int(payload.battleFrame))
            if tuple(result["frame_key"]) != expected_key:
                raise RuntimeError("中央推理响应与决策观测帧不匹配")
        self.diagnostics.count("responses")
        self.diagnostics.count(result["backend"])
        self.diagnostics.observe(**result["timings"], batch_size=result["batch_size"])
        self.diagnostics.observe(consumed_frames=result["consumed_frames"])
        self.last_memory = self.slot["memory"]
        self.diagnostics.state(tcn_segments=result["tcn_segments"])
        self.last_schedule = result["schedule"]
        self.diagnostics.state(schedule=self.last_schedule, tcn_backend=result["tcn_backend"])
        self.diagnostics.observe(tick_late_ms=self.last_schedule["tick_late_ms"])
        self.last_batch_size = int(result["batch_size"])
        self.last_backend = result["backend"]
        self.server_state_active = True
        with self.slot["lock"]:
            self.last_logits = self.slot["logits"].clone()[None]
            self.last_value = self.slot["value"].clone()[None]
        return self.last_logits, self.last_value

    def policy_memory(self) -> torch.Tensor:
        if self.last_memory is None:
            raise ValueError("中央推理尚未返回策略历史")
        with self.slot["lock"]:
            return self.last_memory.clone()[None]
