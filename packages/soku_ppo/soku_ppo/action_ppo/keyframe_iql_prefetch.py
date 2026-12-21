"""IQL 当前/后继状态使用同一锁页上传队列，不在每个优化器前重新解压回放。"""
from dataclasses import dataclass
import time
import numpy as np
import torch
from .keyframe_prefetch import KeyframeBatchPrefetch
from .keyframe_labels import IGNORE


@dataclass
class IQLBatch:
    step: int
    observation: dict
    successor: dict
    payload: dict
    host: dict
    ready: torch.cuda.Event
    upload_start: torch.cuda.Event
    metrics: dict


class KeyframeIQLPrefetch(KeyframeBatchPrefetch):
    def _prepare(self, step):
        cfg = self.config
        started = time.perf_counter()
        if self.validation:
            rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], 999, step]))
            split, weight = "validation", 1.
        else:
            self.store.prime_steps(cfg["seed"], step,
                min(self.total, step+cfg["loader_lookahead_batches"]+1), cfg["batch_size"])
            rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], step]))
            split, weight = "train", cfg["keyframe_weight"]
        current, successor, payload = self.store.sample(
            rng, cfg["batch_size"], cfg["sequence_length"], split, weight)
        metrics = dict(data_sample_seconds=time.perf_counter()-started,
            supervised_frames=int((payload["targets"] != IGNORE).sum()),
            keyframes=int(payload["keyframes"].sum()), td_frames=int(payload["td_valid"].sum()),
            context_frame_slots=int(current["frame_valid"].sum()+successor["frame_valid"].sum()))
        started = time.perf_counter()
        arrays = {f"{prefix}/{key}": value for prefix, group in (
            ("current", current), ("next", successor), ("td", payload)) for key, value in group.items()}
        host = {key: torch.from_numpy(np.ascontiguousarray(value)).pin_memory() for key, value in arrays.items()}
        metrics["pin_memory_seconds"] = time.perf_counter()-started
        started = time.perf_counter()
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            upload_start, ready = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            upload_start.record(self.stream)
            uploaded = {key: value.to(self.device, non_blocking=True) for key, value in host.items()}
            ready.record(self.stream)
        metrics["h2d_submit_seconds"] = time.perf_counter()-started
        group = lambda prefix: {key.split("/", 1)[1]: value for key, value in uploaded.items()
                                if key.startswith(prefix+"/")}
        return IQLBatch(step, group("current"), group("next"), group("td"), host, ready, upload_start, metrics)

    def get(self):
        started = time.perf_counter()
        batch = self.pending.popleft().result()
        batch.metrics["data_wait_seconds"] = time.perf_counter()-started
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(batch.ready)
        for tensor in (*batch.observation.values(), *batch.successor.values(), *batch.payload.values()):
            tensor.record_stream(stream)
        while self.inflight and self.inflight[0].ready.query():
            self.inflight.popleft()
        self.inflight.append(batch)
        self._submit()
        return batch
