"""关键帧 BC 的有界 CPU 预取、锁页内存及独立 CUDA 上传队列。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
import numpy as np
import torch
from .frame_history import FRAME_HISTORY
from .keyframe_labels import IGNORE


@dataclass
class PreparedKeyframeBatch:
    step: int
    observation: dict
    targets: torch.Tensor
    weights: torch.Tensor
    keyframes: torch.Tensor
    host: dict
    ready: torch.cuda.Event
    upload_start: torch.cuda.Event
    metrics: dict


def prepare_batch(batch, step, device, stream, sampled_seconds):
    observation, targets, weights, keyframes = batch
    started = time.perf_counter()
    main_targets = targets[:, FRAME_HISTORY-1:]
    metrics = dict(data_sample_seconds=sampled_seconds,
        supervised_frames=int(np.count_nonzero(main_targets != IGNORE)),
        keyframes=int(np.count_nonzero(keyframes[:, FRAME_HISTORY-1:])),
        context_frame_slots=int(observation["frame_valid"].sum()))
    arrays = dict(observation, _targets=main_targets, _weights=weights[:, FRAME_HISTORY-1:],
                  _keyframes=keyframes[:, FRAME_HISTORY-1:])
    host = {key: torch.from_numpy(np.ascontiguousarray(value)).pin_memory() for key, value in arrays.items()}
    metrics["pin_memory_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    with torch.cuda.device(device), torch.cuda.stream(stream):
        upload_start = torch.cuda.Event(enable_timing=True)
        ready = torch.cuda.Event(enable_timing=True)
        upload_start.record(stream)
        uploaded = {key: value.to(device, non_blocking=True) for key, value in host.items()}
        ready.record(stream)
    metrics["h2d_submit_seconds"] = time.perf_counter() - started
    return PreparedKeyframeBatch(step, {k: v for k, v in uploaded.items() if k not in (
        "_targets", "_weights", "_keyframes")}, uploaded["_targets"], uploaded["_weights"],
        uploaded["_keyframes"], host, ready, upload_start, metrics)


class KeyframeBatchPrefetch:
    def __init__(self, store, config, start_step, device, *, validation=False):
        self.store, self.config, self.device = store, config, device
        self.validation = validation
        self.next_step = start_step
        self.total = config["validation_batches"] if validation else config["steps"]
        self.stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="keyframe-batch")
        self.pending = deque()
        self.inflight = deque()
        self.closed = False
        self.depth = config.get("prefetch_batches", 3)
        try:
            for _ in range(self.depth):
                self._submit()
        except BaseException:
            self.close()
            raise

    def _prepare(self, step):
        cfg = self.config
        started = time.perf_counter()
        if self.validation:
            rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], 999, step]))
            split, weight = "validation", 1.
        else:
            ahead = cfg.get("loader_lookahead_batches", 4)
            self.store.prime_steps(cfg["seed"], step, min(self.total, step+ahead+1), cfg["batch_size"])
            rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], step]))
            split, weight = "train", cfg["keyframe_weight"]
        batch = self.store.sample(rng, cfg["batch_size"], cfg["sequence_length"], split, weight)
        return prepare_batch(batch, step, self.device, self.stream, time.perf_counter()-started)

    def _submit(self):
        if not self.closed and self.next_step < self.total:
            self.pending.append(self.executor.submit(self._prepare, self.next_step))
            self.next_step += 1

    def get(self):
        started = time.perf_counter()
        batch = self.pending.popleft().result()
        batch.metrics["data_wait_seconds"] = time.perf_counter()-started
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(batch.ready)
        for tensor in (*batch.observation.values(), batch.targets, batch.weights, batch.keyframes):
            tensor.record_stream(stream)
        # 主机页内存必须活到异步上传完成；计算前取下一批时也不能提前复用。
        while self.inflight and self.inflight[0].ready.query():
            self.inflight.popleft()
        self.inflight.append(batch)
        self._submit()
        return batch

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            self.stream.synchronize()
            self.pending.clear()
            self.inflight.clear()
