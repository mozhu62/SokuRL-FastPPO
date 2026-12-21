"""多批次 CPU 构建与独立 CUDA stream 上传，主线程只接收可用批次。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
import numpy as np
import torch
from .frame_history import stack_observations
from .offline_bc_cache import batch_arrays


@dataclass
class PreparedBatch:
    inputs: dict
    target: torch.Tensor
    ready: torch.cuda.Event
    host_tensors: dict
    metrics: dict


class BatchPrefetch:
    def __init__(self, sample, start_step, total_steps, device, batches=4):
        self.sample, self.next_step, self.total_steps = sample, start_step, total_steps
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bc-batch")
        self.pending = deque()
        for _ in range(batches):
            self.submit()

    def prepare(self, step):
        started = time.perf_counter()
        observations, labels = self.sample(step)
        sampled = time.perf_counter()
        arrays = batch_arrays(observations) if hasattr(observations[0], "packed_replay") else stack_observations(observations)
        built = time.perf_counter()
        valid_slots = int(arrays["frame_valid"].sum())
        host = {key: torch.from_numpy(value).pin_memory() for key, value in arrays.items()}
        host["target"] = torch.from_numpy(np.asarray(labels, np.int64)).pin_memory()
        pinned = time.perf_counter()
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            inputs = {key: value.to(self.device, non_blocking=True) for key, value in host.items() if key != "target"}
            target = host["target"].to(self.device, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(self.stream)
        return PreparedBatch(inputs, target, ready, host,
            dict(data_sample_seconds=sampled-started, batch_build_seconds=built-sampled,
                 pin_memory_seconds=pinned-built, h2d_submit_seconds=time.perf_counter()-pinned,
                 supervised_samples=len(labels), context_frame_slots=valid_slots))

    def submit(self):
        if self.next_step < self.total_steps:
            self.pending.append(self.executor.submit(self.prepare, self.next_step))
            self.next_step += 1

    def get(self):
        started = time.perf_counter()
        batch = self.pending.popleft().result()
        wait = time.perf_counter()-started
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(batch.ready)
        # 批次在上传 stream 分配，但在训练 stream 使用；防止缓存分配器过早复用。
        for tensor in (*batch.inputs.values(), batch.target):
            tensor.record_stream(stream)
        self.submit()
        batch.metrics["data_wait_seconds"] = wait
        return batch

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.stream.synchronize()
        self.pending.clear()
