"""有界的关键路径耗时；设备异步提交耗时不冒充 CUDA kernel 耗时。"""
import time
from collections import defaultdict, deque

import numpy as np
import torch


class Stages:
    def __init__(self, cuda_device=None):
        self.last = time.perf_counter()
        self.values = {}
        self.cuda_device = cuda_device
        self.events = []
        if cuda_device is not None:
            self._event("start")

    def _event(self, name):
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.cuda_device))
        self.events.append((name, event))

    def mark(self, name):
        now = time.perf_counter()
        self.values[name] = (now - self.last) * 1000
        self.last = now
        if self.cuda_device is not None and name != "action_and_display":
            self._event(name)

    def finish_gpu(self):
        # 只抽样已完成的区间，不为日志强制同步 GPU。区间包括流空闲，不是纯 kernel 时间。
        for (previous_name, before), (name, after) in zip(self.events, self.events[1:]):
            if after.query():
                self.values[f"gpu_stream_sample/{name}"] = before.elapsed_time(after)


class LiveTiming:
    def __init__(self):
        self.rows = defaultdict(lambda: deque(maxlen=2048))
        self.last = time.monotonic()
        self.latest = {}
        self.sent = 0
        self.send_hz = 0.0

    def add(self, **values):
        for key, value in values.items():
            self.rows[key].append(float(value))

    def publish(self):
        now = time.monotonic()
        if now - self.last < 5:
            return
        self.send_hz = self.sent / (now - self.last)
        self.sent = 0
        self.last = now
        self.latest = {key: {"n": len(rows), "p50_ms": float(np.percentile(rows, 50)),
                             "p95_ms": float(np.percentile(rows, 95)), "max_ms": max(rows)}
                       for key, rows in self.rows.items() if rows}
        self.rows.clear()
        if self.latest:
            print(f"IQL关键耗时 最近5秒 send_hz={self.send_hz:.1f} P95(ms): " + " ".join(
                f"{key}={row['p95_ms']:.2f}" for key, row in self.latest.items()), flush=True)
