"""学习线程只更新轻量快照，控制线程低频打印，避免训练日志阻塞控制。"""
from __future__ import annotations

import threading
import time


class LearnerProgress:
    def __init__(self):
        self.lock = threading.Lock()
        self.values = {}
        self.started = self.changed = time.monotonic()

    def reset(self):
        with self.lock:
            self.started = self.changed = time.monotonic()
            self.values = {"phase": "准备本场训练"}

    def update(self, values):
        with self.lock:
            self.values = dict(values)
            self.changed = time.monotonic()

    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            return {**self.values, "total_seconds": now - self.started,
                    "seconds_since_progress": now - self.changed}

    def describe(self):
        row = self.snapshot()
        detail = row.get("phase", "等待学习器")
        if row.get("epochs"):
            detail += f" | epoch={row.get('epoch', 0)}/{row['epochs']}"
        if row.get("minibatches"):
            detail += f" | batch={row.get('minibatch', 0)}/{row['minibatches']}"
        if row.get("eta_seconds") is not None:
            detail += f" | 预计剩余={row['eta_seconds']:.0f}s"
        return (f"训练进度：{detail} | 总耗时={row['total_seconds']:.0f}s "
                f"| 距上次进展={row['seconds_since_progress']:.0f}s")
