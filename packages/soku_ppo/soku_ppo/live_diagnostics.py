"""低频写盘的实战链路诊断；计时只用于观测，不参与控制决策。"""
from collections import Counter, defaultdict, deque
from threading import Lock
from functools import wraps
import time


# 仅保留闭环关键耗时；微操作计时不进入锁和统计缓冲。
KEY_TIMINGS = frozenset({
    "steady_forward_ms", "seed_forward_ms", "policy_sampling_ms", "decide_total_ms",
    "ingest_batch_ms", "observation_to_send_ms", "readback_observed_ms", "capture_oldest_ms",
    "roundtrip_ms",
})


class LiveDiagnostics:
    def __init__(self):
        self.lock = Lock()
        self.counts = Counter()
        self.samples = defaultdict(lambda: deque(maxlen=2048))
        self.latest = {}
        self.started = time.monotonic()
        self.window_seconds = 5.0

    def enabled(self, name):
        return name in KEY_TIMINGS

    def count(self, name, amount=1):
        if not amount:
            return
        with self.lock:
            self.counts[name] += amount

    def observe(self, **values):
        values = {name: value for name, value in values.items() if self.enabled(name)}
        if not values:
            return
        now = time.monotonic()
        with self.lock:
            for name, value in values.items():
                self.samples[name].append((now, float(value)))

    def state(self, **values):
        with self.lock:
            self.latest.update(values)

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            samples = {}
            for name, values in self.samples.items():
                while values and values[0][0] < now - self.window_seconds:
                    values.popleft()
                if values:
                    samples[name] = [value for _, value in values]
            counts, latest = dict(self.counts), dict(self.latest)
        # 排序放在锁外，不阻塞采集线程或推理线程。
        metrics = {}
        for name, values in samples.items():
            rows = sorted(values)
            metrics[name] = {"n": len(rows), "mean": sum(rows) / len(rows), "p50": rows[len(rows) // 2],
                             "p95": rows[min(len(rows) - 1, int(len(rows) * .95))],
                             "max": rows[-1], "last": values[-1]}
        return {"elapsed_s": now - self.started, "window_s": self.window_seconds,
                "counts": counts, "metrics": metrics, "latest": latest}


def timed_method(name):
    def decorate(function):
        @wraps(function)
        def wrapped(self, *args, **kwargs):
            diagnostics = self.live_diagnostics
            if not diagnostics.enabled(name):
                return function(self, *args, **kwargs)
            started = time.perf_counter()
            try:
                return function(self, *args, **kwargs)
            finally:
                diagnostics.observe(**{name: (time.perf_counter() - started) * 1000})
        return wrapped
    return decorate
