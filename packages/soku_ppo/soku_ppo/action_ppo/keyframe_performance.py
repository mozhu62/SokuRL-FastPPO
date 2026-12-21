"""只在日志边界汇总设备统计，分开记录有效监督吞吐和历史计算吞吐。"""
import time
import torch

PERFORMANCE_KEYS = frozenset(("cpu_threads", "cache_gb", "loader_workers",
                              "loader_lookahead_batches", "prefetch_batches", "preload_replays"))


def resume_performance_changes(previous, current):
    changes = {key: dict(before=previous.get(key), after=current.get(key))
               for key in previous.keys() | current.keys() if previous.get(key) != current.get(key)}
    forbidden = set(changes) - PERFORMANCE_KEYS
    if forbidden:
        raise ValueError("续训训练合同变化，禁止作为性能优化加载：" + ", ".join(sorted(forbidden)))
    return changes


class TrainingPerformance:
    def __init__(self, step, samples):
        self.started = time.perf_counter()
        self.step, self.samples = step, samples
        self.rows = []

    def append(self, batch, compute_start, compute_end):
        self.rows.append((batch.metrics, batch.upload_start, batch.ready, compute_start, compute_end))

    def publish(self, step, samples, device):
        # GPU 事件耗时只表示 stream 上的工作；墙钟吞吐包含读取、验证和保存的等待。
        torch.cuda.current_stream(device).synchronize()
        now = time.perf_counter()
        elapsed = now-self.started
        rows = self.rows
        result = dict(window_seconds=elapsed, window_updates_per_second=(step-self.step)/elapsed,
            window_supervised_frames_per_second=(samples-self.samples)/elapsed,
            window_context_frame_slots_per_second=sum(row[0]["context_frame_slots"] for row in rows)/elapsed,
            data_wait_seconds=sum(row[0]["data_wait_seconds"] for row in rows),
            data_sample_seconds=sum(row[0]["data_sample_seconds"] for row in rows),
            pin_memory_seconds=sum(row[0]["pin_memory_seconds"] for row in rows),
            h2d_submit_seconds=sum(row[0]["h2d_submit_seconds"] for row in rows),
            h2d_gpu_seconds=sum(row[1].elapsed_time(row[2]) for row in rows)/1000,
            compute_gpu_seconds=sum(row[3].elapsed_time(row[4]) for row in rows)/1000,
            measured_batches=len(rows))
        self.started, self.step, self.samples = now, step, samples
        self.rows.clear()
        return result
