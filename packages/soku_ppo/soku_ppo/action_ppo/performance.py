"""轻量实测统计，固定窗口避免长期训练无限累积计时样本。"""
from collections import defaultdict, deque
import time


class Performance:
    def __init__(self):
        self.samples = defaultdict(lambda: deque(maxlen=2048))
        self.counts = defaultdict(int)
        self.previous = None
        self.battle_observations = self.battle_missed_frames = self.battle_gap_events = 0
        self.battle_frames = self.battle_seconds = 0.
        self.poll_timeouts = 0

    def timing(self, name, elapsed):
        self.samples[name].append(elapsed * 1000)
        self.counts[name] += 1

    def observe(self, state):
        now = time.perf_counter()
        previous = self.previous
        if previous is None:
            self.previous = (state, now)
            return
        old, stamp = previous
        if not (state.in_battle and old.in_battle and (state.pid, state.round) == (old.pid, old.round)):
            self.previous = (state, now)
            return
        delta = state.frame - old.frame
        if delta <= 0:
            if delta < 0:
                self.previous = (state, now)
            return
        self.previous = (state, now)
        self.battle_observations += 1
        self.battle_frames += delta
        self.battle_seconds += now - stamp
        self.battle_missed_frames += max(0, delta - 1)
        self.battle_gap_events += int(delta > 1)

    def snapshot(self):
        timings = {}
        for key, values in self.samples.items():
            ordered = sorted(values)
            n = len(ordered)
            timings[key] = {"calls": self.counts[key], "window_samples": n,
                "mean_ms": sum(ordered) / n, "p50_ms": ordered[int((n - 1) * .5)],
                "p95_ms": ordered[int((n - 1) * .95)], "p99_ms": ordered[int((n - 1) * .99)],
                "max_ms": ordered[-1]}
        return {"timings": timings, "state_poll_timeouts": self.poll_timeouts, "battle_observations": self.battle_observations,
            # 这里统计最新控制快照之间的距离；真实缺帧须以队列回补后的 frame_delivery 为准。
            "battle_control_skipped_frames": self.battle_missed_frames,
            "battle_control_gap_fraction": self.battle_missed_frames / max(1, self.battle_frames),
            "battle_missed_frames": self.battle_missed_frames, "battle_gap_events": self.battle_gap_events,
            "battle_gap_fraction": self.battle_missed_frames / max(1, self.battle_frames),
            "battle_game_fps": self.battle_frames / max(.001, self.battle_seconds),
            "battle_sample_fps": self.battle_observations / max(.001, self.battle_seconds)}
