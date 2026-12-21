"""集中推理的统一时钟；缺帧环境不无限阻塞正在战斗的环境。"""
import math
import queue
import time


class InferenceSchedule:
    def __init__(self, actor, count):
        self.mode = actor.get("inference_schedule", "dynamic")
        self.hz = float(actor.get("inference_hz", 60.0))
        if self.mode not in ("dynamic", "fixed") or not math.isfinite(self.hz) or self.hz <= 0:
            raise ValueError("推理调度必须为 dynamic/fixed，频率必须为有限正数")
        self.period = 1 / self.hz
        self.count = count
        self.dynamic_wait = float(actor.get("dynamic_batch_wait_ms", 1.0)) / 1000
        self.next_tick = None
        self.tick = 0
        self.skipped_ticks = 0

    def collect(self, requests, stop):
        first = requests.get(timeout=.01)
        arrived = time.perf_counter()
        if self.mode == "fixed":
            if self.next_tick is None:
                self.next_tick = arrived + self.period
            # 只跳过已经过去的时钟点；积压的真实游戏帧仍由 TCN 按顺序消费。
            if self.next_tick < arrived:
                missed = math.floor((arrived - self.next_tick) / self.period)
                self.next_tick += missed * self.period
                self.skipped_ticks += missed
            deadline = self.next_tick
        else:
            deadline = arrived + self.dynamic_wait
        messages = [first]
        forwards = {first["env_id"]} if first["kind"] == "forward" else set()
        while not stop.is_set():
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            if len(forwards) == self.count:
                if self.mode == "fixed":
                    stop.wait(remaining)
                break
            try:
                message = requests.get(timeout=remaining)
            except queue.Empty:
                break
            if message["kind"] == "forward":
                if message["env_id"] in forwards:
                    raise RuntimeError("同一环境出现两个未完成推理请求")
                forwards.add(message["env_id"])
            messages.append(message)
        # 时钟边界收取已发布的其他环境，reset 不占推理名额。
        while len(forwards) < self.count:
            try:
                message = requests.get_nowait()
            except queue.Empty:
                break
            if message["kind"] == "forward":
                if message["env_id"] in forwards:
                    raise RuntimeError("同一环境出现两个未完成推理请求")
                forwards.add(message["env_id"])
            messages.append(message)
        now = time.perf_counter()
        self.tick += 1
        if self.mode == "fixed":
            self.next_tick = deadline + self.period
        return messages, arrived, {"mode": self.mode, "hz": self.hz, "tick": self.tick,
            "valid_envs": sorted(forwards), "missing_envs": sorted(set(range(self.count)) - forwards),
            "tick_late_ms": max(0, now - deadline) * 1000, "skipped_ticks": self.skipped_ticks}

    def pulse(self, stop):
        """连续发布模式由中央主动扫描，不再以首个 Worker 请求启动时钟。"""
        arrived = time.perf_counter()
        if self.next_tick is None:
            self.next_tick = arrived
        if arrived > self.next_tick + self.period:
            missed = math.floor((arrived - self.next_tick) / self.period)
            self.next_tick += missed * self.period
            self.skipped_ticks += missed
        deadline = self.next_tick
        stop.wait(max(0, deadline - arrived))
        self.next_tick = deadline + self.period
        self.tick += 1
        return arrived, {"mode": "continuous_fixed", "hz": self.hz, "tick": self.tick,
                         "tick_late_ms": max(0, time.perf_counter() - deadline) * 1000,
                         "skipped_ticks": self.skipped_ticks}
