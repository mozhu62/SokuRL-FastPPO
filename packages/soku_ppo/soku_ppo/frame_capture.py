"""游戏共享内存只有采集线程读取，奖励和观测仍由 Worker 按序处理。"""
from collections import deque
from threading import Event, Lock, Thread
import time

from .frame_stream import FrameStream


class CapturedFrameStream:
    def __init__(self, pid, diagnostics, capacity=1024):
        self.pid = pid
        self.diagnostics = diagnostics
        self.capacity = capacity
        self.frames = deque()
        self.lock = Lock()
        self.stopping = Event()
        self.reconnect = Event()
        self.dropped = 0
        self.error = None
        self.address = None
        self.latest = 0
        self.kernel = None
        self.thread = Thread(target=self._capture, name=f"frame-capture-{pid}", daemon=True)
        self.thread.start()

    def _capture(self):
        stream = None
        try:
            stream = FrameStream(self.pid)
            self.kernel = stream.kernel
            while not self.stopping.is_set():
                if self.reconnect.is_set():
                    stream.close()
                    with self.lock:
                        self.frames.clear()
                        self.latest = 0
                        self.address = None
                    self.reconnect.clear()
                frames, dropped = stream.read()
                with self.lock:
                    self.address = stream.address
                    self.latest = stream.latest_serial()
                    self.dropped += dropped
                    for frame in frames:
                        if len(self.frames) == self.capacity:
                            self.frames.popleft()
                            self.dropped += 1
                        self.frames.append((frame, time.perf_counter()))
                    depth = len(self.frames)
                if frames or dropped:
                    self.diagnostics.state(capture_buffer_frames=depth)
                    self.diagnostics.count("captured_frames", len(frames))
                self.stopping.wait(.001)
        except BaseException as error:
            self.error = error
        finally:
            if stream is not None:
                stream.close()

    def read(self):
        if self.error is not None:
            raise RuntimeError("独立帧采集失败") from self.error
        with self.lock:
            items = list(self.frames)
            self.frames.clear()
            dropped, self.dropped = self.dropped, 0
        if items:
            self.diagnostics.observe(capture_oldest_ms=(time.perf_counter() - items[0][1]) * 1000)
        return [frame for frame, _ in items], dropped

    def latest_serial(self):
        return self.latest

    def tick_ms(self):
        return int(self.kernel.GetTickCount64()) if self.kernel is not None else 0

    def close(self):
        # Runtime 在失联时调用 close 后会重试 read；真正退出使用 shutdown。
        self.reconnect.set()

    def shutdown(self):
        self.stopping.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError("游戏帧采集线程未能退出")
