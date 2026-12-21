"""监控侧增量读取奖励事件；不轮询整份大日志，不触碰训练/游戏进程。"""
from collections import deque
import json
import os
import threading
import time


class EventTail:
    def __init__(self, path):
        self.path = path
        self.offset = None
        self.identity = None
        self.pending = b""
        self.events = deque(maxlen=160)
        self.decisions = {}
        self.skipped_bytes = 0
        self.error = ""
        self.generation = 0

    def read(self, started_at, expected_pid):
        try:
            with self.path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                reset = self.offset is None or identity != self.identity or stat.st_size < self.offset
                if reset:
                    self.generation += 1
                    self.events.clear()
                    self.decisions.clear()
                    self.pending = b""
                    self.offset = max(0, stat.st_size - 1024 * 1024)
                    self.identity = identity
                # 网页长时间关闭后只追最新尾部；明确报告跳过字节，不能假称全量账本。
                jumped = stat.st_size - self.offset > 2 * 1024 * 1024
                if jumped:
                    new_offset = max(0, stat.st_size - 1024 * 1024)
                    self.skipped_bytes += new_offset - self.offset
                    self.offset, self.pending = new_offset, b""
                stream.seek(self.offset)
                if (reset or jumped) and self.offset:
                    stream.readline()
                start = stream.tell() - len(self.pending)
                raw = self.pending + stream.read(2 * 1024 * 1024)
                self.offset = stream.tell()
            lines = raw.split(b"\n")
            self.pending = lines.pop()
            if len(self.pending) > 1024 * 1024:
                self.skipped_bytes += len(self.pending)
                self.pending = b""
            for line in lines:
                line_id = start
                start += len(line) + 1
                if b'"ppo_debug_reward"' not in line and b'"ppo_debug_buffer_' not in line:
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if not isinstance(row, dict):
                    continue
                if row.get("time", 0) < started_at or (expected_pid and row.get("pid") != expected_pid):
                    continue
                key = str(row.get("decision_id"))
                if row.get("kind") == "ppo_debug_reward":
                    self.events.append({**row, "id": f"{self.generation}:{line_id}"})
                elif row.get("kind") in ("ppo_debug_buffer_accepted", "ppo_debug_buffer_discarded"):
                    self.decisions[key] = {name: row.get(name) for name in (
                        "kind", "acknowledged", "policy_trainable", "reason", "buffer_reward", "discarded_reward")}
                    if len(self.decisions) > 512:
                        self.decisions.pop(next(iter(self.decisions)))
            self.error = ""
        except OSError as error:
            self.error = str(error)
        return [{**row, "buffer": self.decisions.get(str(row.get("decision_id")))} for row in self.events]


class RewardFeed:
    def __init__(self, output):
        self.output = output
        self.tails = {}
        self.lock = threading.Lock()

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def _snapshot(self):
        now = time.time()
        try:
            status = json.loads((self.output / "parallel_status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status = {}
        started_at = status.get("started_at", 0)
        online = bool(status and now - status.get("time", 0) <= 15
                      and status.get("stage") not in ("stopped", "error", "stale"))
        result, active_keys = [], set()
        for env in status.get("envs", []):
            env_id = env.get("env_id")
            if type(env_id) is not int or not 0 <= env_id < 4:
                continue
            root = self.output / "workers" / f"env_{env_id}" / "train_"
            try:
                session = max((path for path in root.iterdir() if path.is_dir()),
                              key=lambda path: path.name, default=None)
            except OSError:
                session = None
            key = (env_id, str(session), started_at, env.get("pid"))
            active_keys.add(key)
            if session and key not in self.tails:
                self.tails[key] = EventTail(session / "events.jsonl")
            tail = self.tails.get(key)
            events = tail.read(started_at, env.get("pid")) if tail else []
            result.append(dict(env_id=env_id, pid=env.get("pid"), state=env.get("state"),
                               session=session.name if session else None, online=online,
                               events=events, skipped_bytes=tail.skipped_bytes if tail else 0,
                               error=tail.error if tail else "等待 Worker 会话"))
        self.tails = {key: value for key, value in self.tails.items() if key in active_keys}
        return dict(now=now, online=online, enabled=status.get("live_reward_events"),
                    session=status.get("session"), envs=result)
