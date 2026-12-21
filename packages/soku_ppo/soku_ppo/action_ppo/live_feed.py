"""按文件位置增量推送事件；慢客户端明确报告缺口，不用最后一条覆盖中间动作。"""
from collections import Counter, deque
import json
import threading
import time
import uuid

from soku_ppo.action_level.actions import ACTION_ORDER, AgentAction
from soku_ppo.action_level.catalog import SPECS
from .battle_trace import ATTACK_KINDS
from .chain_evidence import execution_evidence


class JsonTail:
    def __init__(self, path):
        self.path = path
        self.offset = None

    def read(self):
        if not self.path.exists():
            return []
        size = self.path.stat().st_size
        initial = self.offset is None or size < self.offset
        if initial:
            self.offset = max(0, size - 262144)
        rows = []
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            if initial and self.offset:
                stream.readline()
                self.offset = stream.tell()
            limit = self.offset + 2097152
            while stream.tell() < limit:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                try:
                    rows.append(json.loads(line))
                except (ValueError, UnicodeDecodeError):
                    continue
        return rows


class LiveFeed:
    def __init__(self, output):
        self.output = output
        self.generation = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.tails = {}
        self.events = deque(maxlen=4096)
        self.sequence = 0
        self.last_refresh = 0.
        self.decisions = {}
        self.results = {}
        self.modes = {}
        self.states = {}
        self.sessions = {}
        self.cancel_events = {}
        try:
            config = json.loads((output / "run_config.json").read_text(encoding="utf-8-sig"))
            self.action_names = config["contract"]["actions"]
        except (OSError, ValueError, KeyError):
            self.action_names = [a.value for a in ACTION_ORDER]

    def _tail(self, path):
        return self.tails.setdefault(path, JsonTail(path)).read()

    def _legacy_decision(self, row):
        attacks = []
        for name, legal in zip(self.action_names, row.get("mask", [])):
            try:
                if legal and SPECS[AgentAction(name)].kind in ATTACK_KINDS:
                    attacks.append(name)
            except ValueError:
                pass
        probabilities = row.get("probabilities")
        return {k: v for k, v in {**row, "type": "decision", "attack_options": attacks,
                "attack_cancel_available": 300 <= row.get("source_action", -1) < 600 and bool(attacks),
                "wait_probability": probabilities[self.action_names.index("WAIT")]
                    if probabilities and "WAIT" in self.action_names else None}.items()
                if k not in ("probabilities", "mask")}

    def _refresh(self):
        if time.monotonic() - self.last_refresh < .09:
            return
        self.last_refresh = time.monotonic()
        directories = sorted(p for p in self.output.glob("env*") if p.is_dir()) or [self.output]
        batch = []
        for directory in directories:
            name = directory.name if directory != self.output else "env0"
            trace = directory / "live_events.jsonl"
            if trace.exists():
                self.modes[name] = "frame_trace"
                rows = self._tail(trace)
            else:
                self.modes[name] = "legacy_audit"
                rows = [self._legacy_decision(r) for r in self._tail(directory / "decisions.jsonl")]
                for r in self._tail(directory / "transition_audit.jsonl"):
                    rows.append({"type": "result", "time": r.get("time"), "token": r.get("source_token"),
                                 "side": r.get("side", 0), "requested": r.get("requested_agent_action"),
                                 "source": r.get("source_game_action"), "actual": r.get("actual_game_action"),
                                 "expected": r.get("expected_game_actions"), "result": r.get("result"),
                                 "reason": r.get("failure_reason"), "command_recognized": r.get("command_recognized"),
                                 "frames_to_transition": r.get("frames_to_transition"),
                                 "verification_basis": r.get("verification_basis"),
                                 "evidence": execution_evidence(r)})
            batch.extend({**row, "window": name} for row in rows)
        # 文件可能分批写完，只保证各文件记录不遗漏；墙钟用于呈现，不当作取消证据。
        batch.sort(key=lambda row: row.get("time") or 0)
        for row in batch:
            name = row["window"]
            run_id = row.get("run_id")
            if run_id is not None and run_id != self.sessions.get(name):
                self.sessions[name] = run_id
                self.decisions[name] = deque(maxlen=200)
                self.results[name] = deque(maxlen=200)
                self.cancel_events[name] = deque(maxlen=200)
                self.states.pop(name, None)
            self.sequence += 1
            row["id"] = self.sequence
            self.events.append(row)
            if row.get("side", 0) != 0:
                continue
            if row["type"] == "decision":
                self.decisions.setdefault(name, deque(maxlen=200)).append(row)
            elif row["type"] == "result":
                self.results.setdefault(name, deque(maxlen=200)).append(row)
            elif row["type"] == "cancel":
                self.cancel_events.setdefault(name, deque(maxlen=200)).append(row)
            elif row["type"] == "state":
                self.states[name] = row

    def snapshot(self, cursor=0):
        with self.lock:
            self._refresh()
            # 服务重启后旧 EventSource ID 可能大于新服务计数，需重新发送当前缓冲。
            if cursor > self.sequence:
                cursor = 0
            missed = max(0, self.events[0]["id"] - cursor - 1) if self.events and cursor else 0
            events = [r for r in self.events if r["id"] > cursor]
            windows = {}
            for name, mode in self.modes.items():
                ds = list(self.decisions.get(name, []))
                rs = list(self.results.get(name, []))
                opportunities = [r for r in ds if r.get("attack_cancel_available")]
                half = min(100, len(ds) // 2)
                older, newer = (ds[-2 * half:-half], ds[-half:]) if half else ([], [])
                outcomes = Counter(r.get("result") for r in rs)
                edges = Counter(r.get("evidence", {}).get("kind") for r in rs)
                probabilities = [r["wait_probability"] for r in ds if r.get("wait_probability") is not None]
                windows[name] = {"mode": mode, "state": self.states.get(name),
                    # 重连时最新选择仍可见，不依赖它是否还在事件游标之后。
                    "latest_decision": ds[-1] if ds else None,
                    "latest_result": rs[-1] if rs else None,
                    "recent_decisions": ds[-20:],
                    "sample_size": len(ds), "wait_count": sum(r.get("action") == "WAIT" for r in ds),
                    "mean_wait_probability": sum(probabilities) / len(probabilities) if probabilities else None,
                    "trend_size": half, "previous_wait": sum(r.get("action") == "WAIT" for r in older),
                    "latest_wait": sum(r.get("action") == "WAIT" for r in newer),
                    "cancel_opportunities": len(opportunities),
                    "wait_with_cancel": sum(r.get("action") == "WAIT" for r in opportunities),
                    "outcomes": outcomes, "execution_evidence": edges,
                    "recent_cancel_chains": list(self.cancel_events.get(name, []))[-8:]}
            return {"cursor": self.sequence, "generation": self.generation, "server_time": time.time(), "missed": missed,
                    "events": events, "windows": windows}
