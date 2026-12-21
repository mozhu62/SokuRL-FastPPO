"""增量读取审计文件，只做展示聚合，不加载模型或接管游戏。"""
from collections import Counter, defaultdict, deque
from itertools import zip_longest
import json
from pathlib import Path
import threading
import time
import psutil

from soku_ppo.action_level.actions import ACTION_ORDER
from .outcomes import OutcomeHistory


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


class WindowAudit:
    def __init__(self, directory, name):
        self.directory, self.name = directory, name
        self.offset = 0
        self.counts = defaultdict(Counter)
        self.reasons = Counter()
        self.recent = deque(maxlen=2000)
        self.invalid_lines = 0

    def refresh(self):
        path = self.directory / "transition_audit.jsonl"
        if not path.exists():
            return
        if path.stat().st_size < self.offset:
            self.offset = 0
            self.counts.clear()
            self.reasons.clear()
            self.recent.clear()
            self.invalid_lines = 0
        with path.open("rb") as stream:
            stream.seek(self.offset)
            while True:
                start = stream.tell()
                line = stream.readline()
                # 未写完的尾行留到下次，避免把正在落盘的记录当成损坏日志。
                if not line.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    self.invalid_lines += 1
                    continue
                action = row.get("requested_agent_action", "UNKNOWN")
                result = row.get("result", "UNKNOWN")
                counts = self.counts[action]
                counts["requests"] += 1
                counts[result] += 1
                rejected = row.get("outcome") in ("MASK_ALLOWED_BUT_REJECTED", "MASK_ALLOWED_BUT_NOT_EXECUTED")
                counts["mask_rejected"] += int(rejected)
                counts["game_action_matched"] += int(bool(row.get("game_action_matched")))
                counts["game_action_transitioned"] += int(bool(row.get("game_action_transitioned")))
                counts["input_intent_success"] += int(result == "SUCCESS" and row.get("verification_basis") in
                    ("INPUT_ACK_CONTROL_INTENT", "INPUT_ACK_WAIT", "INPUT_ACK_CHARGE_START", "CHARGE_START_AND_INPUT_ACK", "CHARGE_BUTTON_RELEASE_ACK", "FORWARD_DASH_CONTINUATION_INPUT_ACK"))
                counts["parser_recognized"] += int(row.get("command_recognized") is True)
                counts["parser_not_recognized"] += int(row.get("command_recognized") is False)
                recognized_no_transition = (result in ("FAILED", "TIMEOUT") and
                    row.get("command_recognized") is True and not row.get("game_action_matched"))
                counts["recognized_no_transition"] += int(recognized_no_transition)
                if result != "SUCCESS":
                    self.reasons[row.get("failure_reason") or "无原因记录"] += 1
                summary = {key: row.get(key) for key in ("time", "source_game_action", "source_action_frame",
                    "requested_agent_action", "expected_game_actions", "actual_game_action", "result", "outcome",
                    "failure_reason", "command_recognized", "parser_observed", "command_completed",
                    "game_action_matched", "frames_to_transition", "source_token", "charged_confirmed",
                    "verification_basis", "input_acknowledged", "game_action_transitioned", "requested_agent_action_id")}
                summary.update(id=f"{self.name}:{start}", window=self.name, raw_key_frames=len(row.get("raw_keys_sent", [])))
                self.recent.append(summary)

    def latest_decisions(self):
        path = self.directory / "decisions.jsonl"
        if not path.exists():
            return {}
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            start = max(0, size - 131072)
            stream.seek(start)
            lines = stream.read().splitlines()
        if start:
            lines = lines[1:]
        decisions = {}
        for line in reversed(lines):
            try:
                row = json.loads(line)
                side = str(row.get("side", 0))
                decisions.setdefault(side, row)
                if len(decisions) == 2:
                    break
            except ValueError:
                continue
        return decisions


class DashboardData:
    def __init__(self, output):
        self.output = Path(output).resolve()
        self.lock = threading.Lock()
        self.windows = {}
        self.outcomes = OutcomeHistory(self.output)

    def snapshot(self, window="all", action="all", result="all"):
        with self.lock:
            directories = sorted(self.output.glob("env*"))
            directories = [path for path in directories if path.is_dir()]
            if not directories:
                directories = [self.output]
            for path in directories:
                name = path.name if path != self.output else "env0"
                audit = self.windows.setdefault(name, WindowAudit(path, name))
                audit.refresh()
            selected = [audit for name, audit in self.windows.items() if window == "all" or name == window]
            counts, reasons, totals = defaultdict(Counter), Counter(), Counter()
            for audit in selected:
                for name, values in audit.counts.items():
                    counts[name].update(values)
                    totals.update(values)
                reasons.update(audit.reasons)
            records = []
            # 旧日志没有墙钟时间；按窗口轮流倒序展示，不伪造跨窗口的时间顺序。
            for group in zip_longest(*(reversed(audit.recent) for audit in selected)):
                for row in group:
                    if row is None or (action != "all" and row["requested_agent_action"] != action):
                        continue
                    if result == "unsuccessful" and row["result"] == "SUCCESS":
                        continue
                    if result == "mask_rejected" and row["outcome"] not in ("MASK_ALLOWED_BUT_REJECTED", "MASK_ALLOWED_BUT_NOT_EXECUTED"):
                        continue
                    if result not in ("all", "unsuccessful", "mask_rejected") and row["result"] != result:
                        continue
                    records.append(row)
                    if len(records) == 200:
                        break
                if len(records) == 200:
                    break
            status = read_json(self.output / "status.json")
            if status:
                stamp = status.get("published_at", (self.output / "status.json").stat().st_mtime)
                status["status_age_seconds"] = max(0., time.time() - stamp)
                runtime_pid = status.get("runtime_pid")
                alive = None
                if runtime_pid:
                    try:
                        process = psutil.Process(runtime_pid)
                        alive = abs(process.create_time() - status["runtime_create_time"]) < .01 and process.is_running()
                    except (psutil.Error, KeyError):
                        alive = False
                status["runtime_alive"] = alive
                if status.get("state") in ("training", "live_smoke", "waiting_for_two_games"):
                    if alive is False:
                        status.update(reported_state=status["state"], state="trainer_exited")
                    elif status["status_age_seconds"] > 15 and status.get("phase") != "ppo_update":
                        status.update(reported_state=status["state"], state="status_stale")
            run_config = read_json(self.output / "run_config.json")
            # 历史实验按照自己的动作合同展示，不能把旧 56 维日志解释成当前动作宇宙。
            action_names = run_config.get("contract", {}).get("actions") or [a.value for a in ACTION_ORDER]
            initialization = read_json(self.output / "initialization_audit.json")
            checkpoint = self.output / "last.pt"
            initialization["current_checkpoint"] = bool(initialization and checkpoint.exists() and
                abs(checkpoint.stat().st_mtime - initialization.get("checkpoint_mtime", -1)) < .001)
            return {"output": str(self.output), "status": status, "outcomes": self.outcomes.snapshot(window),
                "actor_update": read_json(self.output / "actor_update.json"),
                "stop_requested": (self.output / "STOP").exists(),
                "initialization": initialization, "run_config": run_config, "action_dim": len(action_names),
                "windows": list(self.windows), "totals": totals,
                "actions": [{"action": name, **counts[name]} for name in action_names],
                "coverage": sum(counts[name]["requests"] > 0 for name in action_names),
                "failure_reasons": [{"reason": reason, "count": count} for reason, count in reasons.most_common(15)],
                "records": records, "invalid_lines": sum(audit.invalid_lines for audit in selected),
                "latest_decisions": {f"{audit.name} / {int(side) + 1}P": row for audit in selected
                    for side, row in (audit.latest_decisions() or {"0": None}).items()}}

    def detail(self, identifier):
        with self.lock:
            window, offset = identifier.split(":", 1)
            audit = self.windows[window]
            position = int(offset)
            if position < 0:
                raise ValueError("无效记录位置")
            with (audit.directory / "transition_audit.jsonl").open("rb") as stream:
                stream.seek(position)
                return json.loads(stream.readline())
