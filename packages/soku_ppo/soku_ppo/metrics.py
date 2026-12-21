from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path


def _finite_number(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _mean(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    return sum(_finite_number(row.get(key)) for row in rows) / len(rows)


def _rolling(values: list[float], window: int) -> list[float]:
    result: list[float] = []
    total = 0.0
    queue: deque[float] = deque()
    for value in values:
        queue.append(value)
        total += value
        if len(queue) > window:
            total -= queue.popleft()
        result.append(total / len(queue))
    return result


def _sum_nested(rows: list[dict], key: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for row in rows:
        for name, value in row.get(key, {}).items():
            result[name] = result.get(name, 0.0) + _finite_number(value)
    return result


class MetricsTracker:
    """保存跨会话训练指标，并生成 GUI 直接可用的稳定摘要。"""

    FORMAT_VERSION = 1

    def __init__(self, path: Path, action_ids: list[int], max_history: int = 2000) -> None:
        self.path = path
        self.action_ids = list(action_ids)
        self.max_history = max_history
        self.rounds: list[dict] = []
        self.updates: list[dict] = []
        self.rejections: list[dict] = []
        self.revision = 0
        self.error = ""
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._import_existing_events()
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("format_version") != self.FORMAT_VERSION:
                return
            if payload.get("action_ids") != self.action_ids:
                return
            self.rounds = list(payload.get("rounds", []))[-self.max_history:]
            self.updates = list(payload.get("updates", []))[-self.max_history:]
            self.rejections = list(payload.get("rejections", []))[-self.max_history:]
            self.revision = int(payload.get("revision", 0))
        except (OSError, ValueError, TypeError):
            # 历史损坏不能阻断实时训练，新数据会在下一次保存时重建文件。
            self.rounds = []
            self.updates = []
            self.rejections = []

    def _import_existing_events(self) -> None:
        """首次升级时把旧会话 JSONL 导入持久化指标，不浪费已经采集的记录。"""
        event_paths = list(self.path.parent.glob("train_/*/events.jsonl"))
        event_paths += list(self.path.parent.glob("eval_/*/events.jsonl"))
        for event_path in sorted(event_paths):
            session = f"{event_path.parent.parent.name}/{event_path.parent.name}"
            session_action_ids: list[int] | None = None
            try:
                lines = event_path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            staged_rounds: list[dict] = []
            staged_updates: list[dict] = []
            staged_rejections: list[dict] = []
            for line in lines:
                try:
                    event = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if event.get("kind") == "started":
                    session_action_ids = event.get("action_ids")
                elif event.get("kind") == "round":
                    row = {key: value for key, value in event.items() if key not in ("kind", "time")}
                    row.setdefault("evaluation", event_path.parent.parent.name == "eval_")
                    staged_rounds.append(row)
                elif event.get("kind") == "update_finished":
                    row = dict(event.get("metrics", {}))
                    row["policy_version"] = event.get("version", 0)
                    staged_updates.append(row)
                elif event.get("kind") == "discard_round_trajectory":
                    staged_rejections.append({
                        "session": session,
                        "reason": event.get("reason", "未知原因"),
                        "samples": int(event.get("samples", 0)),
                    })
            if session_action_ids is not None and session_action_ids != self.action_ids:
                continue
            for row in staged_rounds:
                row.update(session=session, history_index=len(self.rounds) + 1)
                self.rounds.append(row)
            for row in staged_updates:
                row.update(session=session, history_index=len(self.updates) + 1)
                self.updates.append(row)
            self.rejections.extend(staged_rejections)
        self.rounds = self.rounds[-self.max_history:]
        self.updates = self.updates[-self.max_history:]
        self.rejections = self.rejections[-self.max_history:]
        if self.rounds or self.updates or self.rejections:
            self.revision = len(self.rounds) + len(self.updates) + len(self.rejections)
            self._save()

    def _save(self) -> None:
        payload = {
            "format_version": self.FORMAT_VERSION,
            "action_ids": self.action_ids,
            "revision": self.revision,
            "rounds": self.rounds[-self.max_history:],
            "updates": self.updates[-self.max_history:],
            "rejections": self.rejections[-self.max_history:],
        }
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            temporary.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(self.path)
            self.error = ""
        except (OSError, TypeError, ValueError) as error:
            # 可视化历史写盘失败不能中断游戏控制或丢掉已提交模型。
            self.error = str(error)

    def add_round(self, result: dict, session: str) -> None:
        row = dict(result)
        row["session"] = session
        row["history_index"] = len(self.rounds) + 1
        self.rounds.append(row)
        self.rounds = self.rounds[-self.max_history:]
        self.revision += 1
        self._save()

    def add_update(self, metrics: dict, policy_version: int, session: str) -> None:
        # 保留新诊断的空值和版本标签；未知不能变成“数值为零”。
        row = {name: value for name, value in metrics.items()
               if value is None or isinstance(value, (int, float, str, bool))}
        row["action_effects"] = metrics.get("action_effects", [])
        row.update(policy_version=int(policy_version), session=session, history_index=len(self.updates) + 1)
        self.updates.append(row)
        self.updates = self.updates[-self.max_history:]
        self.revision += 1
        self._save()

    def add_rejection(self, reason: str, samples: int, session: str) -> None:
        self.rejections.append({"session": session, "reason": reason, "samples": int(samples)})
        self.rejections = self.rejections[-self.max_history:]
        self.revision += 1
        self._save()

    def dashboard(self) -> dict:
        training_rounds = [row for row in self.rounds if not row.get("evaluation", False)]
        clean = [row for row in training_rounds if row.get("complete")]
        reward_versions = {str(row.get("reward_hash", "旧版未记录")) for row in clean}
        evaluation_clean = [
            row for row in self.rounds
            if row.get("evaluation", False) and row.get("complete")
        ]
        recent20 = clean[-20:]
        rewards = [_finite_number(row.get("reward")) for row in clean]
        damage_balance = [
            _finite_number(row.get("damage_dealt")) - _finite_number(row.get("damage_taken"))
            for row in clean
        ]
        wins = [1.0 if row.get("outcome") == "win" else 0.0 for row in clean]
        frames20 = sum(max(0.0, _finite_number(row.get("frames"))) for row in recent20)
        dealt20 = sum(_finite_number(row.get("damage_dealt")) for row in recent20)
        taken20 = sum(_finite_number(row.get("damage_taken")) for row in recent20)
        events20 = _sum_nested(recent20, "events")
        rewards20 = _sum_nested(recent20, "parts")
        groups20 = _sum_nested(recent20, "action_groups")
        action_counts20 = [0.0] * len(self.action_ids)
        for row in recent20:
            for index, count in enumerate(row.get("action_counts", [])):
                if index < len(action_counts20):
                    action_counts20[index] += _finite_number(count)
        group_total = sum(groups20.values())
        attempts = events20.get("attack_attempt", 0.0)
        hit_events = events20.get("hit_confirm", 0.0)
        blocked = events20.get("attack_blocked", 0.0)
        guard_actions = groups20.get("站防", 0.0) + groups20.get("下防", 0.0)
        graze_actions = groups20.get("DASH/擦弹移动", 0.0)
        update_series = self.updates[-300:]
        clean_series = clean[-300:]
        reward_series = rewards[-300:]
        damage_series = damage_balance[-300:]
        win_series = wins[-300:]
        balance_rows = [
            {"balance": _finite_number(row.get("damage_dealt")) - _finite_number(row.get("damage_taken"))}
            for row in recent20
        ]
        evaluation_runs: dict[str, list[dict]] = {}
        for row in evaluation_clean:
            evaluation_runs.setdefault(str(row.get("session", "未知会话")), []).append(row)
        evaluation_history = []
        for session, rows in evaluation_runs.items():
            evaluation_history.append({
                "session": session,
                "policy_version": int(rows[-1].get("policy_version", 0)),
                "rounds": len(rows),
                "win_rate": sum(row.get("outcome") == "win" for row in rows) / max(1, len(rows)),
                "damage_balance": sum(
                    _finite_number(row.get("damage_dealt")) - _finite_number(row.get("damage_taken"))
                    for row in rows
                ) / max(1, len(rows)),
            })
        latest_evaluation = evaluation_history[-1] if evaluation_history else {}
        previous_evaluation = evaluation_history[-2] if len(evaluation_history) >= 2 else {}
        return {
            "revision": self.revision,
            "summary": {
                "all_rounds": len(training_rounds),
                "clean_rounds": len(clean),
                "incomplete_rounds": len(training_rounds) - len(clean),
                "completion_rate": len(clean) / max(1, len(training_rounds)),
                "reward_versions": len(reward_versions),
                "mixed_reward_versions": len(reward_versions) > 1,
                "accepted_samples": sum(
                    int(row.get(
                        "training_samples_accepted",
                        row.get("training_samples", 0) if row.get("complete") else 0,
                    ))
                    for row in training_rounds
                ),
                "rejected_samples": sum(
                    int(row.get(
                        "training_samples_rejected",
                        row.get("training_samples", 0) if not row.get("complete") else 0,
                    ))
                    for row in training_rounds
                ) + sum(int(row.get("samples", 0)) for row in self.rejections),
                "orphan_incomplete_segments": len(self.rejections),
                "win_rate_20": sum(wins[-20:]) / max(1, len(wins[-20:])),
                "win_rate_50": sum(wins[-50:]) / max(1, len(wins[-50:])),
                "reward_mean_20": _mean(recent20, "reward"),
                "damage_dealt_mean_20": _mean(recent20, "damage_dealt"),
                "damage_taken_mean_20": _mean(recent20, "damage_taken"),
                "damage_balance_mean_20": _mean(balance_rows, "balance"),
                "max_combo_hits_20": max(
                    (int(row.get("max_combo_hits", 0)) for row in recent20),
                    default=0,
                ),
                "max_combo_damage_20": max(
                    (int(row.get("max_combo_damage", 0)) for row in recent20),
                    default=0,
                ),
                "combo_hits_mean_20": _mean(recent20, "max_combo_hits"),
                "combo_damage_mean_20": _mean(recent20, "max_combo_damage"),
                "damage_dealt_per_1000_frames": dealt20 * 1000.0 / max(1.0, frames20),
                "damage_taken_per_1000_frames": taken20 * 1000.0 / max(1.0, frames20),
                "attack_hit_rate": hit_events / max(1.0, attempts),
                "attack_pressure_rate": (hit_events + blocked) / max(1.0, attempts),
                "melee_whiff_per_attack": events20.get("melee_whiff", 0.0) / max(1.0, attempts),
                "guard_success_per_action": events20.get("guard_success", 0.0) / max(1.0, guard_actions),
                "graze_success_per_action": events20.get("graze_success", 0.0) / max(1.0, graze_actions),
                "latest_eval_win_rate": latest_evaluation.get("win_rate", 0.0),
                "latest_eval_damage_balance": latest_evaluation.get("damage_balance", 0.0),
                "eval_win_rate_delta": latest_evaluation.get("win_rate", 0.0) - previous_evaluation.get("win_rate", 0.0),
                "eval_damage_balance_delta": latest_evaluation.get("damage_balance", 0.0) - previous_evaluation.get("damage_balance", 0.0),
            },
            "series": {
                "reward": [row.get("reward", 0.0) for row in clean_series],
                "reward_ma20": _rolling(reward_series, 20),
                "damage_balance": damage_series,
                "damage_balance_ma20": _rolling(damage_series, 20),
                "win_rate_ma20": _rolling(win_series, 20),
                "policy_loss": [row.get("policy_loss", 0.0) for row in update_series if not row.get("critic_only")],
                "value_loss": [row.get("value_loss", 0.0) for row in update_series],
                "approx_kl": [row.get("approx_kl", 0.0) for row in update_series if not row.get("critic_only")],
                "explained_variance": [row.get("explained_variance", 0.0) for row in update_series],
            },
            "reward_parts_20": rewards20,
            "events_20": events20,
            "action_groups_20": {
                name: {"count": count, "ratio": count / max(1.0, group_total)}
                for name, count in sorted(groups20.items())
            },
            "action_counts_20": action_counts20,
            "latest_update": self.updates[-1] if self.updates else {},
            "latest_round": self.rounds[-1] if self.rounds else {},
            # 不补造旧日志没有记录的距离；保留奖励版本和完整性供课程页筛选。
            "goal_history": [
                {"round_number": row.get("round_number"), "session": row.get("session"),
                 "history_index": row.get("history_index"), "complete": row.get("complete", False),
                 "policy_version": row.get("policy_version", 0), "reward_hash": row.get("reward_hash"),
                 "reward_hashes": row.get("reward_hashes", []),
                 "metrics": row.get("approach_metrics", {}),
                 "damage_metrics": {
                     "damage_dealt": row["events"].get("damage_dealt", 0.0),
                     "damage_ticks": row["events"].get("damage_ticks"),
                     "damage_taken": row["events"].get("damage_taken"),
                     "reward": (row["parts"].get("damage_dealt", 0.0) + row["parts"].get("damage_taken", 0.0))
                               if "damage_dealt" in row.get("parts", {}) else None,
                 } if "damage_dealt" in row.get("events", {}) else {}}
                for row in training_rounds[-300:]
            ],
            "evaluation_history": evaluation_history[-20:],
            "recent_rejections": self.rejections[-20:],
        }
