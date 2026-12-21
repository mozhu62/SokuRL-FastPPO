from collections import Counter, defaultdict
import json
from pathlib import Path
import time
from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_level.catalog import SPECS
from soku_ppo.action_level.agent_actions import MANIFEST_HASH, SCHEMA
from soku_ppo.action_level.execution_diagnostics import diagnose_execution
from .performance import Performance
from .battle_trace import BattleTrace, decision_context


class TransitionAudit:
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.file = (self.output / "transition_audit.jsonl").open("a", encoding="utf-8", buffering=1)
        self.decisions_file = (self.output / "decisions.jsonl").open("a", encoding="utf-8", buffering=1)
        shared = Path(__file__).resolve().parents[2] / "outputs/action_level/transition_audit.jsonl"
        shared.parent.mkdir(parents=True, exist_ok=True)
        self.shared = shared.open("a", encoding="utf-8", buffering=1)
        self.groups = defaultdict(Counter)
        self.results = Counter()
        self.sides = Counter()
        self.feedback = Counter()
        self.failures_file = (self.output / "execution_failures.jsonl").open("a", encoding="utf-8", buffering=1)
        self.failure_causes = Counter()
        self.trace = BattleTrace(self.output)

    def write(self, executor, side, availability):
        if executor.record is None:
            return
        record = executor.record.to_dict()
        record["source_state"].pop("pattern_locks", None)
        spec = SPECS[executor.action]
        delivered = executor.index >= len(executor.steps)
        interrupted = record["result"] == "INTERRUPTED"
        rejected = (delivered and not interrupted and record["result"] in ("FAILED", "TIMEOUT")
                    and (not spec.parser_bit or record["command_recognized"] is True)
                    and record["failure_reason"] != "下一决策覆盖尚存缓存")
        outcome = "MASK_ALLOWED_BUT_NOT_EXECUTED" if rejected else record["result"]
        row = {"time": time.time(), "run": str(self.output), "side": side, "mask_legal": True, "availability": availability,
               "outcome": outcome, "command_completed": delivered, "interrupted": interrupted,
               "action_schema": SCHEMA, "manifest_hash": MANIFEST_HASH, **record}
        diagnosis = diagnose_execution(record)
        if diagnosis:
            row["diagnosis"] = diagnosis
            self.failure_causes[diagnosis["code"]] += 1
            self.failures_file.write(json.dumps(dict(time=row["time"], side=side,
                requested=record["requested_agent_action"], token=record["source_token"],
                result=record["result"], diagnosis=diagnosis), ensure_ascii=False) + "\n")
        encoded = json.dumps(row, ensure_ascii=False) + "\n"
        self.file.write(encoded)
        self.shared.write(encoded)
        key = f'{side}:{record["source_game_action"]}:{record["requested_agent_action"]}:{record["source_action_frame"]}'
        self.groups[key][outcome] += 1
        self.results[outcome] += 1
        self.sides[str(side)] += 1
        self.feedback[record["verification_basis"]] += 1
        self.feedback["game_action_matched"] += int(record["game_action_matched"])
        self.feedback["game_action_transitioned"] += int(record["game_action_transitioned"])
        self.feedback["input_intent_success"] += int(record["result"] == "SUCCESS" and
            record["verification_basis"] in ("INPUT_ACK_CONTROL_INTENT", "INPUT_ACK_WAIT", "D_RELEASE_ACK_ONLY", "FLIGHT_STEERING_INPUT_ACK", "INPUT_ACK_CHARGE_START", "CHARGE_BUTTON_RELEASE_ACK", "FORWARD_DASH_CONTINUATION_INPUT_ACK"))
        self.trace.result(row)

    def decision(self, state, side, action, mask, log_prob, entropy, value, probabilities):
        # 记录采样时的真实 Mask 和分布，不能用事后频次冒充当时的策略概率。
        row = {"time": time.time(), "side": side, "token": state.token,
            "source_action": state.action, "source_frame": state.action_frame, "action": action.value,
            "action_id": action.stable_id, "action_schema": SCHEMA, "manifest_hash": MANIFEST_HASH,
            "semantic_state": state.control_action or ("BLOCKSTUN" if state.blockstun else "GAME_ACTION"),
            "mask": [bool(v) for v in mask], "probabilities": probabilities,
            "log_prob": log_prob, "entropy": entropy, "value": value,
            **decision_context(state, mask, probabilities)}
        self.decisions_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.trace.decision(row)

    def flush_summary(self):
        (self.output / "transition_audit_summary.json").write_text(json.dumps({
            "group_key": "side:source_action:target_agent_action:source_frame",
            "results": self.results, "feedback": self.feedback, "groups": dict(self.groups),
            "failure_causes": self.failure_causes}, ensure_ascii=False, indent=2), encoding="utf-8")

    def close(self):
        self.flush_summary()
        self.trace.close()
        self.failures_file.close()
        self.file.close()
        self.decisions_file.close()
        self.shared.close()


class Diagnostics:
    def __init__(self):
        self.started = time.monotonic()
        self.actions, self.transitions = Counter(), defaultdict(Counter)
        self.decisions = self.mask_sum = self.skill_uses = self.hj_cancels = 0
        self.entropy_sum = self.elapsed_frames = self.combo_count = self.combo_damage = 0.
        self.intervals = self.gated_frames = self.command_frames = self.dropped_transitions = 0
        self.gate_checks = Counter()
        self.last_gate = None
        self.previous_combo = 0
        self.categories, self.graph_exclusions = Counter(), Counter()
        # 自由选择模式：旧图/运行期规则会在多大比例上否掉模型自己选的动作。
        self.free_choice = Counter()
        self.performance = Performance()
        self.observation = {}
        self.graze_frames = [0, 0]
        self.inference_cache = Counter()
        self.frame_delivery = Counter()

    def decision(self, state, action, mask, entropy, availability=()):
        self.decisions += 1
        self.actions[action.value] += 1
        self.transitions[str(state.action)][action.value] += 1
        self.mask_sum += sum(mask)
        self.entropy_sum += entropy
        self.skill_uses += SPECS[action].slot >= 0
        self.hj_cancels += SPECS[action].kind == "high_jump" and state.action >= 300
        self.categories[SPECS[action].kind] += 1
        for row in availability:
            if not row.selectable:
                self.graph_exclusions[row.reason] += 1

    def note_free_choice(self, selectable, reason):
        self.free_choice["selectable" if selectable else "blocked"] += 1
        if not selectable:
            self.free_choice["blocked:" + (reason or "UNKNOWN")] += 1

    def snapshot(self, audit):
        n = max(1, self.decisions)
        return {"decisions": self.decisions, "action_usage": self.actions,
            "frame_delivery": {"mode": "ordered_frame_replay_v1", **self.frame_delivery},
            "performance": self.performance.snapshot(),
            "observation": self.observation, "graze_active_observed_frames": self.graze_frames,
            "inference_cache": {**self.inference_cache,
                "mean_reused_frames": self.inference_cache["reused_frames"] / max(1, self.inference_cache["calls"]),
                "mean_encoded_frames": self.inference_cache["encoded_frames"] / max(1, self.inference_cache["calls"])},
            "action_frequency": {a.value: self.actions[a.value] / n for a in ACTION_ORDER},
            "source_target_frequency": {s: {a: v / sum(c.values()) for a, v in c.items()} for s, c in self.transitions.items()},
            "mean_entropy": self.entropy_sum / n, "mean_mask_size": self.mask_sum / n,
            "wait_frequency": self.actions["WAIT"] / n, "skill_use_count": self.skill_uses,
            "hj_cancel_requests": self.hj_cancels, "combo_count": self.combo_count,
            "combo_damage": self.combo_damage, "mean_delta_frames": self.elapsed_frames / max(1, self.intervals),
            "decisions_per_wall_second": self.decisions / max(.001, time.monotonic() - self.started),
            "decisions_per_game_second": 60 * self.intervals / max(1, self.elapsed_frames),
            "executor_results": audit.results,
            "executor_feedback": audit.feedback,
            "combat_chains": audit.trace.snapshot(),
            "executor_success_rate": audit.results["SUCCESS"] / max(1, sum(audit.results.values())),
            "mask_allowed_but_rejected": audit.results["MASK_ALLOWED_BUT_NOT_EXECUTED"],
            "category_usage": self.categories, "graph_exclusions": self.graph_exclusions,
            "free_choice": dict(self.free_choice),
            "flight_usage": sum(self.categories[k] for k in ("flight", "keep_flight", "stop_flight")),
            "tech_usage": self.categories["tech"], "border_escape_usage": self.categories["border_escape"],
            "gate_checks": self.gate_checks, "last_gate": self.last_gate,
            "gated_frames": self.gated_frames, "command_locked_frames": self.command_frames,
            "dropped_transitions": self.dropped_transitions}
