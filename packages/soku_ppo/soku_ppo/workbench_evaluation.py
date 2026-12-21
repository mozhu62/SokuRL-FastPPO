from __future__ import annotations

import copy
import torch
import time
from datetime import datetime

from torch.utils.tensorboard import SummaryWriter

from . import checkpoint
from .config import config_hash
from .config import validate
from .compact_observation import CompactObservationBuilder
from .decision_rules import DECISION_RULE_VERSION, DecisionRules
from .damage_sources import DamageSources
from .models import ActorCritic
from .metrics import MetricsTracker
from .rewards import RewardEngine
from .telemetry import Recorder
from .workbench_storage import write_json

FIELDS = ("package", "actor", "config", "evaluation", "session", "recorder", "writer", "metrics_tracker",
          "dashboard_metrics", "best_report", "env_steps", "game_frames", "next_save", "rounds",
          "eval_results", "eval_protocols", "reward_hash", "rewards", "builder", "decision_rules", "damage_sources",
          "action_counts", "action_available_counts", "action_move_confirmed_counts", "command_counts",
          "issued_actions", "unconfirmed_actions", "accepted_samples", "rejected_samples", "timing")


def start_evaluation(runtime, package: dict, rounds: int, difficulty: str) -> dict:
    """借用同一键盘控制器；只在局间交换推理模型，不创建第二个控制器。"""
    r = runtime
    if rounds < 1 or not difficulty.strip():
        raise ValueError("评估局数或难度标签无效")
    if any(not torch.isfinite(value).all() for value in package["weights"].values()):
        raise ValueError("评估模型含非有限权重")
    with torch.random.fork_rng(devices=[]):
        candidate = ActorCritic(package["spec"]).to(r.device).eval()
    candidate.load_state_dict(package["weights"], strict=True)
    for key in ("input_schema", "model_config", "action_ids", "action_schema", "cancel_rule_version"):
        if package["spec"].get(key) != r.package["spec"].get(key):
            raise ValueError(f"评估模型不兼容：{key}")
    config = copy.deepcopy(package["config"])
    for key in ("environment", "keyboard", "restart", "actor", "paths"):
        config[key] = copy.deepcopy(r.config[key])
    config["recording"]["evaluation_rounds"] = rounds
    config["environment"]["cpu_difficulty_label"] = difficulty
    distribution = package["spec"]["policy_distribution"]
    config["ppo"]["exploration_temperature"] = distribution["temperature"]
    config["ppo"]["exploration_uniform_mix"] = distribution["uniform_mix"]
    validate(config)
    builder = CompactObservationBuilder(package["spec"]["source_config"], package["spec"]["normalization"])
    builder.valid_match_states = set(config["environment"]["active_match_states"])
    rules = DecisionRules(config["ppo"], package["spec"]["action_ids"])
    session = r.output / "eval_" / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "_workbench")
    session.mkdir(parents=True)
    writer = SummaryWriter(str(session / "tensorboard"), flush_secs=5)
    try:
        recorder = Recorder(session, config["recording"])
    except Exception:
        writer.close()
        raise
    context = {name: getattr(r, name) for name in FIELDS}
    context["actor_rng"] = r.generator.get_state().clone()
    context["display"] = r.snapshot()
    # 注册恢复点早于第一次交换字段；任何写盘异常也能恢复原训练上下文。
    r.workbench.eval_context = context
    r.package = copy.deepcopy(package)
    r.package["config"] = copy.deepcopy(config)
    r.actor, r.config, r.evaluation = candidate, config, True
    r.builder, r.decision_rules, r.damage_sources = builder, rules, DamageSources()
    r.session, r.writer, r.recorder = session, writer, recorder
    r.metrics_tracker = MetricsTracker(session / "metrics_history.json", package["spec"]["action_ids"])
    r.dashboard_metrics = r.metrics_tracker.dashboard()
    r.eval_results, r.eval_protocols, r.rounds, r.best_report = [], set(), 0, {}
    r.action_counts = [0] * len(r.action_counts)
    r.action_available_counts = [0] * len(r.action_counts)
    r.action_move_confirmed_counts = [0] * len(r.action_counts)
    r.command_counts = dict.fromkeys(r.command_counts, 0)
    r.issued_actions = r.unconfirmed_actions = r.accepted_samples = r.rejected_samples = 0
    from .timing_quality import TimingQuality
    r.timing = TimingQuality()
    r.rewards = RewardEngine(config["rewards"], package["spec"]["source_config"]["data"])
    r.reward_hash = config_hash(config["rewards"])
    r._write_config()
    r._cut("开始固定模型评估", reset_history=True)
    r.restart.reset(r.control)
    r.previous, r.round_open = None, False
    r._publish(evaluation=True, session=str(session), training={}, action_probabilities=[], current_round={})
    return context


def finish_evaluation(runtime, context: dict) -> dict:
    r = runtime
    try:
        r.control.pause("评估结束；训练状态已恢复，等待继续")
        r._cut("结束评估", reset_history=True)
        report = evaluation_report(r)
        write_json(r.session / "evaluation.json", report)
        if report["eligible"]:
            ranking = r.output / "workbench" / "best_damage_v1.json"
            import json
            old = json.loads(ranking.read_text(encoding="utf-8")) if ranking.exists() else None
            comparable = old is None or old.get("conditions") == report["conditions"]
            if comparable and (old is None or (report["damage_balance"], report["win_rate"]) > (old["damage_balance"], old["win_rate"])):
                checkpoint.save(r._capture_package(), r.output / "workbench" / "best_damage_v1.pt")
                write_json(ranking, report)
                report["promoted_best"] = True
        write_json(r.session / "evaluation.json", report)
        return report
    finally:
        restore_evaluation(r, context)


def restore_evaluation(r, context):
    # 关闭评估日志失败也不能跳过权重、优化器和 RNG 的恢复。
    try:
        if r.writer is not context["writer"]:
            r.writer.close()
    finally:
        try:
            if r.recorder is not context["recorder"]:
                r.recorder.close()
        finally:
            for name in FIELDS:
                setattr(r, name, context[name])
            r.generator.set_state(context["actor_rng"])
            r._cut("恢复训练模型", reset_history=True)
            r.restart.reset(r.control)
            r.previous, r.round_open, r.match_finished = None, False, False
            r.round_stats = {}
            r.round_action_counts = [0] * len(r.action_counts)
            r.workbench.batch_started_at = time.monotonic()
            r._publish(evaluation=False, session=str(r.session), current_round={}, game={},
                       training=context["display"].get("training", {}), action_probabilities=[],
                       dashboard=r.dashboard_metrics, evaluation_status="finished")


def evaluation_report(r) -> dict:
    import statistics
    rows = r.eval_results
    differences = [row["damage_dealt"] - row["damage_taken"] for row in rows]
    conditions = {"difficulty": r.config["environment"]["cpu_difficulty_label"],
                  "characters": [r.config["environment"]["self_character"], r.config["environment"]["opponent_character"]],
                  "actions": r.config["actions"], "decision_rules": {key: r.config["ppo"][key] for key in
                    ("filter_redundant_hitstop", "hitstop_buffer_guard_frames")},
                  "cancel_rule_version": r.package["spec"].get("cancel_rule_version"),
                  "decision_rule_version": DECISION_RULE_VERSION,
                  "protocols": sorted(r.eval_protocols), "sampling": "argmax", "rounds": r.config["recording"]["evaluation_rounds"]}
    return {"id": r.session.name, "ranking_version": "damage_balance_v1", "conditions": conditions,
            "rounds": len(rows), "requested_rounds": conditions["rounds"], "policy_version": r.package["policy_version"],
            "damage_balance": statistics.mean(differences) if rows else None,
            "damage_balance_std": statistics.pstdev(differences) if rows else None,
            "win_rate": sum(row["outcome"] == "win" for row in rows) / len(rows) if rows else None,
            "eligible": len(rows) >= conditions["rounds"] and len(r.eval_protocols) == 1,
            "results": rows, "promoted_best": False}
