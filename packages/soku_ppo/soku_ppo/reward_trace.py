from __future__ import annotations

import csv
import json
import math
import uuid
from pathlib import Path

import torch
import yaml

from .config import config_hash
from .macro_actions import COMMAND_BY_ID
from .policy_masking import normalize_policy_advantages, policy_sample_mask
from .rollout import advantages


TRACE_FORMAT = "soku_reward_trace_v1"


def battle_summary(payload) -> dict:
    result = {}
    for side, player in (("self", payload.left), ("opponent", payload.right)):
        result[side] = {
            "hp": int(player.hp), "action": int(player.action),
            "spirit": int(player.currentSpirit), "combo_hits": int(player.comboHits),
            "guarding": bool(player.frameDataAvailable and int(player.frameFlags) & (1 << 11)),
            "x": float(player.positionX) if math.isfinite(player.positionX) else None,
            "y": float(player.positionY) if math.isfinite(player.positionY) else None,
        }
    evidence = getattr(payload, "combat", None)
    if evidence is not None and evidence.available:
        result["rule_context"] = {"weather": int(payload.activeWeather), "players": [
            {"attack_instance": int(player.attackInstance), "contact_in_move": bool(player.contactInMove),
             "air_dash_count": int(player.airDashCount), "charged_attack": bool(player.chargedAttack),
             "move_lock": int(player.moveLock), "action_lock": int(player.actionLock),
             "skill_cancel_count": int(player.skillCancelCount),
             "effective_levels": list(player.effectiveLevels), "learned_levels": list(player.learnedLevels),
             "skill_cancels_used": list(player.skillCancelsUsed)} for player in evidence.players]}
    return result


def trace_context(config: dict) -> dict:
    from .exploration import settings_from_ppo

    return {"gamma_per_frame": config["ppo"]["gamma_per_frame"],
            "gae_lambda": config["ppo"]["gae_lambda"],
            "reward_hash": config_hash(config["rewards"]),
            "rewards": dict(config["rewards"]),
            "policy_distribution": settings_from_ppo(config["ppo"]),
            "entropy_coef": config["ppo"]["entropy_coef"]}


def build_trace(rollout: dict, context: dict | None, *, diagnostics: dict | None = None,
                state: str = "historical", warnings: list[str] | None = None) -> dict:
    """只读取训练批次；重算优势必须沿用采样批次的参数和边界，不能拿当前 YAML 代替。"""
    data = rollout["data"]
    count = len(data["action"])
    required = ("action", "log_prob", "value", "reward", "next_value", "frames", "terminated", "boundary")
    for name in required:
        value = data.get(name)
        if not isinstance(value, torch.Tensor) or value.shape != (count,):
            raise ValueError(f"轨迹标量列长度不匹配：{name}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"轨迹包含非有限数：{name}")
    if count == 0 or not (data["frames"] > 0).all():
        raise ValueError("轨迹为空或动作持续帧数无效")
    metadata = rollout.get("metadata", [{} for _ in range(count)])
    if len(metadata) != count:
        raise ValueError("轨迹元数据长度不匹配")
    columns = {name: value.detach().cpu().tolist() for name, value in data.items()
               if isinstance(value, torch.Tensor) and value.shape == (count,)}
    eligible = policy_sample_mask(data).cpu()
    raw_adv = normalized = targets = None
    warnings = list(warnings or [])
    if context is not None and "next_observation_valid" not in data:
        warnings.append("旧轨迹没有下一状态有效性标记，不猜测bootstrap有效性，仅展示已记录字段。")
        context = None
    if context is not None:
        gamma, lam = float(context["gamma_per_frame"]), float(context["gae_lambda"])
        if not (0 < gamma <= 1 and 0 <= lam <= 1):
            raise ValueError("轨迹折扣参数无效")
        raw_adv, targets = advantages({name: value.cpu() for name, value in data.items()}, gamma, lam)
        normalized = normalize_policy_advantages(raw_adv, eligible)
    diagnostic = diagnostics or {}
    for name in ("optimized_policy", "optimized_value", "new_probability"):
        if name in diagnostic and len(diagnostic[name]) != count:
            raise ValueError(f"逐步优化诊断长度不匹配：{name}")
    steps = []
    segment = 0
    elapsed = 0
    action_ids = rollout.get("action_ids") or []
    episode_starts = columns.get("episode_start", [False] * count)
    new_probabilities = diagnostic.get("new_probability", [None] * count)
    old_probabilities = data["log_prob"].float().cpu().exp().tolist()
    optimized_policy = diagnostic.get("optimized_policy", [None] * count)
    optimized_value = diagnostic.get("optimized_value", [None] * count)
    for index, meta in enumerate(metadata):
        if index and (columns["boundary"][index - 1] or
                      episode_starts[index] or
                      meta.get("round") != metadata[index - 1].get("round")):
            segment += 1
            elapsed = 0
        action_index = int(columns["action"][index])
        raw = meta.get("raw_action")
        if raw is None:
            raw = action_ids[action_index] if 0 <= action_index < len(action_ids) else action_index
        command = COMMAND_BY_ID.get(raw)
        execution = meta.get("command_execution") or {}
        phases = execution.get("steps") or []
        start = meta.get("start_frame", phases[0].get("frame") if phases else None)
        frames = int(columns["frames"][index])
        old_probability = old_probabilities[index]
        new_probability = new_probabilities[index]
        parts = dict(meta.get("reward_parts") or {})
        step = {
            "index": index, "segment": segment, "segment_frame": elapsed,
            "decision_id": meta.get("decision_id"), "round": meta.get("round"),
            "start_serial": meta.get("start_serial"), "end_serial": meta.get("end_serial"),
            "start_frame": start, "end_frame": meta.get("end_frame", start + frames if start is not None else None),
            "frames": frames, "action_index": action_index, "action_id": raw,
            "action": command.name if command else str(raw),
            "state": meta.get("start_state"), "reward_parts": parts,
            "reward_raw": sum(parts.values()) if parts else None,
            "reward_discounted": float(columns["reward"][index]),
            "reward_events": list(meta.get("reward_events") or []),
            "value": float(columns["value"][index]), "next_value": float(columns["next_value"][index]),
            "gae_raw": float(raw_adv[index]) if raw_adv is not None else None,
            "advantage": float(normalized[index]) if normalized is not None else None,
            "return_target": float(targets[index]) if targets is not None else None,
            "old_probability": old_probability, "new_probability": new_probability,
            "exploration": dict(meta.get("exploration") or {}),
            "probability_delta": new_probability - old_probability if new_probability is not None else None,
            "policy_eligible": bool(eligible[index]),
            "policy_optimized": optimized_policy[index],
            "value_optimized": optimized_value[index],
            "terminal": bool(columns["terminated"][index]), "boundary": bool(columns["boundary"][index]),
            "input_ack_frames": meta.get("input_ack_frames"),
            "expected_input": meta.get("expected_input"),
            "policy_filter_reason": meta.get("policy_filter_reason", ""),
            "command_execution": execution, "observed_action_changes": meta.get("observed_action_changes", []),
        }
        steps.append(step)
        elapsed += frames
    return {"format": TRACE_FORMAT, "policy_version": rollout.get("policy_version"),
            "reward_hash": rollout.get("reward_hash"), "context": context,
            "state": state, "warnings": list(warnings or []), "steps": steps,
            "critic_only": diagnostic.get("critic_only"),
            "updated_policy_version": diagnostic.get("updated_policy_version")}


def write_trace(path: Path, trace: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(trace, stream, ensure_ascii=False, allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_trace(path: Path) -> dict:
    if path.stat().st_size > 512 * 1024 * 1024:
        raise ValueError("轨迹超过 512 MiB，请使用对应的轻量 reward_traces JSON")
    if path.suffix.lower() == ".json":
        trace = json.loads(path.read_text(encoding="utf-8"))
        if trace.get("format") != TRACE_FORMAT or not isinstance(trace.get("steps"), list):
            raise ValueError("不是奖励追踪文件，请打开 reward_traces 下的 JSON")
    else:
        rollout = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(rollout, dict) or "data" not in rollout or "metadata" not in rollout:
            raise ValueError("请选择 rollouts 下的轨迹文件，不是 last.pt 模型权重")
        context = rollout.get("trace_context")
        warnings = ["轨迹 PT 只保存采样数据，逐步优化结果未知；新数据请优先打开配套 reward_traces JSON。"]
        if context is None:
            config_path = path.parent.parent / "config_used.yaml"
            try:
                config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else None
                if config and config_hash(config["rewards"]) == rollout.get("reward_hash"):
                    context = trace_context(config)
                    warnings.append("GAE 按会话 config_used.yaml 重算；旧文件未固化折扣参数，热修改过 gamma/lambda 时可能不同。")
            except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
                warnings.append(f"历史配置读取失败：{error}")
            if context is None:
                warnings.append("缺少可匹配的历史配置，不使用当前参数猜测 GAE。")
        trace = build_trace(rollout, context, warnings=warnings)
    trace["source"] = str(path)
    return trace


def list_traces(output: Path) -> list[Path]:
    files = []
    for root in (output / "train_", output / "eval_"):
        if not root.exists():
            continue
        for session in sorted(root.iterdir(), reverse=True):
            if not session.is_dir():
                continue
            traces = {path.stem: path for path in (session / "rollouts").glob("policy_*.pt")}
            # 有完整旁路诊断时优先显示它，避免同一批数据出现两个入口。
            traces.update({path.stem: path for path in (session / "reward_traces").glob("policy_*.json")})
            files.extend(traces[key] for key in sorted(traces, reverse=True))
    return files


def reward_entries(trace: dict) -> list[dict]:
    result = []
    for step in trace["steps"]:
        events = step.get("reward_events") or []
        if not events and (any(step.get("reward_parts", {}).values()) or step["reward_discounted"] != 0):
            events = [{"frame": None, "parts": step.get("reward_parts", {}),
                       "reward": step.get("reward_raw"), "discounted_reward": step["reward_discounted"],
                       "aggregate": True}]
        for event in events:
            if any(event.get("parts", {}).values()) or event.get("reward", 0) or event.get("discounted_reward", 0):
                if event.get("aggregate") or not event.get("parts"):
                    result.append({**event, "step": step["index"]})
                    continue
                # 同一帧正负奖励分别展示；旧区间没有逐帧偏移，不能伪造分项折扣。
                context = trace.get("context")
                factor = (float(context["gamma_per_frame"]) ** int(event["offset_frames"])
                          if context is not None and "offset_frames" in event else None)
                for component, value in event["parts"].items():
                    if value:
                        result.append({**event, "step": step["index"], "component": component,
                                       "frame_parts": event["parts"], "parts": {component: value},
                                       "reward": value,
                                       "discounted_reward": factor * value if factor is not None else None})
    return result


def reward_credit(trace: dict, entry: dict) -> dict[int, float]:
    """固定价值预测时，单个已记录奖励项对原始 GAE 的线性贡献；不是物理命中归因。"""
    context = trace.get("context")
    if context is None or entry.get("discounted_reward") is None:
        return {}
    index = entry["step"]
    steps = trace["steps"]
    segment = steps[index]["segment"]
    amount = float(entry["discounted_reward"])
    result = {index: amount}
    for previous in range(index - 1, -1, -1):
        step = steps[previous]
        if step["boundary"] or step["segment"] != segment:
            break
        amount *= float(context["gamma_per_frame"]) ** step["frames"] * float(context["gae_lambda"])
        result[previous] = amount
    return result


def export_trace_csv(path: Path, trace: dict) -> None:
    fields = ("policy_version", "index", "segment", "decision_id", "round", "start_frame", "end_frame",
              "action_id", "action", "frames", "reward_raw", "reward_discounted", "reward_parts",
              "value", "next_value", "gae_raw", "advantage", "return_target", "old_probability",
              "new_probability", "probability_delta", "policy_eligible", "policy_optimized", "value_optimized",
              "terminal", "boundary", "state", "reward_events", "exploration")
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for step in trace["steps"]:
                row = {name: step.get(name) for name in fields}
                row["policy_version"] = trace.get("policy_version")
                for name, value in row.items():
                    if isinstance(value, (dict, list)):
                        row[name] = json.dumps(value, ensure_ascii=False)
                writer.writerow(row)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
