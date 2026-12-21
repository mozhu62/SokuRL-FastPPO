"""可关闭的事件级训练审计；关闭时不复制观测、不遍历历史。"""
from __future__ import annotations

import json
import math
import torch

DEFAULTS = dict(enabled=False, reward_events=True, buffer_checks=True, ppo_stats=True,
                action_distribution=True, policy_probe=True, probe_every=1, observation_stats=True,
                reward_overlay=False)


def defaults(config):
    options = config.setdefault("ppo_debug", {})
    for key, value in DEFAULTS.items():
        options.setdefault(key, value)
    if set(options) - set(DEFAULTS):
        raise ValueError("ppo_debug 包含未知配置")
    for key in DEFAULTS:
        if key != "probe_every" and type(options[key]) is not bool:
            raise ValueError(f"ppo_debug.{key} 必须为布尔值")
    if type(options["probe_every"]) is not int or options["probe_every"] < 1:
        raise ValueError("ppo_debug.probe_every 必须为正整数")
    if options["reward_overlay"]:
        raise ValueError("当前仅提供终端事件监控，不支持游戏内 HUD；请设 reward_overlay: false")


def enabled(config, name):
    options = config.get("ppo_debug", {})
    return bool(options.get("enabled") and options.get(name, DEFAULTS.get(name, False)))


def emit(recorder, kind, row):
    print("[PPO DEBUG] " + json.dumps({"event": kind, **row}, ensure_ascii=False, allow_nan=False), flush=True)
    if recorder is not None:
        recorder.event("ppo_debug_" + kind.lower(), **row)


def reward_event(runtime, previous, current, parts, offset):
    debug = enabled(runtime.config, "reward_events")
    if not any(parts.values()) or not (debug or live_events(runtime)):
        return
    pending = runtime.pending
    damage, taken, win, loss = (float(parts.get(name, 0)) for name in ("damage_dealt", "damage_taken", "win", "loss"))
    total = math.fsum(parts.values())
    row = dict(env_id=getattr(runtime, "env_id", 0), pid=int(current.gameProcessId),
        step=runtime.env_steps, serial=int(current.sampleSerial), frame=int(current.battleFrame),
        decision_id=pending.start_serial if pending else None, action=pending.raw_action if pending else None,
        action_label=action_label(pending.raw_action) if pending else "无在途动作",
        expected_input=list(pending.expected) if pending else None,
        readback=list(pending.last_readback) if pending else None,
        events=[name for name, value in parts.items() if value],
        self_hp=[int(previous.left.hp) if previous else None, int(current.left.hp)],
        enemy_hp=[int(previous.right.hp) if previous else None, int(current.right.hp)],
        reward_damage_dealt=damage, reward_damage_received=taken, reward_win=win, reward_loss=loss,
        reward_knockdown=0.0, reward_other=total-damage-taken-win-loss, parts=parts,
        total_reward=total, episode_reward=runtime.round_stats["reward"],
        gamma=runtime.config["ppo"]["gamma_per_frame"], offset_frames=offset,
        discounted_reward=total * runtime.config["ppo"]["gamma_per_frame"] ** offset,
        destination="pending" if pending else "NOT_BUFFERED_NO_ACTION",
        value=pending.value if pending else None,
        entropy=pending.exploration.get("sampling_entropy") if pending else None)
    publish_live(runtime, "REWARD", row, debug)


def live_events(runtime):
    return bool(runtime.config.get("recording", {}).get("live_reward_events", True))


def publish_live(runtime, kind, row, debug):
    # 网页复用事件文件，独立于高开销的详细调试；仅非零事件和相关闭合决策写盘。
    if debug:
        emit(runtime.recorder, kind, row)
    elif live_events(runtime):
        runtime.recorder.event("ppo_debug_" + kind.lower(), **row)


def action_label(raw_action):
    from .joint_actions import controller_input
    if not 0 <= raw_action < 144:
        return f"旧宏动作 {raw_action}"
    h, v, a, b, c, d = controller_input(raw_action)
    direction = ("左" if h < 0 else "右" if h > 0 else "") + ("上" if v < 0 else "下" if v > 0 else "")
    buttons = [name for name, pressed in zip(("A", "B", "C", "D"), (a, b, c, d)) if pressed]
    return "+".join(([direction] if direction else []) + buttons) or "中立/松键"


def check_buffer(pending, stored_reward):
    raw = math.fsum(math.fsum(row["parts"].values()) for row in pending.reward_events)
    discounted = math.fsum(row["discounted_reward"] for row in pending.reward_events)
    if not math.isclose(discounted, stored_reward, rel_tol=1e-6, abs_tol=1e-7):
        raise ValueError(f"奖励入库不一致：事件折扣和={discounted}，Buffer={stored_reward}")
    return {"raw_reward": raw, "discounted_reward": discounted, "buffer_reward": stored_reward}


def buffer_event(runtime, pending, accepted, stored_reward=None, reason="", recovered_to=None):
    debug = enabled(runtime.config, "buffer_checks")
    if not (debug or live_events(runtime)):
        return
    if not debug and not pending.reward_events:
        return
    if recovered_to is not None:
        # 原动作仍被拒绝，但奖励已接回有效尾段，不能再显示为奖励丢弃。
        values = {"recovered_reward": pending.reward, "recovered_to": recovered_to}
    elif accepted:
        values = check_buffer(pending, stored_reward) if debug else {"buffer_reward": stored_reward}
    else:
        values = {"discarded_reward": pending.reward}
    # 零奖励决策也核对，但只有发生奖励或拒收时打印，减少终端负担。
    if pending.reward_events or not accepted:
        event = "TERMINAL_RECOVERED" if recovered_to is not None else "BUFFER_ACCEPTED" if accepted else "BUFFER_DISCARDED"
        publish_live(runtime, event, dict(
            env_id=getattr(runtime, "env_id", 0), pid=getattr(runtime, "target_pid", 0),
            decision_id=pending.start_serial, action=pending.raw_action, frames=pending.frames,
            acknowledged=pending.ack, policy_trainable=pending.policy_trainable, reason=reason, **values), debug)


def tensor_stats(value):
    value = value.detach().float().cpu().reshape(-1)
    if not value.numel():
        return {"count": 0}
    if not torch.isfinite(value).all():
        raise ValueError("调试统计发现 NaN/Inf")
    return dict(count=value.numel(), mean=float(value.mean()), std=float(value.std(unbiased=False)),
                min=float(value.min()), max=float(value.max()))


def batch_stats(rollout, raw_adv, normalized_adv, returns):
    data = rollout["data"]
    result = {name: tensor_stats(value) for name, value in (
        ("buffer_reward", data["reward"]), ("raw_advantage", raw_adv),
        ("normalized_advantage", normalized_adv), ("returns", returns), ("values", data["value"]))}
    raw_rewards = [math.fsum(row.get("reward_parts", {}).values()) for row in rollout["metadata"]]
    result["raw_decision_reward"] = tensor_stats(torch.tensor(raw_rewards))
    return result


def observation_stats(observations):
    result = {}
    for name, value in observations.items():
        if value.numel():
            row = tensor_stats(value)
            flat = value.reshape(len(value), -1)
            row["constant_columns"] = int((flat.amax(0) == flat.amin(0)).sum())
            row["columns"] = flat.shape[1]
            result[name] = row
    return result


def report_update(package, metrics):
    if not enabled(package["config"], "ppo_stats"):
        return
    keys = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "explained_variance",
            "actor_grad_norm", "critic_grad_norm", "gradient_norm", "policy_parameter_delta_l2",
            "critic_parameter_delta_l2", "learning_rate", "completed_epochs", "requested_epochs", "critic_only",
            "episode_reward_mean", "episode_reward_min", "episode_reward_max", "win_rate", "episode_length_mean",
            "damage_dealt_mean", "damage_received_mean", "samples", "debug_statistics", "observation_statistics",
            "advantage_mean", "advantage_std", "return_mean", "sampled_value_mean", "actor_lr", "encoder_lr", "critic_lr")
    row = {key: metrics.get(key) for key in keys}
    warnings = []
    if metrics.get("advantage_std", 1) < 1e-8:
        warnings.append("优势标准差接近零，策略学习信号退化")
    if metrics.get("explained_variance") is not None and metrics["explained_variance"] <= 0:
        warnings.append("本次 Critic explained_variance <= 0，请观察是否持续")
    if not metrics.get("policy_fixed") and metrics.get("policy_samples", 0) and metrics.get("policy_parameter_delta_l2", 0) == 0:
        warnings.append("存在策略样本，但策略参数没有变化")
    if metrics.get("gradient_norm", 0) > 100:
        warnings.append("裁剪前梯度范数超过100")
    if metrics.get("top_action_frequency", 0) > .95:
        warnings.append("单个动作占比超过95%，检查策略塌缩及动作遮罩")
    if enabled(package["config"], "action_distribution"):
        row["action_distribution"] = metrics.get("action_histogram")
        from .action_roles import grouped_action_counts
        counts = metrics.get("action_histogram", [])
        if isinstance(counts, list) and len(counts) == len(package["spec"]["action_ids"]):
            counts = [item["count"] for item in counts]
            groups = grouped_action_counts(package["spec"]["action_ids"], counts)
            row["action_group_fractions"] = {key: value / max(1, sum(counts)) for key, value in groups.items()}
    emit(None, "UPDATE_COMMITTED", dict(update=package["updates"], total_steps=package["env_steps"],
                                        policy_version=package["policy_version"], warnings=warnings, **row))
