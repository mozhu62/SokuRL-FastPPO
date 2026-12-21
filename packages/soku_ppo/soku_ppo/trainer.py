from __future__ import annotations

import math
import time
from collections.abc import Callable

import torch
from torch.distributions import kl_divergence

from .checkpoint import to_cpu
from .policy_memory_store import materialize_memories, select_memories, validate_memories
from .training_replay import forward_recorded
from .frame_history import validate_frame_history
from .segment_replay import check_replay
from .replay_precision import validate_rollout_precision, PRECISION_VERSION
from . import ppo_debug
from .ppo_objective import clipped_policy_terms
from .policy_probe import prepare_probe, evaluate_probe
from .config import config_hash
from .action_roles import action_group, is_graze_candidate
from .models import ActorCritic, cpu_state, device_for
from .recurrent_batches import recurrent_batches
from .rollout import advantages
from .training_diagnostics import policy_diagnostics
from .decision_rules import DECISION_RULE_VERSION
from .policy_masking import masked_mean, normalize_policy_advantages, policy_sample_mask, exploration_statistics
from .exploration import validate_distribution_contract
from .input_schema import INPUT_SCHEMA, observation_dtype, observation_shapes, validate_input_spec
from soku_iql.bc_core.action_space import ACTION_SCHEMA, NEUTRAL_ACTION_ID
from .network_config import NETWORK_VERSION
from .diagnostic_logging import gradient_norms
from .training_setup import OPTIMIZER_SCHEMA, prepare_optimizer
from .reward_trace import build_trace, trace_context
from .bootstrap_validation import validate_bootstrap
from .value_diagnostics import value_metrics
from .training_controls import CONTROL_VERSION, POLICY_MODULES, apply_freezing, frozen_names, module_deltas, validate_controls
from .training_features import actor_is_frozen, build_feature_cache, forward_cached


def update(package: dict, rollout: dict, device_name: str,
           progress_callback: Callable[[dict], None] | None = None,
           epoch_callback: Callable[[dict], None] | None = None,
           cancel_event=None) -> tuple[dict, dict]:
    if progress_callback is not None:
        progress_callback({"active": True, "phase": "校验本场轨迹"})
    validate_controls(package["config"]["ppo"])
    validate_rollout_precision(rollout)
    learner_config = package["config"].get("learner", {})
    learner_threads = learner_config.get("torch_threads", 2)
    cache_batch_size = learner_config.get("feature_cache_minibatch_size", 512)
    cache_enabled = learner_config.get("cache_frozen_features", True)
    if (type(learner_threads) is not int or learner_threads < 1 or
            type(cache_batch_size) is not int or cache_batch_size < 1 or type(cache_enabled) is not bool):
        raise ValueError("学习器线程数、缓存批大小必须为正整数，缓存开关必须为布尔值")
    torch.set_num_threads(learner_threads)
    if package.get("format") != NETWORK_VERSION:
        raise ValueError("学习器只接受新 Baseline 网络，旧模型请先显式迁移")
    validate_input_spec(package["spec"])
    exploration = validate_distribution_contract(package, rollout)
    if rollout.get("network_version") != NETWORK_VERSION:
        raise ValueError("轨迹网络版本不同，请同步采样器/学习器并重新采样")
    if (rollout.get("action_schema") != package["spec"].get("action_schema", ACTION_SCHEMA) or
            rollout.get("action_ids") != package["spec"]["action_ids"] or
            rollout.get("execution_hash") != config_hash(package["config"]["actions"])):
        raise ValueError("轨迹的动作空间、排序或执行时序不一致，拒绝混合按键与完整命令轨迹")
    if (rollout.get("input_schema") != INPUT_SCHEMA or
            rollout.get("ppo_observation_schema") != INPUT_SCHEMA):
        raise ValueError("轨迹输入版本不兼容；请同步采样器与学习器代码并重新采样，不能复用裁剪前轨迹")
    sample_count = len(rollout["data"]["action"])
    if sample_count < 2:
        raise ValueError("采样批次至少需要两个有效样本")
    data = rollout["data"]
    for name in ("action", "log_prob", "value", "reward", "next_value", "frames", "terminated",
                 "boundary", "next_observation_valid", "policy_trainable", "episode_start"):
        tensor = data.get(name)
        if not isinstance(tensor, torch.Tensor) or tensor.shape != (sample_count,):
            raise ValueError(f"轨迹标量列必须为 [N]：{name}")
        if name in ("terminated", "boundary", "next_observation_valid", "policy_trainable", "episode_start"):
            if tensor.dtype != torch.bool:
                raise ValueError(f"轨迹标记必须为布尔值：{name}")
        elif name in ("action", "frames") and tensor.dtype != torch.long:
            raise ValueError(f"轨迹动作与帧数必须为 int64：{name}")
    if not (data["frames"] > 0).all():
        raise ValueError("轨迹每个决策必须包含正的实际游戏帧数")
    for group in ("observations", "next_observations"):
        expected_keys = set(observation_shapes(package["spec"])) | {"action_mask"}
        if set(rollout.get(group, {})) != expected_keys:
            raise ValueError(f"{group} 字段清单不一致，不能残留 History 或缺少动作 mask")
        for name, shape in observation_shapes(package["spec"]).items():
            tensor = rollout.get(group, {}).get(name)
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (sample_count, *shape):
                raise ValueError(f"轨迹输入形状不兼容：{group}.{name}，预期 {(sample_count, *shape)}")
            dtype = observation_dtype(name)
            if tensor.dtype != dtype:
                raise ValueError(f"轨迹输入类型不兼容：{group}.{name}，预期 {dtype}")
        mask = rollout[group]["action_mask"]
        if mask.dtype != torch.bool or mask.shape != (sample_count, package["spec"]["num_actions"]):
            raise ValueError(f"动作 Mask 形状或类型不兼容：{group}")
    if rollout["policy_version"] != package["policy_version"]:
        raise ValueError("轨迹策略版本与学习器不一致，拒绝更新")
    validate_bootstrap(data, rollout["next_observations"])
    if rollout["reward_hash"] != config_hash(package["config"]["rewards"]):
        raise ValueError("轨迹与奖励配置版本不一致")
    start = time.monotonic()
    cfg = package["config"]["ppo"]
    rule_version = rollout.get("decision_rule_version", 0)
    if rule_version != DECISION_RULE_VERSION:
        raise ValueError("不支持的决策规则版本，请同步采样器与学习器")
    if cfg.get("filter_redundant_hitstop") and rule_version != DECISION_RULE_VERSION:
        raise ValueError("旧轨迹缺少决策规则标记，不能混入启用过滤的新训练")
    data = rollout["data"]
    actor_samples = policy_sample_mask(data)
    policy_sample_count = int(actor_samples.sum())
    value_only_batch = policy_sample_count < 2
    if rule_version and "policy_trainable" not in data:
        raise ValueError("新轨迹缺少策略样本有效性标记")
    if progress_callback is not None:
        progress_callback({"active": True, "phase": "加载训练模型和优化器"})
    device = device_for(device_name)
    model = ActorCritic(package["spec"]).to(device)
    model.load_state_dict(package["weights"], strict=True)
    model.train()
    warmup = value_only_batch or package["updates"] < max(
        cfg["critic_only_updates"], package.get("critic_warmup_until", 0))
    warmup = warmup or package.get("bc_warmup_matches_completed", 0) < cfg.get("bc_warmup_matches", 0)
    if cfg.get("training_preset", "legacy") != "legacy":
        warmup = (value_only_batch or cfg["training_preset"] == "critic_only" or
                  package.get("bc_warmup_matches_completed", 0) < cfg.get("bc_warmup_matches", 0) or
                  package["updates"] < package.get("critic_warmup_until", 0))
    if cfg.get("no_warmup", False):
        # 跳过计划性预热；有效策略样本不足时仍只更新价值，避免无效策略梯度。
        warmup = value_only_batch or cfg.get("training_preset") == "critic_only"
    optimizer = prepare_optimizer(model, package, warmup)
    normal_frozen = frozen_names(cfg, warmup=warmup, updates=package["updates"])
    if value_only_batch:
        if "critic" in normal_frozen:
            raise ValueError("有效策略样本不足且 Critic 已冻结，本批没有可更新目标")
        normal_frozen = set(POLICY_MODULES)
        apply_freezing(model, normal_frozen)
    policy_fixed = set(POLICY_MODULES).issubset(normal_frozen)
    reference = None
    if not warmup and package.get("reference_weights") is not None and float(cfg.get("reference_kl_coef", 0)) > 0:
        reference = ActorCritic(package["spec"]).to(device).eval()
        reference.load_state_dict(package["reference_weights"], strict=True)
        reference.requires_grad_(False)
    decay_updates = max(1, int(cfg.get("reference_kl_decay_updates", 1)))
    decay = min(1.0, float(package["updates"]) / decay_updates)
    reference_kl_coef = (
        float(cfg.get("reference_kl_coef", 0)) * (1.0 - decay) +
        float(cfg.get("reference_kl_min_coef", 0)) * decay
    )
    generator = torch.Generator().manual_seed(int(package["config"]["seed"]))
    if package.get("learner_rng") is not None:
        generator.set_state(package["learner_rng"].cpu())
    data = rollout["data"]
    n = len(data["action"])
    if n < 2:
        raise ValueError("采样批次至少需要两个有效样本")
    if data["action"].min() < 0 or data["action"].max() >= len(package["spec"]["action_ids"]):
        raise ValueError("轨迹动作下标越界")
    tensors = list(data.values()) + list(rollout["observations"].values())
    for value in tensors:
        if len(value) != n or (value.is_floating_point() and not torch.isfinite(value).all()):
            raise ValueError("轨迹长度不一致或含非有限数")
    action_mask = rollout["observations"].get("action_mask")
    if action_mask is not None:
        if (action_mask.dtype != torch.bool or action_mask.shape != (n, len(package["spec"]["action_ids"])) or
                not action_mask.any(dim=-1).all() or
                not action_mask.cpu().gather(1, data["action"].long().cpu()[:, None]).all()):
            raise ValueError("轨迹动作遮罩无效或采样动作被遮罩禁止")
    if progress_callback is not None:
        progress_callback({"active": True, "phase": "计算奖励优势 GAE"})
    adv, returns = advantages({key: value.cpu() for key, value in data.items()}, cfg["gamma_per_frame"], cfg["gae_lambda"])
    if not torch.isfinite(adv).all() or not torch.isfinite(returns).all():
        raise ValueError("GAE/return 非有限，拒绝更新")
    raw_advantage_mean = float(adv.mean())
    raw_advantage_std = float(adv.std(unbiased=False))
    return_mean = float(returns.mean())
    return_std = float(returns.std(unbiased=False))
    sampled_value_mean = float(data["value"].float().mean())
    sampled_value_std = float(data["value"].float().std(unbiased=False))
    before_metrics = value_metrics(data["value"], returns, "critic_before_")
    raw_adv = adv
    adv = normalize_policy_advantages(adv.cpu(), actor_samples)
    debug_statistics = (ppo_debug.batch_stats(rollout, raw_adv, adv, returns)
                        if ppo_debug.enabled(package["config"], "ppo_stats") else None)
    del raw_adv
    observation_statistics = (ppo_debug.observation_stats(rollout["observations"])
                              if ppo_debug.enabled(package["config"], "observation_stats") else None)
    keyframe = torch.ones(n, dtype=torch.float32)
    keyframe_cfg = package["config"].get("keyframe_weighting", {})
    if keyframe_cfg.get("enabled", False):
        changed = torch.ones(n, dtype=torch.bool)
        changed[1:] = data["boundary"][:-1].bool() | (data["action"][1:] != data["action"][:-1])
        keyframe[changed] = float(keyframe_cfg.get("changepoint_weight", 1.0))
    # 整场轨迹留在 CPU，只把当前 minibatch 搬到训练设备，避免靠丢样本节省显存。
    data = {k: value.cpu() for k, value in data.items()}
    obs = {k: value.cpu() for k, value in rollout["observations"].items()}
    adv, returns = adv.cpu(), returns.cpu()
    used_samples = torch.zeros(n, dtype=torch.bool)
    used_value_samples = torch.zeros(n, dtype=torch.bool)
    used_policy_samples = torch.zeros(n, dtype=torch.bool)
    sums = dict(policy_loss=0.0, value_loss=0.0, entropy=0.0, approx_kl=0.0,
                clip_fraction=0.0, reference_kl=0.0, gradient_norm=0.0,
                ratio_mean=0.0, value_error_mae=0.0, total_loss=0.0, global_grad_norm=0.0)
    entropy_metrics = {"raw_policy_entropy", "tempered_policy_entropy", "sampling_entropy",
                       "raw_normalized_entropy", "sampling_normalized_entropy", "maximum_legal_entropy"}
    sums.update({name: 0.0 for name in entropy_metrics})
    sums.update({name + "_grad_norm": 0.0 for name in model.module_groups()})
    ratio_max = 0.0
    batches = 0
    policy_metric_weight = 0
    policy_metric_names = {"policy_loss", "entropy", "approx_kl", "clip_fraction", "reference_kl", "ratio_mean"}
    policy_metric_names.update(entropy_metrics)
    early_stop = False
    recurrent = model.memory_dim > 0
    if "policy_memories" not in rollout:
        raise ValueError("循环策略轨迹缺少采样时的记忆状态")
    policy_memories = rollout["policy_memories"]
    validate_memories(policy_memories, n, model.memory_dim)
    if "episode_start" not in data or data["episode_start"].dtype != torch.bool:
        raise ValueError("轨迹缺少显式 GRU 重置标记")
    if (data["terminated"].bool() & ~data["boundary"].bool()).any():
        raise ValueError("终局必须同时标记轨迹边界")
    if (data["episode_start"][1:] & ~data["boundary"][:-1].bool()).any():
        raise ValueError("GRU 重置不能发生在连续 GAE 链的中间")
    for reset_indices in data["episode_start"].nonzero().flatten().split(32):
        if select_memories(policy_memories, reset_indices).count_nonzero():
            raise ValueError("重置后的首个决策仍携带旧历史，拒绝跨局泄漏")
    replay_error = None
    raw_history = policy_memories.get("raw_frames") if isinstance(policy_memories, dict) else None
    if raw_history is not None:
        validate_frame_history(raw_history, n, model.context_frames, rollout["observations"])
        if progress_callback is not None:
            progress_callback({"phase": "连续真实帧：校验采样概率与逐窗口基准", "minibatch": 0, "minibatches": 0})
        replay_error = check_replay(model, rollout, device)
        raw_count = len(next(iter(raw_history["observations"].values())))
        print(f"训练回放：连续真实帧 | 决策={n} 原始帧={raw_count} | "
              f"更新前 log_prob 最大差值={replay_error:.6g} | 不展开逐决策历史", flush=True)
    else:
        policy_memories = materialize_memories(
            policy_memories, progress_callback=progress_callback, cancel_event=cancel_event)
    # 新轨迹共享原始帧，旧轨迹共享展开结果；不修改调用方轨迹。
    rollout = {**rollout, "policy_memories": policy_memories}
    epochs = int(cfg["epochs"])
    extra_epochs = int(cfg.get("critic_extra_epochs", 0))
    extra_completed = 0
    optimization_started = time.monotonic()
    extra_initial = None
    epoch_diagnostics_seconds = 0.0
    completed_epochs = 0
    feature_cache = None
    feature_cache_seconds = 0.0
    phase = "有效策略样本不足，仅训练价值头" if value_only_batch else "价值网络预热" if warmup else (
        "策略训练（编码器冻结）" if package["updates"] < cfg["freeze_encoder_updates"] else "完整联合训练"
    )
    if cfg.get("training_preset", "legacy") != "legacy":
        phase = "固定策略，仅训练价值头" if policy_fixed else "按模块冻结配置训练"
    phase += " / 连续真实帧" if raw_history is not None else " / 旧轨迹逐窗口兼容"
    if progress_callback is not None:
        progress_callback({"active": True, "phase": phase, "epoch": 0, "epochs": epochs,
                           "minibatch": 0, "minibatches": 0, "percent": 0.0,
                           "elapsed_seconds": 0.0, "eta_seconds": 0.0})
    for epoch_index in range(epochs + extra_epochs):
        extra_phase = epoch_index >= epochs
        if early_stop and not extra_phase:
            continue
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("实验已取消，正式模型未修改")
        critic_phase = warmup or policy_fixed or extra_phase
        if critic_phase and float(cfg["value_coef"]) <= 0:
            raise ValueError("仅价值更新阶段 value_coef 必须大于零")
        if extra_phase and extra_initial is None:
            extra_initial = cpu_state(model)
        apply_freezing(model, set(POLICY_MODULES) if extra_phase else normal_frozen)
        if cache_enabled and actor_is_frozen(model):
            if feature_cache is None:
                feature_cache = build_feature_cache(
                    model, rollout, cfg, device, minibatch_size=cache_batch_size,
                    progress_callback=progress_callback, cancel_event=cancel_event)
                feature_cache_seconds += feature_cache["seconds"]
        else:
            # 解冻后的主干每步会更新，不能继续使用冻结阶段的缓存。
            feature_cache = None
        epoch_batches = recurrent_batches(
            data["boundary"], int(cfg["recurrent_sequence_length"]), int(cfg["minibatch_size"]),
            generator, int(cfg.get("recurrent_burn_in", 0)))
        epoch_batch_count = len(epoch_batches)
        if progress_callback is not None:
            progress_callback({"active": True, "phase": "仅价值头额外更新" if extra_phase else phase,
                               "epoch": epoch_index + 1, "epochs": epochs + extra_epochs,
                               "minibatch": 0, "minibatches": epoch_batch_count})
        for batch_index, batch in enumerate(epoch_batches):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("实验已取消，正式模型未修改")
            padded_indices = batch.indices
            loss_mask = batch.loss_mask.to(device)
            selected_indices = padded_indices[batch.loss_mask]
            selected_actor = actor_samples[selected_indices].to(device)
            starts = data["episode_start"][padded_indices].to(device)
            if feature_cache is None or reference is not None:
                padded_obs = {name: value[padded_indices].to(device) for name, value in obs.items()}
            else:
                padded_obs = {"action_mask": obs["action_mask"][padded_indices].to(device)}
            if feature_cache is not None:
                distribution, padded_values = forward_cached(model, feature_cache, padded_indices, padded_obs, device)
            else:
                distribution, padded_values = forward_recorded(
                    model, padded_obs, policy_memories, padded_indices, starts)
            actions = data["action"][padded_indices].long().to(device)
            log_prob = distribution.log_prob(actions)[loss_mask]
            values = padded_values[loss_mask]
            old_log_prob = data["log_prob"][selected_indices].to(device)
            selected_adv = adv[selected_indices].to(device)
            selected_returns = returns[selected_indices].to(device)
            entropy = masked_mean(distribution.entropy()[loss_mask], selected_actor)
            entropy_values = exploration_statistics(distribution)
            if reference is not None:
                with torch.no_grad():
                    reference_distribution, _ = forward_recorded(
                        reference, padded_obs, policy_memories, padded_indices, starts)
                reference_kl = masked_mean(kl_divergence(reference_distribution, distribution)[loss_mask], selected_actor)
            else:
                reference_kl = values.new_zeros(())
            actor_count = int(actor_samples[selected_indices].sum())
            log_ratio = torch.where(selected_actor, log_prob - old_log_prob, torch.zeros_like(log_prob))
            policy_terms, ratio, kl_terms = clipped_policy_terms(log_ratio, selected_adv, cfg["clip_range"])
            kl = masked_mean(kl_terms, selected_actor)
            if not torch.isfinite(ratio).all() or not torch.isfinite(kl):
                raise ValueError("PPO 比率非有限；本次更新未提交")
            if not critic_phase and kl.item() > float(cfg["target_kl"]) * 1.5:
                if batches == 0:
                    difference = log_ratio[selected_actor].abs()
                    raise ValueError(
                        f"首次更新前采样/重算概率不一致：KL={kl.item():.6g}，"
                        f"阈值={float(cfg['target_kl']) * 1.5:.6g}，"
                        f"log_prob差值均值={difference.mean().item():.6g}，"
                        f"最大值={difference.max().item():.6g}；"
                        "已按真实帧历史重放，拒绝跳过 KL 保护；模型未提交")
                early_stop = True
                break
            selected_weight = keyframe[selected_indices].to(device)
            weighted_actor = selected_actor.to(selected_weight.dtype) * selected_weight
            policy_loss = (policy_terms * weighted_actor).sum() / weighted_actor.sum().clamp_min(1.0)
            value_loss = 0.5 * (values - selected_returns).square().mean()
            loss = cfg["value_coef"] * value_loss
            if not critic_phase and actor_count:
                loss = (
                    loss + policy_loss - cfg["entropy_coef"] * entropy +
                    reference_kl_coef * reference_kl
                )
            if not torch.isfinite(loss):
                raise ValueError("PPO loss 非有限；本次更新未提交")
            optimizer.zero_grad(set_to_none=True)
            if not loss.requires_grad:
                # 自定义只训 Actor 时，纯过滤样本的小批次没有梯度，跳过但不伪记优化覆盖。
                if not actor_count and not critic_phase:
                    continue
                raise ValueError("当前损失没有可训练参数，请检查冻结选项")
            loss.backward()
            module_gradients = gradient_norms(model)
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            used_samples[selected_indices] = True
            if float(cfg["value_coef"]) > 0 and any(parameter.requires_grad for name, module in model.module_groups().items()
                                                    if name != "actor" for parameter in module.parameters()):
                used_value_samples[selected_indices] = True
            if not critic_phase:
                used_policy_samples[selected_indices[actor_samples[selected_indices]]] = True
            metrics = {
                **module_gradients,
                **{name: masked_mean(entropy_values[name][loss_mask], selected_actor) for name in entropy_metrics},
                "total_loss": loss,
                "global_grad_norm": gradient_norm,
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy,
                "approx_kl": kl,
                "clip_fraction": masked_mean(((ratio - 1).abs() > cfg["clip_range"]).float(), selected_actor),
                "reference_kl": reference_kl,
                "gradient_norm": gradient_norm,
                "ratio_mean": masked_mean(ratio, selected_actor),
                "value_error_mae": (values - selected_returns).abs().mean(),
            }
            for key, value in metrics.items():
                weight = actor_count if key in policy_metric_names else 1
                sums[key] += float(value.detach()) * weight
            policy_metric_weight += actor_count
            batches += 1
            if actor_count:
                ratio_max = max(ratio_max, float(ratio[selected_actor].max().detach()))
            if progress_callback is not None:
                completed = epoch_index * max(1, epoch_batch_count) + batch_index + 1
                estimated_total = (epochs + extra_epochs) * max(1, epoch_batch_count)
                elapsed = time.monotonic() - start
                fraction = min(1.0, completed / estimated_total)
                # 一次性展开、特征预计算不按 epoch 重复，不能把其耗时线性外推三遍。
                training_elapsed = max(0.0, time.monotonic() - optimization_started -
                                       feature_cache_seconds - epoch_diagnostics_seconds)
                eta = training_elapsed * (1.0 - fraction) / max(fraction, 1e-6)
                progress_callback({
                    "active": True,
                    "phase": "仅价值头额外更新" if extra_phase else phase,
                    "epoch": epoch_index + 1,
                    "epochs": epochs + extra_epochs,
                    "minibatch": batch_index + 1,
                    "minibatches": epoch_batch_count,
                    "percent": fraction * 100.0,
                    "elapsed_seconds": elapsed,
                    "eta_seconds": eta,
                })
        if extra_phase:
            extra_completed += 1
        elif not early_stop:
            completed_epochs += 1
        if epoch_callback is not None:
            diagnostic_start = time.monotonic()
            measured = policy_diagnostics(model, rollout, adv, returns, cfg, device,
                                          feature_cache=feature_cache, cancel_event=cancel_event)
            measured.pop("step_new_probability", None)
            measured.update(module_deltas(model, package["weights"], normal_frozen))
            measured.update(epoch=epoch_index + 1, phase="critic_extra" if extra_phase else "ppo")
            epoch_callback(measured)
            epoch_diagnostics_seconds += time.monotonic() - diagnostic_start
    optimization_seconds = time.monotonic() - optimization_started - epoch_diagnostics_seconds - feature_cache_seconds
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("更新产生非有限权重，拒绝提交")
    if batches == 0:
        raise ValueError("没有执行任何优化步骤：请检查 KL 阈值和采样/重算概率是否一致；策略版本未递增")
    result = dict(package)
    result.update(weights=cpu_state(model), optimizer=to_cpu(optimizer.state_dict()),
                  numerical_precision=PRECISION_VERSION,
                  optimizer_schema=OPTIMIZER_SCHEMA,
                  learner_rng=generator.get_state(), updates=package["updates"] + 1,
                  policy_version=package["policy_version"] + 1)
    stats = {key: value / max(1, policy_metric_weight if key in policy_metric_names else batches)
             for key, value in sums.items()}
    stats.update(before_metrics)
    stats["numerical_precision"] = PRECISION_VERSION
    if debug_statistics is not None:
        stats["debug_statistics"] = debug_statistics
    if observation_statistics is not None:
        stats["observation_statistics"] = observation_statistics
    rounds = rollout.get("round_summaries", [])
    stats["completed_rounds"] = len(rounds)
    if rounds:
        rewards = [row["reward"] for row in rounds]
        stats.update(episode_reward_mean=sum(rewards)/len(rounds), episode_reward_min=min(rewards),
                     episode_reward_max=max(rewards), win_rate=sum(row["outcome"] == "win" for row in rounds)/len(rounds),
                     damage_dealt_mean=sum(row["damage_dealt"] for row in rounds)/len(rounds),
                     damage_received_mean=sum(row["damage_taken"] for row in rounds)/len(rounds),
                     episode_length_mean=sum(row["frames"] for row in rounds)/len(rounds))
    result["bc_warmup_matches_completed"] = min(int(cfg.get("bc_warmup_matches", 0)),
        int(package.get("bc_warmup_matches_completed", 0)) + len(rounds))
    stats["replay_backend"] = "raw_frame_segments" if raw_history is not None else "recorded_windows"
    if replay_error is not None:
        stats["pre_update_log_prob_max_error"] = replay_error
    if extra_initial is not None:
        extra_changes = module_deltas(model, extra_initial, set(POLICY_MODULES))
        stats.update({"critic_extra_" + key: value for key, value in extra_changes.items()})
    stats.update(module_deltas(model, package["weights"], normal_frozen))
    stats.update(training_control_version=CONTROL_VERSION, critic_extra_completed_epochs=extra_completed,
                 policy_fixed=float(policy_fixed), optimization_seconds=optimization_seconds)
    stats.update(feature_cache_seconds=feature_cache_seconds,
                 frozen_feature_cache=float(feature_cache is not None), learner_threads=learner_threads)
    stats.update(update_seconds=time.monotonic() - start, minibatches=batches,
                 policy_distribution_version=exploration["version"],
                 requested_epochs=epochs, completed_epochs=completed_epochs,
                 early_stop=float(early_stop), critic_only=float(warmup or policy_fixed), samples=n,
                 learning_rate=cfg["actor_lr"], actor_lr=cfg["actor_lr"], encoder_lr=cfg["encoder_lr"], critic_lr=cfg["critic_lr"],
                 reference_kl_coef=reference_kl_coef,
                 entropy_coef=float(cfg["entropy_coef"]),
                 exploration_temperature=exploration["temperature"],
                 exploration_uniform_mix=exploration["uniform_mix"],
                 recurrent=float(recurrent), ratio_max=ratio_max,
                 advantage_mean=raw_advantage_mean, advantage_std=raw_advantage_std,
                 return_mean=return_mean, return_std=return_std,
                 sampled_value_mean=sampled_value_mean, sampled_value_std=sampled_value_std)
    stats.update(optimized_unique_samples=int(used_samples.sum()),
                 optimized_value_samples=int(used_value_samples.sum()),
                 policy_samples=policy_sample_count,
                 filtered_policy_samples=n - policy_sample_count,
                 optimized_policy_samples=int(used_policy_samples.sum()),
                 optimized_policy_coverage=float(used_policy_samples.sum()) / max(1, policy_sample_count),
                 value_only_batch=float(value_only_batch), decision_rule_version=DECISION_RULE_VERSION,
                 optimized_sample_coverage=float(used_samples.float().mean()),
                 recurrent_sequence_length=int(cfg["recurrent_sequence_length"]),
                 recurrent_burn_in=int(cfg.get("recurrent_burn_in", 0)))
    noop_index = package["spec"]["action_ids"].index(NEUTRAL_ACTION_ID) if NEUTRAL_ACTION_ID in package["spec"]["action_ids"] else None
    stats["idle_limited_samples"] = int((~action_mask[:, noop_index]).sum()) if action_mask is not None and noop_index is not None else 0
    raw_actions = torch.tensor(package["spec"]["action_ids"])[data["action"].long()]
    graze_actions = torch.tensor(
        [raw for raw in package["spec"]["action_ids"] if is_graze_candidate(raw)],
    )
    for role, key in (("站防", "standing_guard_ratio"), ("下防", "crouching_guard_ratio")):
        ids = torch.tensor([raw for raw in package["spec"]["action_ids"] if action_group(raw) == role], dtype=torch.long)
        stats[key] = float((raw_actions[:, None] == ids[None, :]).any(dim=1).float().mean())
    stats["graze_action_ratio"] = float(
        (raw_actions.unsqueeze(1) == graze_actions.unsqueeze(0)).any(dim=1).float().mean()
    )
    if progress_callback is not None:
        progress_callback({"active": True, "phase": "回放整批样本，统计更新前后动作概率", "percent": 99.0,
                           "epoch": completed_epochs, "epochs": epochs})
    feature_every = int(package["config"].get("diagnostics", {}).get("feature_norm_every_updates", 5))
    diagnostic_start = time.monotonic()
    stats.update(policy_diagnostics(model, rollout, adv, returns, cfg, device,
                                   feature_norms=(result["updates"] == 1 or result["updates"] % feature_every == 0),
                                   progress_callback=progress_callback, cancel_event=cancel_event,
                                   feature_cache=feature_cache))
    step_probability = stats.pop("step_new_probability")
    stats["critic_mse_improvement"] = before_metrics["critic_before_mse"] - stats["critic_after_mse"]
    stats["diagnostic_seconds"] = time.monotonic() - diagnostic_start + epoch_diagnostics_seconds
    if package["config"]["recording"].get("reward_traces", True):
        if progress_callback is not None:
            progress_callback({"active": True, "phase": "整理奖励与训练统计"})
        try:
            stats["decision_trace"] = build_trace(
                rollout, trace_context(package["config"]), state="optimized_uncommitted",
                diagnostics={"new_probability": step_probability,
                             "optimized_policy": used_policy_samples.tolist(),
                             "optimized_value": used_value_samples.tolist(),
                             "critic_only": bool(warmup),
                             "updated_policy_version": result["policy_version"]})
        except Exception as error:
            # 观测功能不能改变优化结果；采样器会把缺失诊断显式显示出来。
            stats["decision_trace_error"] = f"{type(error).__name__}: {error}"
    stats["update_seconds"] = time.monotonic() - start
    delta_square = 0.0
    policy_delta_square = 0.0
    base_square = 0.0
    for name, value in model.state_dict().items():
        original = package["weights"][name].to(value.device)
        delta = (value - original).float()
        delta_square += float(delta.square().sum())
        base_square += float(original.float().square().sum())
        if not name.startswith("value_head."):
            policy_delta_square += float(delta.square().sum())
    stats["parameter_delta_l2"] = math.sqrt(delta_square)
    stats["policy_parameter_delta_l2"] = math.sqrt(policy_delta_square)
    stats["relative_parameter_delta"] = math.sqrt(delta_square / max(base_square, 1e-12))
    if ppo_debug.enabled(package["config"], "policy_probe"):
        probe = prepare_probe(package, rollout)
        if probe is not None and result["updates"] % package["config"]["ppo_debug"]["probe_every"] == 0:
            probe, rows = evaluate_probe(model, probe, result["policy_version"], device)
            stats["policy_probe"] = rows
        if probe is not None:
            result["debug_policy_probe"] = probe
    return result, stats
