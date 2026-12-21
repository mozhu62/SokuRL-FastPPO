import numpy as np
import torch
from .model import observation_batch
from .policy_feedback import PolicyFeedback, parameter_snapshot, parameter_change, action_advantages
from .chain import summarize as chain_summary
from .kl_control import ExactPolicyKL, EpochCheckpoint
from .frozen_features import FrozenDecisionFeatures


class Rollout:
    def __init__(self):
        self.rows = []

    def append(self, row):
        if row["delta_frames"] <= 0 or not row["obs"]["mask"][row["action"]]:
            raise ValueError("拒绝零时长或非法动作轨迹")
        if row["terminated"] and row["next_value"] != 0:
            raise ValueError("真实终局不能 bootstrap")
        self.rows.append(row)

    def cut(self):
        if self.rows:
            self.rows[-1]["boundary"] = True


def frame_gae(rows, gamma, lam):
    advantages = np.zeros(len(rows), dtype=np.float32)
    following = 0.
    for i in range(len(rows) - 1, -1, -1):
        r = rows[i]
        discount = gamma ** r["delta_frames"]
        delta = r["reward"] + discount * (not r["terminated"]) * r["next_value"] - r["value"]
        # gamma 和 lambda 都按游戏帧计；边界切断 GAE，但非终局仍使用真实 next_value。
        following = delta + discount * lam ** r["delta_frames"] * (not r["boundary"]) * following
        advantages[i] = following
    return advantages, advantages + np.asarray([r["value"] for r in rows], dtype=np.float32)


class Learner:
    def __init__(self, model, config):
        self.model, self.config = model, config
        model.policy_temperature = float(config.get("policy_temperature", 1.0))
        if "backbone_learning_rate" in config or "critic_learning_rate" in config:
            groups = [dict(params=list(model.actor.parameters()), lr=config["learning_rate"], name="policy_head"),
                dict(params=[p for name, p in model.named_parameters() if not name.startswith(("actor.", "critic."))],
                     lr=config.get("backbone_learning_rate", config["learning_rate"]), name="backbone"),
                dict(params=list(model.critic.parameters()),
                     lr=config.get("critic_learning_rate", config["learning_rate"]), name="critic")]
        else:
            groups = model.parameters()
        self.optimizer = torch.optim.Adam(groups, lr=config["learning_rate"], eps=1e-5)
        self.frozen_backbone = config.get("backbone_learning_rate") == 0 and hasattr(model, "decision_features")
        if self.frozen_backbone:
            for name, parameter in model.named_parameters():
                if not name.startswith(("actor.", "critic.")):
                    parameter.requires_grad_(False)
        self.updates = 0
        self.feedback = PolicyFeedback(config.get("policy_probe_samples", 96)) if hasattr(model, "decision_features") else None

    def state_dict(self):
        return dict(feedback=self.feedback.state_dict() if self.feedback else None)

    def load_state_dict(self, state):
        if self.feedback and state and state.get("feedback"):
            self.feedback = PolicyFeedback(self.config.get("policy_probe_samples", 96), state["feedback"])

    def _fit_value_head(self, rows, returns, microbatch_size, epochs, encoded=None):
        if not epochs or not hasattr(self.model, "decision_features"):
            return 0
        device = next(self.model.parameters()).device
        # 只拟合新 value 头；编码器和 Actor 不反传，不因随机价值头破坏离线策略。
        if encoded is None:
            with torch.no_grad():
                encoded = torch.cat([self.model.decision_features(observation_batch(
                    [r["obs"] for r in rows[i:i+microbatch_size]], device)).detach()
                    for i in range(0, len(rows), microbatch_size)])
        for _ in range(epochs):
            for idx in torch.randperm(len(rows), device=device).split(self.config["minibatch_size"]):
                self.optimizer.zero_grad(set_to_none=True)
                loss = .5*(self.model.critic(encoded[idx]).squeeze(-1)-returns[idx]).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("PPO value 头预热出现非有限 loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.critic.parameters(), self.config["max_grad_norm"], error_if_nonfinite=True)
                self.optimizer.step()
        return epochs

    def update(self, rollout):
        rows = rollout.rows
        if len(rows) < 2:
            raise ValueError("PPO 更新至少需要两个决策样本")
        device = next(self.model.parameters()).device
        actions = torch.tensor([r["action"] for r in rows], device=device)
        old_log = torch.tensor([r["log_prob"] for r in rows], device=device)
        adv, returns = frame_gae(rows, self.config["gamma"], self.config["gae_lambda"])
        action_feedback = action_advantages(rows, adv)
        adv = torch.tensor(adv, device=device)
        returns = torch.tensor(returns, device=device)
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        optimized_action_feedback = action_advantages(rows, adv.detach().cpu().numpy())
        metrics = []
        self.model.clear_inference_cache()
        self.model.eval()
        microbatch_size = int(self.config.get("microbatch_size", 16))
        if microbatch_size < 1:
            raise ValueError("microbatch_size 必须为正数")
        feature_cache = FrozenDecisionFeatures(self.model, rows, microbatch_size) if self.frozen_backbone else None
        effective_microbatch = self.config["minibatch_size"] if feature_cache else microbatch_size
        parameters_before = parameter_snapshot(self.model)
        if self.feedback:
            self.feedback.prepare(rows)
            probe_before = self.feedback.probabilities(self.model, microbatch_size)
        # 正式更新前核对采样的 log_prob，拒绝混入旧版本或不同输入合同的数据。
        with torch.no_grad():
            errors = []
            for start in range(0, min(128, len(rows)), microbatch_size):
                end = min(start+microbatch_size, 128, len(rows))
                distribution, _ = (feature_cache.distribution(slice(start, end)) if feature_cache else
                    self.model.distribution(observation_batch([r["obs"] for r in rows[start:end]], device)))
                errors.append((distribution.log_prob(actions[start:end])-old_log[start:end]).abs().max())
            log_error = float(torch.stack(errors).max())
        if log_error > self.config.get("old_log_prob_tolerance", .002):
            raise ValueError(f"PPO 采样/更新概率不一致：最大误差 {log_error:.6g}，拒绝更新")
        warmup_epochs = self._fit_value_head(rows, returns, microbatch_size,
            int(self.config.get("critic_warmup_epochs", 0)) if self.updates == 0 else 0,
            feature_cache.features if feature_cache else None)
        mode = self.config.get("kl_control_mode", "sampled_minibatch")
        if mode not in ("sampled_minibatch", "exact_epoch"):
            raise ValueError("未知 PPO KL 控制模式")
        if mode == "exact_epoch" and (self.config["target_kl"] <= 0 or
                float(self.config.get("hard_kl_multiplier", 2.)) < 1 or
                float(self.config.get("minibatch_kl_hard_multiplier", 4.)) < 1):
            raise ValueError("精确 KL 模式的目标必须为正，硬上限倍率不能小于1")
        exact = ExactPolicyKL(self.model, rows, microbatch_size, feature_cache) if mode == "exact_epoch" else None
        exact_kl, kl_history, stop_reason = None, [], "epochs_completed"
        self.model.train()
        stopped_early, epochs_completed, steps = False, 0, 0
        for epoch in range(self.config["epochs"]):
            checkpoint = EpochCheckpoint(self.model, self.optimizer) if exact else None
            metric_start, step_start = len(metrics), steps
            for idx in torch.randperm(len(rows), device=device).split(self.config["minibatch_size"]):
                self.optimizer.zero_grad(set_to_none=True)
                measured = np.zeros(3, dtype=np.float64)
                # 历史仅按微批次展开；梯度按原 minibatch 样本数加权，优化器步数不变。
                for part in idx.split(effective_microbatch):
                    if feature_cache:
                        dist, value = feature_cache.distribution(part)
                    else:
                        obs = observation_batch([rows[index]["obs"] for index in part.tolist()], device)
                        dist, value = self.model.distribution(obs)
                    difference = dist.log_prob(actions[part]) - old_log[part]
                    ratio = difference.exp()
                    clipped = ratio.clamp(1 - self.config["clip"], 1 + self.config["clip"])
                    policy_loss = -torch.minimum(ratio * adv[part], clipped * adv[part]).mean()
                    value_loss = .5 * (value - returns[part]).square().mean()
                    entropy = dist.entropy().mean()
                    loss = policy_loss + self.config["value_coef"] * value_loss - self.config["entropy_coef"] * entropy
                    if not torch.isfinite(loss):
                        raise FloatingPointError("PPO loss 非有限值，停止而非写入损坏权重")
                    weight = len(part) / len(idx)
                    (loss * weight).backward()
                    measured += weight * np.asarray((loss.item(), entropy.item(),
                                                     ((ratio - 1) - difference).mean().item()))
                grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["max_grad_norm"], error_if_nonfinite=True)
                sampled_limit = self.config["target_kl"] * (float(self.config.get("minibatch_kl_hard_multiplier", 4.)) if exact else 1.)
                if measured[2] > sampled_limit:
                    # 整个 minibatch 超过 KL 上限便停止，不只看每轮最后一个 minibatch。
                    self.optimizer.zero_grad(set_to_none=True)
                    stopped_early = True
                    stop_reason = "minibatch_hard_guard" if exact else "sampled_minibatch_kl"
                    break
                self.optimizer.step()
                steps += 1
                metrics.append((*measured, float(grad)))
            epoch_finished = not stopped_early
            if exact:
                candidate = exact.measure(self.model)
                hard_limit = self.config["target_kl"] * float(self.config.get("hard_kl_multiplier", 2.))
                if candidate["mean"] > hard_limit:
                    checkpoint.restore(self.model, self.optimizer)
                    del metrics[metric_start:]
                    steps = step_start
                    exact_kl = exact.measure(self.model)
                    kl_history.append(dict(epoch=epoch+1, accepted=False, candidate=candidate, restored=exact_kl))
                    stopped_early, stop_reason = True, "exact_kl_hard_limit_rollback"
                else:
                    exact_kl = candidate
                    if epoch_finished:
                        epochs_completed = epoch+1
                    kl_history.append(dict(epoch=epoch+1, accepted=True, **candidate))
                    if candidate["mean"] >= self.config["target_kl"]:
                        stopped_early, stop_reason = True, "exact_rollout_kl_target"
                del checkpoint
            if stopped_early:
                break
            epochs_completed = epoch+1
        self.model.eval()
        critic_fit_epochs = int(self.config.get("critic_fit_epochs", 0))
        if critic_fit_epochs < 0 or critic_fit_epochs > 100:
            raise ValueError("critic_fit_epochs必须为0至100")
        if critic_fit_epochs:
            self._fit_value_head(rows, returns, microbatch_size, critic_fit_epochs,
                                 feature_cache.features if feature_cache else None)
        self.model.clear_inference_cache()
        self.updates += 1
        means = np.asarray(metrics).mean(0) if metrics else np.zeros(4)
        feedback = self.feedback.report(probe_before, self.feedback.probabilities(self.model, microbatch_size)) if self.feedback else None
        return dict(update=self.updates, samples=len(rows), loss=means[0], entropy=means[1],
                    approximate_kl=means[2], grad_norm=means[3], discount_unit="game_frame",
                    mean_delta_frames=float(np.mean([r["delta_frames"] for r in rows])),
                    optimizer_steps=steps, epochs_requested=self.config["epochs"], epochs_completed=epochs_completed,
                    early_stop_kl=stopped_early, critic_warmup_epochs=warmup_epochs,
                    kl_control_mode=mode, exact_policy_kl=exact_kl, kl_epoch_history=kl_history,
                    kl_stop_reason=stop_reason,
                    frozen_backbone=self.frozen_backbone, feature_cache_mb=feature_cache.megabytes if feature_cache else 0.,
                    critic_fit_epochs=critic_fit_epochs,
                    effective_microbatch_size=effective_microbatch,
                    old_log_prob_max_error=log_error, actor_change=parameter_change(self.model, parameters_before),
                    policy_probe=feedback, action_advantages=action_feedback,
                    optimized_action_advantages=optimized_action_feedback,
                    decision_chain=chain_summary(rows))
