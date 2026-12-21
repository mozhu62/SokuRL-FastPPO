"""BC 原骨干的独立 Actor、双 Q、V；原 BC 未训练的 critic 不作为价值初始化。"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from soku_iql.learner import expectile_loss, advantage_weights
from .keyframe_labels import IGNORE
from .keyframe_iql_execution import execution_options, joint_value_observation, native_state_features

KIND = "action_keyframe_iql_v1"


def selected_forward(model, observation, indices, value=False, feature_core=native_state_features):
    valid = observation["frame_valid"].bool()
    features = feature_core(model, observation)*valid[..., None]
    temporal = model.backbone.tcn(features, valid)
    gather = lambda data: data.gather(1, indices[..., None].expand(-1, -1, data.shape[-1]))
    current = model.backbone.current_encoder.forward_features(gather(features))
    objects = model.backbone.encode_objects(observation)
    # 只对决策位置融合弹幕；后继前向的未来帧只参与 V(next)，不进入当前 Actor/Q。
    encoded = model.backbone.fusion(torch.cat((current, gather(temporal), *objects), -1))
    return model.critic(encoded).squeeze(-1) if value else model.actor(encoded)


def weighted_mean(value, weight):
    return (value*weight).sum()/weight.sum().clamp_min(1)


class KeyframeIQL:
    def __init__(self, actor, config, device):
        self.config, self.device = config, device
        self.execution = execution_options(config)
        self.feature_core = (torch.compile(native_state_features, dynamic=True, fullgraph=True,
            options={"emulate_precision_casts": True, "compile_threads": 4, "triton.cudagraphs": False})
            if self.execution["compile_features"] else native_state_features)
        self.actor = actor.to(device)
        self.actor.critic.requires_grad_(False)
        self.q1, self.q2, self.value = (copy.deepcopy(actor) for _ in range(3))
        for q in (self.q1, self.q2):
            nn.init.orthogonal_(q.actor.weight, gain=.01)
            nn.init.zeros_(q.actor.bias)
        self.value.actor.requires_grad_(False)
        self.value.critic.requires_grad_(True)
        nn.init.zeros_(self.value.critic.weight)
        nn.init.zeros_(self.value.critic.bias)
        self.target_q1, self.target_q2 = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.target_q1.requires_grad_(False).eval()
        self.target_q2.requires_grad_(False).eval()
        self.modules = dict(actor=self.actor, q1=self.q1, q2=self.q2, value=self.value,
                            target_q1=self.target_q1, target_q2=self.target_q2)
        options = config["iql"]
        parameters = lambda *models: [p for model in models for p in model.parameters() if p.requires_grad]
        self.params = dict(actor=parameters(self.actor), q=parameters(self.q1, self.q2), value=parameters(self.value))
        self.optimizers = {key: torch.optim.AdamW(values, lr=options[
            {"actor": "actor_lr", "q": "critic_lr", "value": "value_lr"}[key]],
            weight_decay=options["weight_decay"], fused=self.execution["fused_optimizer"]) for key, values in self.params.items()}
        self._ema_pairs = [(list(source.parameters()), list(target.parameters())) for source, target in
                           ((self.q1, self.target_q1), (self.q2, self.target_q2))]

    def forward(self, model, observation, indices, value=False):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.config["amp"]):
            return selected_forward(model, observation, indices, value, self.feature_core).float()

    def optimize(self, key, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError(f"IQL {key} loss 非有限，停止更新")
        optimizer = self.optimizers[key]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.params[key], self.config["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        return norm.detach()

    @torch.no_grad()
    def update_targets(self):
        tau = self.config["iql"]["target_tau"]
        for source, target in self._ema_pairs:
            if self.execution["foreach_targets"]:
                torch._foreach_lerp_(target, source, tau)
            else:
                for parameter, old in zip(source, target):
                    old.lerp_(parameter, tau)

    def update(self, batch, step, logging=False):
        p, obs = batch.payload, batch.observation
        action = p["targets"].clamp_min(0).long()
        weight = p["weights"]*p["td_valid"]
        indices, next_indices = p["source_indices"].long(), p["next_indices"].long()
        options = self.config["iql"]
        for key in ("actor", "q1", "q2", "value"):
            self.modules[key].train()
        with torch.no_grad():
            q_min = torch.minimum(self.forward(self.target_q1, obs, indices).gather(-1, action[..., None]).squeeze(-1),
                                  self.forward(self.target_q2, obs, indices).gather(-1, action[..., None]).squeeze(-1))
        value = self.forward(self.value, obs, indices, True)
        v_loss = weighted_mean(expectile_loss(q_min-value, options["expectile"]), weight)
        v_grad = self.optimize("value", v_loss)
        with torch.no_grad():
            if self.execution["reuse_value_history"]:
                combined, combined_indices = joint_value_observation(batch)
                values = self.forward(self.value, combined, combined_indices, True)
                current_value, next_value = values.split(action.shape[1], dim=1)
            else:
                next_value = self.forward(self.value, batch.successor, next_indices, True)
                current_value = self.forward(self.value, obs, indices, True)
            td_target = p["returns"]+p["discount"]*next_value
            advantage = q_min-current_value
            aw = advantage_weights(advantage, options["advantage_beta"], options["max_weight"])
            # 无可靠 TD 的原标签仍训练 BC，不能让随机 Q 的优势给这些帧附加权重。
            aw = torch.where(p["td_valid"], aw, torch.ones_like(aw))
        q_losses = []
        self.optimizers["q"].zero_grad(set_to_none=True)
        # 两个 Q 仍各自反传，保留原有数值路径及独立参数。
        for q in (self.q1, self.q2):
            prediction = self.forward(q, obs, indices).gather(-1, action[..., None]).squeeze(-1)
            loss = weighted_mean((prediction-td_target).square(), weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("IQL Q loss 非有限")
            loss.backward()
            q_losses.append(loss.detach())
        q_grad = nn.utils.clip_grad_norm_(self.params["q"], self.config["max_grad_norm"], error_if_nonfinite=True)
        self.optimizers["q"].step()
        self.update_targets()
        actor_active = step >= options["actor_warmup_steps"]
        actor_loss = torch.zeros((), device=self.device)
        actor_grad = torch.zeros_like(actor_loss)
        if actor_active:
            logits = self.forward(self.actor, obs, indices)
            ce = F.cross_entropy(logits.flatten(0, 1), p["targets"].flatten(),
                                 ignore_index=IGNORE, reduction="none").reshape_as(action)
            # 分母只归一化关键帧采样权重；优势权重不再归一化，保持 IQL 的目标。
            actor_loss = weighted_mean(ce*aw, p["weights"])
            actor_grad = self.optimize("actor", actor_loss)
        if not logging:
            return dict(actor_updated=actor_active)
        valid_count = p["td_valid"].sum().clamp_min(1)
        metrics = dict(value_loss=v_loss, q_loss=sum(q_losses), actor_loss=actor_loss,
            value_grad_norm=v_grad, q_grad_norm=q_grad, actor_grad_norm=actor_grad,
            target_q_mean=weighted_mean(q_min, weight), value_mean=weighted_mean(current_value, weight),
            advantage_mean=weighted_mean(advantage, weight), advantage_weight_mean=weighted_mean(aw, weight),
            reward_mean=weighted_mean(p["returns"], weight), td_target_mean=weighted_mean(td_target, weight),
            duration_mean=(p["duration"]*p["td_valid"]).sum()/valid_count,
            td_valid_fraction=p["td_valid"].sum()/(p["targets"] != IGNORE).sum().clamp_min(1))
        values = torch.stack([value.detach().float() for value in metrics.values()]).cpu().tolist()
        return dict(zip(metrics, values), actor_updated=actor_active)
