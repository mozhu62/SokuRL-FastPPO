"""IQL 的 Actor、双 Q 与 V 使用当前 PPO 编码器，参数彼此独立。"""
import copy
import torch
from torch import nn
from soku_iql.learner import expectile_loss, advantage_weights
from .model import AgentActorCritic


KIND = "action_iql_offline_v1"


class SemanticIQL(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = AgentActorCritic()
        self.q1, self.q2, self.value = [copy.deepcopy(self.actor) for _ in range(3)]
        for model in (self.actor, self.q1, self.q2):
            model.critic.requires_grad_(False)
        self.value.actor.requires_grad_(False)
        for model in (self.q1, self.q2):
            nn.init.orthogonal_(model.actor.weight, gain=.01)
            nn.init.zeros_(model.actor.bias)
        self.target_q1, self.target_q2 = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.target_q1.requires_grad_(False).eval()
        self.target_q2.requires_grad_(False).eval()

    @torch.no_grad()
    def update_targets(self, tau):
        for target, online in ((self.target_q1, self.q1), (self.target_q2, self.q2)):
            for tp, op in zip(target.parameters(), online.parameters(), strict=True):
                tp.lerp_(op, tau)


class SemanticLearner:
    def __init__(self, config):
        self.config, self.device = config, torch.device(config["training"]["device"])
        self.networks = SemanticIQL().to(self.device)
        cfg = config["iql"]
        self.params = dict(actor=[p for p in self.networks.actor.parameters() if p.requires_grad],
            critic=[p for net in (self.networks.q1,self.networks.q2) for p in net.parameters() if p.requires_grad],
            value=[p for p in self.networks.value.parameters() if p.requires_grad])
        self.optimizers = {key: torch.optim.AdamW(params, lr=cfg[key+"_lr"], weight_decay=cfg["weight_decay"])
            for key, params in self.params.items()}
        self.amp = config["training"]["amp"] and self.device.type == "cuda"
        self.scalers = {key: torch.amp.GradScaler("cuda", enabled=self.amp) for key in self.params}

    def forward(self, net, obs, value=False):
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            logits, values = net(obs)
        return values.float() if value else logits.float()

    def optimize(self, key, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{key} 损失非有限")
        optimizer, scaler = self.optimizers[key], self.scalers[key]
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.params[key], self.config["training"]["max_grad_norm"])
        old = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        return scaler.get_scale() >= old, float(norm)

    def train_batch(self, source, successor, raw, step):
        n, cfg = self.networks, self.config["iql"]
        tensors = {k: torch.as_tensor(v, device=self.device) for k,v in raw.items()}
        action = tensors["action"][:, None]
        for net in (n.actor, n.q1, n.q2, n.value):
            net.train()
        with torch.no_grad():
            ref = torch.minimum(self.forward(n.target_q1,source).gather(1,action),
                                self.forward(n.target_q2,source).gather(1,action)).squeeze(1)
        v = self.forward(n.value,source,True)
        v_loss = expectile_loss(ref-v, cfg["expectile"]).mean()
        v_updated, v_grad = self.optimize("value",v_loss)
        with torch.no_grad():
            v_now = self.forward(n.value,source,True)
            # 每帧原奖励不变；高层决策间隔使用 gamma**实际帧数，终局 discount=0。
            target = tensors["reward"] + tensors["discount"]*self.forward(n.value,successor,True)
            weights = advantage_weights(ref-v_now,cfg["advantage_beta"],cfg["max_weight"]) if cfg["actor_advantage_weighting"] else torch.ones_like(ref)
        q1 = self.forward(n.q1,source).gather(1,action).squeeze(1)
        q2 = self.forward(n.q2,source).gather(1,action).squeeze(1)
        q_loss = ((q1-target).square()+(q2-target).square()).mean()
        q_updated, q_grad = self.optimize("critic",q_loss)
        if q_updated:
            n.update_targets(cfg["target_tau"])
        actor_loss, actor_grad, actor_updated = None, None, False
        if step >= cfg["actor_warmup_steps"]:
            logits = self.forward(n.actor,source)
            ce = torch.nn.functional.cross_entropy(logits,tensors["action"],reduction="none")
            previous = tensors["previous"]
            changed = (previous >= 0) & (previous != tensors["action"])
            keyframe = self.config["keyframe_weighting"]
            category = torch.where(changed, keyframe["changepoint_weight"] if keyframe["enabled"] else 1., 1.)
            actor_loss = (category*weights*ce).sum()/category.sum()
            actor_updated, actor_grad = self.optimize("actor",actor_loss)
        return dict(value_loss=float(v_loss.detach()),q_loss=float(q_loss.detach()),
            actor_loss=float(actor_loss.detach()) if actor_loss is not None else None,
            value_updated=v_updated,critic_updated=q_updated,actor_updated=actor_updated,
            value_gradient=v_grad,critic_gradient=q_grad,actor_gradient=actor_grad,
            advantage_mean=float((ref-v_now).mean()),weight_mean=float(weights.mean()),weight_max=float(weights.max()),
            duration_mean=float(tensors["duration"].float().mean()),reward_mean=float(tensors["reward"].mean()),
            terminal_count=int(tensors["terminal"].sum()),warmup=step<cfg["actor_warmup_steps"])
