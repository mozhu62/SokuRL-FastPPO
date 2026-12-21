"""旧 BC TCN256 骨干，输出独立 AgentAction；不额外叠加事件 GRU。"""
import hashlib
import json
import numpy as np
import torch
from torch import nn
from soku_iql.bc_core.config import MODEL_DEFAULTS
from soku_iql.bc_core.models import BCNetwork
from soku_iql.bc_core.nn_modules import CurrentStateEncoder, initialize
from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_level.agent_actions import MANIFEST_HASH
from soku_ppo.action_level.shot_charge import CONTROL_SEMANTICS
from soku_ppo.action_level.input_phase import RULE_VERSION
from .keyframe_labels import SCHEMA
from .frame_history import FRAME_HISTORY
from .keyframe_observation import GAME_ACTION_PAD, KeyframeHistory, observation_batch
from .streaming_tcn import DecisionStreamingTCN
from .sampling_distribution import masked_distribution

FORMAT = "reimu_bc_baseline_tcn128_game_action_keyframes_v8"


class NativeActionEncoder(CurrentStateEncoder):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.previous_action = nn.Embedding(GAME_ACTION_PAD+1, cfg["previous_action_embedding_dim"],
                                            padding_idx=GAME_ACTION_PAD)
        self.apply(initialize)

    def features(self, obs):
        adapted = dict(obs, previous_joint_action_id=obs["previous_game_action"],
                       previous_action_duration=obs["game_action_age"])
        return super().features(adapted)


class KeyframeActorCritic(nn.Module):
    def __init__(self, normalization):
        super().__init__()
        self.normalization = normalization
        cfg = dict(MODEL_DEFAULTS, temporal_mode="tcn128")
        self.backbone = BCNetwork(cfg)
        self.backbone.current_encoder = NativeActionEncoder(cfg)
        self.backbone.policy_head = nn.Identity()
        self.actor = nn.Linear(cfg["fusion_dim"], len(ACTION_ORDER))
        self.critic = nn.Linear(cfg["fusion_dim"], 1)
        nn.init.orthogonal_(self.actor.weight, gain=.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1)
        nn.init.zeros_(self.critic.bias)
        self.clear_inference_cache()

    def policy_contract(self):
        raw = json.dumps(self.normalization, sort_keys=True, separators=(",", ":")).encode()
        return dict(format=FORMAT, control_semantics=CONTROL_SEMANTICS,
            actions=[a.value for a in ACTION_ORDER], manifest_hash=MANIFEST_HASH,
            action_dim=len(ACTION_ORDER), action_ids=[a.stable_id for a in ACTION_ORDER], cards="excluded",
            normalization_sha256=hashlib.sha256(raw).hexdigest(), history=FRAME_HISTORY,
            tcn_input_dim=228, tcn_hidden_dim=256, fusion_dim=1024,
            previous_action="previous_observed_GameAction", keyframe="GameAction_change_restart_or_flight_control_edge",
            label_schema=SCHEMA, input_phase_rules=RULE_VERSION,
            label_alignment="observed_release_edges_and_explicit_prerequisite_delay",
            input_contract="old_BC_state_objects_weather9_resources_plus_native_action_history")

    def new_history(self):
        return KeyframeHistory(self.normalization)

    def clear_inference_cache(self):
        self._live_cache, self._live_version, self._live_core = {}, None, None
        if getattr(self, "_live_accelerator", None) is not None:
            self._live_accelerator.reset()

    def __getstate__(self):
        state = super().__getstate__().copy()
        for key in ("_live_cache", "_live_version", "_live_core", "_live_accelerator"):
            state.pop(key, None)
        return state

    def forward(self, obs, burn_in=0, *, objects_are_supervised=False):
        valid = obs["frame_valid"].bool()
        features = self.backbone.state_features(obs) * valid[..., None]
        temporal = self.backbone.tcn(features, valid)
        current = self.backbone.current_encoder.forward_features(features[:, burn_in:])
        # 训练预取只上传监督段弹幕；TCN 所需的完整逐帧状态和参数结构均保持不变。
        main = {k: v if objects_are_supervised and "_object_" in k else v[:, burn_in:] for k, v in obs.items()
                if k not in ("mask", "decision_indices")}
        objects = self.backbone.encode_objects(main)
        encoded = self.backbone.fusion(torch.cat((current, temporal[:, burn_in:], *objects), -1))
        return self.actor(encoded), self.critic(encoded).squeeze(-1)

    def distribution(self, obs):
        encoded = self.decision_features(obs)
        logits, values = self.actor(encoded), self.critic(encoded).squeeze(-1)
        mask = obs["mask"].bool()
        if mask.shape != logits.shape or not mask.any(-1).all():
            raise ValueError("AgentAction Mask 必须与输出匹配且非空")
        return masked_distribution(logits, mask, getattr(self, "policy_temperature", 1.0)), values

    def decision_features(self, obs):
        """PPO 只监督决策末帧，TCN 仍完整读取历史窗口；不展开历史弹幕的融合网络。"""
        valid = obs["frame_valid"].bool()
        features = self.backbone.state_features(obs) * valid[..., None]
        temporal = self.backbone.tcn(features, valid)
        if "decision_indices" in obs:
            indices = obs["decision_indices"].long()
        else:
            indices = torch.full((features.shape[0],), features.shape[1]-1,
                                 device=features.device, dtype=torch.int64)
        rows = torch.arange(len(indices), device=indices.device)
        current = self.backbone.current_encoder.forward_features(features[rows, indices])
        objects = self.backbone.encode_objects({key: value[rows, indices]
            for key, value in obs.items() if "_object_" in key})
        return self.backbone.fusion(torch.cat((current, temporal[rows, indices], *objects), -1))

    @torch.inference_mode()
    def live_distribution(self, observation):
        if self.training:
            return self.distribution(observation_batch([observation], next(self.parameters()).device))
        if getattr(self, "_live_accelerator", None) is not None:
            logits, value = self._live_accelerator.forward(observation)
            mask = torch.as_tensor(observation["mask"], dtype=torch.bool).unsqueeze(0)
            if mask.shape != logits.shape or not mask.any(-1).all():
                raise ValueError("实时 AgentAction Mask 不匹配或为空")
            return masked_distribution(logits, mask, getattr(self, "policy_temperature", 1.0)), value
        version = tuple(p._version for p in self.parameters())
        if getattr(self, "_live_version", None) != version:
            self._live_cache, self._live_version = {}, version
            self._live_core = DecisionStreamingTCN(self.backbone.tcn)
        key = tuple(map(int, observation["history_stream"]))
        frames = observation["frame_history"]
        old = self._live_cache.pop(key, None)
        overlap = 0
        if old:
            for count in range(min(len(old["frames"]), len(frames)), 0, -1):
                if all(a is b for a, b in zip(old["frames"][-count:], frames[:count])):
                    overlap = count
                    break
        added = frames[overlap:]
        if not added:
            # 重复决策快照不推进时序缓存。
            logits, value = old["logits"], old["value"]
            cache = old["temporal"]
        else:
            device = next(self.parameters()).device
            raw = {name: torch.as_tensor(np.stack([f[name] for f in added]), device=device).unsqueeze(0)
                   for name in added[0]}
            features = self.backbone.state_features(raw)
            valid = torch.ones(features.shape[:2], dtype=torch.bool, device=device)
            temporal, cache = self._live_core.forward(features, valid, old["temporal"] if overlap else None)
            # DecisionStreamingTCN 仅提交末帧之前的状态，下一次必须重算这张末帧。
            current = self.backbone.current_encoder.forward_features(features[:, -1])
            objects = [o[:, -1] for o in self.backbone.encode_objects(raw)]
            encoded = self.backbone.fusion(torch.cat((current, temporal[:, -1], *objects), -1))
            logits, value = self.actor(encoded), self.critic(encoded).squeeze(-1)
        self._live_cache[key] = dict(frames=tuple(frames[:-1]), temporal=cache, logits=logits, value=value)
        if len(self._live_cache) > 8:
            self._live_cache.pop(next(iter(self._live_cache)))
        self.last_inference_cache = dict(reused_frames=overlap, encoded_frames=len(added))
        mask = torch.as_tensor(observation["mask"], device=logits.device).bool().unsqueeze(0)
        if mask.shape != logits.shape or not mask.any(-1).all():
            raise ValueError("实时 AgentAction Mask 不匹配或为空")
        return masked_distribution(logits, mask, getattr(self, "policy_temperature", 1.0)), value

    @torch.inference_mode()
    def act(self, observation):
        dist, value = self.live_distribution(observation)
        action = dist.probs.argmax(-1) if getattr(self, "selection", "sample") == "greedy" else dist.sample()
        self.last_action_probabilities = dist.probs[0].cpu().tolist()
        value = 0. if getattr(self, "inference_only", False) else float(value.item())
        return int(action.item()), float(dist.log_prob(action).item()), value, float(dist.entropy().item())

    @torch.inference_mode()
    def value(self, observation):
        return float(self.live_distribution(observation)[1].item())
