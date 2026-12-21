import torch
from torch import nn
from torch.distributions import Categorical
from soku_ppo.action_level.actions import ACTION_ORDER, SCHEMA as ACTION_SCHEMA
from soku_ppo.action_level.agent_actions import ACTION_DIM, MANIFEST_HASH, MANIFEST
from .observation import ACTION_VOCAB, PAD_ACTION, HISTORY, NUMERIC_SIZE, NUMERIC_FEATURES, SCHEMA
from .frame_history import FRAME_HISTORY, materialize, stack_observations
from .object_encoder import ObjectEncoder, OBJECT_ENCODING_SIZE
from .projectiles import OBJECT_SLOTS, OBJECT_FEATURES, OBJECT_SUMMARY_FEATURES
from soku_iql.bc_core.temporal import TemporalConvEncoder
from .live_inference import live_forward
from soku_ppo.action_level.shot_charge import CONTROL_SEMANTICS

FORMAT = "reimu_noncard_tcn256_objects_ppo_v2"
TEMPORAL_SIZE = 128


def tensors(observation, device="cpu", batch=True):
    if batch:
        observation = materialize(observation)
    result = {k: torch.as_tensor(v, device=device) for k, v in observation.items()}
    return {k: v.unsqueeze(0) for k, v in result.items()} if batch else result


def observation_batch(observations, device="cpu"):
    if observations and isinstance(observations[0], dict) and "frame_history" in observations[0] and "state_continuous" in observations[0]["frame_history"][-1]:
        from .keyframe_observation import observation_batch as baseline_batch
        return baseline_batch(observations, device)
    if observations and hasattr(observations[0], "packed_replay"):
        from .offline_bc_cache import batch_arrays
        return tensors(batch_arrays(observations), device, batch=False)
    return tensors(stack_observations(observations), device, batch=False)


class AgentActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_embedding = nn.Embedding(ACTION_VOCAB, 32, padding_idx=PAD_ACTION)
        self.block_embedding = nn.Embedding(256, 8, padding_idx=255)
        self.history_gru = nn.GRU(41, 64, batch_first=True)
        self.intent_embedding = nn.Embedding(ACTION_DIM + 1, 16, padding_idx=ACTION_DIM)
        self.object_encoder = ObjectEncoder()
        frame_size = NUMERIC_SIZE + 64 + 16 + 16 + OBJECT_ENCODING_SIZE + 2 + 8
        self.temporal = TemporalConvEncoder(frame_size, TEMPORAL_SIZE, TEMPORAL_SIZE, FRAME_HISTORY)
        self.body = nn.Sequential(nn.Linear(frame_size + TEMPORAL_SIZE + 128, 256), nn.Tanh(),
                                  nn.Linear(256, 128), nn.Tanh())
        self.actor = nn.Linear(128, ACTION_DIM)
        self.critic = nn.Linear(128, 1)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=2 ** .5)
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor.weight, gain=.01)
        nn.init.orthogonal_(self.critic.weight, gain=1)

    def _frame_features(self, obs, prefix=""):
        objects = self.object_encoder(obs[prefix + "object_numeric"], obs[prefix + "object_category"],
                                      obs[prefix + "object_mask"].bool())
        return torch.cat((obs[prefix + "numeric"].float(),
            self.action_embedding(obs[prefix + "current_action"].long()).flatten(-2),
            self.block_embedding(obs[prefix + "current_block"].long()).flatten(-2),
            self.intent_embedding(obs[prefix + "control_intent"].long()), objects,
            obs[prefix + "object_available"].float(),
            (obs[prefix + "object_summary"].float() / 32).clamp(0, 10).flatten(-2)), -1)

    def clear_inference_cache(self):
        self._live_cache = {}
        self._live_version = None
        self._live_core = None

    def __getstate__(self):
        state = super().__getstate__().copy()
        # 策略池复制模型时不复制在线帧和中间结果，缓存不属于模型参数。
        state.pop("_live_cache", None)
        state.pop("_live_version", None)
        state.pop("_live_core", None)
        return state

    def _event_features(self, obs):
        ids = obs["history"].long()
        batch = ids.shape[0]
        valid = ids != PAD_ACTION
        sequence = torch.cat((self.action_embedding(ids), self.block_embedding(obs["history_block"].long()),
                              obs["history_age"].float().unsqueeze(-1)), dim=-1).reshape(batch * 2, HISTORY, 41)
        lengths = valid.sum(-1).reshape(-1)
        # 历史左侧补齐转成右侧 padding；空历史使用零输出，不能让 padding 推进记忆。
        order = (torch.arange(HISTORY, device=ids.device)[None, :] + HISTORY - lengths[:, None]) % HISTORY
        sequence = sequence.gather(1, order[:, :, None].expand(-1, -1, 41))
        packed = nn.utils.rnn.pack_padded_sequence(sequence, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.history_gru(packed)
        return (hidden[0] * (lengths > 0)[:, None]).reshape(batch, 128)

    def forward(self, obs):
        history = self._event_features(obs)
        batch = history.shape[0]
        valid_frames = obs["frame_valid"].bool()
        if valid_frames.shape != (batch, FRAME_HISTORY) or not valid_frames[:, -1].all():
            raise ValueError("策略需要包含当前帧的 256 帧观测窗口")
        # 只编码有效实帧；padding 和漏帧不生成角色或弹幕特征。
        selected = {key[7:]: value[valid_frames] for key, value in obs.items() if key.startswith("frames_")}
        frame_features = self._frame_features(selected)
        sequence = frame_features.new_zeros((batch, FRAME_HISTORY, frame_features.shape[-1]))
        sequence[valid_frames] = frame_features
        temporal = self.temporal(sequence, valid_frames)[:, -1]
        current = sequence[:, -1]
        encoded = self.body(torch.cat((current, temporal, history), dim=1))
        return self.actor(encoded), self.critic(encoded).squeeze(-1)

    def distribution(self, obs):
        logits, value = self(obs)
        mask = obs["mask"].bool()
        if mask.shape != logits.shape or not mask.any(-1).all():
            raise ValueError(f"策略只能在非空的 {ACTION_DIM} 维合法 Mask 上采样")
        return Categorical(logits=logits.masked_fill(~mask, -torch.inf)), value

    @torch.inference_mode()
    def act(self, observation):
        dist, value = self.live_distribution(observation)
        action = dist.sample()
        self.last_action_probabilities = dist.probs[0].cpu().tolist()
        return int(action.item()), float(dist.log_prob(action).item()), float(value.item()), float(dist.entropy().item())

    @torch.inference_mode()
    def value(self, observation):
        return float(self.live_distribution(observation)[1].item())

    @torch.inference_mode()
    def live_distribution(self, observation):
        if self.training:
            return self.distribution(tensors(observation, next(self.parameters()).device))
        logits, value = live_forward(self, observation)
        mask = torch.as_tensor(observation["mask"], device=logits.device).bool().unsqueeze(0)
        if mask.shape != logits.shape or not mask.any(-1).all():
            raise ValueError("增量策略需要非空且维度一致的 ActionMask")
        return Categorical(logits=logits.masked_fill(~mask, -torch.inf)), value


def contract(actor=None):
    if actor is not None and hasattr(actor, "policy_contract"):
        return actor.policy_contract()
    return {"format": FORMAT, "control_semantics": CONTROL_SEMANTICS,
            "action_schema": ACTION_SCHEMA, "actions": [a.value for a in ACTION_ORDER],
            "action_ids": [row["id"] for row in MANIFEST], "action_dim": ACTION_DIM, "manifest_hash": MANIFEST_HASH,
            "history_encoder": "full_frame_TCN256_128_plus_shared_event_GRU_41_64", "cards": "excluded_by_user",
            "observation_schema": SCHEMA, "history": FRAME_HISTORY, "action_event_history": HISTORY,
            "numeric_size": NUMERIC_SIZE, "numeric_features": list(NUMERIC_FEATURES), "objects_per_side": OBJECT_SLOTS,
            "object_features": list(OBJECT_FEATURES), "object_summary_features": list(OBJECT_SUMMARY_FEATURES),
            "history_includes_objects": True, "history_unit": "game_frame_including_current",
            "missing_frames": "masked_slots", "rollout_storage": "shared_immutable_frame_snapshots",
            "initialization": "random_scratch", "discount_unit": "game_frame", "gae_lambda_unit": "game_frame"}
