"""
Zero-Init Opponent-Character-Aware FiLM Adapter for KeyframeActorCritic & SeparateCritic.
Isolated in fast_engine (NEVER modifies soku_ppo/soku_iql!).

Design:
  - Adds two zero-initialized [21, 1024] tables (`char_gamma`, `char_beta`) applied right between
    `fusion.LayerNorm` and `fusion.SiLU`:
        h = fusion_ln(fusion_lin(concat768))
        encoded = SiLU(h * (1 + char_gamma[cid]) + char_beta[cid])
  - Step 0 continuity: exact 0.00e+00 numerical equivalence with any existing v1/v2 checkpoint!
  - Slot 20 = UNKNOWN fallback (trained with 15% random dropout so unmapped/unknown opponents never OOD).
"""

from __future__ import annotations

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

from char_registry import NUM_CHAR_SLOTS, UNKNOWN_CHAR_ID
from soku_ppo.action_ppo.keyframe_model import KeyframeActorCritic
from soku_ppo.action_ppo.sampling_distribution import masked_distribution


def _extract_last_char_id(obs: dict, batch_size: int, device: torch.device, indices: torch.Tensor | None = None) -> torch.Tensor:
    raw = obs.get("opponent_char_id")
    if raw is None:
        return torch.full((batch_size,), UNKNOWN_CHAR_ID, dtype=torch.long, device=device)
    t = raw.to(device=device, dtype=torch.long)
    if t.ndim == 2:
        if indices is not None:
            rows = torch.arange(batch_size, device=device)
            t = t[rows, indices]
        else:
            t = t[:, -1]
    elif t.ndim == 0:
        t = t.view(1).expand(batch_size)
    return t.clamp(0, UNKNOWN_CHAR_ID)


def _apply_film_fusion(fusion_seq: nn.Sequential, concat768: torch.Tensor, char_gamma: nn.Embedding, char_beta: nn.Embedding, cid: torch.Tensor) -> torch.Tensor:
    # fusion_seq = Sequential(Linear(768->1024), LayerNorm(1024), SiLU())
    h = fusion_seq[1](fusion_seq[0](concat768))
    g = char_gamma(cid).to(dtype=h.dtype)
    b = char_beta(cid).to(dtype=h.dtype)
    return F.silu(h * (1.0 + g) + b)


class CharAwareKeyframeActorCritic(KeyframeActorCritic):
    def __init__(self, normalization):
        super().__init__(normalization)
        fusion_dim = self.actor.in_features  # 1024
        self.char_gamma = nn.Embedding(NUM_CHAR_SLOTS, fusion_dim)
        self.char_beta = nn.Embedding(NUM_CHAR_SLOTS, fusion_dim)
        nn.init.zeros_(self.char_gamma.weight)
        nn.init.zeros_(self.char_beta.weight)

    def load_weights_compat(self, weights: dict):
        """Load either a legacy KeyframeActorCritic checkpoint (zero-initing FiLM) or a CharAware checkpoint."""
        has_film = ("char_gamma.weight" in weights and "char_beta.weight" in weights)
        missing, unexpected = self.load_state_dict(weights, strict=False)
        if has_film:
            if missing or unexpected:
                raise RuntimeError(f"CharAware load mismatch: missing={missing}, unexpected={unexpected}")
        else:
            allowed_missing = {"char_gamma.weight", "char_beta.weight"}
            bad_missing = set(missing) - allowed_missing
            if bad_missing or unexpected:
                raise RuntimeError(f"Legacy->CharAware load mismatch: missing={bad_missing}, unexpected={unexpected}")
            nn.init.zeros_(self.char_gamma.weight)
            nn.init.zeros_(self.char_beta.weight)
        return has_film

    def decision_features(self, obs):
        valid = obs["frame_valid"].bool()
        features = self.backbone.state_features(obs) * valid[..., None]
        temporal = self.backbone.tcn(features, valid)
        if "decision_indices" in obs:
            indices = obs["decision_indices"].long()
        else:
            indices = torch.full((features.shape[0],), features.shape[1] - 1, device=features.device, dtype=torch.int64)
        rows = torch.arange(len(indices), device=indices.device)
        current = self.backbone.current_encoder.forward_features(features[rows, indices])
        objects = self.backbone.encode_objects({k: v[rows, indices] for k, v in obs.items() if "_object_" in k})
        concat768 = torch.cat((current, temporal[rows, indices], *objects), dim=-1)
        cid = _extract_last_char_id(obs, features.shape[0], features.device, indices)
        return _apply_film_fusion(self.backbone.fusion, concat768, self.char_gamma, self.char_beta, cid)

    def distribution(self, obs):
        encoded = self.decision_features(obs)
        logits, values = self.actor(encoded), self.critic(encoded).squeeze(-1)
        mask = obs["mask"].bool()
        return masked_distribution(logits, mask, getattr(self, "policy_temperature", 1.0)), values


class CharAwareSeparateCritic(nn.Module):
    def __init__(self, ref_actor: CharAwareKeyframeActorCritic):
        super().__init__()
        self.backbone = copy.deepcopy(ref_actor.backbone)
        fusion_dim = ref_actor.critic.in_features
        self.char_gamma = nn.Embedding(NUM_CHAR_SLOTS, fusion_dim)
        self.char_beta = nn.Embedding(NUM_CHAR_SLOTS, fusion_dim)
        nn.init.zeros_(self.char_gamma.weight)
        nn.init.zeros_(self.char_beta.weight)
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        nn.init.orthogonal_(self.head[0].weight, gain=math.sqrt(2))
        nn.init.zeros_(self.head[0].bias)
        nn.init.orthogonal_(self.head[3].weight, gain=0.1)
        nn.init.zeros_(self.head[3].bias)

    def decision_features(self, obs):
        valid = obs["frame_valid"].bool()
        features = self.backbone.state_features(obs) * valid[..., None]
        temporal = self.backbone.tcn(features, valid)
        indices = torch.full((features.shape[0],), features.shape[1] - 1, device=features.device, dtype=torch.int64)
        rows = torch.arange(features.shape[0], device=features.device)
        current = self.backbone.current_encoder.forward_features(features[rows, indices])
        objects = self.backbone.encode_objects({k: v[rows, indices] for k, v in obs.items() if "_object_" in k})
        concat768 = torch.cat((current, temporal[rows, indices], *objects), dim=-1)
        cid = _extract_last_char_id(obs, features.shape[0], features.device, indices)
        return _apply_film_fusion(self.backbone.fusion, concat768, self.char_gamma, self.char_beta, cid)

    def forward(self, obs):
        return self.head(self.decision_features(obs)).squeeze(-1)
