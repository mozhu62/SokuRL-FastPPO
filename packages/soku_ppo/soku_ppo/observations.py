from __future__ import annotations

from dataclasses import replace

import torch

from soku_ai.live.observation import LiveObservation

from .combat_geometry import COMBAT_GEOMETRY_FEATURES, combat_geometry_features
from .combat_state import COMBAT_STATE_FEATURES, combat_state_features
from .movement_state import FRAME_FLAG_GRAZE


FRAME_FLAG_GUARDING = 1 << 11

BASE_TACTICAL_FEATURES = (
    "self_guarding",
    "opponent_guarding",
    "self_graze_active",
    "opponent_graze_active",
)
TACTICAL_FEATURES = BASE_TACTICAL_FEATURES + COMBAT_GEOMETRY_FEATURES + COMBAT_STATE_FEATURES
TACTICAL_SCHEMA = "soku_ppo_tactical_v8"


def update_decision_context(live: LiveObservation, payload, timing: dict) -> LiveObservation:
    observation = dict(live.observation)
    tactical = observation["tactical_state"].clone()
    tactical[-len(COMBAT_STATE_FEATURES):] = torch.tensor(
        combat_state_features(payload, timing, live.self_side), dtype=tactical.dtype,
    )
    observation["tactical_state"] = tactical
    return replace(live, observation=observation)


def add_tactical_state(
    live: LiveObservation,
    payload,
    timing: dict | None = None,
) -> LiveObservation:
    self_player = payload.left if live.self_side == "left" else payload.right
    opponent = payload.right if live.self_side == "left" else payload.left
    base_values = (
        bool(self_player.frameDataAvailable) and bool(int(self_player.frameFlags) & FRAME_FLAG_GUARDING),
        bool(opponent.frameDataAvailable) and bool(int(opponent.frameFlags) & FRAME_FLAG_GUARDING),
        bool(self_player.frameDataAvailable) and bool(int(self_player.frameFlags) & FRAME_FLAG_GRAZE),
        bool(opponent.frameDataAvailable) and bool(int(opponent.frameFlags) & FRAME_FLAG_GRAZE),
    )
    values = (
        *base_values,
        *combat_geometry_features(opponent),
        *combat_state_features(payload, timing, live.self_side),
    )
    if len(values) != len(TACTICAL_FEATURES):
        raise ValueError("PPO 战术状态字段与实际特征长度不一致")
    observation = dict(live.observation)
    observation["tactical_state"] = torch.tensor(values, dtype=torch.float32)
    return replace(live, observation=observation)
