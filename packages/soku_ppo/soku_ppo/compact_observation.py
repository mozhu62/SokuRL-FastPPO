from __future__ import annotations

import torch
from soku_ai.live.observation import LiveObservation, LiveStateUnavailable
from soku_iql.live.observation import ObservationBuilder


class CompactObservationBuilder:
    """把 IQL 在线观测器直接用于 PPO，防止两套状态预处理漂移。"""

    def __init__(self, source_config: dict, normalization: dict):
        data = source_config.get("data", {})
        side = source_config.get("environment", {}).get("player_side", "left")
        self.inner = ObservationBuilder(normalization, side, bool(data.get("vertical_positive_is_down", True)))
        self.valid_match_states = {2}
        self._last_frame_key = None

    def reset(self):
        self.inner.reset()
        self._last_frame_key = None

    def build(self, payload):
        if not int(payload.initialized) or not int(payload.inBattle):
            self.reset()
            raise LiveStateUnavailable("等待进入战斗")
        if int(payload.matchState) not in self.valid_match_states:
            self.reset()
            raise LiveStateUnavailable(f"等待实际战斗帧，当前 match_state={int(payload.matchState)}")
        key = (int(payload.gameProcessId), int(payload.currentRound), int(payload.battleFrame))
        if key == self._last_frame_key:
            return None
        resources = getattr(payload, "resources_frame", None)
        observation = {name: torch.as_tensor(value) for name, value in self.inner.build(payload, resources).items()}
        player = payload.left if self.inner.side == "left" else payload.right
        direction = int(player.direction)
        self._last_frame_key = key
        return LiveObservation(observation=observation, game_process_id=int(payload.gameProcessId),
            sample_serial=int(payload.sampleSerial), battle_frame=int(payload.battleFrame),
            current_round=int(payload.currentRound), self_side=self.inner.side, self_direction=direction,
            facing_right=direction > 0, self_hitstop=int(player.hitstop), history_count=0)
