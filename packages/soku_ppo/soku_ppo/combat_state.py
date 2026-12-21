from __future__ import annotations

# 位号来自随项目提供的 SokuLib FrameData.hpp；攻击属性已不作为模型输入。
FRAME_PROPERTIES = {
    "airborne_flag": 2,
}
COMBAT_STATE_FEATURES = tuple(
    f"{side}_{name}" for side in ("self", "opponent")
    for name in ("hurt_state", *FRAME_PROPERTIES)
) + ("held_action_age",)


def combat_state_features(payload, timing: dict | None = None, self_side: str = "left") -> tuple[float, ...]:
    timing = timing or {}
    players = (payload.left, payload.right) if self_side == "left" else (payload.right, payload.left)
    phases = []
    for player in players:
        action = int(player.action)
        phases.extend((
            float(50 <= action < 150),
            *(float(bool(player.frameDataAvailable) and bool(int(player.frameFlags) & (1 << bit)))
              for bit in FRAME_PROPERTIES.values()),
        ))
    return tuple(phases + [
        min(2.0, max(0.0, float(timing.get("held_frames", 0))) / 12.0),
    ])
