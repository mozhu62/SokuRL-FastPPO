from __future__ import annotations


FRAME_FLAG_AIRBORNE = 1 << 2
FRAME_FLAG_GRAZE = 1 << 10
ATTACK_FLAG_GRAZABLE = 1 << 22


def movement_state(player) -> dict:
    # 实际动作号来自 SokuLib/Action.hpp；在空中不等于飞行，按下 DASH 也不代表已执行。
    action = int(player.action)
    flags = int(player.frameFlags) if int(player.frameDataAvailable) else 0
    flying = action == 214
    air_dashing = action in (202, 203)
    high_jumping = action in (208, 209, 210, 211, 212)
    ground_dashing = action in (200, 201)
    airborne = bool(flags & FRAME_FLAG_AIRBORNE)
    label = ("飞行" if flying else "空中冲刺" if air_dashing else "高跳" if high_jumping
             else "地面冲刺" if ground_dashing else "空中（非飞行）" if airborne else "非飞行")
    return {
        "action": action, "label": label, "flying": flying, "air_dashing": air_dashing,
        "high_jumping": high_jumping, "ground_dashing": ground_dashing,
        "airborne": airborne, "graze_active": bool(flags & FRAME_FLAG_GRAZE),
        "frame_data_available": bool(player.frameDataAvailable),
    }

