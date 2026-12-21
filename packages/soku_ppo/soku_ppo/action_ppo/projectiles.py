"""从同帧 DLL 快照恢复对象输入；对象包括弹幕及游戏发布的其他召唤物。"""
import numpy as np


OBJECT_SLOTS = 3
OBJECT_ACTION_PAD = 2048
OBJECT_BLOCK_PAD = 512
OBJECT_FEATURES = (
    "relative_x", "relative_y", "relative_speed_x", "relative_speed_y", "direction",
    "action_frame", "hitstop", "hit_count", "frame_data_available", "attack_box_present",
)
OBJECT_SCALES = np.asarray((1280, 800, 30, 30, 1, 120, 30, 10, 1, 1), np.float32)
OBJECT_SUMMARY_FEATURES = ("total_count", "published_count", "selected_count", "attack_box_count")


def empty_objects():
    category = np.empty((2, OBJECT_SLOTS, 2), np.int64)
    category[..., 0], category[..., 1] = OBJECT_ACTION_PAD, OBJECT_BLOCK_PAD
    return {
        "object_numeric": np.zeros((2, OBJECT_SLOTS, len(OBJECT_FEATURES)), np.float32),
        "object_category": category,
        "object_mask": np.zeros((2, OBJECT_SLOTS), np.bool_),
        "object_available": np.zeros(2, np.bool_),
        "object_summary": np.zeros((2, len(OBJECT_SUMMARY_FEATURES)), np.float32),
    }


def read_objects(payload, states, side):
    result = empty_objects()
    if payload is None:
        # 离线构造观测时明确标记不可读，不能把缺数据解释成场上没有弹幕。
        return result
    if (int(payload.gameProcessId), int(payload.currentRound), int(payload.battleFrame)) != (
            states[side].pid, states[side].round, states[side].frame):
        raise ValueError("弹幕与角色状态必须来自同一游戏帧")
    own = states[side]
    owners = (payload.left, payload.right) if side == 0 else (payload.right, payload.left)
    for index, owner in enumerate(owners):
        count = min(max(0, int(owner.objectCount)), len(owner.objects))
        candidates = list(owner.objects[:count])
        active = [bool(obj.frameDataAvailable) and any(bool(box.valid) for box in obj.hitBoxes)
                  for obj in candidates]
        # 与原 IQL/PPO 一样，各取离当前控制角色最近的三个对象；集合编码不依赖槽位身份。
        order = sorted(range(count), key=lambda i: (
            (float(candidates[i].positionX) - own.x) ** 2 +
            (float(candidates[i].positionY) - own.y) ** 2, i))[:OBJECT_SLOTS]
        result["object_available"][index] = True
        result["object_summary"][index] = (int(owner.totalObjectCount), count, len(order), sum(active))
        for slot, source in enumerate(order):
            obj = candidates[source]
            raw = np.asarray((float(obj.positionX) - own.x, float(obj.positionY) - own.y,
                float(obj.speedX) - own.speed_x, float(obj.speedY) - own.speed_y, int(obj.direction),
                int(obj.actionFrameCount), int(obj.hitstop), int(obj.hitCount),
                bool(obj.frameDataAvailable), active[source]), np.float32)
            if not np.isfinite(raw).all():
                raise ValueError("弹幕观测含非有限数值，拒绝发送基于损坏状态的动作")
            result["object_numeric"][index, slot] = np.clip(raw / OBJECT_SCALES, -10, 10)
            result["object_category"][index, slot] = (
                int(obj.action) if 0 <= int(obj.action) < OBJECT_ACTION_PAD else OBJECT_ACTION_PAD,
                int(obj.actionBlockId) if 0 <= int(obj.actionBlockId) < OBJECT_BLOCK_PAD else OBJECT_BLOCK_PAD)
            result["object_mask"][index, slot] = True
    return result
