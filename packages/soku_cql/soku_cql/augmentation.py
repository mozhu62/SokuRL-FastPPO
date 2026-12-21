from __future__ import annotations

import json

import numpy as np

from .action_space import ACTION_COUNT, START_ACTION_ID, decode, encode
from .game_geometry import FACING_LEFT, FACING_RIGHT, STAGE_LEFT, STAGE_RIGHT
from .schema import OBJECT_NUMERICAL_FEATURES, STATE_CONTINUOUS_FEATURES, manifest


def mirror_direction(direction):
    """镜像屏幕绝对九宫格，保持所在行不变。"""
    values = np.asarray(direction)
    if not np.issubdtype(values.dtype, np.integer) or not ((values >= 1) & (values <= 9)).all():
        raise ValueError("九宫格 direction 必须为 1..9 的整数")
    values = values.astype(np.int64, copy=False) - 1
    result = (values // 3) * 3 + 3 - values % 3
    return int(result) if result.ndim == 0 else result


def mirror_joint_action(joint_action_id, *, allow_start=False):
    """复用 Joint432 编解码；历史输入的共享 START/PAD=432 保持不变。"""
    values = np.asarray(joint_action_id)
    upper = START_ACTION_ID if allow_start else ACTION_COUNT - 1
    if not np.issubdtype(values.dtype, np.integer) or not ((values >= 0) & (values <= upper)).all():
        raise ValueError(f"joint_action_id 必须为 0..{upper} 的整数")
    valid = values < ACTION_COUNT
    direction, combat, card = decode(np.where(valid, values, 0))
    result = np.where(valid, encode(mirror_direction(direction), combat, card), values).astype(values.dtype)
    return int(result) if result.ndim == 0 else result


def mirror_facing_direction(direction):
    """SokuLib 实际朝向只允许 LEFT=-1、RIGHT=1，未知编码不猜测。"""
    values = np.asarray(direction)
    if not np.isin(values, (FACING_LEFT, FACING_RIGHT)).all():
        raise ValueError("有效人物/对象的 direction 必须为 SokuLib LEFT=-1 或 RIGHT=1")
    return np.where(values == FACING_LEFT, FACING_RIGHT, FACING_LEFT).astype(values.dtype)


def mirror_npz_arrays(arrays):
    """整份 v4 原始 NPZ 一次性镜像；保留字段、帧数、顺序和 offsets，不修改输入。"""
    metadata = json.loads(str(arrays["metadata_json"].item()))
    for key, expected in manifest().items():
        if metadata.get(key) != expected:
            raise ValueError(f"NPZ 字段清单不兼容：{key}")
    if metadata.get("continuous_normalized") is not False:
        raise ValueError("只支持未归一化的原始 NPZ")
    count = len(arrays["episode_id"])
    state = arrays["state_continuous"]
    if (state.shape != (count, len(STATE_CONTINUOUS_FEATURES))
            or not np.issubdtype(state.dtype, np.floating) or not np.isfinite(state).all()):
        raise ValueError("state_continuous 必须为有限浮点数组 [frames,18]")
    result = dict(arrays)
    state = state.copy()
    for side in ("self", "opponent"):
        x = STATE_CONTINUOUS_FEATURES.index(f"{side}_position_x")
        vx = STATE_CONTINUOUS_FEATURES.index(f"{side}_speed_x")
        facing = STATE_CONTINUOUS_FEATURES.index(f"{side}_direction")
        state[:, x] = STAGE_LEFT + STAGE_RIGHT - state[:, x]
        state[:, vx] = -state[:, vx]
        state[:, facing] = mirror_facing_direction(state[:, facing])
    relative = STATE_CONTINUOUS_FEATURES.index("relative_x")
    state[:, relative] = -state[:, relative]
    result["state_continuous"] = state

    for side in ("self", "opponent"):
        key = f"{side}_object_numerical"
        objects, offsets = arrays[key], arrays[f"{side}_object_offsets"]
        if (objects.ndim != 2 or objects.shape[1] != len(OBJECT_NUMERICAL_FEATURES)
                or not np.issubdtype(objects.dtype, np.floating) or not np.isfinite(objects).all()
                or offsets.shape != (count + 1,) or not np.issubdtype(offsets.dtype, np.integer)
                or offsets[0] != 0 or offsets[-1] != len(objects)
                or not ((np.diff(offsets) >= 0) & (np.diff(offsets) <= 3)).all()):
            raise ValueError(f"{side} 对象或 offsets 不符合 v4 扁平存储格式")
        # NPZ 只存有效对象行，没有训练 batch 的补零槽；欧氏距离不变，无需重新排序。
        objects = objects.copy()
        for name in ("relative_position_x", "relative_speed_x"):
            column = OBJECT_NUMERICAL_FEATURES.index(name)
            objects[:, column] = -objects[:, column]
        facing = OBJECT_NUMERICAL_FEATURES.index("direction")
        objects[:, facing] = mirror_facing_direction(objects[:, facing])
        result[key] = objects

    horizontal = arrays["action_horizontal"]
    if (horizontal.shape != (count,) or not np.issubdtype(horizontal.dtype, np.signedinteger)
            or not np.isin(horizontal, (-1, 0, 1)).all()):
        raise ValueError("action_horizontal 必须为 [frames] 有符号 -1/0/1 整数数组")
    # 当前 NPZ 存原始操作轴；只反转水平轴，垂直轴、六按键和方向持续时间原样保留。
    result["action_horizontal"] = -horizontal
    for key in ("joint_action_id", "previous_joint_action_id"):
        if key in arrays:
            if arrays[key].shape != (count,):
                raise ValueError(f"{key} 必须为 [frames]")
            result[key] = mirror_joint_action(arrays[key], allow_start=key == "previous_joint_action_id")
    return result
