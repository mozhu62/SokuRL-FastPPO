"""逐帧保存原始特征，决策轨迹共享帧快照，进入网络时才展开历史窗口。"""
from collections import deque
import numpy as np


# 历史窗口与 TCN 感受野一致：128 帧 = 6 个双卷积块（膨胀 1/2/4/8/16/32）。
FRAME_HISTORY = 128


class FrameHistory:
    def __init__(self):
        self.frames = [deque(maxlen=FRAME_HISTORY), deque(maxlen=FRAME_HISTORY)]
        self.last_key = None

    def append(self, key, frames):
        if self.last_key == key:
            return
        if self.last_key is not None:
            if key[:2] != self.last_key[:2] or key[2] <= self.last_key[2]:
                for history in self.frames:
                    history.clear()
            else:
                # 槽位对应真实游戏帧；丢帧用空槽表示，不复制旧值、不把时间轴压缩。
                gap = min(FRAME_HISTORY, key[2] - self.last_key[2] - 1)
                for history in self.frames:
                    history.extend([None] * gap)
        for history, frame in zip(self.frames, frames):
            for value in frame.values():
                value.setflags(write=False)
            history.append(frame)
        self.last_key = key

    def window(self, side, current):
        if not self.frames[side]:
            raise ValueError("决策前必须先记录当前真实游戏帧")
        # 当前 Executor 意图可能刚发生变化，只替换本次决策的末帧，不改写已保存轨迹。
        for value in current.values():
            value.setflags(write=False)
        return (*tuple(self.frames[side])[:-1], current)

    def summary(self):
        frames = self.frames[0]
        return {"capacity": FRAME_HISTORY, "observed_frames": sum(f is not None for f in frames),
                "missing_frames": sum(f is None for f in frames),
                "padding_frames": FRAME_HISTORY - len(frames)}


def materialize(observation):
    """只在推理或当前小批次中展开；相邻决策的重叠帧在 rollout 中共用数组。"""
    result = {key: np.array(value, copy=True) for key, value in observation.items() if key != "frame_history"}
    window = observation["frame_history"]
    if not window or len(window) > FRAME_HISTORY or window[-1] is None:
        raise ValueError(f"{FRAME_HISTORY} 帧窗口必须包含有效的当前帧")
    valid = np.zeros(FRAME_HISTORY, np.bool_)
    start = FRAME_HISTORY - len(window)
    template = window[-1]
    for key, value in template.items():
        result["frames_" + key] = np.zeros((FRAME_HISTORY, *value.shape), dtype=value.dtype)
    for index, frame in enumerate(window, start):
        if frame is not None:
            valid[index] = True
            for key, value in frame.items():
                result["frames_" + key][index] = value
    result["frame_valid"] = valid
    return result


def stack_observations(observations):
    # 不对整局轨迹展开历史，否则重叠窗口会显著放大内存。
    expanded = [materialize(observation) for observation in observations]
    return {key: np.stack([row[key] for row in expanded]) for key in expanded[0]}
