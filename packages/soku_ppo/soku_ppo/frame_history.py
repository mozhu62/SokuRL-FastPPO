"""训练用原始连续帧：每帧只存一次，决策只保存窗口起点。"""
from __future__ import annotations

import torch


class FrameHistoryStore:
    def __init__(self):
        self.chunks = []
        self.starts = []
        self.segments = []
        self.count = 0
        self.last_keys = ()
        self.window = 0
        self.segment = -1

    def append(self, window):
        if window is None:
            return
        keys = tuple(key for key, _ in window)
        size = len(keys)
        if not size or (self.window and self.window != size):
            raise ValueError("原始帧窗口长度发生变化")
        self.window = size
        delta = keys[-1][-1] - self.last_keys[-1][-1] if self.last_keys else size
        shared = (0 <= delta < size and self.last_keys[delta:] == keys[:size - delta])
        if shared:
            start = self.starts[-1] + delta
            added = window[size - delta:] if delta else ()
        else:
            self.segment += 1
            start, added = self.count, window
        if added:
            # 对象只在决策位置送入对象分支，不为每个历史帧重复保存对象集合。
            names = [name for name in added[0][1] if "_object_" not in name and name != "action_mask"]
            self.chunks.append({name: torch.stack([obs[name].detach().cpu() for _, obs in added])
                                for name in names})
            self.count += len(added)
        self.starts.append(start)
        self.segments.append(self.segment)
        self.last_keys = keys

    def extend(self, other):
        if not other.starts:
            return
        if self.window and self.window != other.window:
            raise ValueError("不能合并不同长度的原始帧窗口")
        base = self.segment + 1
        self.chunks.extend(other.chunks)
        self.starts.extend(start + self.count for start in other.starts)
        self.segments.extend(segment + base for segment in other.segments)
        self.count += other.count
        self.segment = base + other.segment
        self.window = other.window
        # extend 后强制另起段，不用另一局的最后窗口推断重叠。
        self.last_keys = ()

    def export(self):
        return {"format": "raw_frames_v1", "window": self.window,
                "observations": {name: torch.cat([chunk[name] for chunk in self.chunks])
                                 for name in self.chunks[0]},
                "starts": torch.tensor(self.starts, dtype=torch.long),
                "segments": torch.tensor(self.segments, dtype=torch.long)}


def merge_frame_histories(histories):
    first = histories[0]
    offset, segment_offset = 0, 0
    starts, segments = [], []
    for history in histories:
        if history["window"] != first["window"] or set(history["observations"]) != set(first["observations"]):
            raise ValueError("各环境原始帧协议不一致")
        starts.append(history["starts"] + offset)
        segments.append(history["segments"] + segment_offset)
        offset += len(next(iter(history["observations"].values())))
        segment_offset += int(history["segments"].max()) + 1
    return {"format": "raw_frames_v1", "window": first["window"],
            "observations": {name: torch.cat([h["observations"][name] for h in histories])
                             for name in first["observations"]},
            "starts": torch.cat(starts), "segments": torch.cat(segments)}


def validate_frame_history(history, count, context, decisions):
    if history.get("format") != "raw_frames_v1" or history.get("window") != context:
        raise ValueError("原始帧协议或上下文长度不兼容")
    starts, segments = history["starts"], history["segments"]
    observations = history["observations"]
    expected_names = {name for name in decisions if "_object_" not in name and name != "action_mask"}
    if set(observations) != expected_names:
        raise ValueError("原始帧状态字段不完整")
    frames = len(next(iter(observations.values())))
    if (starts.shape != (count,) or segments.shape != (count,) or starts.dtype != torch.long or
            segments.dtype != torch.long or starts.device.type != "cpu" or segments.device.type != "cpu" or
            int(starts.min()) < 0 or int(starts.max()) + context > frames or int(segments.min()) < 0):
        raise ValueError("原始帧决策索引越界")
    if bool((segments[1:] < segments[:-1]).any()):
        raise ValueError("原始帧段编号必须递增")
    same = segments[1:] == segments[:-1]
    delta = starts[1:] - starts[:-1]
    if bool((same & ((delta < 0) | (delta >= context))).any()):
        raise ValueError("原始帧段内窗口不连续")
    if bool((~same & (starts[1:] < starts[:-1] + context)).any()):
        raise ValueError("原始帧跨段窗口发生重叠")
    for name, tensor in observations.items():
        if (len(tensor) != frames or tensor.device.type != "cpu" or
                tensor.shape[1:] != decisions[name].shape[1:] or tensor.dtype != decisions[name].dtype):
            raise ValueError(f"原始帧列长度或设备错误：{name}")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"原始帧含非有限数：{name}")
        if not torch.equal(tensor[starts + context - 1], decisions[name]):
            raise ValueError(f"决策观测与原始帧窗口末帧不一致：{name}")
