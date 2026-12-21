"""采集时无损保存重叠历史，训练前可一次性还原完整窗口。"""
from __future__ import annotations

import torch
from .frame_history import merge_frame_histories


FORMAT = "tcn_windows_v1"
FRAME_WIDTH = 229  # 228 维特征及一位有效标记，与 ActorCritic._pack 一致。


class PolicyMemoryStore:
    def __init__(self):
        self.chunks = []
        self.starts = []
        self.frame_count = 0
        self.window = 0
        self.width = 0
        self.last = None
        self.last_frame = None

    def append(self, memory, metadata):
        if memory is None or not memory.numel():
            if self.starts:
                raise ValueError("轨迹中途缺少策略历史")
            return
        flat = memory.detach().cpu().reshape(-1)
        width = FRAME_WIDTH if flat.numel() % FRAME_WIDTH == 0 else flat.numel()
        rows = flat.reshape(-1, width)
        if self.starts and (rows.shape != (self.window, self.width) or rows.dtype != self.last.dtype):
            raise ValueError("同一轨迹的策略历史形状或类型发生变化")
        self.window, self.width = rows.shape
        frame = metadata.get("exploration", {}).get("observation_frame")
        delta = frame - self.last_frame if frame is not None and self.last_frame is not None else None
        shared = False
        if self.last is not None and delta is not None and 0 <= delta < self.window:
            # 帧号仅用于寻找重叠；逐值核对后才能复用，断帧、换局和重建历史不会串入旧值。
            shared = torch.equal(self.last[delta:], rows[:self.window - delta])
        if shared:
            start = self.starts[-1] + delta
            added = rows[self.window - delta:] if delta else rows[:0]
        else:
            start, added = self.frame_count, rows
        if added.numel():
            self.chunks.append(added.clone())
            self.frame_count += len(added)
        self.starts.append(start)
        self.last, self.last_frame = rows.clone(), frame

    def extend(self, other):
        if not other.starts:
            return
        if self.starts and (self.window, self.width) != (other.window, other.width):
            raise ValueError("不能合并不同形状的策略历史")
        self.chunks.extend(other.chunks)
        self.starts.extend(start + self.frame_count for start in other.starts)
        self.frame_count += other.frame_count
        self.window, self.width = other.window, other.width
        self.last, self.last_frame = other.last, other.last_frame

    def export(self):
        return {"format": FORMAT, "frames": torch.cat(self.chunks, dim=0),
                "starts": torch.tensor(self.starts, dtype=torch.int64), "window": self.window}


def memory_count(memory):
    return len(memory) if isinstance(memory, torch.Tensor) else len(memory["starts"])


def select_memories(memory, indices):
    """兼容旧版二维轨迹；新版只物化本次 minibatch 的前导历史。"""
    indices = indices.detach().cpu().long().reshape(-1)
    if isinstance(memory, torch.Tensor):
        return memory.index_select(0, indices)
    starts = memory["starts"].index_select(0, indices)
    rows = starts[:, None] + torch.arange(memory["window"])[None, :]
    return memory["frames"][rows].reshape(len(indices), memory["window"] * memory["frames"].shape[1])


def materialize_memories(memory, *, progress_callback=None, cancel_event=None):
    """整批展开到 CPU 内存，供多个 epoch 和训练后回放重复索引。"""
    if isinstance(memory, torch.Tensor):
        return memory
    count = memory_count(memory)
    dimension = memory["window"] * memory["frames"].shape[1]
    gib = count * dimension * memory["frames"].element_size() / (1024 ** 3)
    chunk_size = 256
    chunks = (count + chunk_size - 1) // chunk_size
    phase = f"一次性展开策略历史：{gib:.2f} GiB CPU 内存"
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("历史展开已取消，正式模型未修改")
    if progress_callback is not None:
        progress_callback({"active": True, "phase": phase, "minibatch": 0, "minibatches": chunks})
    # 只保留一份完整输出；分块填充避免先整批 gather 再复制，造成双倍内存峰值。
    expanded = torch.empty((count, dimension), dtype=memory["frames"].dtype, device="cpu")
    for start in range(0, count, chunk_size):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("历史展开已取消，正式模型未修改")
        stop = min(count, start + chunk_size)
        expanded[start:stop].copy_(select_memories(memory, torch.arange(start, stop)))
        if progress_callback is not None:
            progress_callback({"active": True, "phase": phase,
                               "minibatch": start // chunk_size + 1, "minibatches": chunks})
    return expanded


def validate_memories(memory, count, dimension):
    if isinstance(memory, torch.Tensor):
        if memory.shape != (count, dimension) or memory.device.type != "cpu":
            raise ValueError("策略历史必须为 CPU 上的 [N, H] 张量")
        values = memory
    else:
        if not isinstance(memory, dict) or memory.get("format") != FORMAT:
            raise ValueError("未知的策略历史存储格式，请同步学习器代码")
        frames, starts, window = memory["frames"], memory["starts"], memory["window"]
        if (frames.ndim != 2 or starts.shape != (count,) or starts.dtype != torch.int64 or
                not isinstance(window, int) or window < 1 or frames.shape[1] * window != dimension or
                frames.device.type != "cpu" or starts.device.type != "cpu" or
                (count and (int(starts.min()) < 0 or int(starts.max()) + window > len(frames)))):
            raise ValueError("策略历史窗口索引或形状无效")
        values = frames
    if not values.is_floating_point():
        raise ValueError("策略历史必须为浮点张量")
    # 验证本身也不能临时展开整场窗口或创建数 GB 的布尔掩码。
    rows_per_check = max(1, 1048576 // max(1, values.shape[-1]))
    for chunk in values.split(rows_per_check):
        if not torch.isfinite(chunk).all():
            raise ValueError("策略历史含非有限数")


def merge_memories(memories):
    stores = []
    for memory in memories:
        if isinstance(memory, torch.Tensor):
            width = FRAME_WIDTH if memory.shape[1] % FRAME_WIDTH == 0 else memory.shape[1]
            window = memory.shape[1] // width
            memory = {"format": FORMAT, "frames": memory.reshape(-1, width),
                      "starts": torch.arange(len(memory), dtype=torch.int64) * window, "window": window}
        if memory.get("format") != FORMAT:
            raise ValueError("未知的策略历史存储格式")
        frames, starts = memory["frames"], memory["starts"]
        if (frames.ndim != 2 or starts.ndim != 1 or starts.dtype != torch.int64 or
                not isinstance(memory["window"], int) or memory["window"] < 1 or
                (len(starts) and (int(starts.min()) < 0 or
                                 int(starts.max()) + memory["window"] > len(frames)))):
            # 合并前检查各自的边界，不能让坏索引借用另一个环境的历史。
            raise ValueError("环境策略历史索引越界")
        stores.append(memory)
    first = stores[0]
    offset, starts = 0, []
    for memory in stores:
        if memory["window"] != first["window"] or memory["frames"].shape[1] != first["frames"].shape[1]:
            raise ValueError("各环境的策略历史形状不同")
        starts.append(memory["starts"] + offset)
        offset += len(memory["frames"])
    result = {"format": FORMAT, "window": first["window"],
              "frames": torch.cat([memory["frames"] for memory in stores]), "starts": torch.cat(starts)}
    raw = [memory.get("raw_frames") for memory in stores]
    if any(history is not None for history in raw):
        if any(history is None for history in raw):
            raise ValueError("不能混合新旧原始帧轨迹，请统一重启采样 Worker")
        result["raw_frames"] = merge_frame_histories(raw)
    return result
