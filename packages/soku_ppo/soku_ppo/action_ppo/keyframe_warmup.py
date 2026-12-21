"""一次预热全部紧凑回放，避免全数据随机采样不断重新解压 NPZ。"""
from pathlib import Path
import time


def preload_replays(store, frames, progress, cancelled):
    names = sorted(set(store.split["train"]) | set(store.split["validation"]))
    began = time.perf_counter()
    if cancelled():
        return False
    sample = store.get(names[0])
    count = len(sample["starts"])
    arrays = [*sample["frames"].values(), sample["starts"],
              sample["labels"]["targets"], sample["labels"]["keyframes"]]
    # usable 最多每帧一个 int64；按完整帧数估上限，不把较短回放的大小外推成全量大小。
    per_frame = sum(value.nbytes for value in arrays)/count + 8
    required = int(frames*per_frame)
    if required > store.budget:
        raise ValueError(f"全量回放数组上限 {required/1024**3:.2f} GiB 超出缓存预算；"
                         "请增加 cache_gb 或关闭 preload_replays，禁止预热后继续循环淘汰")
    available = None
    memory = Path("/proc/meminfo")
    if memory.exists():
        for line in memory.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1])*1024
                break
    reserve = 4*1024**3
    if available is not None and required-store.bytes+reserve > available:
        raise ValueError("服务器可用内存不足以全量预热并留出 4 GiB 余量；"
                         "请关闭 preload_replays，不能挤占其他任务直至 OOM")
    for index, name in enumerate(names):
        if cancelled():
            return False
        store.prime(names[index:index+store.max_pending])
        store.get(name)
        if index % 64 == 0 or index+1 == len(names):
            progress(dict(processed=index+1, total=len(names), required_upper_bound_bytes=required,
                          available_memory_before_bytes=available, seconds=time.perf_counter()-began,
                          **store.report()))
    if store.report()["resident_shards"] != len(names):
        raise RuntimeError("全量预热未保留全部回放；拒绝把不断淘汰的缓存报告为已预热")
    return True
