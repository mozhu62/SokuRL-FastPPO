"""保留原抽样顺序的并行回放缓存和批量历史索引。"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import threading
import time
import numpy as np
from .frame_history import FRAME_HISTORY
from .keyframe_data import KeyframeReplayStore, GraphAlignmentError
from .keyframe_labels import IGNORE

OBJECT_KEYS = frozenset(f"{side}_object_{suffix}" for side in ("self", "opponent")
                        for suffix in ("numerical", "categorical", "mask"))
_WORKER_STORE = None


def _worker_init(directory, split_file, normalization, audit_report):
    import torch
    torch.set_num_threads(1)
    global _WORKER_STORE
    # 子进程只做一次转换；唯一的常驻缓存放在父进程，避免每个 worker 占一份 12 GiB。
    _WORKER_STORE = KeyframeReplayStore(directory, split_file, normalization, 0, audit_report)


def _loaded(data):
    data["usable"] = np.flatnonzero(data["labels"]["targets"] != IGNORE)
    return data


def _worker_load(name):
    try:
        return _loaded(_WORKER_STORE.get(name))
    except GraphAlignmentError as error:
        # 自定义异常构造器不能靠默认 pickle 还原；保留完整报告传回主进程。
        return dict(alignment_error=error.report)


class KeyframeReplayPipeline(KeyframeReplayStore):
    def __init__(self, directory, split_file, normalization, cache_gb, audit_report,
                 workers=4, max_pending=32):
        super().__init__(directory, split_file, normalization, cache_gb, audit_report)
        self._arguments = (directory, split_file, normalization, audit_report)
        self._direct = None
        self._lock = threading.RLock()
        self._pending = {}
        self._max_pending = max_pending
        self._hits = self._misses = self._loads = 0
        self._load_wait = 0.
        self._pool = ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init,
            initargs=self._arguments) if workers else None

    @property
    def max_pending(self):
        return self._max_pending

    @staticmethod
    def selected_names(names, rng, batch_size):
        return rng.choice(names, size=min(4, batch_size), replace=True)

    def prime(self, names):
        if self._pool is None:
            return
        with self._lock:
            for name in map(str, names):
                if name not in self.cache and name not in self._pending:
                    if len(self._pending) >= self._max_pending:
                        break
                    self._pending[name] = self._pool.submit(_worker_load, name)

    def prime_steps(self, seed, start, end, batch_size):
        for step in range(start, end):
            # 使用独立 RNG 预测将读取的分片，不推进真正批次的随机数状态。
            rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
            self.prime(self.selected_names(self.split["train"], rng, batch_size))

    def get(self, name):
        name = str(name)
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("回放路径超出数据目录")
        with self._lock:
            if name in self.cache:
                self._hits += 1
                self.cache.move_to_end(name)
                return self.cache[name][0]
            self._misses += 1
            self.prime((name,))
            future = self._pending.get(name)
        started = time.perf_counter()
        if future is not None:
            data = future.result()
            if "alignment_error" in data:
                report = data["alignment_error"]
                raise GraphAlignmentError(report["replay"], report["unresolved_requests"], report["graph_sha256"])
        else:
            if self._direct is None:
                directory, split, normalization, audit = self._arguments
                self._direct = KeyframeReplayStore(directory, split, normalization, 0, audit)
            data = _loaded(self._direct.get(name))
        waited = time.perf_counter() - started
        arrays = [*data["frames"].values(), data["starts"], data["usable"],
                  data["labels"]["targets"], data["labels"]["keyframes"]]
        size = sum(value.nbytes for value in arrays)
        with self._lock:
            self._load_wait += waited
            self._loads += 1
            self._pending.pop(name, None)
            self.seen[name] = data["labels"]["stats"]
            while self.cache and self.bytes + size > self.budget:
                _, (_, used) = self.cache.popitem(last=False)
                self.bytes -= used
            if size <= self.budget:
                self.cache[name] = data, size
                self.bytes += size
        return data

    def sample(self, rng, batch_size, sequence_length=32, split="train", keyframe_weight=32):
        if batch_size < 1 or sequence_length < 1 or keyframe_weight < 1:
            raise ValueError("批大小、监督长度、关键帧权重必须为正")
        selected = self.selected_names(self.split[split], rng, batch_size)
        self.prime(selected)
        groups = {}
        # q 与兜底 usable 的抽样严格维持原来的逐行次序，分组只用于后续 gather。
        for row in range(batch_size):
            name = str(selected[row % len(selected)])
            if name not in groups:
                groups[name] = (self.get(name), [], [])
            data, rows, positions = groups[name]
            if not len(data["usable"]):
                raise ValueError("回放没有可用动作监督：" + name)
            q = int(rng.integers(len(data["starts"])))
            if not np.any(data["labels"]["targets"][q:q+sequence_length] != IGNORE):
                q = int(rng.choice(data["usable"]))
            rows.append(row)
            positions.append(q)
        total = FRAME_HISTORY - 1 + sequence_length
        template = next(iter(groups.values()))[0]["frames"]
        result = {key: np.empty((batch_size, sequence_length if key in OBJECT_KEYS else total,
                                 *value.shape[1:]), value.dtype) for key, value in template.items()}
        targets = np.empty((batch_size, total), np.int64)
        keyframes = np.empty((batch_size, total), bool)
        valid = np.empty((batch_size, total), bool)
        for data, rows, positions in groups.values():
            rows, q = np.asarray(rows), np.asarray(positions)
            indices = q[:, None] + np.arange(-(FRAME_HISTORY-1), sequence_length)
            safe = np.clip(indices, 0, len(data["starts"])-1)
            active = ((indices >= data["starts"][q, None]) & (indices < len(data["starts"]))
                      & (data["starts"][safe] == data["starts"][q, None]))
            valid[rows] = active
            for key, value in data["frames"].items():
                slots = safe[:, FRAME_HISTORY-1:] if key in OBJECT_KEYS else safe
                mask = active[:, FRAME_HISTORY-1:] if key in OBJECT_KEYS else active
                gathered = value[slots]
                gathered[~mask] = 0
                result[key][rows] = gathered
            target = data["labels"]["targets"][safe].copy()
            active[:, :FRAME_HISTORY-1] = False
            target[~active] = IGNORE
            targets[rows] = target
            keyframes[rows] = data["labels"]["keyframes"][safe] & active & (target != IGNORE)
        weights = np.where(targets == IGNORE, 0., np.where(keyframes, keyframe_weight, 1.)).astype(np.float32)
        result["frame_valid"] = valid
        return result, targets, weights, keyframes

    def report(self):
        with self._lock:
            return dict(hits=self._hits, misses=self._misses, converted_loads=self._loads,
                bytes=self.bytes, budget_bytes=self.budget, resident_shards=len(self.cache),
                pending_shards=len(self._pending), load_wait_seconds=self._load_wait,
                sampler="same_rng_grouped_gather", objects="supervised_frames_only")

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._pending.clear()
