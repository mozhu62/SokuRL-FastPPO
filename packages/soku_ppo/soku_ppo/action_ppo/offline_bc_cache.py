"""紧凑回放缓存与批量历史索引，保留原观测数值和采样次序。"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing
import threading
import numpy as np
from .observation import PAD_ACTION, HISTORY
from .frame_history import FRAME_HISTORY
from soku_ppo.action_level.agent_actions import ACTION_DIM


def pack_replay(data):
    frames = {key: np.stack([frame[key] for frame in data["frames"]]) for key in data["frames"][0]}
    n = len(data["starts"])
    ids = np.full((n, 2, HISTORY), PAD_ACTION, np.int64)
    blocks = np.full_like(ids, 255)
    ages = np.zeros(ids.shape, np.float32)
    for q, sides in enumerate(data["events"]):
        for side, events in enumerate(sides):
            for j, (action, block, t) in enumerate(events, HISTORY-len(events)):
                ids[q, side, j] = action if 0 <= action < PAD_ACTION else PAD_ACTION
                blocks[q, side, j] = min(254, max(0, block))
                ages[q, side, j] = min(600, q-t) / 600
    arrays = [*frames.values(), ids, blocks, ages, data["starts"]]
    for array in arrays:
        array.setflags(write=False)
    return dict(packed_frames=frames, history=ids, history_block=blocks, history_age=ages,
                starts=data["starts"], labels=data["labels"], packed_bytes=sum(a.nbytes for a in arrays))


@dataclass(frozen=True)
class PackedObservation:
    packed_replay: dict
    frame: int


def batch_arrays(observations):
    batch = len(observations)
    template = observations[0].packed_replay["packed_frames"]
    result = {}
    for key, value in template.items():
        result[key] = np.empty((batch, *value.shape[1:]), value.dtype)
        result["frames_" + key] = np.empty((batch, FRAME_HISTORY, *value.shape[1:]), value.dtype)
    result.update(history=np.empty((batch, 2, HISTORY), np.int64),
        history_block=np.empty((batch, 2, HISTORY), np.int64),
        history_age=np.empty((batch, 2, HISTORY), np.float32),
        frame_valid=np.empty((batch, FRAME_HISTORY), bool), mask=np.ones((batch, ACTION_DIM), bool))
    groups = {}
    for row, observation in enumerate(observations):
        groups.setdefault(id(observation.packed_replay), []).append((row, observation))
    for rows in groups.values():
        positions = np.asarray([row for row, _ in rows])
        q = np.asarray([obs.frame for _, obs in rows])
        data = rows[0][1].packed_replay
        indices = q[:, None] + np.arange(1-FRAME_HISTORY, 1)
        # 保持原来的左侧 padding 和回合边界；不借其他回合凑满 256 帧。
        valid = indices >= data["starts"][q, None]
        safe = np.maximum(indices, 0)
        result["frame_valid"][positions] = valid
        for key, value in data["packed_frames"].items():
            result[key][positions] = value[q]
            gathered = value[safe]
            gathered[~valid] = 0
            result["frames_" + key][positions] = gathered
        for key in ("history", "history_block", "history_age"):
            result[key][positions] = data[key][q]
    return result


_WORKER_STORE = None


def _init_worker(directory, split_file, label_mode):
    import torch
    from .offline_bc_data import BehavioralReplayStore
    torch.set_num_threads(1)
    global _WORKER_STORE
    _WORKER_STORE = BehavioralReplayStore(directory, split_file, 1, label_mode, compact_cache=True)


def _load_worker(name):
    return _WORKER_STORE._read_shard(name)


class PackedReplayCache:
    def __init__(self, owner, budget_gb, workers):
        self.owner = owner
        self.budget = int(budget_gb * 1024**3)
        self.bytes = self.hits = self.misses = self.loads = 0
        self.lock = threading.RLock()
        self.pending = {}
        self.executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker, initargs=(str(owner.root), str(owner.split_path), owner.label_mode)) if workers else None

    def prime(self, names):
        if self.executor:
            with self.lock:
                for name in names:
                    if name not in self.owner.cache and name not in self.pending:
                        self.pending[name] = self.executor.submit(_load_worker, name)

    def get(self, name):
        with self.lock:
            if name in self.owner.cache:
                self.hits += 1
                self.owner.cache.move_to_end(name)
                return self.owner.cache[name]
            self.misses += 1
            self.prime((name,))
            future = self.pending.get(name)
        data = future.result() if future else self.owner._read_shard(name)
        with self.lock:
            if name in self.owner.cache:
                return self.owner.cache[name]
            self.pending.pop(name, None)
            self.loads += 1
            self.owner._remember_labels(name, data)
            size = data["packed_bytes"]
            while self.owner.cache and (self.bytes + size > self.budget or len(self.owner.cache) >= self.owner.cache_shards):
                _, old = self.owner.cache.popitem(last=False)
                self.bytes -= old["packed_bytes"]
            if size <= self.budget:
                self.owner.cache[name] = data
                self.bytes += size
        return data

    def report(self):
        return dict(hits=self.hits, misses=self.misses, converted_loads=self.loads,
                    bytes=self.bytes, budget_bytes=self.budget, resident_shards=len(self.owner.cache),
                    pending_shards=len(self.pending), format="dense_arrays_without_expanded_windows")

    def close(self):
        if self.executor:
            self.executor.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()
