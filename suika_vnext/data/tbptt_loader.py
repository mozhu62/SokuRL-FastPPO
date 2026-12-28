"""
Layer 1A (Pure NumPy, 0-PyTorch Firewall): Multi-Slot Stateful TBPTT Shard Corpus Index,
Two-Stage Async Zstd/Assembly Preloader, and Global Zero-Copy SharedMemory Ring Producer.

4-Stage Asynchronous Pipeline (Stages 1 & 2 live here; Stages 3 & 4 live in `training/gpu_prefetch.py`):
  - Stage 1 (Worker Thread A — GIL-free I/O + C++ Zstd): reads `.vnext.zst` from NVMe and runs
    PyArrow C++ Zstd decompression concurrently in the background into a bounded block queue.
  - Stage 2 (Worker Thread B + Main Slicer — `BELOW_NORMAL_PRIORITY_CLASS`): runs vectorized
    `build_match_tbptt_stream` ahead of slot exhaustion into a ready-trajectory queue, then slices
    `[b0:b1, 0:T, ...]` DIRECTLY into the global `[B, T, ...]` SharedMemory ring buffer (eliminating
    100% of main-process gather copies and 100% of mid-step Zstd/assembly stalls).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
from collections import Counter
from dataclasses import dataclass, replace
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..config import (
    AUX_DIMS,
    DEFAULT_EXTRA_DIM,
    DEFAULT_GROUP_DIMS,
    ID_TO_CHAR,
    MAX_ENEMY_OBJS,
    MAX_OWN_OBJS,
    N_BTN,
    SUIKA_CHAR_ID,
)
from .dataset import (
    PreparedMatchTBPTTMeta,
    assemble_match_tbptt_window,
    prepare_match_tbptt_meta,
)
from .shard_io import load_vnext_shard_zst
from .types import (
    BELOW_NORMAL_PRIORITY,
    K_CHOICES_VNEXT,
    K_PROBS_VNEXT,
    REPO_ROOT,
    block_perspective_weight,
)

DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "vnext_manifest.jsonl"
DEFAULT_SHARDS_ROOT = Path(os.environ.get("SOKU_SHARDS_DIR", "data/shards"))


def set_current_process_below_normal_priority() -> bool:
    """Lower current process priority on Windows (`BELOW_NORMAL_PRIORITY_CLASS`) so foreground games never stutter."""
    if os.name != "nt":
        return False
    try:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.argtypes = []
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        return bool(k32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY))
    except Exception:
        return False


@dataclass(frozen=True)
class PerspectiveEntry:
    """Single playable Suika perspective `(shard_path, side)` admitted for a curriculum stage."""

    shard_path: str
    match_id: str
    side: int
    opp_char: int
    weight: float
    window: tuple[int, int, int] | None = None
    wake_cast: tuple[int, int] | None = None


SPELL_PRESS_WEIGHT = 32.


def _wake_weights(block, entry, meta, sl, k_val, targets):
    """仅改变离线监督权重。未来动作和宣言时间绝不写入模型输入。"""
    card, cast = entry.wake_cast
    actual = block.cache.p_u16[:, entry.side, 0]
    hand = block.cache.p_cards[:, entry.side, 0]
    if not (0 < cast < len(actual) and actual[cast] == card + 400
            and actual[cast-1] != actual[cast] and hand[cast-1] == card):
        raise RuntimeError("宣言索引与分片不匹配，请重建索引")
    # 监督位置 u 的按键来自 u+1；K 帧输入延迟不能把高权重压到出招后的空按上。
    u = meta.g_me[sl] + k_val
    offset = u + 1 - cast
    weights = targets["weight"]
    valid = targets["sup"] & (weights > 0)
    near = valid & (offset >= -60) & (offset <= 12)
    direct = near & (targets["intent"] == 0)
    if card == 205:
        weights[valid & (actual[u] == 605)] = 3.
    weights[near] = 4.
    weights[direct & targets["legal_change"] & (targets["btn"][:, 4] > .5)] = 8.
    press = (direct & (offset >= -30) & (offset <= 0) & (hand[u] == card)
             & targets["legal_spell"] & (targets["btn"][:, 5] > .5))
    weights[press] = SPELL_PRESS_WEIGHT


def _prepare_entry(block, entry, k_val, index):
    if entry.window is not None:
        if (block.meta.get("split") != index.split or
                str(block.meta.get("match_id")) != entry.match_id):
            raise RuntimeError("高费事件索引与分片的 split 或 match_id 不匹配")
    meta = prepare_match_tbptt_meta(block, entry.side, K_val=k_val, stage=index.stage)
    if index.importance_sample_weights:
        meta.targets["weight"].fill(1.0)
    if entry.window is None:
        return meta
    # 在完整对局上先生成 K 帧延迟、合法性与交叉换向标签，再按物理帧定位。
    warm, start, end = entry.window
    lo, first, hi = map(int, np.searchsorted(meta.g_me, (warm, start, end - k_val)))
    if hi <= first:
        raise ValueError("当前 K 下专项片段没有有效帧")
    sl = slice(lo, hi)
    tg = {k: v[sl] for k, v in meta.targets.items()}
    tg["reset_mask"][0] = True
    tg["round_reset_mask"][0] = False
    tg["weight"][:first-lo] = 0.0
    if entry.wake_cast is not None:
        _wake_weights(block, entry, meta, sl, k_val, tg)
    return replace(meta, length=hi-lo, targets=tg,
                   **{k: getattr(meta, k)[sl] for k in
                      ("g_me", "g_opp", "ready", "K_arr", "pw", "opp_prev_ok")})


def shard_path_for_match(shards_root: Path, split: str, match_id: str) -> Path:
    bucket = hashlib.md5(match_id.encode("utf-8")).hexdigest()[:2]
    return shards_root / split / bucket / f"{match_id}.vnext.zst"


class ShardCorpusIndex:
    """
    Indexed view over `.vnext.zst` shards for `split in {'train', 'val'}` and `stage in {1, 2, 3}`,
    supporting arbitrary `(min_suika_elo, min_opp_elo)` Apex S4 filtering and per-stage `player_cap`.
    """

    def __init__(
        self,
        *,
        split: str = "train",
        stage: int = 1,
        manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
        shards_root: Path | str = DEFAULT_SHARDS_ROOT,
        shard_paths: Sequence[Path | str] | None = None,
        importance_sample_weights: bool = True,
        min_suika_elo: float | None = None,
        min_opp_elo: float | None = None,
        player_cap: int = 0,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        if int(stage) not in (1, 2, 3):
            raise ValueError(f"stage must be 1, 2, or 3, got {stage!r}")

        self.split = split
        self.stage = int(stage)
        self.importance_sample_weights = bool(importance_sample_weights)
        use_custom_elo = (self.stage == 3) or (min_suika_elo is not None) or (min_opp_elo is not None)
        if use_custom_elo:
            default_s_elo = 2250.0 if self.stage == 3 else (1900.0 if self.stage == 2 else 1700.0)
            default_o_elo = 2150.0 if self.stage == 3 else (1900.0 if self.stage == 2 else 0.0)
            self.min_suika_elo: float | None = float(default_s_elo if min_suika_elo is None else min_suika_elo)
            self.min_opp_elo: float | None = float(default_o_elo if min_opp_elo is None else min_opp_elo)
        else:
            self.min_suika_elo = None
            self.min_opp_elo = None
        self.player_cap: int = (600 if (self.stage == 3 and int(player_cap) == 0) else int(player_cap))
        entries: list[PerspectiveEntry] = []

        if shard_paths is not None:
            for sp in shard_paths:
                p = Path(sp)
                if not p.is_file():
                    continue
                blk, hdr = load_vnext_shard_zst(p)
                meta = hdr.get("meta", {}) or {}
                mid = str(meta.get("match_id", p.stem.replace(".vnext", "")))
                p1_c = int(meta.get("p1_char", SUIKA_CHAR_ID))
                p2_c = int(meta.get("p2_char", SUIKA_CHAR_ID))
                has_elo_meta = ("p1_elo" in meta) and ("p2_elo" in meta)
                for side_i in sorted(blk.labels_by_side.keys()):
                    if use_custom_elo and has_elo_meta:
                        e_self = float(meta["p1_elo"] if int(side_i) == 0 else meta["p2_elo"])
                        e_opp = float(meta["p2_elo"] if int(side_i) == 0 else meta["p1_elo"])
                        assert self.min_suika_elo is not None and self.min_opp_elo is not None
                        if e_self < self.min_suika_elo or e_opp < self.min_opp_elo:
                            continue
                        w = block_perspective_weight(blk, side_i, stage=1)
                    else:
                        eff_st = 2 if self.stage >= 2 else 1
                        w = block_perspective_weight(blk, side_i, stage=eff_st)
                    if w is None or w <= 0.0:
                        continue
                    opp_c = p2_c if side_i == 0 else p1_c
                    entries.append(
                        PerspectiveEntry(
                            shard_path=str(p),
                            match_id=mid,
                            side=int(side_i),
                            opp_char=int(opp_c),
                            weight=float(w),
                        )
                    )
        else:
            m_path = Path(manifest_path)
            s_root = Path(shards_root)

            existing_by_mid: dict[str, str] = {}
            sp_dir = s_root / split
            if sp_dir.is_dir():
                with os.scandir(sp_dir) as b_it:
                    for b_ent in b_it:
                        if not b_ent.is_dir():
                            continue
                        with os.scandir(b_ent.path) as f_it:
                            for f_ent in f_it:
                                name = f_ent.name
                                if name.endswith(".vnext.zst"):
                                    existing_by_mid[name[:-10]] = f_ent.path

            if not use_custom_elo and self.player_cap <= 0:
                sides_key = "stage2_sides" if self.stage == 2 else "stage1_sides"
                weights_key = "s2_player_weights" if self.stage == 2 else "s1_player_weights"
                with m_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if row.get("split") != split:
                            continue
                        admitted_sides = row.get(sides_key) or []
                        if not admitted_sides:
                            continue
                        mid = str(row["match_id"])
                        sp_str = existing_by_mid.get(mid)
                        if sp_str is None:
                            continue
                        w_map = row.get(weights_key) or {}
                        p1_c = int(row.get("p1_char", SUIKA_CHAR_ID))
                        p2_c = int(row.get("p2_char", SUIKA_CHAR_ID))
                        for s_raw in admitted_sides:
                            s_i = int(s_raw)
                            w_val = float(w_map.get(str(s_i), w_map.get(s_i, 1.0)))
                            if w_val <= 0.0:
                                continue
                            opp_c = p2_c if s_i == 0 else p1_c
                            entries.append(
                                PerspectiveEntry(
                                    shard_path=sp_str,
                                    match_id=mid,
                                    side=s_i,
                                    opp_char=opp_c,
                                    weight=w_val,
                                )
                            )
            else:
                # Dynamic Elo filtering over all extracted Suika perspectives (`stage1_sides`) + per-stage player cap
                raw_candidates: list[tuple[str, str, int, int, str, float]] = []
                name_counts: Counter[str] = Counter()
                s_min = float(self.min_suika_elo if self.min_suika_elo is not None else (1900.0 if self.stage == 2 else 1700.0))
                o_min = float(self.min_opp_elo if self.min_opp_elo is not None else (1900.0 if self.stage == 2 else 0.0))
                fallback_w_key = "s2_player_weights" if self.stage >= 2 else "s1_player_weights"

                with m_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if row.get("split") != split:
                            continue
                        s1_sides = row.get("stage1_sides") or []
                        if not s1_sides:
                            continue
                        mid = str(row["match_id"])
                        sp_str = existing_by_mid.get(mid)
                        if sp_str is None:
                            continue
                        p1_c = int(row.get("p1_char", SUIKA_CHAR_ID))
                        p2_c = int(row.get("p2_char", SUIKA_CHAR_ID))
                        elos = (float(row.get("p1_elo", 0.0)), float(row.get("p2_elo", 0.0)))
                        names = (str(row.get("p1_name_norm") or ""), str(row.get("p2_name_norm") or ""))
                        w_map = row.get(fallback_w_key) or {}
                        for s_raw in s1_sides:
                            s_i = int(s_raw)
                            if elos[s_i] < s_min or elos[1 - s_i] < o_min:
                                continue
                            opp_c = p2_c if s_i == 0 else p1_c
                            p_nm = names[s_i]
                            if p_nm:
                                name_counts[p_nm] += 1
                            fb_w = float(w_map.get(str(s_i), w_map.get(s_i, 1.0)))
                            raw_candidates.append((sp_str, mid, s_i, opp_c, p_nm, fb_w))

                for sp_str, mid, s_i, opp_c, p_nm, fb_w in raw_candidates:
                    if self.player_cap > 0:
                        w_val = min(1.0, float(self.player_cap) / float(name_counts[p_nm])) if p_nm else 1.0
                    else:
                        w_val = fb_w
                    if w_val <= 0.0:
                        continue
                    entries.append(
                        PerspectiveEntry(
                            shard_path=sp_str,
                            match_id=mid,
                            side=s_i,
                            opp_char=opp_c,
                            weight=w_val,
                        )
                    )

        if not entries:
            raise ValueError(f"ShardCorpusIndex found 0 valid entries for split={split!r}, stage={stage}")

        self.entries: tuple[PerspectiveEntry, ...] = tuple(entries)
        raw_w = np.array([e.weight for e in self.entries], dtype=np.float64)
        if self.importance_sample_weights:
            self.probs = raw_w / raw_w.sum()
        else:
            self.probs = np.full(len(self.entries), 1.0 / len(self.entries), dtype=np.float64)

    def __len__(self) -> int:
        return len(self.entries)

    def summary(self) -> dict[str, Any]:
        opp_cnt = Counter(ID_TO_CHAR.get(e.opp_char, f"id_{e.opp_char}") for e in self.entries)
        uniq_shards = len({e.shard_path for e in self.entries})
        eff_n = float((sum(e.weight for e in self.entries) ** 2) / max(sum(e.weight**2 for e in self.entries), 1e-9))
        return {
            "split": self.split,
            "stage": self.stage,
            "min_suika_elo": self.min_suika_elo,
            "min_opp_elo": self.min_opp_elo,
            "player_cap": self.player_cap,
            "perspectives": len(self.entries),
            "unique_matches": uniq_shards,
            "effective_weighted_perspectives": round(eff_n, 1),
            "opponent_perspectives": dict(sorted(opp_cnt.items(), key=lambda kv: -kv[1])),
        }


# ---------------------------------------------------------------------------
# Contiguous Flat-Buffer Batch Layout (Zero-Pickle SharedMemory View Protocol)
# ---------------------------------------------------------------------------

INPUT_FIELD_SPECS: tuple[tuple[str, tuple[int, ...], str], ...] = (
    ("self", (DEFAULT_GROUP_DIMS["self"],), "float32"),
    ("opp", (DEFAULT_GROUP_DIMS["opp"],), "float32"),
    ("rel", (DEFAULT_GROUP_DIMS["rel"],), "float32"),
    ("card", (DEFAULT_GROUP_DIMS["card"],), "float32"),
    ("weather", (DEFAULT_GROUP_DIMS["weather"],), "float32"),
    ("ids", (4,), "int64"),
    ("card_idx", (10,), "int64"),
    ("weather_ids", (2,), "int64"),
    ("obj_e", (MAX_ENEMY_OBJS, DEFAULT_GROUP_DIMS["obj"]), "float32"),
    ("obj_e_act", (MAX_ENEMY_OBJS,), "int64"),
    ("obj_e_mask", (MAX_ENEMY_OBJS,), "bool"),
    ("obj_b", (MAX_OWN_OBJS, DEFAULT_GROUP_DIMS["obj"]), "float32"),
    ("obj_b_act", (MAX_OWN_OBJS,), "int64"),
    ("obj_b_mask", (MAX_OWN_OBJS,), "bool"),
    ("extra", (DEFAULT_EXTRA_DIM,), "float32"),
)

TARGET_FIELD_SPECS: tuple[tuple[str, tuple[int, ...], str], ...] = (
    ("sup", (), "bool"),
    ("h_sup", (), "bool"),
    ("weight", (), "float32"),
    ("intent", (), "int64"),
    ("dir", (), "int64"),
    ("btn", (N_BTN,), "float32"),
    ("trig", (), "int64"),
    ("hold", (), "int64"),
    ("cmin", (), "int64"),
    ("legal_change", (), "bool"),
    ("legal_spell", (), "bool"),
    ("dchange", (), "bool"),
    ("opp8", (), "int64"),
    ("opp15", (), "int64"),
    ("risk20", (AUX_DIMS["risk20"],), "float32"),
    ("risk_ok", (), "bool"),
    ("hp60", (), "float32"),
    ("hp60_ok", (), "bool"),
    ("bullet_y", (), "int64"),
    ("reset_mask", (), "bool"),
    ("round_reset_mask", (), "bool"),
)


@dataclass(frozen=True)
class TBPTTBufferLayout:
    """64-byte aligned contiguous `uint8` buffer layout for `[B, T, ...]` inputs & targets."""

    batch_size: int
    seq_len: int
    total_bytes: int
    x_slices: tuple[tuple[str, int, int, tuple[int, ...], np.dtype[Any]], ...]
    t_slices: tuple[tuple[str, int, int, tuple[int, ...], np.dtype[Any]], ...]

    @classmethod
    def build(cls, batch_size: int, seq_len: int) -> TBPTTBufferLayout:
        B = int(batch_size)
        T = int(seq_len)
        offset = 0
        x_sl: list[tuple[str, int, int, tuple[int, ...], np.dtype[Any]]] = []
        t_sl: list[tuple[str, int, int, tuple[int, ...], np.dtype[Any]]] = []
        for spec_list, dst in ((INPUT_FIELD_SPECS, x_sl), (TARGET_FIELD_SPECS, t_sl)):
            for name, tail_shape, dt_name in spec_list:
                dt = np.dtype(dt_name)
                full_shape = (B, T, *tail_shape)
                nbytes = int(np.prod(full_shape)) * dt.itemsize
                dst.append((name, offset, offset + nbytes, full_shape, dt))
                offset = ((offset + nbytes + 63) // 64) * 64
        return cls(
            batch_size=B,
            seq_len=T,
            total_bytes=max(64, offset),
            x_slices=tuple(x_sl),
            t_slices=tuple(t_sl),
        )


def alloc_tbptt_buffer(layout: TBPTTBufferLayout) -> np.ndarray:
    return np.zeros(layout.total_bytes, dtype=np.uint8)


def tbptt_buffer_views(
    buf: np.ndarray, layout: TBPTTBufferLayout
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Zero-copy `(x_dict, targets_dict)` NumPy views into contiguous `uint8` buffer `buf`."""
    x_out: dict[str, np.ndarray] = {}
    t_out: dict[str, np.ndarray] = {}
    for name, s, e, shape, dt in layout.x_slices:
        x_out[name] = buf[s:e].view(dt).reshape(shape)
    for name, s, e, shape, dt in layout.t_slices:
        t_out[name] = buf[s:e].view(dt).reshape(shape)
    return x_out, t_out


# ---------------------------------------------------------------------------
# Rolling-Window Slot Stream + Async Background Zstd Block Preloader (`< 1.2 GB` RAM!)
# ---------------------------------------------------------------------------

ROLLING_ASSEMBLE_WINDOW: int = 1024  # ~12.6 MB per slot instead of 135~400 MB full-match object expansion!
_STAGGERED_INIT_WINDOWS: tuple[int, ...] = (512, 768, 1024, 1280)  # Phase-desynchronizes 1,024f refills across slots!


class _ActiveSlotStream:
    __slots__ = ("meta", "entry", "cursor", "length", "win_start", "win_end", "win_xb")

    def __init__(
        self,
        meta: PreparedMatchTBPTTMeta,
        entry: PerspectiveEntry,
        *,
        window_frames: int = ROLLING_ASSEMBLE_WINDOW,
    ) -> None:
        self.meta = meta
        self.entry = entry
        self.cursor = 0
        self.length = meta.length
        w_end = min(self.length, max(256, int(window_frames)))
        self.win_start = 0
        self.win_end = w_end
        self.win_xb = assemble_match_tbptt_window(meta, 0, w_end)

    def ensure_window(self, window_frames: int = ROLLING_ASSEMBLE_WINDOW) -> None:
        if self.cursor >= self.win_end and self.cursor < self.length:
            w_end = min(self.length, self.cursor + max(256, int(window_frames)))
            self.win_start = self.cursor
            self.win_end = w_end
            self.win_xb = assemble_match_tbptt_window(self.meta, self.win_start, self.win_end)


class _AsyncTrajectoryPreloader:
    """
    Background Disk-I/O + GIL-free PyArrow C++ Zstd Decompression + Metadata Preloader (`~3.8 MB`/match!):
      - Runs `load_vnext_shard_zst` (C++ Zstd) + `prepare_match_tbptt_meta` + initial 1,024-frame window
        concurrently in the background while main worker slices active slots and GPU trains, keeping worker
        memory strictly bounded (`< 140 MB` per worker instead of `1.8+ GB`!).
    """

    def __init__(
        self,
        index: ShardCorpusIndex,
        *,
        rng: np.random.Generator,
        fixed_K: int | None = None,
        zstd_queue_size: int = 3,
        ready_queue_size: int = 3,
    ) -> None:
        self.index = index
        self.rng = rng
        self.fixed_K = fixed_K
        self._stop_evt = threading.Event()
        self._zstd_q: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(zstd_queue_size)))
        self._ready_q: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(ready_queue_size)))

        self._t_zstd = threading.Thread(target=self._zstd_loop, name="vnext-zstd-io", daemon=True)
        self._t_asm = threading.Thread(target=self._asm_loop, name="vnext-feat-asm", daemon=True)
        self._t_zstd.start()
        self._t_asm.start()

    def _put_interruptible(self, q: queue.Queue[Any], item: Any) -> bool:
        while not self._stop_evt.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _get_interruptible(self, q: queue.Queue[Any]) -> tuple[bool, Any]:
        while not self._stop_evt.is_set():
            try:
                return True, q.get(timeout=0.1)
            except queue.Empty:
                continue
        return False, None

    def _zstd_loop(self) -> None:
        n_entries = len(self.index)
        try:
            while not self._stop_evt.is_set():
                idx_i = int(self.rng.choice(n_entries, p=self.index.probs))
                ent = self.index.entries[idx_i]
                k_val = (
                    int(self.fixed_K)
                    if self.fixed_K is not None
                    else int(self.rng.choice(K_CHOICES_VNEXT, p=K_PROBS_VNEXT))
                )
                try:
                    blk, _ = load_vnext_shard_zst(ent.shard_path)
                except Exception:
                    continue
                if not self._put_interruptible(self._zstd_q, (blk, ent, k_val)):
                    break
        except BaseException as ex:
            self._put_interruptible(self._ready_q, ("ERROR", f"Zstd thread failed: {type(ex).__name__}: {ex}"))

    def _asm_loop(self) -> None:
        seq_i = 0
        try:
            while not self._stop_evt.is_set():
                ok, item = self._get_interruptible(self._zstd_q)
                if not ok or item is None:
                    break
                blk, ent, k_val = item
                try:
                    meta = _prepare_entry(blk, ent, k_val, self.index)
                    init_w = _STAGGERED_INIT_WINDOWS[seq_i & 3]
                    seq_i += 1
                    stream = _ActiveSlotStream(meta=meta, entry=ent, window_frames=init_w)
                except ValueError:
                    continue
                if not self._put_interruptible(self._ready_q, ("OK", stream)):
                    break
        except BaseException as ex:
            self._put_interruptible(self._ready_q, ("ERROR", f"Assembly thread failed: {type(ex).__name__}: {ex}"))

    def pop_stream(self) -> _ActiveSlotStream:
        tag, payload = self._ready_q.get()
        if tag == "ERROR":
            raise RuntimeError(payload)
        return payload

    def close(self) -> None:
        self._stop_evt.set()
        for q in (self._zstd_q, self._ready_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break


# ---------------------------------------------------------------------------
# Persistent Multi-Slot Chronological Match Slicer (`SlotTBPTTGenerator`)
# ---------------------------------------------------------------------------


class SlotTBPTTGenerator:
    """
    Pure-NumPy stateful generator maintaining `batch_size` persistent chronological match slots.
    - When `async_preload=True` (used in background worker processes), Zstd C++ decompression and
      `build_match_tbptt_stream` run ahead in `_AsyncTrajectoryPreloader` threads so slot transitions
      take ~0.01 ms instead of 397 ms!
    - When `async_preload=False` (default for deterministic fixed validation streams), executes
      synchronously in exact deterministic order.
    """

    def __init__(
        self,
        index: ShardCorpusIndex,
        *,
        batch_size: int,
        seq_len: int = 256,
        seed: int = 2026,
        worker_id: int = 0,
        fixed_K: int | None = None,
        async_preload: bool = False,
        preload_depth: int = 4,
    ) -> None:
        self.index = index
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.worker_id = int(worker_id)
        self.fixed_K = fixed_K
        self.layout = TBPTTBufferLayout.build(self.batch_size, self.seq_len)
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.index.stage, self.worker_id]))
        self._slots: list[_ActiveSlotStream | None] = [None] * self.batch_size
        self._force_reset_next_t0: bool = True
        self.matches_opened: int = 0
        self._preloader: _AsyncTrajectoryPreloader | None = (
            _AsyncTrajectoryPreloader(
                index,
                rng=self.rng,
                fixed_K=fixed_K,
                zstd_queue_size=preload_depth,
                ready_queue_size=preload_depth,
            )
            if async_preload
            else None
        )

    def force_sync_reset_on_next_chunk(self) -> None:
        """Force `reset_mask[:, 0] = True` on the next emitted chunk (used on step-0 / checkpoint resume)."""
        self._force_reset_next_t0 = True

    def _open_next_stream(self) -> _ActiveSlotStream:
        if self._preloader is not None:
            st = self._preloader.pop_stream()
            self.matches_opened += 1
            return st

        n_entries = len(self.index)
        for _ in range(32):
            idx_i = int(self.rng.choice(n_entries, p=self.index.probs))
            ent = self.index.entries[idx_i]
            k_val = (
                int(self.fixed_K)
                if self.fixed_K is not None
                else int(self.rng.choice(K_CHOICES_VNEXT, p=K_PROBS_VNEXT))
            )
            try:
                blk, _ = load_vnext_shard_zst(ent.shard_path)
                meta = _prepare_entry(blk, ent, k_val, self.index)
                init_w = _STAGGERED_INIT_WINDOWS[self.matches_opened & 3]
                self.matches_opened += 1
                return _ActiveSlotStream(meta=meta, entry=ent, window_frames=init_w)
            except ValueError:
                continue
        raise RuntimeError(f"Failed to load a playable stage={self.index.stage} trajectory after 32 attempts")

    def fill_buffer_slice(
        self,
        out_buf: np.ndarray,
        target_layout: TBPTTBufferLayout,
        b_start: int,
        b_end: int,
    ) -> None:
        """
        Write this generator's `batch_size == (b_end - b_start)` slots DIRECTLY into disjoint rows
        `[b_start:b_end]` of a global `[B_total, T, ...]` SharedMemory buffer (`0` main-process gather copy!).
        """
        assert (b_end - b_start) == self.batch_size
        x_views, t_views = tbptt_buffer_views(out_buf, target_layout)
        T = self.seq_len

        for local_b in range(self.batch_size):
            global_b = b_start + local_b
            pos = 0
            while pos < T:
                st = self._slots[local_b]
                if st is None or st.cursor >= st.length:
                    st = self._open_next_stream()
                    self._slots[local_b] = st
                st.ensure_window()
                take = min(T - pos, st.win_end - st.cursor)
                c0, c1 = st.cursor, st.cursor + take
                w0, w1 = c0 - st.win_start, c1 - st.win_start
                p1 = pos + take
                for k, dst_arr in x_views.items():
                    dst_arr[global_b, pos:p1] = st.win_xb[k][w0:w1]
                for k, dst_arr in t_views.items():
                    dst_arr[global_b, pos:p1] = st.meta.targets[k][c0:c1]
                st.cursor = c1
                pos = p1

        if self._force_reset_next_t0:
            t_views["reset_mask"][b_start:b_end, 0] = True
            t_views["round_reset_mask"][b_start:b_end, 0] = False
            self._force_reset_next_t0 = False

    def fill_buffer(self, out_buf: np.ndarray) -> None:
        """Fill local `[batch_size, seq_len]` `uint8` buffer `out_buf`."""
        self.fill_buffer_slice(out_buf, self.layout, 0, self.batch_size)

    def next_batch(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        buf = alloc_tbptt_buffer(self.layout)
        self.fill_buffer(buf)
        return tbptt_buffer_views(buf, self.layout)

    def close(self) -> None:
        if self._preloader is not None:
            self._preloader.close()


# ---------------------------------------------------------------------------
# Subprocess + Global Zero-Copy SharedMemory Ring Prefetcher (`0` PyTorch)
# ---------------------------------------------------------------------------


def _run_tbptt_worker_stdio() -> int:
    """
    Isolated pure-NumPy worker entrypoint (`python -B -m suika_vnext.data.tbptt_loader`).
    Runs at `BELOW_NORMAL_PRIORITY_CLASS` on Windows so foreground gaming never drops a frame.
    """
    set_current_process_below_normal_priority()
    shms: list[shared_memory.SharedMemory] = []
    gen: SlotTBPTTGenerator | None = None
    try:
        assert "torch" not in sys.modules, "PyTorch must NEVER be imported inside TBPTT data workers!"
        init_line = sys.stdin.readline()
        if not init_line:
            return 0
        cfg = json.loads(init_line)

        idx_shm = shared_memory.SharedMemory(name=cfg["idx_shm_name"])
        try:
            raw_entries = json.loads(bytes(idx_shm.buf[: int(cfg["idx_shm_len"])]).decode("utf-8"))
        finally:
            idx_shm.close()

        entries = tuple(
            PerspectiveEntry(
                shard_path=str(r[0]),
                match_id=str(r[1]),
                side=int(r[2]),
                opp_char=int(r[3]),
                weight=float(r[4]),
                window=tuple(r[5]) if len(r) > 5 and r[5] is not None else None,
                wake_cast=tuple(r[6]) if len(r) > 6 and r[6] is not None else None,
            )
            for r in raw_entries
        )
        raw_w = np.array([e.weight for e in entries], dtype=np.float64)
        imp_w = bool(cfg["importance_sample_weights"])
        probs = (raw_w / raw_w.sum()) if imp_w else np.full(len(entries), 1.0 / len(entries), dtype=np.float64)

        idx_obj = object.__new__(ShardCorpusIndex)
        idx_obj.split = str(cfg["split"])
        idx_obj.stage = int(cfg["stage"])
        idx_obj.importance_sample_weights = imp_w
        idx_obj.entries = entries
        idx_obj.probs = probs

        w_batch = int(cfg["worker_batch_size"])
        global_batch = int(cfg["global_batch_size"])
        seq_len = int(cfg["seq_len"])
        b_start = int(cfg["b_start"])
        b_end = b_start + w_batch
        global_layout = TBPTTBufferLayout.build(global_batch, seq_len)

        gen = SlotTBPTTGenerator(
            idx_obj,
            batch_size=w_batch,
            seq_len=seq_len,
            seed=int(cfg["seed"]),
            worker_id=int(cfg["worker_id"]),
            fixed_K=cfg["fixed_K"],
            async_preload=True,
            preload_depth=int(cfg.get("preload_depth", 4)),
        )
        shms = [shared_memory.SharedMemory(name=nm) for nm in cfg["global_shm_names"]]
        assert "torch" not in sys.modules, "PyTorch leaked into worker during init!"

        sys.stdout.write(json.dumps({"ok": True, "ready": True, "torch_loaded": ("torch" in sys.modules)}) + "\n")
        sys.stdout.flush()

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            cmd = json.loads(line)
            if cmd.get("cmd") == "stop":
                break
            ring_slot = int(cmd["slot"])
            if bool(cmd.get("reset", False)):
                gen.force_sync_reset_on_next_chunk()
            shm_arr = np.ndarray((global_layout.total_bytes,), dtype=np.uint8, buffer=shms[ring_slot].buf)
            gen.fill_buffer_slice(shm_arr, global_layout, b_start, b_end)
            sys.stdout.write(
                json.dumps({"ok": True, "slot": ring_slot, "matches": gen.matches_opened}) + "\n"
            )
            sys.stdout.flush()
        return 0
    except BaseException as ex:
        try:
            sys.stdout.write(json.dumps({"ok": False, "error": f"{type(ex).__name__}: {ex}"}) + "\n")
            sys.stdout.flush()
        except Exception:
            pass
        return 1
    finally:
        if gen is not None:
            gen.close()
        for s in shms:
            try:
                s.close()
            except Exception:
                pass


class StatefulTBPTTPrefetcher:
    """
    Global Zero-Copy SharedMemory Ring Stateful TBPTT Producer.

    - Allocates `ring_slots` GLOBAL `[B, T, ...]` SharedMemory buffers (`_global_shms[0 .. ring_slots - 1]`).
    - Each isolated pure-NumPy worker subprocess (`BELOW_NORMAL_PRIORITY_CLASS`) runs internal background
      Zstd C++ decompression + trajectory assembly threads AND writes its disjoint `[b0:b1]` slice directly
      into `_global_shms[ring_slot]`, requiring ZERO gather copy in the trainer!
    - Exposes zero-copy `acquire_ring_views() -> (ring_slot, x_views, t_views)` + `release_ring_slot(ring_slot)`
      for direct DMA into persistent pinned host buffers (`AsyncGPUDoubleBufferPrefetcher`), as well as
      `next_batch()` for standalone callers.
    """

    def __init__(
        self,
        index: ShardCorpusIndex,
        *,
        batch_size: int = 64,
        seq_len: int = 256,
        num_workers: int = 8,
        ring_slots: int = 3,
        preload_depth: int = 4,
        seed: int = 2026,
        fixed_K: int | None = None,
    ) -> None:
        if batch_size <= 0 or seq_len <= 0:
            raise ValueError(f"Invalid batch_size={batch_size} or seq_len={seq_len}")
        self.index = index
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.num_workers = max(0, int(num_workers))
        self.ring_slots = max(2, int(ring_slots))
        self.preload_depth = max(2, int(preload_depth))
        self.seed = int(seed)
        self.fixed_K = fixed_K
        self.full_layout = TBPTTBufferLayout.build(self.batch_size, self.seq_len)
        self._closed = False
        self._pending_sync_reset = True

        if self.num_workers == 0:
            self._inproc_gen: SlotTBPTTGenerator | None = SlotTBPTTGenerator(
                index,
                batch_size=self.batch_size,
                seq_len=self.seq_len,
                seed=self.seed,
                worker_id=0,
                fixed_K=self.fixed_K,
                async_preload=False,
            )
            self._procs: list[subprocess.Popen[str]] = []
            self._global_shms: list[shared_memory.SharedMemory] = []
            return

        if self.batch_size % self.num_workers != 0:
            raise ValueError(
                f"batch_size={self.batch_size} must be divisible by num_workers={self.num_workers} "
                f"for persistent slot sharding"
            )

        self._inproc_gen = None
        w_batch = self.batch_size // self.num_workers
        self._procs = []
        self._global_shms = []

        idx_bytes = json.dumps(
            [[e.shard_path, e.match_id, e.side, e.opp_char, e.weight, e.window, e.wake_cast]
             for e in self.index.entries],
            ensure_ascii=False,
        ).encode("utf-8")
        idx_shm = shared_memory.SharedMemory(create=True, size=max(64, len(idx_bytes)))
        idx_shm.buf[: len(idx_bytes)] = idx_bytes

        env = dict(os.environ)
        py_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{py_path}" if py_path else str(REPO_ROOT)
        # Prevent each pure-NumPy/PyArrow worker subprocess from reserving 16-thread OpenBLAS + mimalloc arenas
        # (~450 MB virtual commit charge per worker x 16 workers = >7 GB Windows pagefile commit!).
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
        eff_preload = max(1, min(self.preload_depth, w_batch))

        try:
            self._global_shms = [
                shared_memory.SharedMemory(create=True, size=self.full_layout.total_bytes)
                for _ in range(self.ring_slots)
            ]
            global_names = [s.name for s in self._global_shms]

            for w_id in range(self.num_workers):
                proc = subprocess.Popen(
                    [sys.executable, "-B", "-m", "suika_vnext.data.tbptt_loader"],
                    cwd=str(REPO_ROOT),
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    bufsize=1,
                )
                self._procs.append(proc)
                assert proc.stdin is not None and proc.stdout is not None

                init_msg = {
                    "worker_id": w_id,
                    "idx_shm_name": idx_shm.name,
                    "idx_shm_len": len(idx_bytes),
                    "split": self.index.split,
                    "stage": self.index.stage,
                    "importance_sample_weights": self.index.importance_sample_weights,
                    "worker_batch_size": w_batch,
                    "global_batch_size": self.batch_size,
                    "b_start": w_id * w_batch,
                    "seq_len": self.seq_len,
                    "seed": self.seed,
                    "fixed_K": self.fixed_K,
                    "preload_depth": eff_preload,
                    "global_shm_names": global_names,
                }
                proc.stdin.write(json.dumps(init_msg) + "\n")
                proc.stdin.flush()

                ready_line = proc.stdout.readline()
                if not ready_line:
                    err_txt = proc.stderr.read() if proc.stderr is not None else ""
                    raise RuntimeError(f"TBPTT worker {w_id} exited during boot: {err_txt.strip()}")
                ready_obj = json.loads(ready_line)
                if not ready_obj.get("ok") or ready_obj.get("torch_loaded"):
                    raise RuntimeError(f"TBPTT worker {w_id} failed boot check: {ready_obj}")

            # Enqueue all `ring_slots` global ring slots across all workers in lockstep order `0 .. ring_slots - 1`
            for r_idx in range(self.ring_slots):
                cmd_str = json.dumps({"slot": r_idx, "reset": (r_idx == 0)}) + "\n"
                for proc in self._procs:
                    assert proc.stdin is not None
                    proc.stdin.write(cmd_str)
            for proc in self._procs:
                assert proc.stdin is not None
                proc.stdin.flush()

            self._pending_sync_reset = False
        except Exception:
            self.close()
            raise
        finally:
            try:
                idx_shm.close()
                idx_shm.unlink()
            except Exception:
                pass

    def acquire_ring_views(self) -> tuple[int, dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Wait until all `num_workers` workers finish their disjoint slice of the next global SharedMemory
        ring slot and return zero-copy `(ring_slot, x_views, t_views)` directly over `_global_shms[ring_slot]`.
        Caller MUST call `release_ring_slot(ring_slot)` once done reading the views!
        """
        if self._closed:
            raise RuntimeError("StatefulTBPTTPrefetcher is already closed")

        if self._inproc_gen is not None:
            if self._pending_sync_reset:
                self._inproc_gen.force_sync_reset_on_next_chunk()
                self._pending_sync_reset = False
            x_np, t_np = self._inproc_gen.next_batch()
            return -1, x_np, t_np

        expected_slot: int | None = None
        for w_id, proc in enumerate(self._procs):
            assert proc.stdout is not None
            line = proc.stdout.readline()
            if not line:
                err_txt = proc.stderr.read() if proc.stderr is not None else ""
                self.close()
                raise RuntimeError(f"TBPTT worker {w_id} terminated unexpectedly: {err_txt.strip()}")
            msg = json.loads(line)
            if not msg.get("ok"):
                self.close()
                raise RuntimeError(f"TBPTT worker {w_id} error: {msg.get('error')}")
            slot_i = int(msg["slot"])
            if expected_slot is None:
                expected_slot = slot_i
            elif slot_i != expected_slot:
                self.close()
                raise RuntimeError(f"Ring slot desync: worker 0={expected_slot}, worker {w_id}={slot_i}")

        assert expected_slot is not None
        shm_arr = np.ndarray(
            (self.full_layout.total_bytes,),
            dtype=np.uint8,
            buffer=self._global_shms[expected_slot].buf,
        )
        x_views, t_views = tbptt_buffer_views(shm_arr, self.full_layout)
        if self._pending_sync_reset:
            t_views["reset_mask"][:, 0] = True
            t_views["round_reset_mask"][:, 0] = False
            self._pending_sync_reset = False
        return expected_slot, x_views, t_views

    def release_ring_slot(self, ring_slot: int) -> None:
        """Return `ring_slot` to all background workers so they immediately start filling the next batch."""
        if self._closed or ring_slot < 0:
            return
        cmd_str = json.dumps({"slot": int(ring_slot), "reset": False}) + "\n"
        for proc in self._procs:
            if proc.stdin is not None:
                proc.stdin.write(cmd_str)
                proc.stdin.flush()

    def next_batch(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Standalone convenience wrapper returning an owned copy of the next `[B, T, ...]` batch."""
        ring_slot, x_views, t_views = self.acquire_ring_views()
        if ring_slot < 0:
            return x_views, t_views
        try:
            out_buf = np.array(
                np.ndarray(
                    (self.full_layout.total_bytes,),
                    dtype=np.uint8,
                    buffer=self._global_shms[ring_slot].buf,
                ),
                copy=True,
            )
        finally:
            self.release_ring_slot(ring_slot)
        return tbptt_buffer_views(out_buf, self.full_layout)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._inproc_gen is not None:
            self._inproc_gen.close()
        for proc in getattr(self, "_procs", []):
            try:
                if proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
        for proc in getattr(self, "_procs", []):
            try:
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            for pipe in (proc.stdout, proc.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except Exception:
                    pass
        for s in getattr(self, "_global_shms", []):
            try:
                s.close()
            except Exception:
                pass
            try:
                s.unlink()
            except Exception:
                pass

    def __enter__(self) -> StatefulTBPTTPrefetcher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


if __name__ == "__main__":
    raise SystemExit(_run_tbptt_worker_stdio())
