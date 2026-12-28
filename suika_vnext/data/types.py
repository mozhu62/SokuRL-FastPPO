"""Core shard constants, read-only reference-path mount, and `InMemoryMatchBlock` container."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

SHARD_MAGIC = b"SVNXZST1"
BELOW_NORMAL_PRIORITY = 0x4000
ABOVE_NORMAL_PRIORITY = 0x8000
READONLY_DATS = ("th123a.dat", "th123b.dat", "th123c.dat")
BULLET_EDGES = (5, 12, 20)
K_CHOICES_VNEXT = np.array([0, 1, 2, 3, 4], dtype=np.int64)
K_PROBS_VNEXT = np.array([0.40, 0.08, 0.42, 0.07, 0.03], dtype=np.float64)


def ensure_soku_ref_path(
    ref_python: Path | None = None,
    pycache_dir: Path | None = None,
) -> None:
    """外部协议适配器由用户单独提供，延迟到采集或实机对战时检查。"""
    from importlib.util import find_spec
    ref_python = ref_python or Path(os.environ.get("SOKU_AI_PYTHON_DIR", REPO_ROOT/"external/python"))
    pycache_dir = pycache_dir or REPO_ROOT/"build/pycache"
    if not sys.dont_write_bytecode:
        pycache_dir.mkdir(parents=True, exist_ok=True)
        sys.pycache_prefix = str(pycache_dir)
        os.environ["PYTHONPYCACHEPREFIX"] = str(pycache_dir)
    ref_str = str(ref_python)
    if ref_str not in sys.path:
        sys.path.insert(0, ref_str)

    if "soku_ai" not in sys.modules and find_spec("soku_ai") is None:
        raise ImportError("请设置 SOKU_AI_PYTHON_DIR，指向包含 soku_ai 子目录的 Python 目录。")

def _wrap_u16(v: int) -> int:
    return int(v) & 0xFFFF


def _wrap_i16(v: int) -> int:
    return ((int(v) + 32768) & 0xFFFF) - 32768


def _wrap_i8(v: int) -> int:
    return ((int(v) + 128) & 0xFF) - 128


class InMemoryMatchBlock:
    """Single-match adapter compatible with vectorized `soku_ai` helpers and `assemble_vnext`."""

    def __init__(
        self,
        cache: SimpleNamespace,
        x: SimpleNamespace,
        n_frames: int,
        labels_by_side: dict[int, dict[str, np.ndarray]] | None = None,
        meta: dict[str, Any] | None = None,
    ):
        self.root = ""
        self.cache = cache
        self.x = x
        self.n_frames = int(n_frames)
        self.matches = [{"frame_start": 0, "frame_end": int(n_frames)}]
        self.match_start = np.array([0], dtype=np.int64)
        self.match_end = np.array([int(n_frames)], dtype=np.int64)
        self.labels_by_side = labels_by_side or {}
        self.meta: dict[str, Any] = dict(meta) if meta is not None else {}
        # Bypass legacy 13D `habit` cumsum in `assemble_v13.assemble` (Suika V-Next excises `habit`)
        self._habit_store = np.broadcast_to(np.zeros((1, 1, 12), dtype=np.uint16), (int(n_frames), 2, 12))

    def match_of(self, g: Any) -> np.ndarray:
        return np.zeros_like(np.asarray(g, dtype=np.int64))


def block_perspective_weight(block: InMemoryMatchBlock, side: int, stage: int = 1) -> float | None:
    """
    Return the Stage 1 / Stage 2 player-dominance weight for `(block, side)`,
    or `None` if `side` is not admitted for `stage` (e.g. `stage == 2` on a Stage-1-only match).
    """
    side_i = int(side)
    if side_i not in block.labels_by_side:
        return None
    meta = getattr(block, "meta", None) or {}
    if not meta:
        return 1.0
    st_i = int(stage)
    sides_key = "stage2_sides" if st_i == 2 else "stage1_sides"
    weights_key = "s2_player_weights" if st_i == 2 else "s1_player_weights"
    if sides_key in meta:
        admitted = [int(s) for s in meta[sides_key]]
        if side_i not in admitted:
            return None
    w_map = meta.get(weights_key)
    if isinstance(w_map, dict):
        if str(side_i) in w_map:
            return float(w_map[str(side_i)])
        if side_i in w_map:
            return float(w_map[side_i])
    return 1.0
