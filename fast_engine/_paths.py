"""Portable path & sys.path bootstrap for SokuRL-FastPPO fast_engine scripts."""
from __future__ import annotations

import os
import sys
from pathlib import Path

FAST_ENGINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = FAST_ENGINE_DIR.parent
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
PACKAGES_DIR = REPO_ROOT / "packages"
CONFIGS_DIR = REPO_ROOT / "configs"


def ensure_repo_sys_path() -> None:
    """Ensure fast_engine and local packages/* are importable without pip install -e."""
    candidates = [
        FAST_ENGINE_DIR,
        PACKAGES_DIR / "soku_ppo",
        PACKAGES_DIR / "soku_iql",
        PACKAGES_DIR / "soku_ai",
        PACKAGES_DIR / "soku_cql",
    ]
    for p in reversed(candidates):
        s = str(p)
        if p.exists() and s not in sys.path:
            sys.path.insert(0, s)


def get_game_exe(default: str = "") -> Path:
    env_val = os.environ.get("SOKU_GAME_EXE", "").strip()
    if env_val:
        return Path(env_val)
    return Path(default) if default else Path(r"C:\Games\th123\th123.exe")


def get_fast_game_dir(default: str = r"C:\FXTZ_FAST_GAME") -> Path:
    return Path(os.environ.get("SOKU_FAST_GAME_DIR", default).strip() or default)


def get_godai_pack_dir() -> Path:
    env_val = os.environ.get("SOKU_GODAI_PACK_DIR", "").strip()
    if env_val:
        return Path(env_val)
    return FAST_ENGINE_DIR / "godai_pack"
