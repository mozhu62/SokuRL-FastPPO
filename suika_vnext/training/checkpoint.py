"""
Atomic Crash-Safe Checkpointing & Schema Verification for Suika V-Next Training.

Combines `yidhar_v13/.../bc_v13.py` atomic `tmp -> os.replace` checkpoint persistence with
`soku_bc/checkpoint.py` strict structural schema validation and FP32 master-weight assertions.
"""
from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from ..config import SuikaVNextConfig
from ..model import SuikaPolicyVNext

CKPT_ALGORITHM = "suika_vnext_bc"
CKPT_ALGORITHM_PPO = "suika_vnext_ppo"
ALLOWED_CKPT_ALGORITHMS: frozenset[str] = frozenset({CKPT_ALGORITHM, CKPT_ALGORITHM_PPO})
CKPT_ARCH_VERSION = "suika_griffin_v1"

_STRUCTURAL_CFG_KEYS: tuple[str, ...] = (
    "d_model",
    "trunk_ff",
    "temp_ff",
    "local_window",
    "local_q_heads",
    "local_kv_heads",
    "local_rope_base",
    "rglru_c",
    "drop_keyhold",
)

_REQUIRED_CKPT_KEYS: frozenset[str] = frozenset(
    {
        "algorithm",
        "arch_version",
        "model_cfg",
        "model",
        "optimizer",
        "step",
        "stage",
        "frames_seen",
        "best_val_nll",
        "train_cfg",
        "rng_cpu",
    }
)


def save_bc_checkpoint(
    path: Path | str,
    net: SuikaPolicyVNext,
    opt: torch.optim.Optimizer,
    *,
    step: int,
    stage: int,
    frames_seen: int,
    best_val_nll: float,
    train_cfg: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Validate finite FP32 master weights and write an atomic `.pt` checkpoint via `tmp -> os.replace`.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    for name, p in net.named_parameters():
        if p.dtype != torch.float32:
            raise TypeError(f"Refusing to save non-FP32 master parameter {name!r} (dtype={p.dtype})")
        if not bool(torch.isfinite(p).all()):
            raise RuntimeError(f"Refusing to save non-finite parameter {name!r} at step={step}!")

    payload: Dict[str, Any] = {
        "algorithm": CKPT_ALGORITHM,
        "arch_version": CKPT_ARCH_VERSION,
        "model_cfg": asdict(net.cfg),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "optimizer": opt.state_dict(),
        "step": int(step),
        "stage": int(stage),
        "frames_seen": int(frames_seen),
        "best_val_nll": float(best_val_nll),
        "train_cfg": dict(train_cfg),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if extra:
        payload["extra"] = dict(extra)

    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst)
    return dst


def load_bc_checkpoint(
    path: Path | str,
    *,
    map_location: str | torch.device = "cpu",
    expected_cfg: Optional[SuikaVNextConfig] = None,
) -> Dict[str, Any]:
    """Load and schema-validate a `suika_vnext_bc` checkpoint."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"BC checkpoint not found: {src}")

    pkg = torch.load(src, map_location=map_location, weights_only=False)
    if not isinstance(pkg, dict):
        raise ValueError(f"Invalid checkpoint container in {src}: expected dict, got {type(pkg).__name__}")
    if pkg.get("algorithm") not in ALLOWED_CKPT_ALGORITHMS or pkg.get("arch_version") != CKPT_ARCH_VERSION:
        raise ValueError(
            f"Incompatible checkpoint header in {src}: "
            f"algorithm={pkg.get('algorithm')!r}, arch_version={pkg.get('arch_version')!r}"
        )
    missing = _REQUIRED_CKPT_KEYS - pkg.keys()
    if missing:
        raise ValueError(f"Checkpoint {src} missing required keys: {sorted(missing)}")

    if expected_cfg is not None:
        exp_d = asdict(expected_cfg)
        got_d = pkg["model_cfg"]
        for k in _STRUCTURAL_CFG_KEYS:
            if got_d.get(k) != exp_d.get(k):
                raise ValueError(
                    f"Checkpoint {src} model_cfg[{k!r}]={got_d.get(k)!r} != expected {exp_d.get(k)!r}"
                )
    return pkg


def restore_bc_resume_state(
    ckpt: Dict[str, Any],
    net: SuikaPolicyVNext,
    opt: torch.optim.Optimizer,
    *,
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Restore model weights, AdamW optimizer state, RNG state, and step counters for same-stage resume."""
    net.load_state_dict(ckpt["model"], strict=True)
    opt.load_state_dict(ckpt["optimizer"])
    if restore_rng:
        rng_cpu = ckpt.get("rng_cpu")
        if isinstance(rng_cpu, torch.Tensor):
            torch.set_rng_state(rng_cpu.cpu().to(torch.uint8))
        rng_cuda = ckpt.get("rng_cuda")
        if torch.cuda.is_available() and isinstance(rng_cuda, list) and len(rng_cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([t.cpu().to(torch.uint8) for t in rng_cuda])
    return {
        "step": int(ckpt["step"]),
        "stage": int(ckpt["stage"]),
        "frames_seen": int(ckpt["frames_seen"]),
        "best_val_nll": float(ckpt["best_val_nll"]),
    }


def init_policy_weights_from_checkpoint(
    path: Path | str,
    net: SuikaPolicyVNext,
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Initialize ONLY `net` weights from an earlier stage checkpoint (e.g. Stage-1 `best.pt` -> Stage-2 fine-tuning,
    or Stage-2 `best.pt` -> Phase-3 Online PPO), leaving optimizer state and step counters fresh.
    """
    pkg = load_bc_checkpoint(path, map_location="cpu", expected_cfg=net.cfg)
    net.load_state_dict(pkg["model"], strict=strict)
    return {
        "init_from": str(path),
        "source_stage": int(pkg["stage"]),
        "source_step": int(pkg["step"]),
        "source_best_val_nll": float(pkg["best_val_nll"]),
    }
