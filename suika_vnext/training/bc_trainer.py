"""
Two-Stage Curriculum Stateful TBPTT Behavioral Cloning Engine for Suika V-Next.

Refactored from `yidhar_v13/.../bc_v13.py` (`_train`, `lr_at`, window-batched device->host telemetry)
and upgraded to `SuikaPolicyVNext`'s engineering standards (`SOFTWARE_ARCHITECTURE.md`):
  1. Full-Match Chronological Stateful TBPTT (`StatefulTBPTTPrefetcher`, `T = 256`, `burnin = 0`):
     carries `LiveStateVNext(rglru_h, kv_cache, key_keep_tail)` across steps on all `B` persistent slots.
  2. Zero Per-Step GPU->CPU Sync: runs `compute_bc_loss(..., sync_metrics=False, return_state=True)` under
     BF16 `autocast` with FP32 master weights (`build_adamw`) and reads scalar telemetry to CPU ONLY once
     every `log_every` steps.
  3. Fixed Deterministic Validation Stream (`evaluate_bc_validation`): every validation checkpoint is
     scored on the exact same held-out multi-round validation trajectories (`best.pt` + optional
     post-stage prior-calibrated `best_calibrated.pt`).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from ..config import AUX_WEIGHTS, SuikaVNextConfig
from ..data.tbptt_loader import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SHARDS_ROOT,
    ShardCorpusIndex,
    SlotTBPTTGenerator,
    StatefulTBPTTPrefetcher,
    set_current_process_below_normal_priority,
)
from ..losses import compute_bc_loss
from ..model import LiveStateVNext, SuikaPolicyVNext
from ..optim import build_adamw
from .calibration import calibrate_policy_priors
from .checkpoint import (
    init_policy_weights_from_checkpoint,
    load_bc_checkpoint,
    restore_bc_resume_state,
    save_bc_checkpoint,
)
from .gpu_prefetch import AsyncGPUDoubleBufferPrefetcher
from .metrics import evaluate_bc_validation


def cosine_lr_at(
    step: int,
    total_steps: int,
    base_lr: float = 3e-4,
    final_lr: float = 3e-5,
    warmup_steps: int = 1000,
) -> float:
    """Linear warmup over `[0 .. warmup_steps - 1]` followed by cosine decay to `final_lr`."""
    w = max(0, int(warmup_steps))
    if w > 0 and step < w:
        return float(base_lr) * float(step + 1) / float(w)
    denom = max(1, int(total_steps) - w)
    prog = min(1.0, max(0.0, float(step - w) / float(denom)))
    return float(final_lr) + 0.5 * (float(base_lr) - float(final_lr)) * (1.0 + math.cos(math.pi * prog))


def resolve_device_and_bf16(device_arg: str, bf16_arg: str) -> tuple[torch.device, bool]:
    if device_arg == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_arg)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA/ROCm device, but torch.cuda.is_available() is False")
    if bf16_arg == "auto":
        use_bf16 = dev.type == "cuda"
    elif bf16_arg == "on":
        use_bf16 = dev.type == "cuda"
    elif bf16_arg == "off":
        use_bf16 = False
    else:
        raise ValueError(f"bf16 must be 'auto', 'on', or 'off', got {bf16_arg!r}")
    return dev, use_bf16


def batch_to_device(
    x_np: dict[str, np.ndarray],
    t_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    pin_memory: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    def _to(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if pin_memory and device.type == "cuda":
            t = t.pin_memory()
            return t.to(device, non_blocking=True)
        return t.to(device)

    return ({k: _to(v) for k, v in x_np.items()}, {k: _to(v) for k, v in t_np.items()})


@dataclass
class BCTrainConfig:
    """Complete configuration for a Stage-1, Stage-2, or S4 (Apex S4) Stateful TBPTT BC run."""

    stage: int = 1
    out_dir: str = r"runs/bc_stage1"
    manifest_path: str = str(DEFAULT_MANIFEST_PATH)
    shards_root: str = str(DEFAULT_SHARDS_ROOT)
    train_shard_paths: Optional[tuple[str, ...]] = None
    val_shard_paths: Optional[tuple[str, ...]] = None
    min_suika_elo: Optional[float] = None
    min_opp_elo: Optional[float] = None
    player_cap: int = 0
    max_train_perspectives: int = 0
    max_val_perspectives: int = 0

    batch_size: int = 32
    seq_len: int = 256
    total_steps: int = 40000

    lr: float = 3e-4
    lr_final: float = 3e-5
    warmup_steps: int = 1000
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    film_stem_lr_mult: float = 1.0

    extra_dropout_p: float = 0.25
    card_pos_weight: float = 1.0
    onset_dir_weight: float = 1.0

    num_workers: int = 8
    ring_slots: int = 4
    preload_depth: int = 4
    gpu_double_buffers: int = 2
    qos: str = "max"           # "max" (100% saturation) or "gaming" (BELOW_NORMAL + gentle WDDM yield)
    gpu_yield_ms: float = 0.0  # Optional sleep in ms after opt.step() so foreground 3D/2D games never drop VSync frames
    val_batch_size: int = 32
    val_steps: int = 16
    val_every: int = 500
    log_every: int = 20
    save_minutes: float = 10.0
    snapshot_every: int = 5000

    device: str = "auto"
    bf16: str = "auto"
    seed: int = 2026
    threads: int = 4
    resume: bool = True
    init_from: Optional[str] = None
    calibrate_at_end: bool = True

    @classmethod
    def stage1_preset(cls, out_dir: str | Path, **overrides: Any) -> BCTrainConfig:
        base = dict(
            stage=1,
            out_dir=str(out_dir),
            total_steps=40000,
            lr=3e-4,
            lr_final=3e-5,
            warmup_steps=1500,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def stage2_preset(
        cls,
        out_dir: str | Path,
        *,
        init_from: str | Path,
        **overrides: Any,
    ) -> BCTrainConfig:
        base = dict(
            stage=2,
            out_dir=str(out_dir),
            init_from=str(init_from),
            total_steps=16000,
            lr=1e-4,
            lr_final=1e-5,
            warmup_steps=600,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def s4_preset(
        cls,
        out_dir: str | Path,
        *,
        init_from: str | Path,
        **overrides: Any,
    ) -> BCTrainConfig:
        """
        S4 Pure S4 (`对四`) Robust Pool Fine-Tuning (`suika_elo >= 2250`, `opp_elo >= 2150`, `player_cap = 600`).
        10,000 steps x (32 x 256) = 81.92M frames (~1.25 epochs over the 8,175 S4 train perspectives).
        """
        base = dict(
            stage=3,
            out_dir=str(out_dir),
            init_from=str(init_from),
            min_suika_elo=2250.0,
            min_opp_elo=2150.0,
            player_cap=600,
            total_steps=10000,
            lr=5e-5,
            lr_final=5e-6,
            warmup_steps=400,
            val_steps=32,
            val_every=250,
            snapshot_every=2500,
        )
        base.update(overrides)
        return cls(**base)


def _cap_index_entries(index: ShardCorpusIndex, max_n: int, seed: int) -> ShardCorpusIndex:
    if max_n <= 0 or len(index) <= max_n:
        return index
    rng = np.random.default_rng(seed)
    chosen = sorted(int(i) for i in rng.choice(len(index), size=max_n, replace=False))
    sub = object.__new__(ShardCorpusIndex)
    sub.split = index.split
    sub.stage = index.stage
    sub.min_suika_elo = index.min_suika_elo
    sub.min_opp_elo = index.min_opp_elo
    sub.player_cap = index.player_cap
    sub.importance_sample_weights = index.importance_sample_weights
    sub.entries = tuple(index.entries[i] for i in chosen)
    raw_w = np.array([e.weight for e in sub.entries], dtype=np.float64)
    sub.probs = (raw_w / raw_w.sum()) if sub.importance_sample_weights else np.full(len(sub.entries), 1.0 / len(sub.entries))
    return sub


def build_fixed_validation_stream(
    val_index: ShardCorpusIndex,
    *,
    val_batch_size: int,
    seq_len: int,
    val_steps: int,
    seed: int,
) -> list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]]:
    """
    Pre-assemble a deterministic held-out stateful validation stream of `val_steps` `[B_val, T]` chunks
    (covering both `K=0` local and `K=0..4` netplay mix via `K_PROBS_VNEXT`) so every checkpoint in a run
    is judged on the exact same trajectories with zero Monte-Carlo drift.
    """
    gen = SlotTBPTTGenerator(
        val_index,
        batch_size=val_batch_size,
        seq_len=seq_len,
        seed=seed + 9001,
        worker_id=0,
        fixed_K=None,
    )
    gen.force_sync_reset_on_next_chunk()
    return [gen.next_batch() for _ in range(max(1, int(val_steps)))]


def run_bc_training(
    cfg: BCTrainConfig,
    *,
    model_cfg: Optional[SuikaVNextConfig] = None,
) -> Dict[str, Any]:
    """Execute a complete Stage-1 or Stage-2 Stateful TBPTT BC run with crash-safe resume & calibration."""
    if cfg.qos not in ("max", "gaming"):
        raise ValueError(f"qos must be 'max' or 'gaming', got {cfg.qos!r}")
    if cfg.qos == "gaming":
        set_current_process_below_normal_priority()

    if cfg.threads > 0:
        torch.set_num_threads(int(cfg.threads))
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))

    device, use_bf16 = resolve_device_and_bf16(cfg.device, cfg.bf16)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Index Train & Val Shard Corpora
    t_idx0 = time.perf_counter()
    train_idx = ShardCorpusIndex(
        split="train",
        stage=cfg.stage,
        manifest_path=cfg.manifest_path,
        shards_root=cfg.shards_root,
        shard_paths=cfg.train_shard_paths,
        importance_sample_weights=True,
        min_suika_elo=cfg.min_suika_elo,
        min_opp_elo=cfg.min_opp_elo,
        player_cap=cfg.player_cap,
    )
    val_idx = ShardCorpusIndex(
        split="val",
        stage=cfg.stage,
        manifest_path=cfg.manifest_path,
        shards_root=cfg.shards_root,
        shard_paths=cfg.val_shard_paths,
        importance_sample_weights=False,
        min_suika_elo=cfg.min_suika_elo,
        min_opp_elo=cfg.min_opp_elo,
        player_cap=0,
    )
    train_idx = _cap_index_entries(train_idx, cfg.max_train_perspectives, cfg.seed + 11)
    val_idx = _cap_index_entries(val_idx, cfg.max_val_perspectives, cfg.seed + 29)
    idx_sec = time.perf_counter() - t_idx0

    # 2. Build FP32-master Model & Decoupled AdamW Optimizer
    m_cfg = model_cfg if model_cfg is not None else SuikaVNextConfig()
    net = SuikaPolicyVNext(m_cfg).to(device=device, dtype=torch.float32)
    opt = build_adamw(
        net,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        film_stem_lr_mult=cfg.film_stem_lr_mult,
    )

    # 3. Resume or Initialize from Prior Stage
    step = 0
    frames_seen = 0
    best_val_nll = float("inf")
    init_meta: Dict[str, Any] = {"mode": "scratch"}
    latest_ckpt = out_dir / "latest.pt"
    best_ckpt = out_dir / "best.pt"

    if cfg.resume and latest_ckpt.is_file():
        pkg = load_bc_checkpoint(latest_ckpt, map_location="cpu", expected_cfg=m_cfg)
        if int(pkg["stage"]) != int(cfg.stage):
            raise ValueError(
                f"Refusing to --resume stage={cfg.stage} from {latest_ckpt} with stage={pkg['stage']}; "
                f"use a new out_dir with --init-from instead."
            )
        restored = restore_bc_resume_state(pkg, net, opt, restore_rng=True)
        step = restored["step"]
        frames_seen = restored["frames_seen"]
        best_val_nll = restored["best_val_nll"]
        init_meta = {"mode": "resumed", "from": str(latest_ckpt), **restored}
    elif cfg.init_from:
        init_info = init_policy_weights_from_checkpoint(cfg.init_from, net, strict=True)
        init_meta = {"mode": "init_from", **init_info}

    run_header = {
        "stage": cfg.stage,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "use_bf16": use_bf16,
        "index_scan_sec": round(idx_sec, 3),
        "train_corpus": train_idx.summary(),
        "val_corpus": val_idx.summary(),
        "param_counts": net.count_params(),
        "init": init_meta,
        "train_cfg": asdict(cfg),
    }
    (out_dir / "config.json").write_text(json.dumps(run_header, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"event": "bc_engine_ready", **run_header}, ensure_ascii=False), flush=True)

    # 4. Pre-build fixed deterministic validation stream
    val_batches = build_fixed_validation_stream(
        val_idx,
        val_batch_size=cfg.val_batch_size,
        seq_len=cfg.seq_len,
        val_steps=cfg.val_steps,
        seed=cfg.seed,
    )

    # When fine-tuning from a prior stage (`step == 0 and cfg.init_from`), evaluate step-0 baseline NLL
    # on the target stage's held-out validation stream so `best.pt` is monotonically non-regressing!
    if step == 0 and cfg.init_from and best_val_nll == float("inf"):
        t_v0 = time.perf_counter()
        val_init = evaluate_bc_validation(net, val_batches, device=device, use_bf16=use_bf16)
        v0_sec = time.perf_counter() - t_v0
        best_val_nll = float(val_init["action_nll"])
        save_bc_checkpoint(
            best_ckpt,
            net,
            opt,
            step=0,
            stage=cfg.stage,
            frames_seen=0,
            best_val_nll=best_val_nll,
            train_cfg=asdict(cfg),
            extra={"val": val_init, "baseline_init": True},
        )
        print(
            json.dumps(
                {
                    "event": "bc_validation_init",
                    "stage": cfg.stage,
                    "step": 0,
                    "best_val_nll": round(best_val_nll, 5),
                    "val_sec": round(v0_sec, 2),
                    **val_init,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    if step >= cfg.total_steps:
        val_final = evaluate_bc_validation(net, val_batches, device=device, use_bf16=use_bf16)
        return {
            "status": "already_completed",
            "stage": cfg.stage,
            "step": step,
            "frames_seen": frames_seen,
            "best_val_nll": min(best_val_nll, float(val_final["action_nll"])),
            "final_val": val_final,
            "best_checkpoint": str(best_ckpt if best_ckpt.is_file() else latest_ckpt),
        }

    # 5. Launch Stateful TBPTT Training Loop (Zero Per-Step GPU->CPU Sync!)
    net.train()
    train_state: Optional[LiveStateVNext] = None
    tokens_per_step = int(cfg.batch_size) * int(cfg.seq_len)
    pin_mem = device.type == "cuda"

    metrics_path = out_dir / "metrics.jsonl"
    val_path = out_dir / "val_history.jsonl"
    last_val_report: Dict[str, Any] = {}

    # Seed data stream deterministically at `(cfg.seed + step * 7919)` on resume so resumed steps draw fresh trajectories
    stream_seed = int(cfg.seed) if step == 0 else int(cfg.seed + step * 7919)

    with (
        StatefulTBPTTPrefetcher(
            train_idx,
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            num_workers=cfg.num_workers,
            ring_slots=cfg.ring_slots,
            preload_depth=cfg.preload_depth,
            seed=stream_seed,
        ) as shm_prefetcher,
        AsyncGPUDoubleBufferPrefetcher(
            shm_prefetcher,
            device=device,
            num_buffers=cfg.gpu_double_buffers,
        ) as gpu_prefetcher,
        metrics_path.open("a", encoding="utf-8") as metrics_fh,
        val_path.open("a", encoding="utf-8") as val_fh,
    ):
        acc_window: list[tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]] = []
        t_win0 = time.perf_counter()
        t_save0 = time.perf_counter()
        data_wait_sec = 0.0
        effective_yield_sec = (
            max(float(cfg.gpu_yield_ms), 6.0) / 1000.0
            if (cfg.qos == "gaming" and cfg.gpu_yield_ms <= 0.0)
            else max(0.0, float(cfg.gpu_yield_ms) / 1000.0)
        )

        while step < cfg.total_steps:
            t_d0 = time.perf_counter()
            buf_slot, x_t, t_t = gpu_prefetcher.acquire_batch()
            data_wait_sec += time.perf_counter() - t_d0

            try:
                cur_lr = cosine_lr_at(step, cfg.total_steps, cfg.lr, cfg.lr_final, cfg.warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss, raw_m = compute_bc_loss(
                        net,
                        x_t,
                        t_t,
                        state_init=train_state,
                        aux_weights=AUX_WEIGHTS,
                        extra_dropout_p=cfg.extra_dropout_p,
                        card_pos_weight=cfg.card_pos_weight,
                        onset_dir_weight=cfg.onset_dir_weight,
                        return_state=True,
                        sync_metrics=False,
                    )
                train_state = raw_m.pop("next_state")  # type: ignore[assignment]
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), float(cfg.grad_clip))
                opt.step()
            finally:
                gpu_prefetcher.release_batch(buf_slot)
                del x_t, t_t

            if effective_yield_sec > 0.0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                time.sleep(effective_yield_sec)

            step += 1
            frames_seen += tokens_per_step
            acc_window.append((loss.detach(), gn.detach(), {k: v.detach() for k, v in raw_m.items() if isinstance(v, torch.Tensor)}))

            need_val = (cfg.val_every > 0 and step % cfg.val_every == 0) or (step == cfg.total_steps)
            need_log = (cfg.log_every > 0 and step % cfg.log_every == 0) or need_val

            if need_log and acc_window:
                # Single batched device -> host transfer for the entire `log_every` window!
                part_keys = sorted(set().union(*[p.keys() for _, _, p in acc_window]))
                stacked = torch.stack(
                    [
                        torch.stack([l_i.float(), g_i.float()] + [p_i.get(k, torch.zeros_like(l_i)).float() for k in part_keys])
                        for l_i, g_i, p_i in acc_window
                    ]
                ).cpu().numpy()

                if not np.isfinite(stacked[:, 0]).all():
                    raise RuntimeError(f"Non-finite BC training loss detected in window ending at step={step}!")

                dt_win = max(time.perf_counter() - t_win0, 1e-9)
                n_win = len(acc_window)
                fps = (n_win * tokens_per_step) / dt_win
                pipe_tel = gpu_prefetcher.pop_window_telemetry()
                row: Dict[str, Any] = {
                    "stage": cfg.stage,
                    "qos": cfg.qos,
                    "step": step,
                    "total_steps": cfg.total_steps,
                    "frames_seen": frames_seen,
                    "lr": round(cur_lr, 8),
                    "ms_per_step": round(1000.0 * dt_win / n_win, 2),
                    "frames_per_sec": round(fps, 1),
                    **pipe_tel,
                    "loss_total": round(float(stacked[:, 0].mean()), 5),
                    "grad_norm_mean": round(float(stacked[:, 1].mean()), 4),
                    "grad_norm_max": round(float(stacked[:, 1].max()), 4),
                }
                for idx_k, k_name in enumerate(part_keys):
                    row[k_name] = round(float(stacked[:, 2 + idx_k].mean()), 5)

                print(json.dumps(row, ensure_ascii=False), flush=True)
                metrics_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                metrics_fh.flush()
                acc_window.clear()
                data_wait_sec = 0.0

                if need_val:
                    t_v0 = time.perf_counter()
                    val_rep = evaluate_bc_validation(net, val_batches, device=device, use_bf16=use_bf16)
                    val_sec = time.perf_counter() - t_v0
                    cur_val_nll = float(val_rep["action_nll"])
                    improved = cur_val_nll < best_val_nll
                    if improved:
                        best_val_nll = cur_val_nll
                        save_bc_checkpoint(
                            best_ckpt,
                            net,
                            opt,
                            step=step,
                            stage=cfg.stage,
                            frames_seen=frames_seen,
                            best_val_nll=best_val_nll,
                            train_cfg=asdict(cfg),
                            extra={"val": val_rep},
                        )
                    val_row = {
                        "stage": cfg.stage,
                        "step": step,
                        "frames_seen": frames_seen,
                        "improved_best": improved,
                        "best_val_nll": round(best_val_nll, 5),
                        "val_sec": round(val_sec, 2),
                        **val_rep,
                    }
                    last_val_report = val_row
                    print(json.dumps({"event": "bc_validation", **val_row}, ensure_ascii=False), flush=True)
                    val_fh.write(json.dumps(val_row, ensure_ascii=False) + "\n")
                    val_fh.flush()

                t_win0 = time.perf_counter()

            now_s = time.perf_counter()
            need_periodic_save = (cfg.save_minutes > 0 and (now_s - t_save0) >= cfg.save_minutes * 60.0) or (
                step == cfg.total_steps
            )
            need_snapshot = cfg.snapshot_every > 0 and (step % cfg.snapshot_every == 0)

            if need_periodic_save or need_snapshot:
                save_bc_checkpoint(
                    latest_ckpt,
                    net,
                    opt,
                    step=step,
                    stage=cfg.stage,
                    frames_seen=frames_seen,
                    best_val_nll=best_val_nll,
                    train_cfg=asdict(cfg),
                )
                if need_snapshot:
                    save_bc_checkpoint(
                        out_dir / f"ckpt_{step:07d}.pt",
                        net,
                        opt,
                        step=step,
                        stage=cfg.stage,
                        frames_seen=frames_seen,
                        best_val_nll=best_val_nll,
                        train_cfg=asdict(cfg),
                    )
                t_save0 = now_s

    # 6. Optional Post-Stage Marginal Prior Calibration -> `best_calibrated.pt` (leaves raw MLE `best.pt` intact!)
    cal_report: Optional[Dict[str, Any]] = None
    calibrated_ckpt_path: Optional[str] = None
    src_for_cal = best_ckpt if best_ckpt.is_file() else latest_ckpt
    if cfg.calibrate_at_end and src_for_cal.is_file():
        best_pkg = load_bc_checkpoint(src_for_cal, map_location="cpu", expected_cfg=m_cfg)
        cal_base = SuikaPolicyVNext(m_cfg).to(device=device, dtype=torch.float32)
        cal_base.load_state_dict(best_pkg["model"], strict=True)
        cal_net, cal_report = calibrate_policy_priors(
            cal_base, val_batches, device=device, use_bf16=use_bf16, in_place=True
        )
        cal_dst = out_dir / "best_calibrated.pt"
        save_bc_checkpoint(
            cal_dst,
            cal_net,
            opt,
            step=int(best_pkg["step"]),
            stage=cfg.stage,
            frames_seen=int(best_pkg["frames_seen"]),
            best_val_nll=float(best_pkg["best_val_nll"]),
            train_cfg=asdict(cfg),
            extra={"calibration": cal_report, "calibrated_from": str(src_for_cal)},
        )
        calibrated_ckpt_path = str(cal_dst)
        print(json.dumps({"event": "bc_calibrated", "path": calibrated_ckpt_path, **cal_report}, ensure_ascii=False), flush=True)

    summary = {
        "status": "ok",
        "stage": cfg.stage,
        "final_step": step,
        "frames_seen": frames_seen,
        "best_val_nll": round(best_val_nll, 5),
        "latest_checkpoint": str(latest_ckpt),
        "best_checkpoint": str(best_ckpt if best_ckpt.is_file() else latest_ckpt),
        "calibrated_checkpoint": calibrated_ckpt_path,
        "calibration": cal_report,
        "last_val": last_val_report,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_two_stage_curriculum(
    root_out_dir: str | Path,
    *,
    stage1_steps: int = 40000,
    stage2_steps: int = 16000,
    common_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    End-to-end Two-Stage BC Curriculum Orchestrator:
      - Stage 1 (`suika_elo >= 1700` broad foundation) -> `root_out_dir/stage1/best.pt`
      - Stage 2 (`both elo >= 1900` apex fine-tuning, initialized from `stage1/best.pt`) -> `root_out_dir/stage2/best.pt`
    """
    root = Path(root_out_dir)
    ov = dict(common_overrides or {})
    s1_cfg = BCTrainConfig.stage1_preset(root / "stage1", total_steps=stage1_steps, **ov)
    s1_res = run_bc_training(s1_cfg)

    s2_cfg = BCTrainConfig.stage2_preset(
        root / "stage2",
        init_from=s1_res["best_checkpoint"],
        total_steps=stage2_steps,
        **ov,
    )
    s2_res = run_bc_training(s2_cfg)
    full_summary = {"stage1": s1_res, "stage2": s2_res}
    (root / "curriculum_summary.json").write_text(json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return full_summary
