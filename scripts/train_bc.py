"""人类录像模仿学习，支持两段课程、可选 S4 精调和校准。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from suika_vnext.data.tbptt_loader import DEFAULT_MANIFEST_PATH, DEFAULT_SHARDS_ROOT
from suika_vnext.training import BCTrainConfig, run_bc_training, run_two_stage_curriculum


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Suika V-Next Two-Stage Stateful TBPTT BC Training Engine")
    p.add_argument(
        "--stage",
        choices=("1", "2", "3", "two-stage"),
        default="1",
        help="Curriculum mode: '1' (Broad >=1700), '2' (both >=1900), '3' (Pure S4 suika>=2250 & opp>=2150), or 'two-stage'",
    )
    p.add_argument("--out", required=True, help="Output run directory (or parent directory for --stage two-stage)")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH), help="Path to vnext_manifest.jsonl")
    p.add_argument("--shards-root", default=str(DEFAULT_SHARDS_ROOT), help="Path to data/shards")
    p.add_argument("--init-from", default=None, help="Checkpoint path to initialize policy weights from (e.g. stage2/best.pt)")
    p.add_argument("--min-suika-elo", type=float, default=None, help="Optional explicit Suika Elo floor (S4 default: 2250)")
    p.add_argument("--min-opp-elo", type=float, default=None, help="Optional explicit Opponent Elo floor (S4 default: 2150)")
    p.add_argument("--player-cap", type=int, default=0, help="Per-stage named-player dominance cap (S4 default: 600)")

    p.add_argument("--batch", type=int, default=32, help="Global persistent stream batch size B")
    p.add_argument("--seq-len", type=int, default=256, help="TBPTT sequence chunk length T")
    p.add_argument("--steps", type=int, default=None, help="Training steps (defaults: 40000 for stage 1, 16000 for stage 2)")
    p.add_argument("--stage1-steps", type=int, default=40000, help="Stage-1 steps when --stage two-stage (327.7M frames)")
    p.add_argument("--stage2-steps", type=int, default=16000, help="Stage-2 steps when --stage two-stage (131.1M frames)")

    p.add_argument("--lr", type=float, default=None, help="Peak learning rate (defaults: 3e-4 stage 1, 1e-4 stage 2)")
    p.add_argument("--lr-final", type=float, default=None, help="Final cosine LR (defaults: 3e-5 stage 1, 1e-5 stage 2)")
    p.add_argument("--warmup", type=int, default=None, help="Warmup steps (defaults: 1000 stage 1, 400 stage 2)")
    p.add_argument("--wd", type=float, default=1e-4, help="Decoupled AdamW weight decay on 2D non-Embedding weights")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient L2 norm clip")
    p.add_argument("--film-stem-lr-mult", type=float, default=1.0, help="LR multiplier for stems & DualFiLM")

    p.add_argument("--extra-dropout", type=float, default=0.25, help="Physical key-stream Markov span mask rate")
    p.add_argument("--card-pos-weight", type=float, default=1.0, help="Positive weight for change/spell (1.0 = exact MLE)")
    p.add_argument("--onset-dir-weight", type=float, default=1.0, help="Weight on direction-change frames (1.0 = exact MLE)")

    p.add_argument("--workers", type=int, default=None, help="Pure-NumPy SharedMemory prefetcher workers (defaults: 8 max, 4 gaming)")
    p.add_argument("--ring-slots", type=int, default=4, help="Global SharedMemory ring slots")
    p.add_argument("--preload-depth", type=int, default=4, help="Async Zstd/assembly preload queue depth per worker")
    p.add_argument("--qos", choices=("max", "gaming"), default="max", help="'max' for 100%% GPU speed; 'gaming' for stutter-free background training while gaming")
    p.add_argument("--gpu-yield-ms", type=float, default=0.0, help="Explicit GPU yield sleep (ms) per step (auto 6ms in --qos gaming)")
    p.add_argument("--val-batch", type=int, default=32, help="Validation batch size B_val")
    p.add_argument("--val-steps", type=int, default=None, help="Number of fixed validation chunks (defaults: 16 for S1/S2, 32 for S4)")
    p.add_argument("--val-every", type=int, default=None, help="Run validation every N steps (defaults: 500 for S1/S2, 250 for S4)")
    p.add_argument("--log-every", type=int, default=20, help="Flush GPU->CPU window metrics every N steps")
    p.add_argument("--save-minutes", type=float, default=10.0, help="Periodic latest.pt save interval in minutes")
    p.add_argument("--snapshot-every", "--milestone-every", type=int, default=None,
                   help="每 N 步保存 ckpt_<step>.pt，0 表示关闭")

    p.add_argument("--max-train-perspectives", type=int, default=0, help="Optional cap on train perspectives for debug")
    p.add_argument("--max-val-perspectives", type=int, default=0, help="Optional cap on val perspectives for debug")
    p.add_argument("--device", default="auto", help="Device ('auto', 'cuda', or 'cpu')")
    p.add_argument("--bf16", choices=("auto", "on", "off"), default="auto", help="BF16 mixed-precision autocast")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
    return p


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_arg_parser().parse_args()

    is_gaming = args.qos == "gaming"
    eff_batch = int(args.batch)
    eff_seq = int(args.seq_len)
    if args.workers is None:
        target_w = 4 if is_gaming else min(8, max(1, os.cpu_count() or 8))
        eff_workers = 1
        for cand_w in range(min(target_w, eff_batch), 0, -1):
            if eff_batch % cand_w == 0:
                eff_workers = cand_w
                break
    else:
        eff_workers = int(args.workers)

    common = dict(
        manifest_path=args.manifest,
        shards_root=args.shards_root,
        batch_size=eff_batch,
        seq_len=eff_seq,
        weight_decay=args.wd,
        grad_clip=args.grad_clip,
        film_stem_lr_mult=args.film_stem_lr_mult,
        extra_dropout_p=args.extra_dropout,
        card_pos_weight=args.card_pos_weight,
        onset_dir_weight=args.onset_dir_weight,
        num_workers=eff_workers,
        ring_slots=args.ring_slots,
        preload_depth=args.preload_depth,
        qos=args.qos,
        gpu_yield_ms=args.gpu_yield_ms,
        val_batch_size=args.val_batch,
        log_every=args.log_every,
        save_minutes=args.save_minutes,
        max_train_perspectives=args.max_train_perspectives,
        max_val_perspectives=args.max_val_perspectives,
        device=args.device,
        bf16=args.bf16,
        seed=args.seed,
        threads=args.threads,
        resume=args.resume,
        calibrate_at_end=args.calibrate,
    )
    if args.min_suika_elo is not None:
        common["min_suika_elo"] = args.min_suika_elo
    if args.min_opp_elo is not None:
        common["min_opp_elo"] = args.min_opp_elo
    if args.player_cap > 0:
        common["player_cap"] = args.player_cap
    if args.val_steps is not None:
        common["val_steps"] = args.val_steps
    if args.val_every is not None:
        common["val_every"] = args.val_every
    if args.snapshot_every is not None:
        common["snapshot_every"] = args.snapshot_every

    if args.stage == "two-stage":
        summary = run_two_stage_curriculum(
            args.out,
            stage1_steps=args.stage1_steps,
            stage2_steps=args.stage2_steps,
            common_overrides=common,
        )
    elif args.stage == "1":
        if args.steps is not None:
            common["total_steps"] = args.steps
        if args.lr is not None:
            common["lr"] = args.lr
        if args.lr_final is not None:
            common["lr_final"] = args.lr_final
        if args.warmup is not None:
            common["warmup_steps"] = args.warmup
        if args.init_from is not None:
            common["init_from"] = args.init_from
        cfg = BCTrainConfig.stage1_preset(args.out, **common)
        summary = run_bc_training(cfg)
    elif args.stage == "2":
        if args.init_from is None and not (Path(args.out) / "latest.pt").is_file():
            raise ValueError("--stage 2 requires --init-from <stage1/best.pt> unless resuming an existing latest.pt")
        if args.steps is not None:
            common["total_steps"] = args.steps
        if args.lr is not None:
            common["lr"] = args.lr
        if args.lr_final is not None:
            common["lr_final"] = args.lr_final
        if args.warmup is not None:
            common["warmup_steps"] = args.warmup
        cfg = BCTrainConfig.stage2_preset(args.out, init_from=args.init_from or "", **common)
        summary = run_bc_training(cfg)
    else:
        if args.init_from is None and not (Path(args.out) / "latest.pt").is_file():
            raise ValueError("S4 requires --init-from <stage2/best.pt or stage1/best.pt> unless resuming latest.pt")
        if args.steps is not None:
            common["total_steps"] = args.steps
        if args.lr is not None:
            common["lr"] = args.lr
        if args.lr_final is not None:
            common["lr_final"] = args.lr_final
        if args.warmup is not None:
            common["warmup_steps"] = args.warmup
        cfg = BCTrainConfig.s4_preset(args.out, init_from=args.init_from or "", **common)
        summary = run_bc_training(cfg)

    print("=== BC_TRAINING_COMPLETE ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
