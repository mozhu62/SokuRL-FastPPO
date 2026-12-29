"""
Layer 4 (`scripts/train_ppo.py`): CLI Entrypoint for Single-Learner Suika Mirror Online PPO
(`SuikaPolicyVNext`, reusing existing `data/workers/worker0..15`).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from suika_vnext.rl import DEFAULT_RL_BASE_PORT, DEFAULT_WORKERS_ROOT, PPOTrainConfig, SuikaMirrorPPOTrainer

DEFAULT_ANCHOR = PROJECT_ROOT / "runs" / "bc_v1_curriculum" / "s4" / "best_calibrated.pt"
FALLBACK_ANCHOR = PROJECT_ROOT / "runs" / "bc_v1_curriculum" / "s4" / "best.pt"


def _default_anchor_path() -> Path:
    from suika_vnext.live_catalog import resolve_model
    calibrated = resolve_model("bc", PROJECT_ROOT)
    return calibrated if calibrated.is_file() else FALLBACK_ANCHOR


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Suika V-Next Online Mirror PPO Trainer (GPU-Batched Lockstep)")
    p.add_argument("--init-from", default=str(_default_anchor_path()), help="Initial policy checkpoint (.pt)")
    p.add_argument("--anchor", default=str(_default_anchor_path()), help="冻结的人类 BC 对战锚点")
    p.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "ppo_suika_mirror"), help="Output run directory")
    p.add_argument("--workers", type=int, default=4, help="Concurrent headless th123 workers (reuses worker0..15)")
    p.add_argument("--workers-root", default=str(DEFAULT_WORKERS_ROOT))
    p.add_argument("--base-port", type=int, default=DEFAULT_RL_BASE_PORT)
    p.add_argument("--updates", type=int, default=100, help="Total PPO updates")
    p.add_argument("--rollout-steps", type=int, default=1024, help="Frames per learner stream per update")
    p.add_argument("--chunk-len", type=int, default=64, help="Recurrent TBPTT chunk length")
    p.add_argument("--actor-lr", type=float, default=3e-5)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--kl-coef", type=float, default=0.06, help="主教师前向 KL 系数")
    p.add_argument("--kl-teacher-ckpt", help="主 KL 教师，默认使用 BC 锚点")
    p.add_argument("--secondary-kl-teacher-ckpt", help="可选第二 KL 教师")
    p.add_argument("--secondary-kl-coef", type=float, default=0.)
    p.add_argument("--entropy-ref-ckpt", help="首次校准目标熵的参考模型，默认使用 BC 锚点")
    p.add_argument("--kl-threat-scale", type=float, default=1.0)
    p.add_argument("--critic-warmup", type=int, default=3, help="Critic-only warmup updates before Actor unlocks")
    p.add_argument("--selfplay-prob", type=float, default=0.30)
    p.add_argument("--anchor-prob", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--gae-lambda", type=float, default=0.97)
    p.add_argument("--rival-human-delay-prob", type=float, default=0.0)
    p.add_argument("--qos", choices=("max", "gaming"), default="max")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--rollout-device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--rollout-threads", type=int, default=0, help="Per-net CPU rollout threads (0 = auto)")
    p.add_argument("--no-mp-env", action="store_true", help="Disable 0-Torch multi-process env pool")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--smoke", action="store_true", help="Fast 2-update end-to-end smoke check")
    return p


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()

    updates = 2 if args.smoke else int(args.updates)
    rollout_steps = 128 if args.smoke else int(args.rollout_steps)
    warmup = 1 if args.smoke else int(args.critic_warmup)

    cfg = PPOTrainConfig(
        init_ckpt=str(args.init_from),
        anchor_ckpt=str(args.anchor),
        out_dir=str(args.out),
        num_workers=int(args.workers),
        workers_root=str(args.workers_root),
        base_port=int(args.base_port),
        rollout_steps=rollout_steps,
        chunk_len=int(args.chunk_len),
        actor_lr=float(args.actor_lr),
        critic_lr=float(args.critic_lr),
        kl_coef=float(args.kl_coef),
        kl_teacher_ckpt=args.kl_teacher_ckpt,
        secondary_kl_teacher_ckpt=args.secondary_kl_teacher_ckpt,
        secondary_kl_coef=args.secondary_kl_coef,
        entropy_ref_ckpt=args.entropy_ref_ckpt,
        kl_threat_scale=float(args.kl_threat_scale),
        critic_warmup_updates=warmup,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        selfplay_prob=float(args.selfplay_prob),
        anchor_prob=float(args.anchor_prob),
        rival_human_delay_prob=float(args.rival_human_delay_prob),
        qos=str(args.qos),
        device=str(args.device),
        rollout_device=str(args.rollout_device),
        rollout_cpu_threads=int(args.rollout_threads),
        use_mp_env=not bool(args.no_mp_env),
        seed=int(args.seed),
    )
    trainer = SuikaMirrorPPOTrainer(cfg)
    try:
        trainer.train(updates)
    finally:
        trainer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
