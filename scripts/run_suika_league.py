"""
Layer 4 (`scripts/run_suika_league.py`): CLI entrypoint for the unattended Suika Mirror League
(Main phase <-> Main Exploiter phase), reusing `data/workers/worker0..15`.

Runs forever by default (`--generations 0`) and resumes automatically from `<out>/league_state.json`.
Graceful stop: create the file `<out>/STOP` (the run checkpoints and exits with code 0).
For unattended operation launch it through `scripts/league_supervisor.py` (auto-restart + hang watchdog).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from suika_vnext.rl.milestones import MilestoneRegistry
from suika_vnext.rl import (
    DEFAULT_RL_BASE_PORT,
    DEFAULT_WORKERS_ROOT,
    SuikaLeagueConfig,
    SuikaMirrorLeagueCoordinator,
)

DEFAULT_ANCHOR = PROJECT_ROOT / "runs" / "bc_v1_curriculum" / "s4" / "best_calibrated.pt"
FALLBACK_ANCHOR = PROJECT_ROOT / "runs" / "bc_v1_curriculum" / "s4" / "best.pt"
DEFAULT_YIDHAR_B88 = Path(os.environ.get("SOKU_BLIND_OPPONENT_CKPT", Path(__file__).resolve().parents[1]/"external/yidhar_b88.pt"))


def _default_anchor_path() -> Path:
    from suika_vnext.live_catalog import resolve_model
    calibrated = resolve_model("bc", PROJECT_ROOT)
    return calibrated if calibrated.is_file() else FALLBACK_ANCHOR


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Suika V-Next unattended Mirror League (Main + Main Exploiter)")
    p.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "league_suika_mirror_v1"), help="League output directory")
    p.add_argument("--agent-prefix", default="g", help="单个小写系列字母，旧联赛 g，机器进化联赛 r")
    p.add_argument("--anchor", help="人类 BC 锚点，优先使用开档时复制的冻结副本")
    p.add_argument("--init-main", default=None, help="Optional initial Main checkpoint (defaults to --anchor)")
    p.add_argument("--generations", type=int, default=0, help="Generations to run in this process (0 = until STOP file)")
    p.add_argument("--workers", type=int, default=16, help="Concurrent headless th123 workers (reuses worker0..15)")
    p.add_argument("--workers-root", default=str(DEFAULT_WORKERS_ROOT))
    p.add_argument("--base-port", type=int, default=DEFAULT_RL_BASE_PORT)
    p.add_argument("--rollout-steps", type=int, default=1024)
    p.add_argument("--chunk-len", type=int, default=64)
    p.add_argument("--main-phase-frames", type=int, default=1_500_000, help="Game frames of Main training per pool snapshot")
    p.add_argument("--exploiter-max-frames", type=int, default=1_500_000, help="Exploiter timeout in game frames")
    p.add_argument("--exploiter-eval-every-frames", type=int, default=300_000)
    p.add_argument("--no-exploiter", action="store_true", help="Disable the Main Exploiter phase")
    p.add_argument("--no-admit-on-timeout", action="store_true", help="Only admit Exploiters that pass the win gate")
    p.add_argument("--exploiter-timeout-min-wr", type=float, default=0.35, help="Min WR vs Main to admit a timed-out Exploiter")
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--gae-lambda", type=float, default=0.97)
    p.add_argument("--critic-warmup-updates", type=int, default=3)
    p.add_argument("--main-anchor-prob", type=float, default=0.05)
    p.add_argument("--eval-round-frames", type=int, default=18000)
    p.add_argument("--nash-pair-budget", type=int, default=2)
    p.add_argument("--diagnostic-ckpt", help="只读死防基准，不加入训练池及胜率矩阵")
    p.add_argument("--main-kl", type=float, default=0.06)
    primary = p.add_mutually_exclusive_group()
    primary.add_argument("--kl-teacher-ckpt", help="主 KL 教师，默认沿用 --anchor")
    primary.add_argument("--use-active-milestone-teacher", action="store_true",
                         help="启动时校验并固定当前联赛的 active 里程碑")
    p.add_argument("--secondary-kl-teacher-ckpt", help="可选第二 KL 教师")
    p.add_argument("--secondary-kl-coef", type=float, default=0.)
    p.add_argument("--entropy-ref-ckpt", help="熵目标首次校准参考，默认沿用 --anchor")
    p.add_argument("--exploiter-kl", type=float, default=0.015)
    p.add_argument("--exploiter-schedule", choices=("1:1", "3:1"), default="1:1", help="LE 与 ME 的排班比例")
    p.add_argument("--le-kl-coef", type=float, help="仅覆盖 LE 的 KL 系数，允许为 0")
    p.add_argument("--me-kl-coef", type=float, help="仅覆盖 ME 的 KL 系数，允许为 0")
    p.add_argument("--le-specialty-min-matches", type=int, default=16, help="LE 对单个非锚点对手的专项复评场数")
    p.add_argument("--exploiter-win-gate", type=float, default=0.70)
    p.add_argument("--eval-pairs", type=int, default=8, help="Paired 1P+2P BO3 pairs per evaluation (2*pairs matches)")
    p.add_argument("--max-concurrent-rivals", type=int, default=2, help="Distinct PFSP pool nets in play per rotation")
    p.add_argument("--checkpoint-every", type=int, default=10, help="Resume checkpoint cadence (updates)")
    p.add_argument(
        "--eval-yidhar-b88",
        default=str(DEFAULT_YIDHAR_B88) if DEFAULT_YIDHAR_B88.is_file() else None,
        help="Optional read-only Yidhar b88 Suika checkpoint (only used inline when --inline-yidhar-exam is set)",
    )
    p.add_argument(
        "--inline-yidhar-exam",
        action="store_true",
        help="Run the slow PyTorch Yidhar b88 exam inline inside the league loop (default: off; run scripts/blind_exam_watcher.py in parallel instead)",
    )
    p.add_argument("--no-yidhar-exam", action="store_true", help="Explicitly disable inline Yidhar b88 exam (already off by default)")
    p.add_argument("--include-yidhar-in-pool", action="store_true", help="Also admit Yidhar b88 into the sparring pool")
    p.add_argument("--qos", choices=("max", "gaming"), default="max")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--rollout-device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--rollout-threads", type=int, default=0, help="Per-net CPU rollout threads (0 = auto)")
    p.add_argument("--no-mp-env", action="store_true", help="Disable 0-Torch multi-process env pool")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--smoke", action="store_true", help="Tiny 1-generation smoke run (Main + eval + Exploiter)")
    return p


def build_config(args: argparse.Namespace) -> SuikaLeagueConfig:
    if args.agent_prefix != "g" and Path(args.out).resolve() == PROJECT_ROOT/"runs"/"league_suika_mirror_v1":
        raise ValueError("新系列必须显式指定独立的 --out 目录")
    fork_anchor = Path(args.out)/"pool"/"anchor_s4_bc.pt"
    anchor = args.anchor or (fork_anchor if args.agent_prefix != "g" and fork_anchor.is_file() else _default_anchor_path())
    teacher = args.kl_teacher_ckpt
    if args.use_active_milestone_teacher:
        path = MilestoneRegistry(args.out).active_checkpoint()
        if path is None:
            raise ValueError("未启用里程碑，不能自动回退到 BC 教师")
        teacher = str(path.resolve())
    smoke = bool(args.smoke)
    workers = 2 if smoke else int(args.workers)
    rollout = 128 if smoke else int(args.rollout_steps)
    fpu = workers * rollout
    return SuikaLeagueConfig(
        out_dir=str(args.out),
        anchor_ckpt=str(anchor),
        agent_prefix=args.agent_prefix,
        kl_teacher_ckpt=teacher, secondary_kl_teacher_ckpt=args.secondary_kl_teacher_ckpt,
        secondary_kl_coef=args.secondary_kl_coef, entropy_ref_ckpt=args.entropy_ref_ckpt,
        gamma=args.gamma, gae_lambda=args.gae_lambda, main_anchor_prob=args.main_anchor_prob,
        eval_round_frames=args.eval_round_frames, diagnostic_ckpt=args.diagnostic_ckpt,
        nash_pair_budget=0 if smoke else args.nash_pair_budget, recheck_pairs=1 if smoke else 8,
        init_main_ckpt=args.init_main,
        generations=1 if smoke else int(args.generations),
        num_workers=workers,
        workers_root=str(args.workers_root),
        base_port=int(args.base_port),
        rollout_steps=rollout,
        chunk_len=int(args.chunk_len),
        main_phase_frames=2 * fpu if smoke else int(args.main_phase_frames),
        exploiter_max_frames=3 * fpu if smoke else int(args.exploiter_max_frames),
        exploiter_eval_every_frames=3 * fpu if smoke else int(args.exploiter_eval_every_frames),
        enable_exploiter=not bool(args.no_exploiter),
        exploiter_admit_on_timeout=not bool(args.no_admit_on_timeout),
        exploiter_timeout_min_wr=0.0 if smoke else float(args.exploiter_timeout_min_wr),
        main_kl_coef=float(args.main_kl),
        exploiter_kl_coef=float(args.exploiter_kl),
        exploiter_schedule=args.exploiter_schedule,
        le_kl_coef=args.le_kl_coef,
        me_kl_coef=args.me_kl_coef,
        le_specialty_min_matches=args.le_specialty_min_matches,
        exploiter_win_gate=float(args.exploiter_win_gate),
        critic_warmup_updates=1 if smoke else args.critic_warmup_updates,
        exploiter_critic_warmup_updates=1 if smoke else 2,
        eval_pairs=1 if smoke else int(args.eval_pairs),
        eval_yidhar_ckpt=(
            args.eval_yidhar_b88
            if (bool(args.inline_yidhar_exam) and (not smoke) and (not args.no_yidhar_exam))
            else None
        ),
        include_yidhar_in_pool=bool(args.include_yidhar_in_pool),
        max_concurrent_pool_rivals=int(args.max_concurrent_rivals),
        checkpoint_every_updates=1 if smoke else int(args.checkpoint_every),
        qos=str(args.qos),
        device=str(args.device),
        rollout_device=str(args.rollout_device),
        rollout_cpu_threads=int(args.rollout_threads),
        use_mp_env=not bool(args.no_mp_env),
        seed=int(args.seed),
    )


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    coord = SuikaMirrorLeagueCoordinator(build_config(args))
    try:
        summary = coord.run()
        summary.pop("payoff", None)
        print("\n=== SUIKA MIRROR LEAGUE EXIT ===", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    finally:
        coord.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
