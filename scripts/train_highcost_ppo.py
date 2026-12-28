"""短程专项 PPO。只在联赛和盲测已暂停时复用训练槽位，不读写现有学习器。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from suika_vnext.live_catalog import resolve_model
from suika_vnext.rl.decks import load_deck_file
from suika_vnext.rl.highcost_files import (DECKS, EXPERIMENT, LEAGUE, check_paused, digest,
                                           exclusive_file, fresh_output)
from suika_vnext.rl.ppo_trainer import PPOTrainConfig, RivalSpec, SuikaMirrorPPOTrainer


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("A","B"), default="A")
    p.add_argument("--init")
    p.add_argument("--anchor", default="bc", help="固定的人类 BC 权重")
    p.add_argument("--opponents", nargs="+", default=["main_g33,main_g29"])
    p.add_argument("--learner-deck-config", type=Path, default=DECKS)
    p.add_argument("--out", type=Path)
    p.add_argument("--frames", type=int, default=500000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--kl-coef", type=float, default=.02)
    p.add_argument("--reward-profile", choices=["zero_sum_v1"], default="zero_sum_v1")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    if not 1 <= args.workers <= 16 or args.frames < 1 or not 0 < args.kl_coef < float("inf"):
        p.error("workers 限 1～16，帧数和 KL 系数应为正")
    args.opponents = [s.strip() for group in args.opponents for s in group.split(",") if s.strip()]
    if not args.opponents:
        p.error("至少需要一个冻结对手")
    return args


def resolve_path(name):
    p = Path(name).expanduser()
    if p.suffix == ".pt" and len(p.parts) == 1 and not p.exists():
        name = p.stem
    return resolve_model(name).resolve(strict=True)


def plan(a):
    default = "exp_g30" if a.arm == "A" else str(EXPERIMENT/"wakeup/ckpt_0000400.pt")
    start = resolve_path(a.init or default)
    anchor = resolve_path(a.anchor)
    mains = [resolve_path(x) for x in a.opponents]
    if len(set(p.stem for p in mains)) != len(mains):
        raise ValueError("对手 ID 不得重复")
    pool = load_deck_file(a.learner_deck_config)
    out = a.out or EXPERIMENT/f"ppo_{a.arm}"
    cfg = PPOTrainConfig(init_ckpt=str(start), anchor_ckpt=str(anchor), out_dir=str(out.resolve()),
                         num_workers=a.workers, device=a.device, seed=a.seed, reward_profile=a.reward_profile,
                         kl_coef=a.kl_coef, selfplay_prob=0., anchor_prob=0., rival_human_delay_prob=0.)
    cfg.validate()
    return cfg, pool, [RivalSpec(p.stem, str(p)) for p in mains], math.ceil(a.frames/(cfg.num_workers*cfg.rollout_steps))


class SpecialistTrainer(SuikaMirrorPPOTrainer):
    def __init__(self, cfg, decks, opponents, **kwargs):
        self.learner_decks = decks
        super().__init__(cfg, **kwargs)
        self.set_opponent_distribution(opponents, [1.] * len(opponents))

    def _sample_slot_assignment(self, sl, *, fixed_mode=None):
        # 每两场同一对手、同一专项卡组，交换学习席位；不挪用训练器本身的延迟随机流。
        a = super()._sample_slot_assignment(sl, fixed_mode="pool_rival")
        pair = sl.matches_completed // 2
        a.rival = self.rivals[(sl.worker_id + pair) % len(self.rivals)]
        deck = self.learner_decks[(sl.worker_id + pair // len(self.rivals)) % len(self.learner_decks)]
        a.p1_deck, a.p2_deck = (deck, None) if a.learner_side == 0 else (None, deck)
        return a


def update_report(metrics, totals):
    played = [r for r in metrics["matches"] if r.get("mode") == "pool_rival"]
    wins = sum(int(r["won"]) for r in played)
    totals.update(wins=wins, games=len(played))
    combat = metrics["combat"]["learner"]
    return dict(update=metrics["update"], frames=metrics["env_frames"], warmup=metrics["warmup_only"],
                wins=wins, matches=len(played), win_rate=wins/len(played) if played else None,
                cumulative_wr=totals["wins"]/totals["games"] if totals["games"] else None,
                forward_kl=metrics.get("forward_kl"), lp_diff=metrics.get("init_lp_diff"),
                **{k:combat.get(k,0) for k in ("cast_203", "cast_205", "giant_frames", "giant_net_hp")})


def run(a):
    cfg, decks, mains, updates = plan(a)
    check_paused(LEAGUE)
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    with exclusive_file(EXPERIMENT/"ppo.lock"):
        check_paused(LEAGUE)
        out = fresh_output(cfg.out_dir, [cfg.init_ckpt, cfg.anchor_ckpt, *(r.ckpt_path for r in mains)])
        setup = dict(arm=a.arm, init=cfg.init_ckpt, anchor=cfg.anchor_ckpt,
                     init_sha256=digest(cfg.init_ckpt), opponents=[r.ckpt_path for r in mains],
                     learner_decks=decks, updates=updates, requested_frames=a.frames, seed=a.seed)
        (out/"setup.json").write_text(json.dumps(setup, indent=2), encoding="utf8")
        print(json.dumps(setup), flush=True)
        totals = Counter()
        with closing(SpecialistTrainer(cfg, decks, mains)) as trainer, \
                (out/"updates.jsonl").open("x", encoding="utf8") as log:
            for step in range(1, updates+1):
                if (out/"STOP").exists() or not (LEAGUE/"STOP").is_file():
                    trainer.save_checkpoint(out/"interrupted.pt", extra=setup)
                    raise RuntimeError("专项训练已停止，请核实联赛暂停状态")
                metrics = trainer.step_update()
                print(json.dumps(update_report(metrics, totals)), flush=True)
                print(json.dumps(metrics), file=log, flush=True)
                if step % 10 == 0 and step != updates:
                    trainer.save_checkpoint(out/f"ckpt_{step:07d}.pt", extra=setup)
            trainer.save_checkpoint(out/"final.pt", extra=setup)
    return out/"final.pt"


if __name__ == "__main__":
    print(run(arguments()))
