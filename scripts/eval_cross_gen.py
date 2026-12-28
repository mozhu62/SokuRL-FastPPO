"""固定种子、每对双方同卡组的跨代换边复评，每个对手输出一行 JSON。"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_highcost_sparring import isolated_copy, load_cpu, play, summarize
from suika_vnext.live_catalog import resolve_model
from suika_vnext.rl.decks import draw_suika_deck
from suika_vnext.rl.evaluation import PairedResults
from suika_vnext.rl.headless_env import DEFAULT_WORKERS_ROOT, HeadlessSuikaMirrorEnv
from suika_vnext.rl.highcost_files import digest


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=int, default=18)
    p.add_argument("--workers-root", type=Path, default=DEFAULT_WORKERS_ROOT)
    p.add_argument("--candidate", default="main_g49")
    p.add_argument("--opponent", action="append")
    p.add_argument("--matches", type=int, default=16, help="每个对手的 BO3 场数")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--report", type=Path)
    a = p.parse_args(argv)
    if a.worker < 18 or a.worker == 20:
        p.error("不能使用训练、盲测或观战端口")
    if a.matches <= 0 or a.matches % 2 or a.retries < 0:
        p.error("场数必须为正偶数，补赛次数不能为负")
    if a.report and a.report.exists():
        p.error("报告文件已存在，请指定新路径")
    a.opponent = a.opponent or ["main_g28", "main_g33", "main_g42"]
    return a


def evaluate(env, candidate, opponent, decks, args):
    ledger = PairedResults(args.matches, args.retries)
    for pair, deck in enumerate(decks):
        for side in (0, 1):
            job = dict(pair=pair, cand_side=side, retries=0)
            while True:
                seed = args.seed + pair * (args.retries + 1) + job["retries"]
                try:
                    result = play(env, (candidate, opponent), side, (deck, deck), seed)
                except (EOFError, OSError, RuntimeError) as exc:
                    retry = ledger.finish(job, error=repr(exc))
                else:
                    retry = ledger.finish(job, result)
                ledger.attempts[-1]["seed"] = seed
                if not retry:
                    break

    info = summarize(ledger)
    # 原行为汇总包含失败尝试；跨代主指标只用完整配对，按实际战斗帧加权。
    rows = [row["behavior"]["combat"][side] for pair in ledger.valid.values()
            if len(pair) == 2 for side, row in pair.items()]
    frames = sum(row.get("frames", 0) for row in rows)
    won, lost = map(int, info["round_score"].split(":"))
    return dict(info, win_rate=info["sym_win_rate"] if info["matches"] else None,
                avg_hp_diff=info["mean_hp_diff"] if info["matches"] else None,
                rounds_won=won, rounds_lost=lost, active_frames=frames,
                flight_rate=round(sum(row.get("flight_frames", 0) for row in rows)/frames, 6) if frames else None)


def main(argv=None):
    import torch
    args = arguments(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rng = random.Random(args.seed)
    decks = [draw_suika_deck(rng, skill_variant_mix_prob=0.) for _ in range(args.matches//2)]
    path = resolve_model(args.candidate)
    candidate = load_cpu(path)
    report = dict(candidate=args.candidate, candidate_sha256=digest(path), seed=args.seed,
                  scheduled_per_opponent=args.matches, pair_decks=decks, delay_range=[4,2],
                  k=0, results=[])
    with isolated_copy(args.workers_root, args.worker) as root:
        with closing(HeadlessSuikaMirrorEnv(worker_id=args.worker, workers_root=root,
                     existing_worker_only=True, max_round_frames=18000, qos="gaming", seed=args.seed)) as env:
            for name in args.opponent:
                other = resolve_model(name)
                result = evaluate(env, candidate, load_cpu(other), decks, args)
                result.update(opponent=name, opponent_sha256=digest(other))
                report["results"].append(result)
                fields = ("opponent", "win_rate", "wins", "matches", "scheduled", "avg_hp_diff",
                          "rounds_won", "rounds_lost", "p1_win_rate", "p2_win_rate", "truncated",
                          "voided", "incomplete_pairs", "flight_rate")
                print(json.dumps(dict(candidate=args.candidate, **{k:result[k] for k in fields}),
                                 ensure_ascii=False), flush=True)
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                with args.report.open("x", encoding="utf-8") as f:
                    json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
    return int(any(row["incomplete_pairs"] for row in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
