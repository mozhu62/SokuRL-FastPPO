"""仅在空闲独立 worker 的临时副本中评测，默认 8 对换边 BO3。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import shutil
import socket
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from suika_vnext.live_catalog import resolve_model
from suika_vnext.rl.decks import draw_suika_deck, load_deck_file
from suika_vnext.rl.evaluation import Behavior, PairedResults
from suika_vnext.rl.highcost_files import deck_digest, digest
from suika_vnext.rl.headless_env import DEFAULT_WORKERS_ROOT, DEFAULT_RL_BASE_PORT, HeadlessSuikaMirrorEnv

RUN = ROOT/"runs/sparring_highcost_v1"


def _cleanup_copy(tmp):
    # Windows 可能在游戏退出后短暂占用 DLL。只重试本次创建的副本，不影响评测结果。
    for delay in (0, 0.2, 0.5, 1.0):
        if delay:
            time.sleep(delay)
        try:
            shutil.rmtree(tmp)
            return
        except OSError as exc:
            if isinstance(exc, FileNotFoundError) and exc.filename == str(tmp):
                return
            last_error = exc
    print(f"[警告] 评测临时目录未清理，请稍后检查 {tmp}（{last_error}）", file=sys.stderr, flush=True)


@contextmanager
def isolated_copy(root, worker):
    """只锁指定 worker；所有可写游戏文件都使用副本。原目录不写卡、不换 DLL。"""
    if worker < 18 or DEFAULT_RL_BASE_PORT + worker == 17340:
        raise ValueError("禁止使用训练、盲测或观战端口")
    base = Path(root).resolve()
    src = base / f"worker{worker}"
    if src.resolve() != src or not (src/".vnext-worker-ready").is_file():
        raise ValueError(f"评测 worker 未就绪：{src}")
    lock = src/".rl-worker.lock"
    if not lock.is_file() or lock.resolve() != lock:
        raise ValueError("缺少独立 worker 锁")
    with lock.open("r+b") as fh:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with socket.socket() as sock:
            if os.name == "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", DEFAULT_RL_BASE_PORT + worker))
        tmp = Path(tempfile.mkdtemp(prefix="highcost_", dir=src))
        try:
            dst = tmp/src.name
            dst.mkdir()
            for p in src.iterdir():
                if p.name in (".rl-worker.lock", "currentModule.txt", "rl_last_match.log"):
                    continue
                if p.name in ("profile", "modules", "th105", "tsk"):
                    if p.resolve() != p or any(t.is_symlink() or t.is_junction() for t in p.rglob("*")):
                        raise ValueError(f"拒绝带外部链接的游戏子目录：{p}")
                    shutil.copytree(p, dst/p.name)
                elif p.is_file() and p.resolve() == p:
                    if p.name.lower() in ("th123a.dat", "th123b.dat", "th123c.dat"):
                        os.link(p, dst/p.name)
                    else:
                        shutil.copy2(p, dst/p.name)
            (dst/"crashes").mkdir()
            (dst/"replay").mkdir()
            yield tmp
        finally:
            _cleanup_copy(tmp)


class SpellStats:
    """攒成率按有效小局计，宣言转化率按有合法首卡的小局计，避免长时间持卡加权。"""

    def __init__(self):
        self.totals = Counter()
        self.seen = set()
        self.thrown = self.hit = False

    def step(self, obs, out, side):
        o = obs[side]
        if o.is_new_round or o.is_new_match:
            self.seen.clear()
            self.thrown = self.hit = False
        if not o.active_battle:
            return
        cards = o.raw_frame.players[side].cards
        n = sum(c != 65535 for c in cards)
        def once(key):
            if key not in self.seen:
                self.seen.add(key)
                self.totals[key] += 1
        once("rounds")
        for cost in (4, 5):
            if n >= cost:
                once(f"funded_{cost}")
        nxt = out.obs[side].action_id
        first = int(cards[0]) if len(cards) else -1
        if first in (203, 205):
            if o.x_step["card"][0, 2] > 0:
                once(f"ready_{first}")
            if nxt == first + 400 and nxt != o.action_id:
                if f"ready_{first}" in self.seen:
                    once(f"converted_{first}")
                if first == 203:
                    self.thrown, self.hit = True, False
        # 桥接没有逐伤害来源，按成功进入 603 后的动作窗口归因，残留弹幕可能同时命中。
        if self.thrown and (o.action_id == 603 or nxt == 603):
            dealt = int(out.events[side].dealt)
            self.totals["throw_damage"] += dealt
            if dealt and not self.hit:
                self.totals["throw_hits"] += 1
                self.hit = True
        if nxt != 603 or out.round_done:
            self.thrown = False


def summarize(ledger):
    report = ledger.summary()
    counts = Counter()
    for pair in ledger.valid.values():
        if len(pair) != 2:
            continue
        for row in pair.values():
            info = row["behavior"]
            counts.update(info["special"])
            combat = info["combat"][row["cand_side"]]
            for key in ("cast_203", "cast_205", "giant_net_hp", "giant_frames"):
                counts[key] += combat.get(key, 0)
    def ratio(a, b):
        return round(counts[a]/counts[b], 5) if counts[b] else None
    report["special"] = dict(counts=counts,
        funded_4_rate=ratio("funded_4", "rounds"), funded_5_rate=ratio("funded_5", "rounds"),
        cast_203_rate=ratio("converted_203", "ready_203"), cast_205_rate=ratio("converted_205", "ready_205"),
        giant_net_hp=counts["giant_net_hp"], throw_hit_rate=ratio("throw_hits", "cast_203"),
        throw_damage=counts["throw_damage"])
    return report


def load_cpu(path):
    from suika_vnext import SuikaPolicyVNext, SuikaVNextConfig
    from suika_vnext.training.checkpoint import load_bc_checkpoint
    pkg = load_bc_checkpoint(path, map_location="cpu")
    net = SuikaPolicyVNext(SuikaVNextConfig(**pkg["model_cfg"])).eval()
    net.load_state_dict(pkg["model"], strict=True)
    train = pkg.get("train_cfg") or {}
    ppo = pkg["algorithm"] == "suika_vnext_ppo" or train.get("source_algorithm") == "suika_vnext_ppo"
    threshold = (2. if ppo and not train.get("enable_charge_hysteresis") else
                 float(train.get("charge_continue_threshold", .55)))
    return net, threshold


def play(env, players, side, decks, seed):
    from contextlib import ExitStack
    from suika_vnext import CppLiveAgentSession
    trace, spells = Behavior(), SpellStats()
    dealt = [0, 0]
    env.rng.seed(seed)
    with ExitStack() as stack:
        seats = [stack.enter_context(CppLiveAgentSession(net, seed=seed+i,
                 charge_continue_threshold=threshold)) for i,(net,threshold) in enumerate(players)]
        if side:
            seats.reverse()
        obs = env.reset(p1_deck=decks[side], p2_deck=decks[1-side], k_delays=(0,0),
                        p1_delay_range=(4,2), p2_delay_range=(4,2))
        frames = 0
        while True:
            keys = []
            for i, (session, o) in enumerate(zip(seats, obs)):
                if o.is_new_match:
                    session.reset_match()
                elif o.is_new_round:
                    session.reset_round()
                t = session.step_frame(o.x_step, face=o.face, action_id=o.action_id,
                                       sequence=o.sequence, pose=o.pose, cur_view=o.fair_view, side=i)
                keys.append((t.kx, t.ky, t.buttons_mask))
            out = env.step(*keys)
            trace.step(obs, keys, out)
            spells.step(obs, out, side)
            for i in (0,1):
                dealt[i] += int(out.events[i].dealt)
            frames += 1
            if out.match_done:
                return dict(p1_wins=out.p1_wins, p2_wins=out.p2_wins, hp_dealt=dealt, frames=frames,
                            truncated=out.truncated, voided=out.voided,
                            behavior={**trace.export(), "special": dict(spells.totals)})
            obs = out.obs


def evaluate(env, candidate, main, pool, args):
    rng = random.Random(args.seed)
    ledger = PairedResults(args.matches, args.retries)
    for pair in range(args.matches//2):
        decks = (pool[pair % len(pool)], draw_suika_deck(rng, skill_variant_mix_prob=0.))
        for side in (0,1):
            job = dict(pair=pair, cand_side=side, retries=0)
            while True:
                try:
                    response = play(env, (candidate,main), side, decks, args.seed+pair*101+job["retries"])
                except (EOFError, OSError, RuntimeError) as exc:
                    retry = ledger.finish(job, error=repr(exc))
                else:
                    retry = ledger.finish(job, response)
                print(json.dumps({**ledger.attempts[-1], "decks":decks}, ensure_ascii=False), flush=True)
                if not retry:
                    break
    return summarize(ledger)


def main():
    import torch
    from contextlib import closing
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, default=18)
    parser.add_argument("--workers-root", type=Path, default=DEFAULT_WORKERS_ROOT)
    parser.add_argument("--candidate", action="append", help="可重复指定 bc、exp_g30 或专项快照路径")
    parser.add_argument("--main", default="main_g29")
    parser.add_argument("--matches", type=int, default=16)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--deck-config", type=Path, default=ROOT/"configs/high_cost_decks.json")
    parser.add_argument("--report", type=Path, help="写出候选、对手和卡组均可复核的 JSON")
    args = parser.parse_args()
    if args.matches <= 0 or args.matches % 2 or args.retries < 0:
        parser.error("场数必须是正偶数，补赛次数不能为负")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    decks = load_deck_file(args.deck_config)
    if args.report and args.report.exists():
        parser.error("报告文件已存在，请指定新路径")
    main_path = resolve_model(args.main)
    opponent_hash = digest(main_path)
    opponent = load_cpu(main_path)
    reports = []
    failed = False
    with isolated_copy(args.workers_root, args.worker) as temp:
        with closing(HeadlessSuikaMirrorEnv(worker_id=args.worker, workers_root=temp,
                     existing_worker_only=True, max_round_frames=18000, qos="gaming", seed=args.seed)) as env:
            for name in (args.candidate or [str(RUN/"bc_seed/best.pt")]):
                path = resolve_model(name)
                candidate_hash = digest(path)
                report = evaluate(env, load_cpu(path), opponent, decks, args)
                failed |= report["matches"] != args.matches
                reports.append(dict(candidate=name, opponent=args.main, opponent_id=main_path.stem,
                                    candidate_sha256=candidate_hash, opponent_sha256=opponent_hash,
                                    decks_sha256=deck_digest(decks), seed=args.seed, **report))
                print(json.dumps(reports[-1], ensure_ascii=False), flush=True)
            # 先将完整报告写入并关闭文件，再释放游戏句柄与临时目录。
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                with args.report.open("x", encoding="utf-8") as f:
                    json.dump(reports[0] if len(reports) == 1 else reports, f, ensure_ascii=False, indent=2)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
