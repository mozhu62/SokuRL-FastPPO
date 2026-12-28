"""联赛暂停后离线注册已复评的专项陪练。无训练器、无环境、无 PyTorch。"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from suika_vnext.rl.decks import load_deck_file
from suika_vnext.rl.highcost_files import DECKS, LEAGUE, check_paused, deck_digest, digest, exclusive_file, paused_transaction
from suika_vnext.rl.payoff import SymmetricPayoffMatrix

FILES = ("pool.json", "payoff_matrix.json", "league_state.json")
JOURNAL = ".highcost-pending"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def checked_score(report):
    """每对每侧仅计一场真实完赛，允许失败尝试，但不能缺边或重复计入。"""
    n = report["scheduled"]
    if (type(n) is not int or n <= 0 or n % 2 or report["matches"] != n
            or report["incomplete_pairs"] != 0 or report["attempts"] != len(report["outcomes"])):
        raise ValueError("复评场数不足或换边未完成")
    valid = {}
    for row in report["outcomes"]:
        pair, side = row["pair"], row["cand_side"]
        if type(pair) is not int or type(side) is not int or not 0 <= pair < n//2 or side not in (0,1):
            raise ValueError("非法换边编号")
        if row["terminated"] is not True:
            if not (row["voided"] or row["truncated"]):
                raise ValueError("缺少有效的结束原因")
            continue
        rounds = row["rounds"]
        if (row["voided"] or row["truncated"] or (pair,side) in valid or len(rounds) != 2
                or any(type(x) is not int for x in rounds) or sorted(rounds) not in ([0,2],[1,2])
                or row["won"] is not (rounds[side] == 2) or row["frames"] <= 0):
            raise ValueError("重复对局或比分无效")
        valid[pair,side] = row["won"]
    wins = sum(valid.values())
    if (len(valid) != n or wins != report["wins"] or n-wins != report["losses"]
            or abs(float(report["sym_win_rate"])-round(wins/n,4)) > .000051):
        raise ValueError("逐场结果与汇总不一致")
    return wins, n-wins


def review_files(paths, checkpoint_hash, decks, opponents):
    seen, scores = set(), {}
    for path in paths:
        data = read_json(Path(path))
        reports = data if isinstance(data, list) else [data]
        selected = [r for r in reports if r.get("candidate_sha256") == checkpoint_hash]
        if not selected:
            raise ValueError("未找到匹配权重的复评，请用新版评测脚本 --report 导出")
        for report in selected:
            opp = report["opponent_id"]
            if opp not in opponents:
                raise ValueError(f"对手未入池：{opp}")
            if (report["opponent_sha256"] != digest(opponents[opp]["ckpt_path"])
                    or report["decks_sha256"] != deck_digest(decks)):
                raise ValueError("对手权重或评测卡组与注册内容不符")
            key = (opp, int(report["seed"]))
            if key in seen:
                raise ValueError("同一对手、同一随机种子不可重复登记")
            seen.add(key)
            wins, losses = checked_score(report)
            prev = scores.get(opp, (0,0))
            scores[opp] = (prev[0]+wins, prev[1]+losses)
    if not scores:
        raise ValueError("至少需要一份有效复评")
    return scores


def destinations(root, name):
    if not re.fullmatch(r"exp_[A-Za-z0-9_]+", name):
        raise ValueError("陪练 ID 必须以 exp_ 开头并仅使用字母、数字和下划线")
    pool = root/"pool"
    if pool.resolve() != pool or not pool.is_dir():
        raise ValueError("冻结池目录不存在或包含重定向")
    return pool/f"{name}.pt", pool/f"{name}_decks.json"


@contextmanager
def staging_dir(parent):
    # Windows 同卷移动会保留源 ACL。用普通目录继承目标父目录权限，避免 mkdtemp 的 0700。
    stage = parent/f".highcost-stage-{os.getpid()}-{time.time_ns()}"
    stage.mkdir(exist_ok=False)
    try:
        yield stage
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def restore(root):
    pending = root/JOURNAL
    if pending.resolve() != pending:
        raise ValueError("拒绝恢复外部链接")
    name = read_json(pending/"journal.json")["rival_id"]
    paths = destinations(root, name)
    # 旧版 pending 可能带受限 ACL。仅复制备份内容，在根目录下重新继承权限。
    with staging_dir(root) as stage:
        for filename in FILES:
            tmp = stage/("restore-"+filename)
            shutil.copyfile(pending/("old-"+filename), tmp)
            os.replace(tmp, root/filename)
    for p in paths:
        p.unlink(missing_ok=True)
    finish(root)


def finish(root):
    # 原子移走恢复标志是提交点，清理失败不能导致下次误回滚。
    done = root/f".highcost-done-{time.time_ns()}"
    os.replace(root/JOURNAL, done)
    shutil.rmtree(done, ignore_errors=True)


def commit(root, name, checkpoint, checkpoint_hash, decks, contents):
    dest = destinations(root, name)
    pending = root/JOURNAL
    with staging_dir(root) as stage, staging_dir(dest[0].parent) as pool_stage:
        for filename, data in zip(FILES, contents):
            shutil.copyfile(root/filename, stage/("old-"+filename))
            write_json(stage/filename, data)
        shutil.copyfile(checkpoint, pool_stage/"frozen.pt")
        if digest(pool_stage/"frozen.pt") != checkpoint_hash:
            raise ValueError("复评权重在复制期间发生变化")
        write_json(pool_stage/"decks.json", decks)
        write_json(stage/"journal.json", {"rival_id":name})
        check_paused(root)
        os.replace(stage, pending)
        try:
            # 三份文件不能一次 rename。停机独占期间逐项原子替换，最后提交状态。
            for src, dst in zip(("frozen.pt","decks.json"), dest):
                os.replace(pool_stage/src, dst)
            for filename in FILES:
                os.replace(pending/filename, root/filename)
            finish(root)
        except BaseException:
            restore(root)
            raise


def register(root, name, checkpoint, config, reports, *, dry_run=False):
    root = Path(root).resolve(strict=True)
    check_paused(root)
    with paused_transaction(root), exclusive_file(root/".highcost.lock"):
        if (root/JOURNAL).exists():
            raise RuntimeError("上次提交未完成，请保持 STOP 并执行 --recover")
        model, deck_file = destinations(root, name)
        pool, raw, state = (read_json(root/file) for file in FILES)
        opponents = {r["rival_id"]:r for r in pool}
        if (len(opponents) != len(pool) or len(raw["agents"]) != len(pool)
                or set(raw["agents"]) != set(opponents)):
            raise ValueError("对手池与正式矩阵不一致")
        if name in opponents or any(os.path.lexists(p) for p in (model,deck_file)):
            raise FileExistsError(f"拒绝覆盖冻结陪练 {name}")
        checkpoint = Path(checkpoint).resolve(strict=True)
        with zipfile.ZipFile(checkpoint) as z:
            if not any(n.endswith("/data.pkl") for n in z.namelist()):
                raise ValueError("不是 PyTorch 权重归档")
        sha = digest(checkpoint)
        decks = load_deck_file(config)
        scores = review_files(reports, sha, decks, opponents)
        payoff = SymmetricPayoffMatrix.from_dict(raw)
        payoff.ensure_agent(name)
        for opp, (w,l) in scores.items():
            payoff.record_matches(name, opp, wins_a=w, losses_a=l)
        pool.append(dict(rival_id=name, kind="vnext", role="exploiter", generation=state["gen"],
                         ckpt_path=str(model), deck_config=str(deck_file), deck_pool=decks,
                         skill_variant_mix_prob=0., fixed_anchor=False,
                         temperature=1., btn_temp=1., intent_temp=1., hold_temp=1.))
        state.setdefault("registered_sparring", {})[name] = dict(
            sha256=sha, decks_sha256=deck_digest(decks), results=scores, ts=time.time())
        state["updated_ts"] = time.time()
        contents = (pool, payoff.to_dict(), state)
        if not dry_run:
            commit(root, name, checkpoint, sha, decks, contents)
        return dict(rival_id=name, pool_size=len(pool), results=scores, dry_run=dry_run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--league", type=Path, default=LEAGUE)
    p.add_argument("--rival-id", default="exp_highcost_v1")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--deck-config", type=Path, default=DECKS)
    p.add_argument("--eval-json", "--reports", type=Path, nargs="+")
    op = p.add_mutually_exclusive_group()
    op.add_argument("--recover", action="store_true")
    op.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.recover:
        root = args.league.resolve(strict=True)
        check_paused(root)
        with paused_transaction(root), exclusive_file(root/".highcost.lock"):
            restore(root)
        print("已恢复注册前的三份联赛文件。")
        return
    if not args.checkpoint or not args.eval_json:
        p.error("需要 --checkpoint 和 --eval-json")
    print(json.dumps(register(args.league, args.rival_id, args.checkpoint, args.deck_config,
                              args.eval_json, dry_run=args.dry_run), ensure_ascii=False))


if __name__ == "__main__":
    main()
