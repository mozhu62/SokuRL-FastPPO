"""独立外部盲测。只用空闲 worker 的临时副本，不写联赛或常驻盲测的成绩文件。"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import blind_exam_watcher as blind
from scripts.eval_highcost_sparring import isolated_copy
from suika_vnext.live_catalog import model_kind, resolve_model
from suika_vnext.rl.highcost_files import digest


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=int, default=18)
    p.add_argument("--workers-root", type=Path, default=blind.DEFAULT_WORKERS_ROOT)
    p.add_argument("--candidate", required=True, help="V-Next 模型代号或 .pt 路径")
    p.add_argument("--opponent", default="yidhar_b88")
    p.add_argument("--opponent-kind", choices=("vnext","yidhar_v13"), help="自定义外部模型路径可指定加载器")
    p.add_argument("--matches", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--report", type=Path)
    args = p.parse_args(argv)
    if not 18 <= args.worker <= 65535-blind.DEFAULT_RL_BASE_PORT or args.worker == 20:
        p.error("只允许空闲的 worker18 及以上，worker20 端口留给观战")
    if args.matches <= 0 or args.matches % 2:
        p.error("场数必须为正偶数")
    if args.report and args.report.exists():
        p.error("报告已存在，请指定新文件")
    if model_kind(args.candidate) != "vnext":
        p.error("候选必须是 V-Next 权重")
    return args


def main(argv=None):
    a = arguments(argv)
    candidate = resolve_model(a.candidate).resolve(strict=True)
    opponent = resolve_model(a.opponent).resolve()
    if not opponent.is_file():
        raise FileNotFoundError(f"请设置 SOKU_BLIND_OPPONENT_CKPT 或用 --opponent 指定权重：{opponent}")
    kind = a.opponent_kind or model_kind(a.opponent)
    fingerprint = digest(candidate)
    blind.torch.set_num_threads(2)
    blind.torch.manual_seed(a.seed)
    with isolated_copy(a.workers_root, a.worker) as root:
        with closing(blind.HeadlessSuikaMirrorEnv(
                worker_id=a.worker, workers_root=root, existing_worker_only=True,
                persistent_batch=True, qos="gaming", seed=a.seed, max_round_frames=18000)) as env:
            slot = blind._EvalWorkerSlot(a.worker, workers_root=root, base_port=blind.DEFAULT_RL_BASE_PORT,
                                         opp_ckpt=opponent, opp_kind=kind, seed=a.seed, existing_env=env)
            result = blind.run_symmetric_blind_exam(
                [slot], cand_id=a.candidate, cand_ckpt=candidate, opp_id=a.opponent,
                n_pairs=a.matches//2, seed=a.seed)
            complete = result["matches"] == a.matches and not result["incomplete_pairs"]
            result.update(candidate_sha256=fingerprint, opponent_kind=kind,
                          passed_14_of_16=(complete and result["wins"] >= 14) if a.matches == 16 else None)
            # 清理目录前先关闭报告文件。异常或缺对也保留完整审计结果。
            if a.report:
                a.report.parent.mkdir(parents=True, exist_ok=True)
                with a.report.open("x", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return int(not complete)


if __name__ == "__main__":
    raise SystemExit(main())
