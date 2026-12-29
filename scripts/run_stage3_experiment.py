"""单次运行一条独立 Stage 3 分支，禁止向正式联赛回写结果。"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from suika_vnext.data.capture import ensure_private_workers
from suika_vnext.rl.experiments import prepare
from suika_vnext.rl.highcost_files import digest, exclusive_file
from suika_vnext.rl.ppo_trainer import SuikaMirrorPPOTrainer
from suika_vnext.training.checkpoint import CKPT_ALGORITHM_PPO, load_bc_checkpoint


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, default=ROOT/"configs/profiles/suika_mirror.json")
    p.add_argument("--experiment", choices=["P2","P3","P4"], default="P2")
    p.add_argument("--arm", help="使用配置样板中本实验的一组参数，默认取第一组")
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--agent-id", help="起点权重在胜率矩阵中的 ID，默认取文件名")
    p.add_argument("--league-dir", type=Path)
    p.add_argument("--pool-json", type=Path, help="原始 pool.json 或同实验第一支的 frozen_pool.json")
    p.add_argument("--weights-json", type=Path, help="对手 ID 到固定抽样权重的 JSON 映射")
    p.add_argument("--anchor-ckpt", type=Path, help="人类 BC 对战锚点")
    p.add_argument("--kl-coef", type=float)
    primary = p.add_mutually_exclusive_group()
    primary.add_argument("--kl-teacher-ckpt", type=Path)
    primary.add_argument("--use-active-milestone-teacher", action="store_true")
    p.add_argument("--secondary-kl-teacher-ckpt", type=Path)
    p.add_argument("--secondary-kl-coef", type=float)
    p.add_argument("--entropy-ref-ckpt", type=Path)
    p.add_argument("--workers", type=int)
    p.add_argument("--seed", type=int, help="覆盖断点中的抽样随机状态")
    p.add_argument("--frames", type=int)
    p.add_argument("--device", default="auto")
    p.add_argument("--reset-optimizers", action="store_true")
    p.add_argument("--reset-entropy", action="store_true")
    p.add_argument("--prepare-only", action="store_true", help="仅校验配置并冻结输入，不启动游戏")
    return p.parse_args(argv)


def restore(trainer, args):
    # 构造函数已从同一份冻结输入加载 Actor 和 Critic。这里只恢复训练状态，不接续旧游戏。
    pkg = load_bc_checkpoint(trainer.cfg.init_ckpt, map_location="cpu", expected_cfg=trainer.model_cfg)
    if pkg["algorithm"] != CKPT_ALGORITHM_PPO:
        return
    extra = pkg.get("extra") or {}
    if not args.reset_optimizers:
        trainer.actor_opt.load_state_dict(pkg["optimizer"])
        trainer.critic_opt.load_state_dict(pkg["critic_optimizer"])
    if not args.reset_entropy and "entropy_ctrl" in pkg:
        trainer.entropy_ctrl.load_state_dict(pkg["entropy_ctrl"])
    trainer.frames_seen = int(pkg["frames_seen"])
    trainer.update_idx = int(pkg["step"])
    if pkg.get("train_cfg",{}).get("gamma",.995) == trainer.cfg.gamma:
        trainer.warmup_remaining = int(extra.get("warmup_remaining",0))
    if args.seed is not None:
        torch.manual_seed(args.seed)
        return
    if "sampling_rng" in extra:
        trainer.rng.setstate(extra["sampling_rng"])
        trainer.gen.set_state(extra["rollout_rng"])
        for generator, state in zip(trainer._rival_gens,extra["rival_rng"]):
            generator.set_state(state)
    if pkg.get("rng_cpu") is not None:
        torch.set_rng_state(pkg["rng_cpu"])
    if trainer.device.type == "cuda" and pkg.get("rng_cuda"):
        torch.cuda.set_rng_state_all(pkg["rng_cuda"])


def write_final_metadata(path, meta):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    stream = tmp.open("x",encoding="utf8")
    try:
        with stream as f:
            json.dump(meta,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def train(trainer, args, rivals, weights, updates, meta):
    out = Path(trainer.cfg.out_dir)
    restore(trainer,args)
    trainer.set_opponent_distribution(rivals,[weights[r.rival_id] for r in rivals])
    # 只记录结果，不调用联赛的在线胜率反馈、入池或冠军发布逻辑。
    with (out/"train_log.jsonl").open("x",encoding="utf8") as log:
        for i in range(1,updates+1):
            if (out/"STOP").is_file():
                trainer.save_checkpoint(out/"interrupted.pt",extra={"branch_updates":i-1,
                                        "role":meta["role"], "init_agent_id":meta["init_agent_id"]})
                return False
            metrics = trainer.step_update()
            row = dict(metrics, branch_update=i, branch_env_frames=i*trainer.cfg.rollout_steps*trainer.cfg.num_workers)
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=log,flush=True)
            print(json.dumps({k:v for k,v in row.items() if k not in ("matches","combat")}),flush=True)
    trainer.save_checkpoint(out/"final.pt",extra={"role":meta["role"],"branch_updates":updates,
                            "init_agent_id":meta["init_agent_id"],
                            "frozen_pool_sha256":meta["frozen_pool_sha256"]})
    meta["final_sha256"] = digest(out/"final.pt")
    meta["status"] = "completed"
    write_final_metadata(out/"experiment_meta.json",meta)
    return True


def main(argv=None):
    args = arguments(argv)
    cfg,rivals,weights,updates,meta = prepare(args)
    print(f"已冻结 {len(rivals)} 个对手，计划 {updates} 次更新，输出目录 {cfg.out_dir}",flush=True)
    if args.prepare_only:
        return 0
    (ROOT/"runs").mkdir(exist_ok=True)
    with exclusive_file(ROOT/"runs/.stage3-experiment.lock"):
        # 启动并发子进程前串行准备实验专用目录，不能共用正式联赛 worker。
        ensure_private_workers(cfg.num_workers, workers_root=Path(cfg.workers_root))
        with closing(SuikaMirrorPPOTrainer(cfg)) as trainer:
            return 0 if train(trainer,args,rivals,weights,updates,meta) else 1


if __name__ == "__main__":
    raise SystemExit(main())
