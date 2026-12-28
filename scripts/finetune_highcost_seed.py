"""从校准 BC 独立微调高费陪练。默认 20 个 S4 内战槽位，203 和 205 各 6 个。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from suika_vnext import SuikaPolicyVNext, SuikaVNextConfig
from suika_vnext.data.highcost import read_index
from suika_vnext.data.tbptt_loader import StatefulTBPTTPrefetcher
from suika_vnext.losses import compute_bc_loss
from suika_vnext.optim import build_adamw
from suika_vnext.training.bc_trainer import batch_to_device, cosine_lr_at, resolve_device_and_bf16
from suika_vnext.training.checkpoint import load_bc_checkpoint, save_bc_checkpoint

BASE = ROOT/"runs/bc_v1_curriculum/s4/best_calibrated.pt"
RUN = ROOT/"runs/sparring_highcost_v1"
GROUPS = ((0, 20, 4), (203, 6, 2), (205, 6, 2))


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", type=Path, default=BASE)
    p.add_argument("--out", type=Path, default=RUN/"bc_seed")
    p.add_argument("--index", type=Path, default=RUN/"events.jsonl")
    p.add_argument("--shards-root", type=Path, default=Path(os.environ.get("SOKU_SHARDS_DIR", "data/shards")))
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--in-process", action="store_true", help="单进程数据加载，供小样本验证")
    p.add_argument("--val-steps", type=int, default=8)
    args = p.parse_args(argv)
    if not 1 <= args.steps <= 1500 or args.val_steps < 1:
        p.error("steps 必须在 1～1500 之间，val-steps 必须为正")
    return args


def mixed_batch(streams):
    # 槽位顺序固定，不能在 chunk 间洗牌，否则上一段的对手记忆会传到另一条轨迹。
    acquired = []
    try:
        for stream in streams:
            slot, x, y = stream.acquire_ring_views()
            acquired.append((stream, slot, x, y))
        return tuple({k: np.concatenate([part[idx][k] for part in acquired], axis=0)
                      for k in acquired[0][idx]} for idx in (2, 3))
    finally:
        for stream, slot, _, _ in acquired:
            stream.release_ring_slot(slot)


def validation_batches(indexes, args, seq_len):
    # 固定随机种子和输入延迟，同一组样本用于开训前及所有快照。
    batches = {}
    for card, _, _ in GROUPS:
        with StatefulTBPTTPrefetcher(indexes["val", card], batch_size=2, seq_len=seq_len,
                                    seed=args.seed+card, fixed_K=2, num_workers=0) as source:
            batches[str(card or "regular")] = [source.next_batch() for _ in range(args.val_steps)]
    return batches


@torch.no_grad()
def validate(net, batches, device, bf16):
    net.eval()
    result = {}
    for name, group in batches.items():
        state, n, total = None, 0, 0.
        for x, y in group:
            xb, yb = batch_to_device(x, y, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                _, stats = compute_bc_loss(net, xb, yb, state_init=state, extra_dropout_p=0.,
                                           return_state=True, sync_metrics=False)
            state = stats["next_state"]
            count = float((y["sup"] * y["weight"]).sum())
            total += count * float(stats["loss_action"])
            n += count
        if n <= 0 or not np.isfinite(total):
            raise ValueError(f"验证集 {name} 没有可用的监督决策或 NLL 非有限")
        result[name] = total / n
    net.train()
    return result


def train(args, *, seq_len=256):
    out = args.out.resolve()
    if out == args.init.resolve().parent or out.is_relative_to((ROOT/"runs/bc_v1_curriculum").resolve()):
        raise ValueError("请使用独立目录，禁止覆盖 BC 锚点")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"输出目录非空，请指定新目录：{out}")
    indexes = read_index(args.index, args.shards_root)
    pkg = load_bc_checkpoint(args.init, map_location="cpu")
    if pkg["algorithm"] != "suika_vnext_bc" or pkg["stage"] != 3:
        raise ValueError("专项种子要求 S4 BC 起点")
    device, bf16 = resolve_device_and_bf16(args.device, "auto")
    torch.manual_seed(args.seed)
    net = SuikaPolicyVNext(SuikaVNextConfig(**pkg["model_cfg"])).to(device)
    net.load_state_dict(pkg["model"], strict=True)
    opt = build_adamw(net, lr=5e-6, weight_decay=1e-4, film_stem_lr_mult=1.)
    cfg = dict(stage=3, init_from=str(args.init), index=str(args.index), seed=args.seed,
               total_steps=args.steps, seq_len=seq_len, batch_size=32, lr=5e-6, lr_final=1e-6,
               weight_decay=1e-4, card_pos_weight=1., slots=[n for _, n, _ in GROUPS])
    val = validation_batches(indexes, args, seq_len)
    out.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")
    with ExitStack() as stack:
        log = stack.enter_context((out/"metrics.jsonl").open("x", encoding="utf-8"))
        streams = [stack.enter_context(StatefulTBPTTPrefetcher(
            indexes["train", card], batch_size=n, seq_len=seq_len, seed=args.seed+card,
            num_workers=0 if args.in_process else workers, ring_slots=3))
            for card, n, workers in GROUPS]
        state = None
        for step in range(args.steps+1):
            if step:
                lr = cosine_lr_at(step-1, args.steps-1, 5e-6, 1e-6, warmup_steps=0)
                for group in opt.param_groups:
                    group["lr"] = lr
                xb, yb = batch_to_device(*mixed_batch(streams), device, pin_memory=device.type=="cuda")
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                    loss, metrics = compute_bc_loss(net, xb, yb, state_init=state, return_state=True,
                                                    sync_metrics=False, card_pos_weight=1.)
                state = metrics["next_state"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                if step % 25 == 0:
                    print(f"step={step} lr={lr:.3g} train_nll={float(metrics['loss_action']):.5f}", flush=True)
            if step % 250 and step != args.steps:
                continue
            nll = validate(net, val, device, bf16)
            score = sum(nll[str(c or "regular")]*n for c, n, _ in GROUPS) / 32
            row = dict(step=step, val_nll=nll, weighted_nll=score)
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps(row), flush=True)
            if step == 0:
                continue
            improved = score < best_score
            best_score = min(best_score, score)
            names = [f"ckpt_{step:07d}.pt"] + (["best.pt"] if improved else [])
            for name in names:
                save_bc_checkpoint(out/name, net, opt, step=step, stage=3, frames_seen=32*seq_len*step,
                                   best_val_nll=best_score, train_cfg=cfg, extra=row)
    return out/"best.pt"


if __name__ == "__main__":
    torch.set_num_threads(4)
    print(train(arguments()))
