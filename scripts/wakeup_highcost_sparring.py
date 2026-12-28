"""用真实 203/205 宣言唤醒独立陪练，普通决策使用人类 BC 的前向 KL。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.finetune_highcost_seed import mixed_batch, validation_batches
from suika_vnext import SuikaPolicyVNext, SuikaVNextConfig
from suika_vnext.config import INVALID_INTENT, N_DIR
from suika_vnext.data.highcost import read_index
from suika_vnext.data.tbptt_loader import StatefulTBPTTPrefetcher, SPELL_PRESS_WEIGHT
from suika_vnext.live_catalog import resolve_model
from suika_vnext.losses import compute_bc_loss
from suika_vnext.optim import build_adamw
from suika_vnext.rl.highcost_files import EXPERIMENT, digest, fresh_output
from suika_vnext.rl.ppo_loss import compute_tree_forward_kl
from suika_vnext.training.bc_trainer import batch_to_device, cosine_lr_at, resolve_device_and_bf16
from suika_vnext.training.checkpoint import load_bc_checkpoint, save_bc_checkpoint


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", default="bc")
    p.add_argument("--anchor", default="bc", help="固定的人类 BC 权重")
    p.add_argument("--index", type=Path, default=EXPERIMENT/"events.jsonl")
    p.add_argument("--shards-root", type=Path, default=Path(os.environ.get("SOKU_SHARDS_DIR", "data/shards")))
    p.add_argument("--out", type=Path, default=EXPERIMENT/"wakeup")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--slots", type=int, nargs=3, default=[8,12,12], metavar=("S4","C203","C205"))
    p.add_argument("--bc-kl", type=float, default=1.)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="auto")
    p.add_argument("--val-steps", type=int, default=12)
    p.add_argument("--in-process", action="store_true")
    a = p.parse_args(argv)
    if min(a.slots) < 1 or min(a.steps, a.val_steps) < 1 or not all(
            math.isfinite(x) and x > 0 for x in (a.lr, a.bc_kl)):
        p.error("槽位、步数、学习率和 Teacher KL 均须为正数")
    return a


def key_masks(y):
    active = y["sup"].bool() & (y["weight"] > 0)
    return active, active & (y["weight"] == SPELL_PRESS_WEIGHT), active & (y["weight"] == 1)


def forward(net, teacher, x, y, states, coef):
    # 教师和学生分别携带跨块状态，输入、重置位置完全一致，关闭随机特征丢弃。
    with torch.no_grad():
        reference, _, _, hidden = teacher.forward_sequence(
            x, state_init=states[1], reset_mask=y["reset_mask"], round_reset_mask=y["round_reset_mask"],
            return_state=True, extra_dropout_p=0.)
    bc, info = compute_bc_loss(net, x, y, state_init=states[0], return_state=True, aux_weights={},
                               extra_dropout_p=0., return_decisions=True, sync_metrics=False)
    active, key, ordinary = key_masks(y)
    feat = info["decision_features"]
    kl, _ = compute_tree_forward_kl(net, teacher, feat[ordinary], reference[ordinary],
                                   y["intent"][ordinary], y["dir"][ordinary],
                                   y["btn"][ordinary], y["trig"][ordinary])
    drift = kl.sum() / ordinary.sum().clamp_min(1)
    return (bc + coef*drift, (info["next_state"], hidden["next_state"]),
            (feat, info["decision_nll"], active, key, ordinary, kl))


@torch.no_grad()
def spell_probability(net, feat):
    # P(直按) × 所有方向下的开卡边缘概率，不能假设模型会选真人方向。
    n = len(feat)
    if not n:
        return feat.new_empty(0)
    root = net.intent_logits(feat).float()
    root[:, INVALID_INTENT] = -1e9
    directions = net.dir_logits(feat).float().softmax(-1)
    ids = torch.arange(N_DIR, device=feat.device).repeat(n)
    press = net.btn_logits(feat.repeat_interleave(N_DIR, 0), ids)[:,5].float().sigmoid()
    return root.softmax(-1)[:,0] * (directions * press.view(n,N_DIR)).sum(-1)


@torch.no_grad()
def validate(net, teacher, val, device, amp):
    report = {}
    for label, stream in val.items():
        states = (None,None)
        total = count = key_sum = p_sum = keys = kl_sum = ordinary_count = 0
        for batch in stream:
            x, y = batch_to_device(*batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                _, states, metrics = forward(net, teacher, x, y, states, 0.)
                feat, nll, valid, key, ordinary, kl = metrics
                p_sum += float(spell_probability(net, feat[key]).sum())
            count += int(valid.sum())
            total += float(nll[valid].sum())
            keys += int(key.sum())
            key_sum += float(nll[key].sum())
            ordinary_count += int(ordinary.sum())
            kl_sum += float(kl.sum())
        if not count or not all(map(math.isfinite, (total, key_sum, p_sum, kl_sum))):
            raise ValueError(f"{label} 验证无有效决策或结果不有限")
        report[label] = dict(nll=total/count, key_frames=keys, key_nll=key_sum/keys if keys else None,
                             spell_probability=p_sum/keys if keys else None,
                             bc_kl=kl_sum/ordinary_count if ordinary_count else None)
    return report


def train(a):
    src = resolve_model(a.init)
    idx = read_index(a.index, a.shards_root, wakeup=True)
    pkg = load_bc_checkpoint(src, map_location="cpu")
    device, amp = resolve_device_and_bf16(a.device, "auto")
    torch.manual_seed(a.seed)
    net = SuikaPolicyVNext(SuikaVNextConfig(**pkg["model_cfg"])).to(device).eval()
    net.load_state_dict(pkg["model"], strict=True)
    anchor = resolve_model(a.anchor)
    reference = load_bc_checkpoint(anchor, map_location="cpu")
    if reference["algorithm"] != "suika_vnext_bc":
        raise ValueError("--anchor 需要固定的人类 BC 权重")
    teacher = deepcopy(net).eval().requires_grad_(False)
    teacher.load_state_dict(reference["model"], strict=True)
    opt = build_adamw(net, lr=a.lr, weight_decay=1e-4)
    out = fresh_output(a.out, [src, anchor])
    val = validation_batches(idx, a, 256)
    cfg = dict(anchor_sha256=digest(anchor), init_from=str(src), init_sha256=digest(src), source_algorithm=pkg["algorithm"],
               slots=a.slots, bc_kl=a.bc_kl, lr=a.lr, total_steps=a.steps, seed=a.seed,
               seq_len=256, batch_size=sum(a.slots), index=str(a.index), weight_decay=1e-4)
    with ExitStack() as stack:
        log = stack.enter_context((out/"metrics.jsonl").open("x", encoding="utf8"))
        streams = [stack.enter_context(StatefulTBPTTPrefetcher(
            idx["train", card], batch_size=n, seq_len=256, seed=a.seed+card,
            num_workers=0 if a.in_process else math.gcd(n, workers)))
            for n,card,workers in zip(a.slots, (0,203,205), (2,3,3))]
        states = (None, None)
        for step in range(a.steps+1):
            if step:
                lr = cosine_lr_at(step-1, a.steps-1, a.lr, a.lr*.2, warmup_steps=0)
                for group in opt.param_groups:
                    group["lr"] = lr
                x,y = batch_to_device(*mixed_batch(streams), device, pin_memory=device.type=="cuda")
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    loss, states, _ = forward(net, teacher, x, y, states, a.bc_kl)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            if step % 100 and step != a.steps:
                continue
            metrics = validate(net, teacher, val, device, amp)
            row = {"step": step, **metrics}
            print(json.dumps(row), flush=True)
            print(json.dumps(row), file=log, flush=True)
            if step:
                save_bc_checkpoint(out/f"ckpt_{step:07d}.pt", net, opt, step=step, stage=3,
                                   frames_seen=sum(a.slots)*256*step, train_cfg=cfg,
                                   best_val_nll=metrics["regular"]["nll"], extra=row)


if __name__ == "__main__":
    torch.set_num_threads(4)
    train(arguments())
