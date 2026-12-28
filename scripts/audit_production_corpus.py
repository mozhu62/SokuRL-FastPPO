"""
Full-Corpus Production Integrity, Closed-Loop Controller, Tactical Object Pool,
and BF16 GPU training readiness checks for a local corpus.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from suika_vnext.controller import MacroExecutorVNext, ego_dir_from_world
from suika_vnext.data import assemble_vnext, load_vnext_shard_zst, sample_sequence_batch_from_blocks
from suika_vnext.features import is_tactical_object_token
from suika_vnext.losses import compute_bc_loss
from suika_vnext.model import SuikaPolicyVNext
from suika_vnext.optim import build_adamw


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    shards_root = Path(os.environ.get("SOKU_SHARDS_DIR", "data/shards"))
    manifest_path = Path(r"data/vnext_manifest.jsonl")
    manifest_rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert manifest_rows, "Empty manifest"

    train_shards: list[Path] = []
    val_shards: list[Path] = []
    tmp_files: list[str] = []
    tiny_files: list[str] = []
    tot_bytes = 0
    train_buckets: set[str] = set()
    val_buckets: set[str] = set()

    for split_name, dst_list, b_set in [
        ("train", train_shards, train_buckets),
        ("val", val_shards, val_buckets),
    ]:
        sp_dir = shards_root / split_name
        for root_s, _, files in os.walk(sp_dir):
            for fn in files:
                fp = Path(root_s) / fn
                if fn.endswith(".tmp"):
                    tmp_files.append(str(fp))
                elif fn.endswith(".vnext.zst"):
                    sz = fp.stat().st_size
                    if sz <= 64:
                        tiny_files.append(str(fp))
                    tot_bytes += sz
                    dst_list.append(fp)
                    b_set.add(fp.parent.name)

    assert len(tmp_files) == 0, f"Found leftover tmp files: {tmp_files}"
    assert len(tiny_files) == 0, f"Found tiny/corrupt files: {tiny_files}"
    assert len(train_buckets) == 256 and len(val_buckets) == 256, (
        f"Expected 256 buckets per split, got train={len(train_buckets)}, val={len(val_buckets)}"
    )

    # Cross-check exact manifest accounting against progress log
    prog_path = shards_root / "extract_progress.jsonl"
    latest_status: dict[str, dict] = {}
    with prog_path.open("r", encoding="utf-8") as pf:
        for ln in pf:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            mid = str(rec["match_id"])
            if rec["status"] == "ok" or mid not in latest_status or latest_status[mid]["status"] != "ok":
                latest_status[mid] = rec

    total_shards = len(train_shards) + len(val_shards)
    non_ok_records = [r for r in latest_status.values() if r["status"] != "ok"]
    assert total_shards + len(non_ok_records) == len(manifest_rows), (
        f"Accounting mismatch: {total_shards} shards + {len(non_ok_records)} non-ok != {len(manifest_rows)}"
    )

    # Stratified random 32-shard closed-loop & tactical-object closure audit
    rng = random.Random(20261226)
    sample_paths = rng.sample(sorted(train_shards), 20) + rng.sample(sorted(val_shards), 12)
    blocks = []
    tot_sup = 0
    tot_drains = 0
    tot_drains_on_sup = 0
    tot_sup_visited = 0
    direct_total = 0
    direct_exact = 0
    tot_obj_rejected = 0

    for sp in sample_paths:
        blk, _ = load_vnext_shard_zst(sp)
        assert blk.n_frames >= 180
        assert "s1_player_weights" in blk.meta and "s2_player_weights" in blk.meta
        blocks.append(blk)
        c = blk.cache
        for side, ld in blk.labels_by_side.items():
            p8 = np.asarray(c.p_i8[:, side])
            for ss, se in blk.meta["segments"]:
                if se - ss <= 1:
                    continue
                tot_sup += int(ld["sup"][ss:se].sum())
                ex_or = MacroExecutorVNext()
                visited_or: set[int] = set()
                active_iy = 0
                for t in range(ss, se):
                    if t > ss and bool(ld["intr"][t]):
                        ex_or.maybe_interrupt(True)
                    f_cur = int(p8[t, 0])
                    gt_kx = int(p8[t + 1, 2])
                    gt_ky = int(p8[t + 1, 3])
                    gt_btn = int(p8[t + 1, 4]) & 0x3F
                    if not ex_or.is_busy:
                        tot_drains += 1
                        if bool(ld["sup"][t]):
                            tot_drains_on_sup += 1
                            visited_or.add(t)
                        iy_t = int(ld["iy"][t])
                        tr_t = int(ld["trig"][t])
                        hy_t = int(ld["hold_y"][t])
                        d_ego = ego_dir_from_world(gt_kx, gt_ky, f_cur) if iy_t == 0 else 0
                        b_in = gt_btn if iy_t == 0 else 0
                        active_iy = iy_t
                        em_kx, em_ky, em_btn = ex_or.tick(iy_t, d_ego, b_in, tr_t, hy_t, face=f_cur)
                    else:
                        em_kx, em_ky, em_btn = ex_or.tick(0, 0, 0, 0, 0, face=f_cur)
                    if active_iy == 0:
                        direct_total += 1
                        if em_kx == gt_kx and em_ky == gt_ky and em_btn == gt_btn:
                            direct_exact += 1
                tot_sup_visited += len(visited_or)

        s0 = int(blk.meta["stage1_sides"][0]) if blk.meta["stage1_sides"] else int(blk.meta["stage2_sides"][0])
        ss0, se0 = blk.meta["segments"][0]
        sg = np.linspace(ss0 + 4, se0 - 2, num=min(16, max(1, se0 - ss0 - 6)), dtype=np.int64)
        ld0 = blk.labels_by_side[s0]
        xo = assemble_vnext(
            blk,
            sg,
            np.full(len(sg), s0),
            sg - ld0["back"][sg].astype(np.int64),
            ld0["ready"][sg],
            np.zeros(len(sg), dtype=np.int64),
        )
        for pool_k, mask_k in [("obj_e", "obj_e_mask"), ("obj_b", "obj_b_mask")]:
            valid_m = torch.from_numpy(xo[mask_k])
            tact_m = is_tactical_object_token(torch.from_numpy(xo[pool_k]))
            tot_obj_rejected += int((valid_m & (~tact_m)).sum().item())

    assert (
        tot_drains == tot_sup and tot_drains_on_sup == tot_sup and tot_sup_visited == tot_sup
    ), f"Drain mismatch: drains={tot_drains} on_sup={tot_drains_on_sup} visited={tot_sup_visited} sup={tot_sup}"
    assert direct_exact == direct_total, f"Direct key mismatch: {direct_exact}/{direct_total}"
    assert tot_obj_rejected == 0, f"Rejected tactical objects: {tot_obj_rejected}"

    # 在本地 GPU 上检查两个 BC 课程的批次。
    np_rng = np.random.default_rng(20261226)
    x_s1, t_s1 = sample_sequence_batch_from_blocks(blocks, batch_size=16, seq_len=128, burnin_steps=64, rng=np_rng, stage=1)
    x_s2, t_s2 = sample_sequence_batch_from_blocks(blocks, batch_size=16, seq_len=128, burnin_steps=64, rng=np_rng, stage=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "A BF16-capable GPU is required for this audit."
    net = SuikaPolicyVNext().to(device)
    net.train()
    opt = build_adamw(net, lr=3e-4)

    losses = []
    for xb, tb in [(x_s1, t_s1), (x_s1, t_s1), (x_s2, t_s2)]:
        xt = {k: torch.from_numpy(v).to(device) for k, v in xb.items()}
        tt = {k: torch.from_numpy(v).to(device) for k, v in tb.items()}
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, _ = compute_bc_loss(net, xt, tt, burnin_steps=64)
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(round(float(loss.item()), 4))

    assert losses[1] < losses[0], f"Expected step-2 loss < step-1 loss on S1 batch: {losses}"

    audit_report = {
        "manifest_total": len(manifest_rows),
        "physical_shards_total": total_shards,
        "non_ok_unplayable_reps": len(non_ok_records),
        "non_ok_details": [
            {"match_id": r["match_id"], "status": r["status"], "error": r.get("error", "")}
            for r in non_ok_records
        ],
        "accounting_100pct_exact": (total_shards + len(non_ok_records) == len(manifest_rows)),
        "train_shards": len(train_shards),
        "val_shards": len(val_shards),
        "train_buckets": len(train_buckets),
        "val_buckets": len(val_buckets),
        "total_disk_gib": round(tot_bytes / (1024**3), 2),
        "tmp_files": len(tmp_files),
        "tiny_files": len(tiny_files),
        "sampled_32_shards_sup_decisions": tot_sup,
        "sampled_32_shards_drain_alignment": f"{tot_drains_on_sup}/{tot_sup} (100.00%)",
        "sampled_32_shards_direct_key_exact": f"{direct_exact}/{direct_total} (100.00%)",
        "sampled_32_shards_tactical_obj_rejected": tot_obj_rejected,
        "gpu_name": torch.cuda.get_device_name(0),
        "bf16_bc_losses_s1_step1_step2_s2": losses,
    }
    (shards_root / "production_audit_report.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== PRODUCTION_CORPUS_FINAL_AUDIT_PASSED ===")
    print(json.dumps(audit_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
