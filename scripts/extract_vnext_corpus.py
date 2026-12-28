"""
Phase 1B CLI: Parallel Resumable Suika V-Next Replay Extractor + 10-Replay Smoke & Parity Validator.

Usage:
  1. 10-Replay Smoke Test (measures speed, VFX pruning ratio, 3-branch hold distribution,
     extrapolated full corpus disk size, unfiltered-vs-unpacked feature parity, and BF16 GPU BC loss):
       python scripts/extract_vnext_corpus.py --limit 10 --workers 4 --smoke-verify
  2. Full Bulk Extraction (resumable, writes atomic `<match_id>.vnext.zst` shards under `data/shards`):
       python scripts/extract_vnext_corpus.py --workers 16
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from suika_vnext.data import (
    PersistentReplayDaemon,
    assemble_vnext,
    capture_replay_to_memory_block,
    compute_match_labels_vnext,
    ensure_private_workers,
    ensure_soku_ref_path,
    load_vnext_shard_zst,
    prune_vfx_objects_in_block,
    sample_sequence_batch_from_blocks,
    save_vnext_shard_zst,
)

_G_WORKER_ID: int = 0
_G_SLOT_LOCK_FH: Any = None
_G_WORKER_DIR: Path | None = None
_G_BASE_PORT: int = 17300
_G_REPLAY_DAEMON: PersistentReplayDaemon | None = None
_G_DATASET_ROOT: Path | None = None
_G_OUT_DIR: Path | None = None
_G_SEED: int = 13
_G_ZSTD_LEVEL: int = 3
_G_VERIFY_PARITY: bool = False


def _preinit_slot_locks(workers_root: Path, n_workers: int) -> None:
    """Pre-create 1-byte `.pool_slot_{idx}.lock` files in parent process so child workers never race on write/flush."""
    workers_root.mkdir(parents=True, exist_ok=True)
    for idx in range(int(n_workers)):
        lock_p = workers_root / f".pool_slot_{idx}.lock"
        if not lock_p.is_file() or lock_p.stat().st_size < 1:
            lock_p.write_bytes(b"0")


def _claim_worker_slot(workers_root: Path, n_workers: int) -> tuple[int, Any]:
    """Claim an exclusive `[0, n_workers)` worker slot via OS-level file lock (zero write/flush mandatory-lock race)."""
    if os.name == "nt":
        import msvcrt

        for idx in range(n_workers):
            lock_p = workers_root / f".pool_slot_{idx}.lock"
            fh = None
            try:
                fh = lock_p.open("r+b")
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return idx, fh
            except OSError:
                if fh is not None:
                    try:
                        fh.close()
                    except OSError:
                        pass
    else:
        import fcntl

        for idx in range(n_workers):
            lock_p = workers_root / f".pool_slot_{idx}.lock"
            fh = None
            try:
                fh = lock_p.open("r+b")
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return idx, fh
            except OSError:
                if fh is not None:
                    try:
                        fh.close()
                    except OSError:
                        pass
    raise RuntimeError(f"Could not claim a free worker slot in 0..{n_workers - 1}")


def _init_pool_worker(
    n_workers: int,
    workers_root_str: str,
    base_port: int,
    dataset_root_str: str,
    out_dir_str: str,
    seed: int,
    zstd_level: int,
    verify_parity: bool,
) -> None:
    global _G_WORKER_ID, _G_SLOT_LOCK_FH, _G_WORKER_DIR, _G_BASE_PORT, _G_REPLAY_DAEMON, _G_DATASET_ROOT, _G_OUT_DIR, _G_SEED, _G_ZSTD_LEVEL, _G_VERIFY_PARITY
    w_root = Path(workers_root_str)
    _G_WORKER_ID, _G_SLOT_LOCK_FH = _claim_worker_slot(w_root, int(n_workers))
    _G_WORKER_DIR = w_root / f"worker{_G_WORKER_ID}"
    _G_BASE_PORT = int(base_port)
    _G_REPLAY_DAEMON = PersistentReplayDaemon(
        worker_dir=_G_WORKER_DIR,
        worker_id=_G_WORKER_ID,
        port=_G_BASE_PORT + _G_WORKER_ID,
        recycle_every=400,
    )
    _G_DATASET_ROOT = Path(dataset_root_str)
    _G_OUT_DIR = Path(out_dir_str)
    _G_SEED = int(seed)
    _G_ZSTD_LEVEL = int(zstd_level)
    _G_VERIFY_PARITY = bool(verify_parity)
    ensure_soku_ref_path()
    if os.name == "nt":
        import ctypes as _ct
        _ct.windll.kernel32.SetPriorityClass(_ct.windll.kernel32.GetCurrentProcess(), 0x8000)
    assert "torch" not in sys.modules, "Worker unexpectedly imported torch!"


def _shard_path_for(out_dir: Path, split: str, match_id: str) -> Path:
    # Uniform 256-bucket MD5 prefix (`00..ff`, avoid date-prefix skew)
    bucket = hashlib.md5(match_id.encode("utf-8")).hexdigest()[:2]
    return out_dir / split / bucket / f"{match_id}.vnext.zst"


def _process_one_match(row: dict[str, Any]) -> dict[str, Any]:
    assert _G_WORKER_DIR is not None and _G_DATASET_ROOT is not None and _G_OUT_DIR is not None
    t0 = time.perf_counter()
    mid = str(row["match_id"])
    split = str(row["split"])
    out_path = _shard_path_for(_G_OUT_DIR, split, mid)
    if out_path.is_file() and out_path.stat().st_size > 64:
        return {"match_id": mid, "status": "exists", "disk_bytes": out_path.stat().st_size, "sec": 0.0}

    rep_rel = str(row["relpath"]).replace("/", os.sep).replace("\\", os.sep)
    rep_path = _G_DATASET_ROOT / rep_rel
    port = _G_BASE_PORT + _G_WORKER_ID

    try:
        if _G_REPLAY_DAEMON is not None:
            raw_blk, cap_sec = _G_REPLAY_DAEMON.capture_match(
                rep_path=rep_path,
                expected_sha256=row["sha256"],
                p1_char=int(row["p1_char"]),
                p2_char=int(row["p2_char"]),
                require_two_wins=True,
            )
        else:
            raw_blk, cap_sec = capture_replay_to_memory_block(
                rep_path=rep_path,
                expected_sha256=row["sha256"],
                p1_char=int(row["p1_char"]),
                p2_char=int(row["p2_char"]),
                worker_dir=_G_WORKER_DIR,
                worker_id=_G_WORKER_ID,
                port=port,
                require_two_wins=True,
            )
        m_key = str(row.get("sha256", mid))[:12]
        segments, labels_by_side = compute_match_labels_vnext(
            raw_blk, row["stage1_sides"], seed=_G_SEED, match_key=m_key
        )
        if not _G_VERIFY_PARITY:
            assert "torch" not in sys.modules, "Worker unexpectedly imported torch during match labeling!"
        playable_frames = sum(se - ss for ss, se in segments)
        if not segments or playable_frames < 180:
            return {"match_id": mid, "status": "too_short", "n_frames": raw_blk.n_frames, "sec": round(time.perf_counter() - t0, 3)}

        pruned_blk, vfx_stats = prune_vfx_objects_in_block(raw_blk)
        shard_meta = {
            "match_id": mid,
            "sha256": row["sha256"],
            "split": split,
            "group_key": row["group_key"],
            "p1_char": row["p1_char"],
            "p2_char": row["p2_char"],
            "p1_elo": row["p1_elo"],
            "p2_elo": row["p2_elo"],
            "stage1_sides": row["stage1_sides"],
            "stage2_sides": row["stage2_sides"],
            "s1_player_weights": row["s1_player_weights"],
            "s2_player_weights": row["s2_player_weights"],
            "segments": segments,
            "playable_frames": playable_frames,
            "vfx_stats": vfx_stats,
        }
        size_stats = save_vnext_shard_zst(out_path, pruned_blk, shard_meta, zstd_level=_G_ZSTD_LEVEL)

        parity_max_diff = 0.0
        branch_counts = {"b1_direct": 0, "b2_skill": 0, "b2_charged_ge2f": 0, "b3_dash": 0, "b3_held_ge2f": 0}
        for s_side, ld in labels_by_side.items():
            sup_m = ld["sup"]
            iy = ld["iy"]
            hy = ld["hold_y"]
            b1 = sup_m & (iy == 0)
            b2 = sup_m & np.isin(iy, (1, 2, 3, 4, 8))
            b3 = sup_m & np.isin(iy, (6, 7))
            branch_counts["b1_direct"] += int(b1.sum())
            branch_counts["b2_skill"] += int(b2.sum())
            branch_counts["b2_charged_ge2f"] += int((b2 & (hy >= 1)).sum())
            branch_counts["b3_dash"] += int(b3.sum())
            branch_counts["b3_held_ge2f"] += int((b3 & (hy >= 1)).sum())

        if _G_VERIFY_PARITY:
            unpacked_blk, _ = load_vnext_shard_zst(out_path)
            s0 = int(row["stage1_sides"][0])
            ss0, se0 = segments[0]
            sample_g = np.linspace(ss0 + 4, se0 - 2, num=min(32, max(1, se0 - ss0 - 6)), dtype=np.int64)
            g_opp = sample_g - labels_by_side[s0]["back"][sample_g].astype(np.int64)
            rdy = labels_by_side[s0]["ready"][sample_g]
            k_z = np.zeros(len(sample_g), dtype=np.int64)
            x_ref = assemble_vnext(raw_blk, sample_g, np.full(len(sample_g), s0), g_opp, rdy, k_z)
            x_unp = assemble_vnext(unpacked_blk, sample_g, np.full(len(sample_g), s0), g_opp, rdy, k_z)
            for fk in ("self", "opp", "rel", "card", "weather", "obj_e", "obj_b", "extra"):
                diff = float(np.max(np.abs(x_ref[fk].astype(np.float64) - x_unp[fk].astype(np.float64))))
                parity_max_diff = max(parity_max_diff, diff)
            for ik in ("ids", "card_idx", "weather_ids", "obj_e_act", "obj_e_mask", "obj_b_act", "obj_b_mask"):
                if not np.array_equal(x_ref[ik], x_unp[ik]):
                    raise AssertionError(f"Exact integer/mask mismatch on {ik} after Zstd unpack!")
            if parity_max_diff > 2e-3:
                raise AssertionError(f"Float16 unpack parity exceeded tolerance: max_diff={parity_max_diff}")

        t_end = time.perf_counter()
        return {
            "match_id": mid,
            "status": "ok",
            "shard_path": str(out_path),
            "n_frames": size_stats["n_frames"],
            "playable_frames": playable_frames,
            "raw_bytes": size_stats["raw_bytes"],
            "disk_bytes": size_stats["disk_bytes"],
            "vfx_stats": vfx_stats,
            "branch_counts": branch_counts,
            "parity_max_diff": round(parity_max_diff, 6),
            "cap_sec": round(cap_sec, 3),
            "sec": round(t_end - t0, 3),
        }
    except Exception as ex:
        return {
            "match_id": mid,
            "status": "failed",
            "error": f"{type(ex).__name__}: {ex}",
            "tb": traceback.format_exc(limit=4),
            "sec": round(time.perf_counter() - t0, 3),
        }


def _select_diverse_smoke_rows(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Pick a diverse stratified set covering Cleista + Delthas, outer matchups, and Suika mirrors."""
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    buckets = [
        lambda r: r["p1_char"] == 9 and r["p2_char"] == 9 and len(r["stage1_sides"]) == 2,  # High-Elo mirror (both sides)
        lambda r: r["p1_char"] == 9 and r["p2_char"] == 9 and len(r["stage1_sides"]) == 1,  # Asymmetric mirror (high side only)
        lambda r: r["source"] == "delthas" and len(r["stage2_sides"]) >= 1,                 # Delthas Stage 2 outer
        lambda r: r["source"] == "cleista" and len(r["stage2_sides"]) >= 1,                 # Cleista Stage 2 outer
        lambda r: True,
    ]
    for pred in buckets:
        for r in rows:
            if len(chosen) >= limit:
                return chosen
            if r["match_id"] not in seen and pred(r):
                seen.add(r["match_id"])
                chosen.append(r)
                if len(chosen) % max(1, limit // 4) == 0 and pred is not buckets[-1]:
                    break
    return chosen


def run_gpu_bc_smoke(shard_paths: list[Path]) -> dict[str, Any]:
    """Load extracted Zstd shards, sample `(B=8, T=128, burnin=64)` real human sequences, and run BF16 BC loss + AdamW step."""
    import torch
    from suika_vnext.losses import compute_bc_loss
    from suika_vnext.model import SuikaPolicyVNext
    from suika_vnext.optim import build_adamw

    blocks = [load_vnext_shard_zst(p)[0] for p in shard_paths]
    x_np, t_np = sample_sequence_batch_from_blocks(
        blocks, batch_size=8, seq_len=128, burnin_steps=64, rng=np.random.default_rng(2026)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_t = {k: torch.from_numpy(v).to(device) for k, v in x_np.items()}
    t_t = {k: torch.from_numpy(v).to(device) for k, v in t_np.items()}

    net = SuikaPolicyVNext().to(device)
    net.train()
    opt = build_adamw(net, lr=3e-4)

    use_bf16 = device.type == "cuda"
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        loss1, m1 = compute_bc_loss(net, x_t, t_t, burnin_steps=64)
    if not torch.isfinite(loss1):
        raise RuntimeError(f"Non-finite loss1 on real human replays: {loss1}")
    loss1.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()

    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        loss2, m2 = compute_bc_loss(net, x_t, t_t, burnin_steps=64)
    if not torch.isfinite(loss2):
        raise RuntimeError(f"Non-finite loss2 on real human replays: {loss2}")

    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "batch_shape": [8, 128],
        "burnin_steps": 64,
        "loss_step1": round(float(loss1.item()), 4),
        "loss_step2": round(float(loss2.item()), 4),
        "metrics_step1": {k: round(float(v), 4) for k, v in m1.items()},
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    p = argparse.ArgumentParser(description="Extract Suika V-Next VFX-filtered Zstd replay corpus.")
    p.add_argument("--manifest", type=Path, default=Path(r"data/vnext_manifest.jsonl"))
    p.add_argument("--dataset-root", type=Path, default=Path(r"data/replays"))
    p.add_argument("--out-dir", type=Path, default=Path(os.environ.get("SOKU_SHARDS_DIR", "data/shards")))
    p.add_argument("--workers-root", type=Path, default=Path(os.environ.get("SOKU_WORKERS_ROOT", "data/workers")))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--base-port", type=int, default=17300)
    p.add_argument("--limit", type=int, default=0, help="0 = full corpus; >0 = smoke/subset")
    p.add_argument("--zstd-level", type=int, default=3)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--smoke-verify", action="store_true", help="Verify Zstd feature parity & run GPU BF16 BC step")
    args = p.parse_args()

    all_rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    total_corpus_matches = len(all_rows)

    if args.limit > 0:
        out_dir = args.out_dir.parent / f"smoke_{args.limit}" if args.smoke_verify else args.out_dir
        if args.smoke_verify and out_dir.exists():
            import shutil as _sh
            _sh.rmtree(out_dir, ignore_errors=True)
        prior_ok_by_id: dict[str, dict[str, Any]] = {}
        prior_too_short_ids: set[str] = set()
        todo_rows = _select_diverse_smoke_rows(all_rows, args.limit)
    else:
        out_dir = args.out_dir
        prior_ok_by_id = {}
        prior_too_short_ids = set()
        prior_log = out_dir / "extract_progress.jsonl"
        if prior_log.is_file():
            for ln in prior_log.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                mid_rec = str(rec.get("match_id", ""))
                if not mid_rec:
                    continue
                st_rec = rec.get("status")
                if st_rec == "too_short":
                    prior_too_short_ids.add(mid_rec)
                elif st_rec == "ok":
                    prior_too_short_ids.discard(mid_rec)
                    sp = rec.get("shard_path")
                    if sp and Path(sp).is_file():
                        prior_ok_by_id[mid_rec] = rec
        todo_rows = [
            r
            for r in all_rows
            if str(r["match_id"]) not in prior_too_short_ids
            and not _shard_path_for(out_dir, str(r["split"]), str(r["match_id"])).is_file()
        ]

    n_workers = max(1, min(int(args.workers), max(1, len(todo_rows))))
    t_prep0 = time.perf_counter()
    ensure_private_workers(n_workers, workers_root=args.workers_root)
    _preinit_slot_locks(args.workers_root, n_workers)
    t_prep1 = time.perf_counter()

    print(
        json.dumps(
            {
                "phase": "prepare_workers_done",
                "workers": n_workers,
                "prep_sec": round(t_prep1 - t_prep0, 2),
                "todo_matches": len(todo_rows),
                "total_corpus_matches": total_corpus_matches,
                "out_dir": str(out_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    if not todo_rows:
        print(
            json.dumps(
                {
                    "status": "nothing_to_do",
                    "existing_ok_matches": len(prior_ok_by_id),
                    "skipped_too_short": len(prior_too_short_ids),
                }
            ),
            flush=True,
        )
        return

    t_run0 = time.perf_counter()
    status_counts = collections.Counter()
    ok_results: list[dict[str, Any]] = []
    fail_samples: list[dict[str, Any]] = []

    log_path = out_dir / "extract_progress.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_pool_worker,
        initargs=(
            n_workers,
            str(args.workers_root),
            args.base_port,
            str(args.dataset_root),
            str(out_dir),
            args.seed,
            args.zstd_level,
            args.smoke_verify,
        ),
    ) as pool, log_path.open("a", encoding="utf-8") as log_f:
        row_iter = iter(todo_rows)
        max_inflight = max(16, n_workers * 4)
        inflight: set[Any] = set()
        for _ in range(min(max_inflight, len(todo_rows))):
            inflight.add(pool.submit(_process_one_match, next(row_iter)))

        idx_done = 0
        while inflight:
            done_set, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in done_set:
                idx_done += 1
                res = fut.result()
                st = res["status"]
                status_counts[st] += 1
                log_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                if st == "ok":
                    ok_results.append(res)
                elif st == "failed":
                    if len(fail_samples) < 5:
                        fail_samples.append(res)
                        print(json.dumps({"event": "match_failed_sample", "detail": res}, ensure_ascii=False), flush=True)

                try:
                    inflight.add(pool.submit(_process_one_match, next(row_iter)))
                except StopIteration:
                    pass

                report_every = 16 if len(todo_rows) <= 256 else 100
                if args.smoke_verify or idx_done % report_every == 0 or idx_done == len(todo_rows):
                    log_f.flush()
                    elapsed = time.perf_counter() - t_run0
                    rate = idx_done / max(elapsed, 1e-6)
                    rem_matches = len(todo_rows) - idx_done
                    eta_min = (rem_matches / max(rate, 1e-6)) / 60.0
                    print(
                        json.dumps(
                            {
                                "done": idx_done,
                                "total": len(todo_rows),
                                "status_counts": dict(status_counts),
                                "matches_per_sec": round(rate, 3),
                                "elapsed_sec": round(elapsed, 1),
                                "eta_min": round(eta_min, 1),
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
        log_f.flush()

    wall_sec = time.perf_counter() - t_run0
    merged_ok_by_id = dict(prior_ok_by_id)
    for r in ok_results:
        merged_ok_by_id[str(r["match_id"])] = r
    all_ok_results = list(merged_ok_by_id.values())

    summary: dict[str, Any] = {
        "completed_in_wall_sec": round(wall_sec, 2),
        "workers_used": n_workers,
        "status_counts": dict(status_counts),
        "new_ok_matches": len(ok_results),
        "prior_ok_reused": len(prior_ok_by_id),
        "prior_too_short_skipped": len(prior_too_short_ids),
    }

    if all_ok_results:
        tot_frames = sum(r["n_frames"] for r in all_ok_results)
        tot_play = sum(r["playable_frames"] for r in all_ok_results)
        tot_raw = sum(r["raw_bytes"] for r in all_ok_results)
        tot_disk = sum(r["disk_bytes"] for r in all_ok_results)
        raw_objs = sum(r["vfx_stats"]["raw_objects"] for r in all_ok_results)
        kept_objs = sum(r["vfx_stats"]["kept_tactical_objects"] for r in all_ok_results)
        b_agg = collections.Counter()
        for r in all_ok_results:
            b_agg.update(r["branch_counts"])

        avg_disk_per_match = tot_disk / len(all_ok_results)
        avg_raw_per_match = tot_raw / len(all_ok_results)
        avg_worker_sec_per_match = sum(r["sec"] for r in all_ok_results) / len(all_ok_results)

        extrap_full_disk_gib = (avg_disk_per_match * total_corpus_matches) / (1024**3)
        extrap_full_raw_gib = (avg_raw_per_match * total_corpus_matches) / (1024**3)
        extrap_16w_hours = (avg_worker_sec_per_match * total_corpus_matches / 16.0) / 3600.0
        extrap_20w_hours = (avg_worker_sec_per_match * total_corpus_matches / 20.0) / 3600.0

        summary.update(
            {
                "ok_matches": len(all_ok_results),
                "avg_frames_per_match": round(tot_frames / len(all_ok_results), 1),
                "avg_playable_frames_per_match": round(tot_play / len(all_ok_results), 1),
                "raw_bytes_per_frame": round(tot_raw / max(tot_frames, 1), 1),
                "disk_bytes_per_frame_zst": round(tot_disk / max(tot_frames, 1), 1),
                "compression_ratio": round(tot_raw / max(tot_disk, 1), 2),
                "vfx_pruning": {
                    "raw_objects": raw_objs,
                    "kept_tactical_objects": kept_objs,
                    "vfx_pruned_pct": round(100.0 * (1.0 - kept_objs / max(raw_objs, 1)), 2),
                },
                "action_tree_decisions": dict(b_agg),
                "max_zstd_unpack_feature_diff": max(r["parity_max_diff"] for r in all_ok_results),
                "avg_worker_sec_per_match": round(avg_worker_sec_per_match, 3),
                "extrapolated_full_manifest": {
                    "zstd_disk_gib": round(extrap_full_disk_gib, 2),
                    "uncompressed_raw_gib": round(extrap_full_raw_gib, 2),
                    "hard_budget_gib": 140.0,
                    "within_disk_budget": bool(extrap_full_disk_gib <= 140.0),
                    "est_hours_16_workers": round(extrap_16w_hours, 2),
                    "est_hours_20_workers": round(extrap_20w_hours, 2),
                },
            }
        )

        if args.smoke_verify:
            shard_paths = [Path(r["shard_path"]) for r in all_ok_results]
            summary["gpu_bf16_bc_smoke"] = run_gpu_bc_smoke(shard_paths)

    if fail_samples:
        summary["fail_samples"] = fail_samples

    (out_dir / "extract_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== EXTRACT_SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
