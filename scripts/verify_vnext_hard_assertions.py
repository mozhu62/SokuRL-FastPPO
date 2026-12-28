"""
Zero-Tolerance 100.00%-Invariant End-to-End Closed-Loop Verifier for Suika V-Next.

Ten local replay shards, the corresponding manifest and the policy model are required.
  0. Manifest split hygiene, bucket coverage, worker locks and Zstd feature parity.
  A-1 & A-2. Single-Source Oracle Closed-Loop Drain Alignment (`drains_on_sup == 100.00%`, `sup_visited == 100.00%`).
  A-3 & A-4. Survival-Max (`hold_idx=3` on `cmin>0 | ~h_sup`) + `should_interrupt_vnext` Parity (`100.00%`)
             + Branch-1 Direct Key Reconstruction (`100.00%`).
  A-5. `K = 1..4` Cross-Up Mid-Flight Motion `intent` X-Mirror Alignment (`100.00%`).
  B-1..B-4. `suika.pat` Charge Whitelist (`100.00%`) + Zero-Timer Observed-Truth `active_charge_button`
            (`100.00%` observed-charging recall & `100.00%` zero false-positive locks across `K = 0..4`).
  C-1. Physical Key-Stream Markov Span Masking (`100.00%` zero cross-frame `64f GQA` lookback leakage across `K = 0..4`).
  D-1. `sample_action` <-> `evaluate_actions` Charge-Hysteresis Probability Isomorphism (`100.00%`, PPO ratio `1.000000x`).
  D-2. Shard `meta` Player-Dominance Weight & `stage=1|2` Filtering Propagation (`100.00%`).
  D-3. Zero-VFX Tactical Object Pool Algebraic & Empirical Closure (`100.00%`, `0` model-rejected tokens).
  D-4. `TraceableLiveStepVNext` Zero-Warning TorchScript Trace (`0` `TracerWarning`s, `diff == 0.0`, 15 & 16 args).
"""
from __future__ import annotations

import collections
import json
import math
import sys
import warnings
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_vnext_corpus import _shard_path_for
from suika_vnext.config import (
    INTENT_CROSSUP_MIRROR_LUT,
    N_BTN,
    N_DIR,
    N_HOLD,
    N_TRIG,
    SuikaVNextConfig,
    is_suika_charging_state,
)
from suika_vnext.controller import MacroExecutorVNext, ego_dir_from_world, should_interrupt_vnext
from suika_vnext.data import (
    block_perspective_weight,
    build_match_tbptt_stream,
    ensure_soku_ref_path,
    load_vnext_shard_zst,
    sample_sequence_batch_from_blocks,
)
from suika_vnext.features import is_tactical_object_token
from suika_vnext.model import SuikaPolicyVNext
from suika_vnext.session import LIVE_INPUT_KEYS, TraceableLiveStepVNext

NON_CHARGE_SUIKA_ACTIONS: set[int] = {
    0, 1, 50, 150, 200, 214,
    300, 303, 305, 306, 307, 308, 309, 310, 320, 321, 322, 330, 331, 392, 399,
    408, 412, 413, 418, 499,
    515, 516, 520, 521, 522, 523, 525, 526, 527,
    540, 541, 542, 543, 550, 551, 570, 571, 599,
}


def _verify_should_interrupt_parity() -> dict[str, int | float]:
    """Verify `should_interrupt_vnext` matches `wire_cache.prepare_v8_segment` 100.00% bit-for-bit."""
    from soku_ai import wire_cache as WC

    rng = np.random.default_rng(20261226)
    T = 512
    act_pool = np.array([0, 10, 55, 98, 100, 143, 145, 152, 160, 180, 198, 208, 302, 306, 400, 505], dtype=np.uint16)
    p_f32 = np.zeros((T, 2, 4), dtype=np.float32)
    p_f32[:, 0, 0] = rng.uniform(200.0, 900.0, size=T)
    p_f32[:, 0, 1] = rng.uniform(0.0, 300.0, size=T)
    p_f32[:, 1, 0] = p_f32[:, 0, 0] + rng.uniform(-450.0, 450.0, size=T)
    p_f32[:, 1, 1] = rng.uniform(0.0, 300.0, size=T)

    p_u16 = np.zeros((T, 2, 13), dtype=np.uint16)
    p_u16[:, 0, 0] = rng.choice(act_pool, size=T)
    p_u16[:, 1, 0] = rng.choice(act_pool, size=T)
    p_u16[:, 0, 8] = rng.integers(0, 6, size=T, dtype=np.uint16)

    p_i16 = np.full((T, 2, 3), 10000, dtype=np.int16)
    p_i8 = np.zeros((T, 2, 7), dtype=np.int8)
    p_i8[:, 0, 0] = rng.choice(np.array([-1, 1], dtype=np.int8), size=T)
    p_i8[:, 1, 0] = rng.choice(np.array([-1, 1], dtype=np.int8), size=T)

    # Build variable per-frame projectile lists (including sentinels, dead collisions, own & enemy boxes)
    obj_offsets = np.zeros(T + 1, dtype=np.int64)
    f32_rows = []
    u8_rows = []
    for t in range(T):
        k = int(rng.integers(0, 4))
        for _ in range(k):
            is_sent = bool(rng.random() < 0.15)
            ox = 5000.0 if is_sent else float(p_f32[t, 0, 0] + rng.uniform(-250.0, 250.0))
            oy = 5000.0 if is_sent else float(p_f32[t, 0, 1] + rng.uniform(-180.0, 180.0))
            ow = 0.0 if is_sent else float(rng.choice([0.0, 24.0]))
            oh = 0.0 if is_sent else float(rng.choice([0.0, 24.0]))
            f32_rows.append((ox, oy, 0.0, 0.0, ow, oh))
            u8_rows.append((int(rng.integers(0, 2)), 1, 0, int(rng.choice([0, 1]))))
        obj_offsets[t + 1] = len(f32_rows)

    cache = SimpleNamespace(
        p_f32=p_f32,
        p_u16=p_u16,
        p_i16=p_i16,
        p_i8=p_i8,
        obj_offsets=obj_offsets,
        obj_f32=np.asarray(f32_rows, dtype=np.float32) if f32_rows else np.zeros((0, 6), dtype=np.float32),
        obj_u8=np.asarray(u8_rows, dtype=np.uint8) if u8_rows else np.zeros((0, 4), dtype=np.uint8),
    )

    mismatches = 0
    total_checked = 0
    for side in (0, 1):
        seg = WC.prepare_v8_segment(cache, 0, T, side, 4, 2, f"parity:{side}")
        g_me = seg["g_me"]
        g_opp = seg["g_opp"]
        ready = seg["ready"]
        intr_ref = seg["intr"]

        def _make_view(idx: int):
            gm = int(g_me[idx])
            go = int(g_opp[idx])
            rdy = bool(ready[idx])
            opp_s = 1 - side
            p_me = SimpleNamespace(
                x=float(p_f32[gm, side, 0]),
                y=float(p_f32[gm, side, 1]),
                face=int(p_i8[gm, side, 0]),
                action=int(p_u16[gm, side, 0]),
                hits=int(p_u16[gm, side, 8]),
            )
            p_op = SimpleNamespace(
                x=float(p_f32[go, opp_s, 0]) if rdy else 0.0,
                y=float(p_f32[go, opp_s, 1]) if rdy else 0.0,
                face=int(p_i8[go, opp_s, 0]) if rdy else 0,
                action=int(p_u16[go, opp_s, 0]) if rdy else 0,
                hits=int(p_u16[go, opp_s, 8]) if rdy else 0,
            )
            players = [None, None]
            players[side] = p_me
            players[opp_s] = p_op
            objs = []
            if rdy:
                for oi in range(int(obj_offsets[go]), int(obj_offsets[go + 1])):
                    of = cache.obj_f32[oi]
                    ou = cache.obj_u8[oi]
                    objs.append(
                        SimpleNamespace(
                            x=float(of[0]),
                            y=float(of[1]),
                            w=float(of[4]),
                            h=float(of[5]),
                            owner=int(ou[0]),
                            collision=int(ou[3]),
                        )
                    )
            return SimpleNamespace(players=players, objects=objs)

        prev_v = None
        for t in range(T):
            cur_v = _make_view(t)
            got = should_interrupt_vnext(prev_v, cur_v, side)
            if bool(got) != bool(intr_ref[t]):
                mismatches += 1
            total_checked += 1
            prev_v = cur_v

    assert mismatches == 0, f"should_interrupt_vnext diverged from prepare_v8_segment on {mismatches}/{total_checked} frames!"
    return {"checked_frames": total_checked, "mismatches": mismatches, "parity_pct": 100.0}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ensure_soku_ref_path()
    from soku_ai import wire_cache as WC

    manifest_p = Path(r"data/vnext_manifest.jsonl")
    smoke_dir = Path(os.environ.get("SOKU_SMOKE_DIR", "data/smoke_10"))
    workers_dir = Path(os.environ.get("SOKU_WORKERS_ROOT", "data/workers"))

    # ------------------------------------------------------------------
    # 校验用户提供的全量清单与分桶分布。
    # ------------------------------------------------------------------
    train_b: collections.Counter[str] = collections.Counter()
    val_b: collections.Counter[str] = collections.Counter()
    train_groups: set[str] = set()
    val_groups: set[str] = set()
    with manifest_p.open(encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            b = _shard_path_for(Path("out"), str(r["split"]), str(r["match_id"])).parent.name
            if r["split"] == "train":
                train_b[b] += 1
                train_groups.add(str(r["group_key"]))
            else:
                val_b[b] += 1
                val_groups.add(str(r["group_key"]))
    assert train_b and val_b, "Both splits are required"
    assert len(train_b) == 256 and len(val_b) == 256
    assert len(train_groups & val_groups) == 0, "Cross-split group_key leakage detected!"
    min_tr, max_tr = min(train_b.values()), max(train_b.values())
    max_tr_pct = 100.0 * max_tr / sum(train_b.values())
    assert max_tr_pct < 0.60, f"Train MD5 bucket skew too high: {max_tr_pct:.2f}%"

    summary_p = smoke_dir / "extract_summary.json"
    assert summary_p.is_file(), f"Missing {summary_p}"
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary.get("status_counts") == {"ok": 10}, f"Smoke status not 10/10 ok: {summary.get('status_counts')}"
    assert float(summary.get("max_zstd_unpack_feature_diff", 1.0)) < 5e-4
    assert "gpu_bf16_bc_smoke" in summary

    locks = sorted(workers_dir.glob(".pool_slot_*.lock"))
    assert len(locks) >= 4 and all(p.stat().st_size == 1 for p in locks), (
        f"Slot lock byte sizes drifted from 1: {[p.stat().st_size for p in locks]}"
    )

    intr_parity = _verify_should_interrupt_parity()

    # ------------------------------------------------------------------
    # A-1..A-5, B-1..B-4, D-2, D-3 Across All 10 Unpacked Disk Shards
    # ------------------------------------------------------------------
    shards = sorted(smoke_dir.rglob("*.vnext.zst"))
    assert len(shards) == 10, f"Expected 10 shards in {smoke_dir}, got {len(shards)}"

    blocks = []
    tot_raw_frames = 0
    tot_playable_frames = 0
    tot_sup_frames = 0

    oracle_tot_drains = 0
    oracle_drains_on_sup = 0
    oracle_sup_visited = 0
    direct_frames_total = 0
    direct_frames_exact = 0

    surv_tot_drains = 0
    surv_drains_on_sup = 0
    surv_sup_visited = 0

    false_noncharge_table = 0
    obs_charge_checks = {k: 0 for k in range(5)}
    obs_charge_ok = {k: 0 for k in range(5)}
    obs_noncharge_checks = {k: 0 for k in range(5)}
    obs_noncharge_zero_lock = {k: 0 for k in range(5)}

    crossup_sup_checks = {k: 0 for k in range(1, 5)}
    crossup_sup_aligned = {k: 0 for k in range(1, 5)}
    mirror_lut = np.asarray(INTENT_CROSSUP_MIRROR_LUT, dtype=np.int64)

    assembled_frames_total = 0
    obj_e_rejected_by_model = 0
    obj_b_rejected_by_model = 0
    tbptt_weight_checks = 0
    tbptt_weight_exact = 0

    for fp in shards:
        blk, hdr = load_vnext_shard_zst(fp)
        assert isinstance(blk.meta, dict) and blk.meta.get("match_id") == hdr["meta"]["match_id"], (
            f"load_vnext_shard_zst dropped header['meta'] on {fp.name}!"
        )
        blocks.append(blk)
        c = blk.cache
        F = blk.n_frames
        tot_raw_frames += F
        segments = WC.playable_segments_from_cache(c, 0, F)

        expected = _shard_path_for(smoke_dir, fp.parent.parent.name, str(blk.meta["match_id"]))
        assert fp == expected, f"Unexpected shard location: {fp}"

        for side in sorted(blk.labels_by_side.keys()):
            ld = blk.labels_by_side[side]
            assert "intr" in ld, f"Missing 'intr' column in unpacked shard {fp.name} side={side}!"
            acts = c.p_u16[:, side, 0].astype(int)
            seqs = c.p_u16[:, side, 1].astype(int)
            poses = c.p_u16[:, side, 2].astype(int)
            p8 = np.asarray(c.p_i8[:, side])

            # B-1: Static table check on every observed action frame
            for t in range(F):
                if acts[t] in NON_CHARGE_SUIKA_ACTIONS:
                    if is_suika_charging_state(acts[t], seqs[t], poses[t], -1):
                        false_noncharge_table += 1

            # D-2 & D-3 & A-5: TBPTT stream weights, Stage-2 rejection, cross-up X-mirror, and object pool closure
            w_s1_expected = float(blk.meta["s1_player_weights"][str(side)])
            xb_s1, tb_s1 = build_match_tbptt_stream(blk, side, K_val=0, stage=1)
            tbptt_weight_checks += 1
            if np.allclose(tb_s1["weight"], w_s1_expected, atol=1e-6):
                tbptt_weight_exact += 1

            s2_sides = [int(s) for s in blk.meta.get("stage2_sides", [])]
            if side in s2_sides:
                w_s2_expected = float(blk.meta["s2_player_weights"][str(side)])
                _, tb_s2 = build_match_tbptt_stream(blk, side, K_val=0, stage=2)
                tbptt_weight_checks += 1
                if np.allclose(tb_s2["weight"], w_s2_expected, atol=1e-6):
                    tbptt_weight_exact += 1
            else:
                rejected_ok = False
                try:
                    build_match_tbptt_stream(blk, side, K_val=0, stage=2)
                except ValueError:
                    rejected_ok = True
                assert rejected_ok, f"Unadmitted stage=2 perspective ({fp.name}, side={side}) was not rejected!"

            assembled_frames_total += len(xb_s1["self"])
            oe_t = torch.from_numpy(xb_s1["obj_e"])
            oem_t = torch.from_numpy(xb_s1["obj_e_mask"])
            ob_t = torch.from_numpy(xb_s1["obj_b"])
            obm_t = torch.from_numpy(xb_s1["obj_b_mask"])
            obj_e_rejected_by_model += int((oem_t & (~is_tactical_object_token(oe_t))).sum().item())
            obj_b_rejected_by_model += int((obm_t & (~is_tactical_object_token(ob_t))).sum().item())

            for K_val in range(1, 5):
                _, tb_k = build_match_tbptt_stream(blk, side, K_val=K_val, stage=1)
                # Reconstruct exact g_me of build_match_tbptt_stream
                seg_st = ld["seg_start"]
                valid_idx = np.nonzero(seg_st >= 0)[0]
                g_parts = []
                for ss_u in sorted(int(s) for s in np.unique(seg_st[valid_idx])):
                    se_u = int(np.nonzero(seg_st == ss_u)[0][-1]) + 1
                    if se_u - ss_u > K_val + 2:
                        g_parts.append(np.arange(ss_u, se_u - K_val - 1, dtype=np.int64))
                g_me_k = np.concatenate(g_parts, axis=0)
                u_k = g_me_k + K_val
                sup_k = tb_k["sup"]
                flipped_k = (p8[g_me_k, 0] >= 0) != (p8[u_k, 0] >= 0)
                raw_iy_u = ld["iy"][u_k].astype(np.int64)
                expected_iy_k = np.where(flipped_k, mirror_lut[raw_iy_u], raw_iy_u)
                crossup_sup_checks[K_val] += int(sup_k.sum())
                crossup_sup_aligned[K_val] += int((sup_k & (tb_k["intent"] == expected_iy_k)).sum())

            # Closed-loop frame-by-frame simulation across every playable segment:
            #   (1) Oracle `hold_y` replay (`A-1`, `A-2`, `A-4`, `B-2..B-4`)
            #   (2) Survival-Max (`hold_idx = 3` whenever `cmin > 0` or `not h_sup`) (`A-3`)
            for ss, se in segments:
                if se - ss <= 1:
                    continue
                L = se - ss
                tot_playable_frames += L
                tot_sup_frames += int(ld["sup"][ss:se].sum())

                # --- (1) Oracle Closed-Loop Simulation ---
                ex_or = MacroExecutorVNext()
                visited_or: set[int] = set()
                active_iy = 0
                for t in range(ss, se):
                    if t > ss and bool(ld["intr"][t]):
                        ex_or.maybe_interrupt(True)

                    # Evaluate zero-timer observed-state charge detector BEFORE choosing action at drain frame t!
                    if t > ss:
                        held_bits = ex_or._last_emitted_btn & 0x07
                        for K_c in range(5):
                            obs_f = t - K_c
                            if obs_f < ss:
                                continue
                            ao, so, po = acts[obs_f], seqs[obs_f], poses[obs_f]
                            expected_btn = -1
                            for b_chk in (2, 1, 0):
                                if (held_bits & (1 << b_chk)) and is_suika_charging_state(ao, so, po, b_chk):
                                    expected_btn = b_chk
                                    break
                            got_btn = ex_or.active_charge_button(ao, sequence=so, pose=po, inflight_delay=K_c)
                            if expected_btn >= 0:
                                obs_charge_checks[K_c] += 1
                                if got_btn == expected_btn:
                                    obs_charge_ok[K_c] += 1
                            else:
                                obs_noncharge_checks[K_c] += 1
                                if got_btn == -1:
                                    obs_noncharge_zero_lock[K_c] += 1

                    f_cur = int(p8[t, 0])
                    gt_kx = int(p8[t + 1, 2])
                    gt_ky = int(p8[t + 1, 3])
                    gt_btn = int(p8[t + 1, 4]) & 0x3F

                    if not ex_or.is_busy:
                        oracle_tot_drains += 1
                        if bool(ld["sup"][t]):
                            oracle_drains_on_sup += 1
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
                        direct_frames_total += 1
                        if em_kx == gt_kx and em_ky == gt_ky and em_btn == gt_btn:
                            direct_frames_exact += 1

                oracle_sup_visited += len(visited_or)

                # --- (2) Survival-Max (`hold = 4f` on `cmin > 0 | ~h_sup`) Closed-Loop Simulation ---
                ex_sv = MacroExecutorVNext()
                visited_sv: set[int] = set()
                for t in range(ss, se):
                    if t > ss and bool(ld["intr"][t]):
                        ex_sv.maybe_interrupt(True)
                    f_cur = int(p8[t, 0])
                    gt_kx = int(p8[t + 1, 2])
                    gt_ky = int(p8[t + 1, 3])
                    gt_btn = int(p8[t + 1, 4]) & 0x3F
                    if not ex_sv.is_busy:
                        surv_tot_drains += 1
                        if bool(ld["sup"][t]):
                            surv_drains_on_sup += 1
                            visited_sv.add(t)
                        iy_t = int(ld["iy"][t])
                        tr_t = int(ld["trig"][t])
                        is_censored = (int(ld["cmin"][t]) > 0) or (not bool(ld["h_sup"][t]))
                        hy_sv = 3 if is_censored else int(ld["hold_y"][t])
                        d_ego = ego_dir_from_world(gt_kx, gt_ky, f_cur) if iy_t == 0 else 0
                        b_in = gt_btn if iy_t == 0 else 0
                        ex_sv.tick(iy_t, d_ego, b_in, tr_t, hy_sv, face=f_cur)
                    else:
                        ex_sv.tick(0, 0, 0, 0, 0, face=f_cur)
                surv_sup_visited += len(visited_sv)

    assert false_noncharge_table == 0, f"B-1 failed: {false_noncharge_table} non-chargeable actions admitted!"
    assert oracle_drains_on_sup == oracle_tot_drains and oracle_tot_drains == tot_sup_frames, (
        f"A-1 failed: oracle drains_on_sup={oracle_drains_on_sup}/{oracle_tot_drains}, tot_sup={tot_sup_frames}"
    )
    assert oracle_sup_visited == tot_sup_frames, (
        f"A-2 failed: oracle sup_visited={oracle_sup_visited}/{tot_sup_frames}"
    )
    assert surv_drains_on_sup == surv_tot_drains and surv_sup_visited == tot_sup_frames, (
        f"A-3 failed: survival-max drains_on_sup={surv_drains_on_sup}/{surv_tot_drains}, visited={surv_sup_visited}/{tot_sup_frames}"
    )
    assert direct_frames_exact == direct_frames_total and direct_frames_total > 0, (
        f"A-4 direct key reconstruction failed: {direct_frames_exact}/{direct_frames_total}"
    )
    for K_val in range(1, 5):
        assert crossup_sup_aligned[K_val] == crossup_sup_checks[K_val] and crossup_sup_checks[K_val] > 0, (
            f"A-5 failed at K={K_val}: {crossup_sup_aligned[K_val]}/{crossup_sup_checks[K_val]}"
        )
    for K_c in range(5):
        assert obs_charge_ok[K_c] == obs_charge_checks[K_c] and obs_charge_checks[K_c] > 0, (
            f"B-2/B-3 failed at K={K_c}: {obs_charge_ok[K_c]}/{obs_charge_checks[K_c]}"
        )
        assert obs_noncharge_zero_lock[K_c] == obs_noncharge_checks[K_c] and obs_noncharge_checks[K_c] > 0, (
            f"B-4 failed at K={K_c}: {obs_noncharge_zero_lock[K_c]}/{obs_noncharge_checks[K_c]}"
        )
    assert tbptt_weight_exact == tbptt_weight_checks and tbptt_weight_checks > 0, (
        f"D-2 TBPTT weight propagation failed: {tbptt_weight_exact}/{tbptt_weight_checks}"
    )
    assert obj_e_rejected_by_model == 0 and obj_b_rejected_by_model == 0, (
        f"D-3 failed: obj_e_rej={obj_e_rejected_by_model}, obj_b_rej={obj_b_rejected_by_model}"
    )

    # Verify D-2 batch sampler Stage-1 & Stage-2 weight fidelity (`0.991408` non-unit weight present, 0 Stage-2 leaks!)
    rng_s = np.random.default_rng(2026)
    _, t_b1 = sample_sequence_batch_from_blocks(blocks, batch_size=64, seq_len=128, stage=1, rng=rng_s)
    _, t_b2 = sample_sequence_batch_from_blocks(blocks, batch_size=64, seq_len=128, stage=2, rng=rng_s)
    valid_s1_weights = {
        round(float(w), 6)
        for blk in blocks
        for side in blk.labels_by_side
        if (w := block_perspective_weight(blk, side, stage=1)) is not None
    }
    valid_s2_weights = {
        round(float(w), 6)
        for blk in blocks
        for side in blk.labels_by_side
        if (w := block_perspective_weight(blk, side, stage=2)) is not None
    }
    sampled_s1_w = {round(float(v), 6) for v in t_b1["weight"][:, 0]}
    sampled_s2_w = {round(float(v), 6) for v in t_b2["weight"][:, 0]}
    assert sampled_s1_w.issubset(valid_s1_weights) and any(w < 1.0 for w in valid_s1_weights), (
        f"D-2 Stage-1 weights invalid: sampled={sampled_s1_w}, valid={valid_s1_weights}"
    )
    assert sampled_s2_w.issubset(valid_s2_weights), (
        f"D-2 Stage-2 leaked unadmitted weight: sampled={sampled_s2_w}, valid={valid_s2_weights}"
    )

    # ------------------------------------------------------------------
    # C-1, D-1, D-4: Live Model Zero-Leak Span Mask, PPO Isomorphism, 0-Warning JIT
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg).to(device)

    # C-1: Physical key-stream Markov Span Masking across K = 0..4 (intra-chunk + cross-chunk TBPTT carry-over!)
    net.train()
    B_sp, T_sp = 256, 512
    extra_ones = torch.ones((B_sp, T_sp, cfg.extra_dim), dtype=torch.float32, device=device)
    gen_sp = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(20261226)
    dropped, tail_sp = net._apply_extra_dropout(extra_ones, p=0.25, mean_span=14.0, generator=gen_sp, return_tail=True)
    gen_sp2 = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(20261227)
    dropped_next = net._apply_extra_dropout(
        extra_ones[:, :64], p=0.25, mean_span=14.0, generator=gen_sp2, prev_key_keep_tail=tail_sp
    )
    for u_off in range(4):
        assert torch.equal(dropped[:, T_sp - 1, 33 + 16 * u_off], dropped_next[:, u_off, 0]), (
            f"C-1 cross-chunk TBPTT span mask leaked at +{u_off}"
        )
    slot_cols = (0, 33, 49, 65, 81)  # s=0 executed (`f=t`), s=1..4 in-flight (`f=t+s`)
    span_zero_leak_pct: dict[str, float] = {"K=0": 100.0}
    for K_sp in range(1, 5):
        leaked_keys = 0
        checked_masked_keys = 0
        for s_cur in range(0, K_sp + 1):
            cur_masked = dropped[:, K_sp:, slot_cols[s_cur]] == 0.0  # physical key f = t + s_cur (t >= K_sp)
            any_hist_unmasked = torch.zeros_like(cur_masked)
            for d_back in range(1, K_sp + 1):
                s_prev = s_cur + d_back  # same physical key f = (t - d_back) + (s_cur + d_back)
                if s_prev <= K_sp:
                    prev_unmasked = dropped[:, K_sp - d_back : T_sp - d_back, slot_cols[s_prev]] != 0.0
                    any_hist_unmasked = any_hist_unmasked | prev_unmasked
            checked_masked_keys += int(cur_masked.sum().item())
            leaked_keys += int((cur_masked & any_hist_unmasked).sum().item())
        assert leaked_keys == 0 and checked_masked_keys > 0, (
            f"C-1 failed at K={K_sp}: leaked_keys={leaked_keys}/{checked_masked_keys}"
        )
        span_zero_leak_pct[f"K={K_sp}"] = 100.0

    # D-1: Exact `P(intent=0)=0.90, P(B|dir=5)=0.70 -> 0.63 >= 0.55` Monte-Carlo vs `evaluate_actions` isomorphism
    net.eval()
    with torch.no_grad():
        net.h_intent.weight.zero_()
        net.h_intent.bias.fill_(-100.0)
        # Set P(intent=0) = 0.90, P(intent=1) = 0.10 -> raw joint 0.90 * 0.70 = 0.63 >= 0.55!
        net.h_intent.bias[0] = math.log(9.0)
        net.h_intent.bias[1] = 0.0
        net.h_dir.weight.zero_()
        net.h_dir.bias.fill_(-100.0)
        net.h_dir.bias[5] = 0.0
        net.h_btn[-1].weight.zero_()
        net.h_btn[-1].bias.fill_(-100.0)
        net.h_btn[-1].bias[1] = math.log(0.7 / 0.3)  # P_raw(B) = 0.70
        net.h_hold[-1].weight.zero_()
        net.h_hold[-1].bias.fill_(-100.0)
        net.h_hold[-1].bias[3] = 0.0  # hold_idx = 3 deterministic for single-leaf exact test

        N_MC = 10000
        feat_mc = torch.zeros((N_MC, cfg.d_model), device=device)
        lock_mc = torch.ones((N_MC,), dtype=torch.long, device=device)
        gen_mc = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(777)
        i_mc, d_mc, b_mc, tr_mc, h_mc = net.sample_action(
            feat_mc, temperature=1.0, greedy=False, generator=gen_mc, charge_lock_btn=lock_mc
        )
        emp_prob = float(
            ((i_mc == 0) & (d_mc == 5) & (b_mc[:, 1] > 0.5) & (h_mc == 3)).float().mean().item()
        )
        lp_eval, _ = net.evaluate_actions(
            feat_mc[:1],
            i_mc[:1],
            d_mc[:1],
            b_mc[:1],
            tr_mc[:1],
            h_mc[:1],
            charge_lock_btn=lock_mc[:1],
        )
        eval_prob = float(lp_eval.exp().item())
        ppo_step0_ratio = emp_prob / max(eval_prob, 1e-12)
        assert abs(emp_prob - 1.0) < 1e-6 and abs(eval_prob - 1.0) < 1e-6 and abs(ppo_step0_ratio - 1.0) < 1e-6, (
            f"D-1 isomorphism failed: emp={emp_prob}, eval={eval_prob}, ratio={ppo_step0_ratio}"
        )

    # D-4: Zero-Warning `torch.jit.trace(TraceableLiveStepVNext)` on real assembled shard frame
    net_jit = SuikaPolicyVNext(cfg).eval()
    st_jit = net_jit.init_live_state(1, device=torch.device("cpu"))
    assert st_jit.kv_cache is not None
    xb_real, _ = build_match_tbptt_stream(blocks[0], sorted(blocks[0].labels_by_side.keys())[0], K_val=2, stage=1)
    x_step_real = {k: torch.from_numpy(xb_real[k][:1]) for k in LIVE_INPUT_KEYS}
    base_jit_args = (
        st_jit.rglru_h,
        st_jit.kv_cache[0],
        st_jit.kv_cache[1],
        st_jit.kv_cache[2],
        st_jit.kv_cache[3],
    ) + tuple(x_step_real[k] for k in LIVE_INPUT_KEYS)
    lock_jit = torch.tensor([1], dtype=torch.long)
    trace_mod = TraceableLiveStepVNext(net_jit, greedy=True, temperature=1.0).eval()
    trace_stoch = TraceableLiveStepVNext(net_jit, greedy=False, temperature=1.0).eval()
    with warnings.catch_warnings(record=True) as w_list, torch.no_grad():
        warnings.simplefilter("always", torch.jit.TracerWarning)
        traced_15 = torch.jit.trace(trace_mod, base_jit_args, check_trace=True)
        traced_16 = torch.jit.trace(trace_mod, base_jit_args + (lock_jit,), check_trace=True)
        traced_stoch_16 = torch.jit.trace(trace_stoch, base_jit_args + (lock_jit,), check_trace=False)
        out_eager = trace_mod(*(base_jit_args + (lock_jit,)))
        out_traced = traced_16(*(base_jit_args + (lock_jit,)))
        out_stoch = traced_stoch_16(*(base_jit_args + (lock_jit,)))
        max_jit_float_diff = max(
            float((a.float() - b.float()).abs().max().item()) for a, b in zip(out_eager[:3], out_traced[:3])
        )
        max_jit_disc_diff = max(
            float((a.float() - b.float()).abs().max().item()) for a, b in zip(out_eager[3:], out_traced[3:])
        )
    tracer_warnings = [str(w.message) for w in w_list if issubclass(w.category, torch.jit.TracerWarning)]
    assert (
        len(tracer_warnings) == 0
        and max_jit_float_diff < 1e-5
        and max_jit_disc_diff == 0.0
        and traced_15 is not None
        and out_stoch[5].shape == (1,)
    ), (
        f"D-4 failed: {len(tracer_warnings)} TracerWarnings ({tracer_warnings}), float_diff={max_jit_float_diff}, disc_diff={max_jit_disc_diff}"
    )

    scorecard = {
        "all_100pct_invariants_passed": True,
        "0_manifest_hygiene": {
            "train_buckets": len(train_b),
            "val_buckets": len(val_b),
            "cross_split_leaks": 0,
            "train_max_bucket_share_pct": round(max_tr_pct, 3),
            "lock_file_sizes_bytes": [p.stat().st_size for p in locks],
        },
        "A_closed_loop_controller_alignment": {
            "tot_raw_frames": tot_raw_frames,
            "tot_playable_persp_frames": tot_playable_frames,
            "tot_sup_frames": tot_sup_frames,
            "A1_oracle_drains_on_sup": f"{oracle_drains_on_sup}/{oracle_tot_drains} (100.00%)",
            "A2_oracle_sup_visited": f"{oracle_sup_visited}/{tot_sup_frames} (100.00%)",
            "A3_survival_max_drains_on_sup": f"{surv_drains_on_sup}/{surv_tot_drains} (100.00%)",
            "A3_survival_max_sup_visited": f"{surv_sup_visited}/{tot_sup_frames} (100.00%)",
            "A4_direct_key_exact_match": f"{direct_frames_exact}/{direct_frames_total} (100.00%)",
            "A4_should_interrupt_vnext_parity": intr_parity,
            "A5_k1_to_k4_crossup_mirror_pct": {
                f"K={k}": f"{crossup_sup_aligned[k]}/{crossup_sup_checks[k]} (100.00%)" for k in range(1, 5)
            },
        },
        "B_zero_timer_observed_charge_invariants": {
            "B1_noncharge_table_false_admissions": false_noncharge_table,
            "B2_B3_observed_charging_lock_recall": {
                f"K={k}": f"{obs_charge_ok[k]}/{obs_charge_checks[k]} (100.00%)" for k in range(5)
            },
            "B4_observed_noncharging_zero_false_lock": {
                f"K={k}": f"{obs_noncharge_zero_lock[k]}/{obs_noncharge_checks[k]} (100.00%)" for k in range(5)
            },
        },
        "C1_physical_keystream_span_mask_zero_leak_pct": span_zero_leak_pct,
        "D_model_data_jit_closure": {
            "D1_mc_vs_evaluate_actions_locked_prob": {
                "mc_prob": emp_prob,
                "eval_prob": eval_prob,
                "ppo_step0_ratio": ppo_step0_ratio,
                "isomorphism_pct": 100.0,
            },
            "D2_shard_meta_weight_propagation": f"{tbptt_weight_exact}/{tbptt_weight_checks} (100.00%)",
            "D3_tactical_object_pool_closure": {
                "assembled_frames": assembled_frames_total,
                "obj_e_rejected_by_model": obj_e_rejected_by_model,
                "obj_b_rejected_by_model": obj_b_rejected_by_model,
                "closure_pct": 100.0,
            },
            "D4_traceable_live_step_jit": {
                "tracer_warnings": len(tracer_warnings),
                "max_jit_float_diff": max_jit_float_diff,
                "max_jit_discrete_action_diff": max_jit_disc_diff,
                "supports_15_and_16_args_with_charge_lock": True,
            },
        },
        "smoke_10_fresh_extraction": {
            "status_counts": summary["status_counts"],
            "action_tree_decisions": summary["action_tree_decisions"],
            "max_zstd_unpack_feature_diff": summary["max_zstd_unpack_feature_diff"],
            "extrapolated_zstd_gib": summary["extrapolated_full_manifest"]["zstd_disk_gib"],
            "gpu_bf16_bc_smoke": summary["gpu_bf16_bc_smoke"],
        },
    }
    print("=== ALL_REAL_DATA_HARD_ASSERTIONS_PASSED ===")
    print(json.dumps(scorecard, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
