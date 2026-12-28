"""Verify bit-level FP32 parity (< 1e-4) and throughput of `VNextFastInfer.dll` vs PyTorch `SuikaPolicyVNext`."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from suika_vnext.config import SuikaVNextConfig
from suika_vnext.live_catalog import resolve_model
from suika_vnext.fast_infer import VNextFastInferLib, pack_vnext_weights
from suika_vnext.model import SuikaPolicyVNext
from suika_vnext.training.checkpoint import load_bc_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        default=str(resolve_model("bc",ROOT)),
    )
    ap.add_argument("--steps", type=int, default=85)
    ap.add_argument("--bench-iters", type=int, default=2000)
    args = ap.parse_args()

    pkg = load_bc_checkpoint(args.ckpt, map_location="cpu")
    cfg = SuikaVNextConfig(**pkg["model_cfg"])
    net = SuikaPolicyVNext(cfg).eval()
    net.load_state_dict(pkg["model"], strict=True)

    lib = VNextFastInferLib()
    print(f"DLL weights_size={lib.weights_size:,} B ({lib.weights_size / 1e6:.2f} MB), state_size={lib.state_size:,} B")

    t0 = time.perf_counter()
    w_buf = pack_vnext_weights(net, version=1, expected_size=lib.weights_size)
    print(f"pack_vnext_weights: {(time.perf_counter() - t0) * 1000.0:.2f} ms")
    w_arr = np.frombuffer(w_buf, dtype=np.uint8)
    w_ptr = int(w_arr.ctypes.data)

    st_cpp = lib.create_state(seed=12345)
    st_pt = net.init_live_state(1, device=torch.device("cpu"), dtype=torch.float32)

    rng = np.random.default_rng(2026)
    max_core_err = 0.0
    max_h_err = 0.0
    max_k_err = 0.0
    max_v_err = 0.0
    max_lp_err = 0.0
    max_ent_err = 0.0
    core_cpp = np.zeros((256,), dtype=np.float32)
    h_snap = np.zeros((256,), dtype=np.float32)
    k_snap = np.zeros((4, 64, 64), dtype=np.float32)
    v_snap = np.zeros((4, 64, 64), dtype=np.float32)
    m_snap = np.zeros((64,), dtype=np.uint8)

    with torch.no_grad():
        for t in range(int(args.steps)):
            if t == 72:
                lib.reset_round(st_cpp)
                st_pt = st_pt.reset_round_where(torch.ones((1,), dtype=torch.bool))
            is_clear = (t % 3) == 0
            w_vec = (
                np.zeros((1, 41), dtype=np.float32)
                if is_clear
                else rng.standard_normal((1, 41)).astype(np.float32) * 0.3
            )
            w_ids = np.array([[22, 22]] if is_clear else [[(t % 20) + 1, ((t + 5) % 20) + 1]], dtype=np.int64)
            obj_e = np.zeros((1, 24, 56), dtype=np.float32)
            obj_e_act = np.zeros((1, 24), dtype=np.int64)
            obj_e_mask = np.zeros((1, 24), dtype=np.bool_)
            obj_b = np.zeros((1, 24, 56), dtype=np.float32)
            obj_b_act = np.zeros((1, 24), dtype=np.int64)
            obj_b_mask = np.zeros((1, 24), dtype=np.bool_)
            if (t % 2) == 1:
                ne = (t % 6) + 1
                for j in range(ne):
                    obj_e[0, j] = rng.standard_normal(56).astype(np.float32) * 0.2
                    obj_e[0, j, 1] = 1.0
                    obj_e[0, j, 3] = 1.0 if j != 1 else 0.0  # VFX decoy on j==1
                    obj_e[0, j, 4] = 0.0
                    obj_e[0, j, 21] = 0.0
                    obj_e[0, j, 43] = 0.0
                    obj_e[0, j, 46] = 0.0
                    obj_e[0, j, 48] = 0.0
                    obj_e_act[0, j] = int(rng.integers(1, 800))
                    obj_e_mask[0, j] = True
                nb = (t % 4) + 1
                for j in range(nb):
                    obj_b[0, j] = rng.standard_normal(56).astype(np.float32) * 0.2
                    obj_b[0, j, 1] = 1.0
                    obj_b[0, j, 3] = 1.0
                    obj_b[0, j, 21] = 0.0
                    obj_b_act[0, j] = int(rng.integers(1, 800))
                    obj_b_mask[0, j] = True

            x_np = {
                "self": rng.standard_normal((1, 168)).astype(np.float32) * 0.25,
                "opp": rng.standard_normal((1, 169)).astype(np.float32) * 0.25,
                "rel": rng.standard_normal((1, 34)).astype(np.float32) * 0.25,
                "card": rng.standard_normal((1, 108)).astype(np.float32) * 0.25,
                "weather": w_vec,
                "ids": np.array([[int(rng.integers(1, 4000)), int(rng.integers(1, 4000)), 10, 10]], dtype=np.int64),
                "card_idx": rng.integers(0, 480, size=(1, 10), dtype=np.int64),
                "weather_ids": w_ids,
                "obj_e": obj_e,
                "obj_e_act": obj_e_act,
                "obj_e_mask": obj_e_mask,
                "obj_b": obj_b,
                "obj_b_act": obj_b_act,
                "obj_b_mask": obj_b_mask,
                "extra": rng.standard_normal((1, 96)).astype(np.float32) * 0.2,
            }
            x_pt = {k: torch.from_numpy(v) for k, v in x_np.items()}
            core_pt, st_pt, _, _ = net.step_features(x_pt, st_pt, in_place_cache=False)

            cb = (t % 3) - 1 if (t % 4 == 0) else -1
            greedy = (t % 7) == 0
            act = lib.step_and_act(
                w_ptr,
                st_cpp,
                x_np,
                skip_action=False,
                compute_log_prob=True,
                greedy=greedy,
                charge_lock_btn=cb,
                temperature=0.85,
                btn_temp=1.0,
                intent_temp=1.0,
                hold_temp=0.90,
                out_core=core_cpp,
            )

            max_core_err = max(max_core_err, float(np.abs(core_pt[0].numpy() - core_cpp).max()))
            step_s = lib.get_snapshot(st_cpp, h_snap, k_snap, v_snap, m_snap)
            assert st_pt.kv_cache is not None
            assert step_s == int(st_pt.kv_cache[3][0].item())
            assert np.array_equal(m_snap.astype(np.bool_), st_pt.kv_cache[2][0].numpy())
            max_h_err = max(max_h_err, float(np.abs(st_pt.rglru_h[0].numpy() - h_snap).max()))
            max_k_err = max(max_k_err, float(np.abs(st_pt.kv_cache[0][0].numpy() - k_snap).max()))
            max_v_err = max(max_v_err, float(np.abs(st_pt.kv_cache[1][0].numpy() - v_snap).max()))

            if not greedy:
                by_t = torch.tensor([[act.buttons_vec[i] for i in range(6)]], dtype=torch.float32)
                lp_pt, ent_pt = net.evaluate_actions(
                    core_pt,
                    torch.tensor([act.intent], dtype=torch.long),
                    torch.tensor([act.eff_dir], dtype=torch.long),
                    by_t,
                    torch.tensor([act.trig], dtype=torch.long),
                    torch.tensor([act.hold], dtype=torch.long),
                    temperature=0.85,
                    btn_temp=1.0,
                    intent_temp=1.0,
                    hold_temp=0.90,
                    charge_lock_btn=torch.tensor([cb], dtype=torch.long),
                )
                max_lp_err = max(max_lp_err, abs(float(lp_pt[0].item()) - act.log_prob))
                max_ent_err = max(max_ent_err, abs(float(ent_pt[0].item()) - act.entropy))

    print(f"PARITY {args.steps}f (64f RoPE wrap + round_reset + VFX + FiLM + charge_lock):")
    print(f"  max_core_err = {max_core_err:.3e}")
    print(f"  max_h_err    = {max_h_err:.3e}")
    print(f"  max_k_err    = {max_k_err:.3e}")
    print(f"  max_v_err    = {max_v_err:.3e}")
    print(f"  max_lp_err   = {max_lp_err:.3e}")
    print(f"  max_ent_err  = {max_ent_err:.3e}")
    assert max_core_err < 1e-4 and max_h_err < 1e-4 and max_lp_err < 1e-4 and max_ent_err < 1e-4

    # Throughput micro-benchmark (single core, hot L3 weights)
    for label, ne, skip in [
        ("empty_busy", 0, True),
        ("empty_dec", 0, False),
        ("combat_4e2b_busy", 4, True),
        ("combat_4e2b_dec", 4, False),
    ]:
        x_np["obj_e_mask"][:] = False
        x_np["obj_b_mask"][:] = False
        if ne > 0:
            x_np["obj_e_mask"][0, :ne] = True
            x_np["obj_e"][0, :ne, 1] = 1.0
            x_np["obj_e"][0, :ne, 3] = 1.0
            x_np["obj_b_mask"][0, :2] = True
            x_np["obj_b"][0, :2, 1] = 1.0
            x_np["obj_b"][0, :2, 3] = 1.0
        for _ in range(50):
            lib.step_and_act(w_ptr, st_cpp, x_np, skip_action=skip, compute_log_prob=True)
        n_it = int(args.bench_iters)
        t0 = time.perf_counter()
        for _ in range(n_it):
            lib.step_and_act(w_ptr, st_cpp, x_np, skip_action=skip, compute_log_prob=True)
        dt = (time.perf_counter() - t0) * 1000.0 / n_it
        print(f"BENCH {label:18s}: {dt:.4f} ms/frame ({1000.0 / dt:,.0f} steps/s per core)")

    lib.destroy_state(st_cpp)
    print("ALL_CPP_PARITY_AND_BENCH_OK")


if __name__ == "__main__":
    main()
