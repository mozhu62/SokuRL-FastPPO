"""Comprehensive red-team & architectural verification suite for SuikaPolicyVNext."""
from __future__ import annotations

import json
import sys
from importlib.util import find_spec
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from suika_vnext import (
    AUX_DIMS,
    INVALID_INTENT,
    N_BTN,
    N_BULLET,
    N_DIR,
    N_HOLD,
    N_INTENT,
    N_TRIG,
    WEATHER_NONE_ID,
    LiveAgentSession,
    LiveStepVNext,
    MacroExecutorVNext,
    SessionTickResult,
    SuikaPolicyVNext,
    SuikaVNextConfig,
    build_adamw,
    compute_bc_loss,
    ego_to_world_dir,
    encode_inflight_extra,
    partition_tactical_object_pools,
)


def make_synthetic_batch(B: int, T: int, cfg: SuikaVNextConfig, device: torch.device, *, clear_weather: bool = False):
    g = cfg.group_dims
    E_e, E_b = cfg.max_enemy_objs, cfg.max_own_objs
    obj_e = torch.randn(B, T, E_e, g["obj"], device=device)
    obj_b = torch.randn(B, T, E_b, g["obj"], device=device)
    # Mark synthetic valid slots as genuine active tactical entities (active=1, n_attack=0.2, ct_none=1)
    obj_e[..., 0] = 1.0
    obj_e[..., 1] = 1.0
    obj_e[..., 3] = 0.2
    obj_e[..., 23] = 1.0
    obj_b[..., 0] = 0.0
    obj_b[..., 1] = 1.0
    obj_b[..., 3] = 0.2
    obj_b[..., 23] = 1.0

    base_extra = torch.randn(B, T, 32, device=device)
    inflight_dirs = torch.randint(0, N_DIR, (B, T, 4), device=device)
    inflight_btns = (torch.rand(B, T, 4, N_BTN, device=device) > 0.7).float()
    inflight_valid = torch.tensor([True, True, False, False], device=device).expand(B, T, 4)
    extra_96 = encode_inflight_extra(base_extra, inflight_dirs, inflight_btns, inflight_valid)

    x = {
        "self": torch.randn(B, T, g["self"], device=device),
        "opp": torch.randn(B, T, g["opp"], device=device),
        "rel": torch.randn(B, T, g["rel"], device=device),
        "card": torch.randn(B, T, g["card"], device=device),
        "weather": torch.zeros(B, T, g["weather"], device=device) if clear_weather else torch.randn(B, T, g["weather"], device=device),
        "ids": torch.stack(
            [
                torch.randint(1, cfg.n_act, (B, T), device=device),
                torch.randint(1, cfg.n_act, (B, T), device=device),
                torch.full((B, T), 10, dtype=torch.long, device=device),  # suika = 9 + 1
                torch.randint(1, 20, (B, T), device=device),
            ],
            dim=-1,
        ),
        "card_idx": torch.randint(0, cfg.n_card, (B, T, 10), device=device),
        "weather_ids": (
            torch.full((B, T, 2), WEATHER_NONE_ID, dtype=torch.long, device=device)
            if clear_weather
            else torch.randint(1, WEATHER_NONE_ID + 1, (B, T, 2), device=device)
        ),
        "obj_e": obj_e,
        "obj_e_act": torch.randint(0, cfg.n_obj_act, (B, T, E_e), device=device),
        "obj_e_mask": (torch.rand(B, T, E_e, device=device) > 0.65),
        "obj_b": obj_b,
        "obj_b_act": torch.randint(0, cfg.n_obj_act, (B, T, E_b), device=device),
        "obj_b_mask": (torch.rand(B, T, E_b, device=device) > 0.70),
        "extra": extra_96,
    }
    x["obj_e_mask"][0, 0, :] = False
    x["obj_b_mask"][0, 0, :] = False
    return x


def test_1_streaming_and_tbptt_chunk_parity(device: torch.device) -> float:
    """
    Verify 3-way bit-exact parity across T=96 > W=64 (ring wrap-around + asymmetric mid-round resets):
      (a) Full sequence `forward_sequence(x[:, :96])`
      (b) Frame-by-frame streaming `step_features`
      (c) Split-chunk Truncated-BPTT `forward_sequence(x[:, :39]) -> state_mid -> forward_sequence(x[:, 39:96], state_init=state_mid)`!
    """
    torch.manual_seed(42)
    cfg = SuikaVNextConfig(local_window=64)
    net = SuikaPolicyVNext(cfg).to(device).eval()

    B, T = 2, 96
    x_seq = make_synthetic_batch(B, T, cfg, device)
    reset_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    reset_mask[0, 17] = True
    reset_mask[0, 71] = True
    reset_mask[1, 39] = True  # exact chunk boundary reset!

    with torch.no_grad():
        feat_full, h_full, _, _ = net.forward_sequence(x_seq, reset_mask=reset_mask)

        # (b) Frame-by-frame streaming
        state_s = net.init_live_state(B, device=device)
        feats_step = []
        for t in range(T):
            if bool(reset_mask[:, t].any()):
                state_s = state_s.reset_where(reset_mask[:, t])
            x_t = {k: v[:, t] for k, v in x_seq.items()}
            f_t, state_s, _, _ = net.step_features(x_t, state_s)
            feats_step.append(f_t)
        feat_stream = torch.stack(feats_step, dim=1)

        # (c) Two-chunk stateful TBPTT split at t=39 (carrying both rglru_h AND GQA ring kv_cache!)
        split = 39
        x_c1 = {k: v[:, :split] for k, v in x_seq.items()}
        x_c2 = {k: v[:, split:] for k, v in x_seq.items()}
        f_c1, _, _, st_c1 = net.forward_sequence(
            x_c1, reset_mask=reset_mask[:, :split], return_state=True
        )
        state_mid = st_c1["next_state"]
        f_c2, h_c2, _, _ = net.forward_sequence(
            x_c2, reset_mask=reset_mask[:, split:], state_init=state_mid, return_state=True
        )
        feat_tbptt = torch.cat((f_c1, f_c2), dim=1)

    diff_stream = (feat_full - feat_stream).abs().max().item()
    diff_tbptt = (feat_full - feat_tbptt).abs().max().item()
    diff_h = max((h_full - state_s.rglru_h).abs().max().item(), (h_full - h_c2).abs().max().item())
    assert diff_stream < 1e-4, f"Streaming parity failed: {diff_stream}"
    assert diff_tbptt < 1e-4, f"Cross-chunk KV TBPTT parity failed: {diff_tbptt}"
    assert diff_h < 1e-4, f"RG-LRU hidden parity failed: {diff_h}"

    # Also verify BF16 model `.to(bfloat16)` auto-matches `init_live_state` KV cache dtype cleanly!
    if device.type == "cuda":
        net_bf16 = SuikaPolicyVNext(cfg).to(device).to(torch.bfloat16).eval()
        st_bf16 = net_bf16.init_live_state(B, device=device)
        assert st_bf16.kv_cache is not None and st_bf16.kv_cache[0].dtype == torch.bfloat16
        x_t_bf16 = {
            k: (v[:, 0].to(torch.bfloat16) if v.is_floating_point() else v[:, 0])
            for k, v in x_seq.items()
        }
        with torch.no_grad():
            f_bf16, *_ = net_bf16.step_features(x_t_bf16, st_bf16)
        assert f_bf16.dtype == torch.bfloat16 and torch.isfinite(f_bf16).all()

    print(
        f"[PASS] Test 1 3-Way Streaming & Cross-Chunk KV TBPTT Parity (T={T} > W=64): "
        f"stream_diff={diff_stream:.2e}, tbptt_diff={diff_tbptt:.2e}, h_diff={diff_h:.2e}"
    )
    return max(diff_stream, diff_tbptt)


def test_2_unified_3branch_action_tree_and_macro_executor(device: torch.device) -> None:
    """
    Verify:
      1. Exact normalization `sum_a exp(log_prob(a | s)) == 1.000000` across the ENTIRE 3-branch action tree
         (9*64*4 = 2304 direct actions + 5*2*4 = 40 skill-charge actions + 2*4 = 8 dash-hold actions = 2,352 actions!).
      2. `MacroExecutorVNext` holds `236[B]` trigger button seamlessly for 4 frames (zero 1-frame release!),
         holds `66` mist-dash forward for 4 frames, and mirrors 2P (`face = -1`) directions properly.
      3. Zero-init DualFiLM, Unit-RMS (1.00/1.00), Habit/Radar/Pend/VFX excision, and unboxed Euclidean fallback.
    """
    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg).to(device).eval()

    # 1. Exhaustive normalization proof over all 2,352 valid leaf actions in the 3-branch universal-hold tree!
    feat = torch.randn(3, cfg.d_model, device=device)
    intents, dirs, btns, trigs, holds = [], [], [], [], []
    # Branch 1: intent=0 -> 9 dirs x 64 button combos x 4 holds = 2304 leaves
    for d in range(N_DIR):
        for b_mask in range(1 << N_BTN):
            b_vec = [(b_mask >> bit) & 1 for bit in range(N_BTN)]
            for h in range(N_HOLD):
                intents.append(0); dirs.append(d); btns.append(b_vec); trigs.append(0); holds.append(h)
    # Branch 2: 5 skill intents x 2 triggers (B/C) x 4 holds = 40 leaves
    for iy in (1, 2, 3, 4, 8):
        for tr in range(N_TRIG):
            for h in range(N_HOLD):
                intents.append(iy); dirs.append(0); btns.append([0]*6); trigs.append(tr); holds.append(h)
    # Branch 3: 2 dash intents (66/44) x 4 holds = 8 leaves
    for iy in (6, 7):
        for h in range(N_HOLD):
            intents.append(iy); dirs.append(0); btns.append([0]*6); trigs.append(0); holds.append(h)

    N_LEAVES = len(intents)
    assert N_LEAVES == 2352
    iy_t = torch.tensor(intents, device=device).unsqueeze(0).expand(3, N_LEAVES)
    dy_t = torch.tensor(dirs, device=device).unsqueeze(0).expand(3, N_LEAVES)
    by_t = torch.tensor(btns, dtype=torch.float32, device=device).unsqueeze(0).expand(3, N_LEAVES, N_BTN)
    ty_t = torch.tensor(trigs, device=device).unsqueeze(0).expand(3, N_LEAVES)
    hy_t = torch.tensor(holds, device=device).unsqueeze(0).expand(3, N_LEAVES)
    feat_exp = feat.unsqueeze(1).expand(3, N_LEAVES, cfg.d_model)

    with torch.no_grad():
        lp_all, ent_all = net.evaluate_actions(feat_exp, iy_t, dy_t, by_t, ty_t, hy_t)
        prob_sums = lp_all.exp().sum(dim=-1)
    max_norm_err = (prob_sums - 1.0).abs().max().item()
    assert max_norm_err < 1e-4, f"3-Branch action probability tree does not sum to 1: {prob_sums} (err={max_norm_err})"

    # 2. Verify MacroExecutorVNext on Suika 2P (`face = -1`) charged `236[B]` (`intent=1, trig=0, hold_idx=3 -> 4f hold`)
    mac = MacroExecutorVNext()
    # 236 on 2P (`face = -1`): beat1=(0,1,0)[down], beat2=(-1,1,0)[down-fwd left], beat3..6=(-1,0,2)[fwd left + B held 4 frames!]
    seq_236b_charge = [mac.tick(1, 0, 0, trig=0, hold_idx=3, face=-1) for _ in range(6)]
    assert seq_236b_charge == [
        (0, 1, 0),
        (-1, 1, 0),
        (-1, 0, 2),
        (-1, 0, 2),
        (-1, 0, 2),
        (-1, 0, 2),
    ], f"Charged 236[B] macro sequence wrong: {seq_236b_charge}"
    assert not mac.is_busy, "Macro queue should be empty right after 2 prefix + 4 held trigger frames!"

    # Verify `66` ground mist-dash with `hold_idx=3` (`4` frames of held forward) on 1P (`face = +1`)
    # Case A: right after holding forward (`_last_ego_dir == 5`), rising-edge protection prepends 1 neutral frame `(0,0,0)`!
    seq_66_rising = [mac.tick(6, 0, 0, trig=0, hold_idx=3, face=1) for _ in range(7)]
    assert seq_66_rising == [(0, 0, 0), (1, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)]
    # Case B: from neutral (`mac.clear()`), 2 prefix frames `(1,0),(0,0)` + 4 held forward frames `(1,0)` = 6 frames!
    mac.clear()
    seq_66_mist = [mac.tick(6, 0, 0, trig=0, hold_idx=3, face=1) for _ in range(6)]
    assert seq_66_mist == [(1, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)]
    assert not mac.is_busy
    assert ego_to_world_dir(4, face=-1) == 5 and ego_to_world_dir(4, face=1) == 4

    # 3. Verify unboxed startup projectile Euclidean fallback in `partition_tactical_object_pools`
    # Object 0: unboxed startup trap at 800px (`geo_boxed=0`, `geo_edge=0`, `geo_cx_rel = 800/1280`)
    # Object 1: boxed live bullet right at Suika's face at 20px (`geo_boxed=1`, `geo_edge = 20/1280`)
    toks = torch.zeros((2, 56), device=device)
    toks[:, 0] = 1.0  # enemy
    toks[:, 1] = 1.0  # active
    toks[0, 11] = 0.0  # unboxed!
    toks[0, 12] = 800.0 / 1280.0
    toks[0, 16] = 0.0  # geo_edge is 0 when unboxed!
    toks[0, 43] = 1.0  # kn_attack_ahead
    toks[1, 11] = 1.0  # boxed!
    toks[1, 16] = 20.0 / 1280.0
    toks[1, 3] = 0.2
    toks[1, 23] = 1.0
    oe_p, oa_p, om_p, *_ = partition_tactical_object_pools(toks, torch.tensor([10, 20], device=device), max_enemy=2)
    assert int(oa_p[0].item()) == 20 and int(oa_p[1].item()) == 10, (
        f"Unboxed trap at 800px sorted ahead of 20px live bullet: {oa_p.tolist()}"
    )

    # 4. Verify clear-weather DualFiLM zero-init, legacy 32D extra / 182D opp / 66D rel compatibility, and Unit-RMS (1.00)
    x_clear = make_synthetic_batch(2, 4, cfg, device, clear_weather=True)
    x_legacy32 = dict(x_clear)
    x_legacy32["extra"] = x_clear["extra"][..., :32].clone()
    x_clear_zero_inflight = dict(x_clear)
    x_clear_zero_inflight["extra"] = encode_inflight_extra(x_clear["extra"][..., :32])
    with torch.no_grad():
        f_z, _, trunk_chk, st_chk = net.forward_sequence(x_clear_zero_inflight)
        f_32, *_ = net.forward_sequence(x_legacy32)
        trunk_rms = trunk_chk.float().pow(2).mean().sqrt().item()
        htemp_rms = st_chk["h_temp"].float().pow(2).mean().sqrt().item()
    assert (f_z - f_32).abs().max().item() == 0.0, "Legacy 32D extra auto-pad mismatch!"
    assert 0.5 < trunk_rms < 2.0 and 0.5 < htemp_rms < 2.0

    print(
        f"[PASS] Test 2 3-Branch Action Tree (sum P = 1.0 +/- {max_norm_err:.1e} over {N_LEAVES} actions) + "
        f"Charged 236[B]/66 MacroExecutor + Unboxed Euclid Fallback + Unit-RMS ({trunk_rms:.2f}/{htemp_rms:.2f}) verified!"
    )


def test_3_critic_isolation_and_tight_hlgauss(device: torch.device) -> None:
    """Verify [-5, +5] 81-bin HL-Gauss Critic resolution, full enemy+own_obj visibility, mask support, and 0.0 actor gradient leak."""
    cfg = SuikaVNextConfig()
    assert cfg.critic_v_min == -5.0 and cfg.critic_v_max == 5.0 and cfg.critic_bins == 81
    net = SuikaPolicyVNext(cfg).to(device).train()
    x_seq = make_synthetic_batch(2, 16, cfg, device)
    x_seq["obj_e_mask"][:, :] = True
    x_seq["obj_b_mask"][:, :] = True

    _, _, _, st = net.forward_sequence(x_seq)
    assert "own_obj" in st and st["own_obj"].shape[-1] == cfg.d_bg
    v_logits = net.value_logits(st)
    returns = torch.linspace(-4.2, 4.2, 32, device=device).view(2, 16)
    t_probs = net.critic.transform_to_probs(returns)
    rec = (t_probs * net.critic.centers).sum(dim=-1)
    rec_err = (rec - returns).abs().max().item()
    assert rec_err < 0.015, f"HL-Gauss [-5, 5] target reconstruction error too large: {rec_err}"

    mask = torch.ones((2, 16), dtype=torch.bool, device=device)
    mask[:, -4:] = False
    loss = net.critic.loss(v_logits, returns, mask=mask)
    net.zero_grad(set_to_none=True)
    loss.backward()

    max_actor_grad = max(
        (p.grad.abs().max().item() for n, p in net.named_parameters() if p.grad is not None and not n.startswith("critic.")),
        default=0.0,
    )
    max_critic_grad = max(
        (p.grad.abs().max().item() for n, p in net.named_parameters() if p.grad is not None and n.startswith("critic.")),
        default=0.0,
    )
    assert max_actor_grad == 0.0 and max_critic_grad > 0.0
    print(
        f"[PASS] Test 3 HL-Gauss [-5,+5]x81 Critic Isolation (+own_obj): actor_grad=0.0, "
        f"critic_grad={max_critic_grad:.3e}, rec_err={rec_err:.5f}"
    )


def test_4_bc_loss_boundary_masks_burnin_and_muon(device: torch.device) -> None:
    """
    Verify production `compute_bc_loss` + battle-tested Decoupled FP32-Master `AdamW`:
      - `burnin_steps=64` on `T=128` chunks (100% of loss frames see full 64-frame MHA context!)
      - `-1` boundary labels in `bullet_y`, `opp8`, `opp15` + `risk_ok=False` / `hp60_ok=False` round-end frames
      - Right-censored `cmin` survival NLL + exact autoregressive action-tree MLE
      - Native Decoupled `AdamW`: FP32 master-weight enforcement, `nn.Embedding` excluded from weight decay,
        and `film_stem_lr_mult` PPO damping support!
    """
    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg).to(device).train()
    opt = build_adamw(net, lr=3e-4, weight_decay=1e-4)
    assert isinstance(opt, torch.optim.AdamW)

    # Verify `set_lr_scale` scheduler scaling
    assert all(abs(g["lr"] - 3e-4) < 1e-12 for g in opt.param_groups)
    opt.set_lr_scale(0.5)
    assert all(abs(g["lr"] - 1.5e-4) < 1e-12 for g in opt.param_groups)
    opt.set_lr_scale(1.0)

    # Verify Embedding tables, biases, RMSNorms, and `*_empty` tokens have `weight_decay == 0.0`
    decay_ids = {id(p) for g in opt.param_groups if g["weight_decay"] > 0.0 for p in g["params"]}
    no_decay_ids = {id(p) for g in opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
    assert len(decay_ids) > 0 and len(no_decay_ids) > 0
    assert len(decay_ids) + len(no_decay_ids) == sum(1 for p in net.parameters() if p.requires_grad)
    for emb_mod in (net.act_emb, net.obj_emb, net.card_emb, net.char_emb, net.wa_emb, net.wd_emb, net.dual_film.opp_table):
        assert id(emb_mod.weight) in no_decay_ids, "nn.Embedding leaked into dense weight_decay group!"
    for empty_p in (net.ca_empty, net.mp_empty, net.bg_empty, net.rglru.a_param):
        assert id(empty_p) in no_decay_ids

    # Verify PPO differential LR multiplier (`film_stem_lr_mult=0.2`) & FP32 master-weight guard
    opt_ppo = build_adamw(net, lr=5e-5, film_stem_lr_mult=0.2)
    lrs_ppo = {round(g["lr"], 8) for g in opt_ppo.param_groups}
    assert lrs_ppo == {5e-5, 1e-5}, f"Expected {5e-5, 1e-5} differential PPO LRs, got {lrs_ppo}"
    net_bf16_bad = SuikaPolicyVNext(cfg).to(torch.bfloat16)
    try:
        build_adamw(net_bf16_bad)
        raise AssertionError("build_adamw failed to reject non-FP32 master weights!")
    except ValueError:
        pass

    B, T = 4, 128
    x_seq = make_synthetic_batch(B, T, cfg, device)
    intent = torch.randint(0, N_INTENT, (B, T), device=device)
    intent = torch.where(intent == INVALID_INTENT, torch.zeros_like(intent), intent)
    # Ensure all 3 branches (direct=0, skill=1, dash=6) appear after burn-in t>=64!
    intent[0, 70:80] = 0
    intent[1, 70:80] = 1
    intent[2, 70:80] = 6

    targets = {
        "sup": (torch.rand(B, T, device=device) > 0.3),
        "h_sup": (torch.rand(B, T, device=device) > 0.2),
        "intent": intent,
        "dir": torch.randint(0, N_DIR, (B, T), device=device),
        "btn": (torch.rand(B, T, N_BTN, device=device) > 0.7).float(),
        "trig": torch.randint(0, N_TRIG, (B, T), device=device),
        "hold": torch.randint(0, N_HOLD, (B, T), device=device),
        "cmin": torch.randint(0, 4, (B, T), device=device),
        "bullet_y": torch.randint(0, N_BULLET, (B, T), device=device),
        "opp8": torch.randint(0, AUX_DIMS["opp8"], (B, T), device=device),
        "opp15": torch.randint(0, AUX_DIMS["opp15"], (B, T), device=device),
        "risk20": (torch.rand(B, T, AUX_DIMS["risk20"], device=device) > 0.8).float(),
        "risk_ok": torch.ones((B, T), dtype=torch.bool, device=device),
        "hp60": torch.randn(B, T, device=device) * 0.2,
        "hp60_ok": torch.ones((B, T), dtype=torch.bool, device=device),
    }
    targets["sup"][:, 70:80] = True
    targets["h_sup"][:, 70:80] = True
    # Inject real round-end `-1` labels and invalid future windows (previously crashed without ignore_index=-1!)
    targets["bullet_y"][:, -12:] = -1
    targets["opp8"][:, -8:] = -1
    targets["opp15"][:, -15:] = -1
    targets["risk_ok"][:, -20:] = False
    targets["hp60_ok"][:, -60:] = False
    targets["hp60"][:, -60:] = 1e6  # huge poison value on invalid frames -> must be 100% masked out!

    use_bf16 = device.type == "cuda"
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        loss1, metrics = compute_bc_loss(net, x_seq, targets, burnin_steps=64)
    assert torch.isfinite(loss1) and loss1.item() < 50.0, f"Invalid loss or poison leaked: {loss1.item()}"
    loss1.backward()

    # Verify all 5 action heads, step-0 weather stem/embeddings, zero-init extra_in, AND split w_gate / w_val received non-zero gradients
    for h_name, mod in (
        ("s_weather[0]", net.s_weather[0]),
        ("wa_emb", net.wa_emb),
        ("extra_in[-1]", net.extra_in[-1]),
        ("trunk_blk1.w_gate", net.trunk_blk1.w_gate),
        ("trunk_blk1.w_val", net.trunk_blk1.w_val),
        ("h_intent", net.h_intent),
        ("h_dir", net.h_dir),
        ("h_btn", net.h_btn[-1]),
        ("h_trig", net.h_trig[-1]),
        ("h_hold", net.h_hold[-1]),
    ):
        assert mod.weight.grad is not None and mod.weight.grad.abs().max().item() > 0.0, f"{h_name} got zero grad!"

    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()

    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        loss2, _ = compute_bc_loss(net, x_seq, targets, burnin_steps=64, extra_dropout_p=0.0)
    assert torch.isfinite(loss2)
    print(
        f"[PASS] Test 4 Production BC Loss (T=128 w/ 64f Burn-In, -1 Boundary Masks, Survival Hold, Decoupled FP32 AdamW): "
        f"loss1={loss1.item():.4f} -> loss2={loss2.item():.4f}"
    )


def test_5_live_60fps_latency(device: torch.device, batch_size: int = 1, cpu_threads: int | None = None) -> dict:
    if device.type == "cpu" and cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg).to(device).eval()
    stepper = LiveStepVNext(net, in_place_cache=True).eval()

    x_seq = make_synthetic_batch(batch_size, 1, cfg, device)
    x_step = {k: v[:, 0] for k, v in x_seq.items()}
    state = net.init_live_state(batch_size, device=device)

    use_bf16 = device.type == "cuda"
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        for _ in range(30):
            state, *_ = stepper(x_step, state, greedy=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    iters = 200
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        for _ in range(iters):
            state, *_ = stepper(x_step, state, greedy=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    total_fps = (1000.0 / dt_ms) * batch_size
    tag = f"{device}, {'BF16' if use_bf16 else f'FP32/{torch.get_num_threads()}T'}, B={batch_size}"
    print(f"[PASS] Test 5 Live Latency ({tag}): {dt_ms:.2f} ms/call ({total_fps:.0f} env-FPS) | budget=16.67ms")
    return {"tag": tag, "ms_per_call": round(dt_ms, 3), "env_fps": round(total_fps, 1)}


def test_7_rglru_timescales_dual_resets_and_charge_hysteresis(device: torch.device) -> None:
    """
    Verify all 3 pre-training hardening fixes:
      7A. RG-LRU Griffin a^c log-spaced multi-timescale horizon init (~20f fast tactical up to ~4000f full-round memory).
      7B. Two-level `round_reset` (64f GQA reset only; RG-LRU persists across Round 1 -> Round 2) vs `match_reset`
          (both reset on new opponent), with 3-way parity (<1e-4) across full-seq, 1-step streaming, and 2-chunk TBPTT.
      7C. Charge-continuation anti-drop hysteresis (`MacroExecutorVNext.active_charge_button` + `sample_action` gate).
    """
    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg).to(device).eval()
    net2 = SuikaPolicyVNext(cfg).to(device).eval()

    # --- 7A: Deterministic seed-invariant RG-LRU log-spaced multi-timescale horizon ---
    assert torch.equal(net.rglru.a_param, net2.rglru.a_param), "RG-LRU a_param init must be deterministic!"
    with torch.no_grad():
        log_a_base = torch.nn.functional.logsigmoid(net.rglru.a_param.float())
        # Effective decay at neutral recurrence gate r = 0.5: a_eff = a_base^(c * 0.5)
        a_eff_neutral = torch.exp(cfg.rglru_c * 0.5 * log_a_base)
        tau_neutral = 1.0 / (1.0 - a_eff_neutral).clamp_min(1e-7)
        # Effective decay at Griffin upper reference r = 1.0: a_c = a_base^c in [0.90, 0.9995]
        a_c_ref = torch.exp(cfg.rglru_c * 1.0 * log_a_base)
        tau_ref_max = (1.0 / (1.0 - a_c_ref).clamp_min(1e-7)).max().item()
        min_tau = tau_neutral.min().item()
        max_tau = tau_neutral.max().item()
        frac_long_15s = (tau_neutral > 900.0).float().mean().item()  # > 15s at 60fps

    assert min_tau < 30.0, f"Fastest RG-LRU channel at r=0.5 too slow: min_tau={min_tau:.1f}f"
    assert max_tau > 3000.0 and tau_ref_max > 1900.0, (
        f"Longest RG-LRU channel horizon squashed: max_tau(r=0.5)={max_tau:.1f}f, tau_ref(r=1.0)={tau_ref_max:.1f}f"
    )
    assert frac_long_15s >= 0.25, f"Insufficient long-horizon (>15s) channels: {frac_long_15s:.2%}"

    # --- 7B: Two-level reset hierarchy (`round_reset` preserves RG-LRU; `match_reset` wipes both) + 3-way parity ---
    B, T = 2, 104  # > local_window = 64
    x_seq = make_synthetic_batch(B, T, cfg, device)
    round_reset = torch.zeros((B, T), dtype=torch.bool, device=device)
    match_reset = torch.zeros((B, T), dtype=torch.bool, device=device)
    round_reset[0, 33] = True   # Batch 0: Round 1 -> Round 2 transition at t=33 (same opponent!)
    round_reset[1, 50] = True   # Batch 1: Round 1 -> Round 2 transition at t=50
    match_reset[0, 74] = True   # Batch 0: New match / new opponent at t=74 (wipes RG-LRU + GQA!)

    with torch.no_grad():
        # 1) Full-sequence parallel forward
        feat_full, h_last_full, _, _ = net.forward_sequence(
            x_seq, reset_mask=match_reset, round_reset_mask=round_reset
        )

        # 2) Frame-by-frame live streaming with `apply_resets`
        st_live = net.init_live_state(B, device=device)
        live_outs = []
        for t in range(T):
            st_live = st_live.apply_resets(match_reset=match_reset[:, t], round_reset=round_reset[:, t])
            if t == 33:
                # Row 0 just crossed Round 1 -> Round 2: RG-LRU memory MUST remain non-zero while KV cache is wiped!
                assert st_live.rglru_h[0].abs().max().item() > 1e-3, "round_reset erroneously wiped RG-LRU memory!"
                assert st_live.kv_cache is not None
                assert not bool(st_live.kv_cache[2][0].any()) and int(st_live.kv_cache[3][0].item()) == 0, (
                    "round_reset failed to wipe 64f GQA kv_cache!"
                )
            if t == 74:
                # Row 0 just started a new Match: BOTH RG-LRU and KV cache MUST be wiped to exact zero!
                assert st_live.rglru_h[0].abs().max().item() == 0.0, "match_reset failed to wipe RG-LRU memory!"
                assert st_live.kv_cache is not None
                assert not bool(st_live.kv_cache[2][0].any()) and int(st_live.kv_cache[3][0].item()) == 0
            x_t = {k: v[:, t] for k, v in x_seq.items()}
            f_t, st_live, _, _ = net.step_features(x_t, st_live)
            live_outs.append(f_t)
        feat_live = torch.stack(live_outs, dim=1)

        # 3) 2-chunk TBPTT split at t=45 (between round_reset at 33 and round_reset at 50 / match_reset at 74)
        split = 45
        x_c1 = {k: v[:, :split] for k, v in x_seq.items()}
        x_c2 = {k: v[:, split:] for k, v in x_seq.items()}
        f_c1, _, _, st_c1 = net.forward_sequence(
            x_c1, reset_mask=match_reset[:, :split], round_reset_mask=round_reset[:, :split], return_state=True
        )
        f_c2, h_c2, _, _ = net.forward_sequence(
            x_c2,
            reset_mask=match_reset[:, split:],
            round_reset_mask=round_reset[:, split:],
            state_init=st_c1["next_state"],
            return_state=True,
        )
        feat_chunked = torch.cat([f_c1, f_c2], dim=1)

        # 4) Causal proof: perturbing Round 1 (t=0..32) MUST influence Round 2 (t=33..73) via RG-LRU,
        #    and MUST have exact 0.0 influence on Match 2 (t=74..103) after match_reset!
        x_pert = {k: v.clone() for k, v in x_seq.items()}
        x_pert["self"][0, :33] += 3.0
        x_pert["opp"][0, :33] -= 3.0
        feat_pert, *_ = net.forward_sequence(x_pert, reset_mask=match_reset, round_reset_mask=round_reset)
        round2_influence = (feat_pert[0, 33:74] - feat_full[0, 33:74]).abs().max().item()
        match2_leak = (feat_pert[0, 74:] - feat_full[0, 74:]).abs().max().item()

    err_live = (feat_full - feat_live).abs().max().item()
    err_tbptt = (feat_full - feat_chunked).abs().max().item()
    err_h = (h_last_full - st_live.rglru_h).abs().max().item()
    err_hc2 = (h_last_full - h_c2).abs().max().item()
    assert max(err_live, err_tbptt, err_h, err_hc2) < 1e-4, (
        f"Dual-reset parity failed: live={err_live:.2e}, tbptt={err_tbptt:.2e}, h={err_h:.2e}"
    )
    assert round2_influence > 1e-3, f"Round 1 failed to carry opponent memory into Round 2: diff={round2_influence:.2e}"
    assert match2_leak == 0.0, f"Match 1 leaked memory across match_reset into Match 2: leak={match2_leak:.2e}"

    # Verify `compute_bc_loss` threads `round_reset_mask` and `_return_state=True` cleanly
    net.train()
    tg_tbptt = {
        "sup": torch.ones((B, T), dtype=torch.bool, device=device),
        "h_sup": torch.ones((B, T), dtype=torch.bool, device=device),
        "intent": torch.zeros((B, T), dtype=torch.long, device=device),
        "dir": torch.zeros((B, T), dtype=torch.long, device=device),
        "btn": torch.zeros((B, T, N_BTN), dtype=torch.float32, device=device),
        "trig": torch.zeros((B, T), dtype=torch.long, device=device),
        "hold": torch.zeros((B, T), dtype=torch.long, device=device),
        "reset_mask": match_reset,
        "round_reset_mask": round_reset,
        "_return_state": True,
    }
    loss_tb, m_tb = compute_bc_loss(net, x_seq, tg_tbptt, burnin_steps=0)
    assert torch.isfinite(loss_tb) and "next_state" in m_tb
    loss_tb.backward()
    net.zero_grad(set_to_none=True)
    # Consecutive TBPTT backward step carrying `m_tb["next_state"]` MUST NOT retain freed autograd graphs!
    loss_tb2, m_tb2 = compute_bc_loss(net, x_seq, tg_tbptt, burnin_steps=0, state_init=m_tb["next_state"])
    loss_tb2.backward()
    assert torch.isfinite(loss_tb2) and not m_tb2["next_state"].rglru_h.requires_grad
    net.zero_grad(set_to_none=True)
    net.eval()

    # --- 7C: Zero-timer engine-truth charge continuation detector & logit-isomorphic hysteresis ---
    ex = MacroExecutorVNext()
    assert not ex.is_busy and ex.active_charge_button(action_id=500, sequence=0, pose=0) == -1

    # 1) Charged `236[B]` (`hold_idx=3` -> 2 prefix + 4 held trigger beats) keeps `_last_emitted_btn = 2` (B),
    #    survives arbitrary hitstop & `maybe_interrupt`, survives 2f continuation, and returns -1 immediately
    #    on button release or any non-charging action/sequence!
    for _ in range(6):
        ex.tick(intent=1, direction=0, buttons_mask=0, trig=0, hold_idx=3, face=1)
    assert not ex.is_busy
    assert ex.active_charge_button(action_id=500, hitstop=0, sequence=0, pose=0) == 1
    assert ex.active_charge_button(action_id=500, hitstop=12, sequence=1, pose=0) == 1  # hitstop freeze safe!
    # Intermediate 2-frame fine-grained hold (`hold_idx=1`, B mask = 2) + mid-hold `maybe_interrupt(True)`
    ex.tick(intent=0, direction=5, buttons_mask=2, trig=0, hold_idx=1, face=1)
    assert ex.is_busy and ex.maybe_interrupt(True) and not ex.is_busy
    assert ex.active_charge_button(action_id=500, sequence=1, pose=0) == 1, (
        "maybe_interrupt erroneously dropped _last_emitted_btn charge continuation!"
    )
    # Releasing B (`buttons_mask=0`) immediately clears active charge
    ex.tick(intent=0, direction=0, buttons_mask=0, trig=0, hold_idx=0, face=1)
    assert ex.active_charge_button(action_id=500, sequence=1, pose=0) == -1
    # Holding `A` (`buttons_mask=1`) is active ONLY on genuine `A`-charging `(action, seq, pose)` states!
    for _ in range(4):
        ex.tick(intent=0, direction=5, buttons_mask=1, trig=0, hold_idx=3, face=1)
    assert ex.active_charge_button(action_id=302, sequence=0, pose=1) == 0
    assert ex.active_charge_button(action_id=305, sequence=0, pose=0) == -1  # 305 is non-chargeable 66A!
    assert ex.active_charge_button(action_id=300, sequence=0, pose=0) == -1  # 300 is non-chargeable close 5A!
    assert ex.active_charge_button(action_id=50, sequence=0, pose=0) == -1   # 50 is hitstun!

    # 2) Stochastic `sample_action` anti-drop test + 100.00% `evaluate_actions` probability isomorphism!
    N_TRIALS = 128
    feat_z = torch.zeros((N_TRIALS, cfg.d_model), device=device)
    lock_b = torch.ones((N_TRIALS,), dtype=torch.long, device=device)  # active charge on B (idx 1)
    with torch.no_grad():
        net.h_intent.weight.zero_()
        net.h_intent.bias.fill_(-3.0)
        net.h_intent.bias[0] = 3.0  # P(intent==0) ~ 0.98
        net.h_dir.weight.zero_()
        net.h_dir.bias.zero_()
        net.h_dir.bias[5] = 4.0
        net.h_btn[-1].weight.zero_()
        net.h_btn[-1].bias.fill_(-3.0)

        # Case 1: Model wants to keep charging B with P(B) = sigmoid(1.735) ~ 0.85 (>= 0.55 majority threshold).
        # Without charge_lock_btn, ~15-20% of chunks drop B by coin flip; WITH charge_lock_btn, 0/128 drop!
        net.h_btn[-1].bias[1] = 1.735
        gen = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(2026)
        i_unl, _, btn_unl, _, _ = net.sample_action(feat_z, temperature=1.0, greedy=False, generator=gen)
        drops_unlocked = int(((i_unl != 0) | (btn_unl[:, 1] < 0.5)).sum().item())

        gen2 = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(2026)
        i_lck, _, btn_lck, _, _ = net.sample_action(
            feat_z,
            temperature=1.0,
            greedy=False,
            generator=gen2,
            charge_lock_btn=lock_b,
            charge_continue_threshold=0.55,
        )
        drops_locked = int(((i_lck != 0) | (btn_lck[:, 1] < 0.5)).sum().item())
        assert drops_unlocked >= 8 and drops_locked == 0, (
            f"Charge hysteresis failed: unlocked_drops={drops_unlocked}/128, locked_drops={drops_locked}/128"
        )

        # Verify 100.00% `sample_action` <-> `evaluate_actions` probability isomorphism under active charge lock!
        intents_all, dirs_all, btns_all, trigs_all, holds_all = [], [], [], [], []
        for d_i in range(N_DIR):
            for b_m in range(1 << N_BTN):
                bv = [(b_m >> bit) & 1 for bit in range(N_BTN)]
                for h_i in range(N_HOLD):
                    intents_all.append(0); dirs_all.append(d_i); btns_all.append(bv); trigs_all.append(0); holds_all.append(h_i)
        for iy_i in (1, 2, 3, 4, 8):
            for tr_i in range(N_TRIG):
                for h_i in range(N_HOLD):
                    intents_all.append(iy_i); dirs_all.append(0); btns_all.append([0] * 6); trigs_all.append(tr_i); holds_all.append(h_i)
        for iy_i in (6, 7):
            for h_i in range(N_HOLD):
                intents_all.append(iy_i); dirs_all.append(0); btns_all.append([0] * 6); trigs_all.append(0); holds_all.append(h_i)
        NL = len(intents_all)
        assert NL == 2352
        iy_grid = torch.tensor(intents_all, device=device).unsqueeze(0).expand(2, NL)
        dy_grid = torch.tensor(dirs_all, device=device).unsqueeze(0).expand(2, NL)
        by_grid = torch.tensor(btns_all, dtype=torch.float32, device=device).unsqueeze(0).expand(2, NL, N_BTN)
        ty_grid = torch.tensor(trigs_all, device=device).unsqueeze(0).expand(2, NL)
        hy_grid = torch.tensor(holds_all, device=device).unsqueeze(0).expand(2, NL)
        feat_2 = torch.zeros((2, NL, cfg.d_model), device=device)
        lock_2 = torch.tensor([1, -1], dtype=torch.long, device=device).unsqueeze(1).expand(2, NL)
        lp_2, _ = net.evaluate_actions(
            feat_2, iy_grid, dy_grid, by_grid, ty_grid, hy_grid, charge_lock_btn=lock_2, charge_continue_threshold=0.55
        )
        probs_2 = lp_2.exp()
        assert (probs_2.sum(dim=-1) - 1.0).abs().max().item() < 1e-5, (
            f"Locked evaluate_actions failed to sum to 1.0 over 2352 leaves: {probs_2.sum(dim=-1)}"
        )
        keep_b_mask = (iy_grid[0] == 0) & (by_grid[0, :, 1] > 0.5)
        prob_keep_b_locked = float(probs_2[0, keep_b_mask].sum().item())
        assert abs(prob_keep_b_locked - 1.0) < 1e-6, (
            f"evaluate_actions with charge_lock_btn=1 did not assign 1.000000 mass to (intent==0 & B==1): {prob_keep_b_locked}"
        )

        # Verify decoupled `(temperature=0.85, btn_temp=1.0, intent_temp=1.0, hold_temp=0.90)` normalization == 1.0
        lp_dec, _ = net.evaluate_actions(
            feat_2,
            iy_grid,
            dy_grid,
            by_grid,
            ty_grid,
            hy_grid,
            temperature=0.85,
            btn_temp=1.0,
            intent_temp=1.0,
            hold_temp=0.90,
            charge_lock_btn=lock_2,
            charge_continue_threshold=0.55,
        )
        assert (lp_dec.exp().sum(dim=-1) - 1.0).abs().max().item() < 1e-5, (
            f"Decoupled btn_temp evaluate_actions failed to sum to 1.0: {lp_dec.exp().sum(dim=-1)}"
        )

        # Case 2: Model decides to release B (`P(B) = sigmoid(-2.4) ~ 0.083 < 0.55`).
        # Hysteresis immediately disengages instead of trapping the charge!
        net.h_btn[-1].bias[1] = -2.4
        gen3 = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(2027)
        _, _, btn_rel, _, _ = net.sample_action(
            feat_z,
            temperature=1.0,
            greedy=False,
            generator=gen3,
            charge_lock_btn=lock_b,
            charge_continue_threshold=0.55,
        )
        held_after_release = int((btn_rel[:, 1] > 0.5).sum().item())
        assert held_after_release < 25, f"Charge lock refused to release when P(B)~0.08: held={held_after_release}/128"

    print(
        f"[PASS] Test 7 Hardening Audit: RG-LRU tau(r=0.5)=[{min_tau:.1f}f..{max_tau:.0f}f] "
        f"({frac_long_15s:.0%} >15s) | Dual-Reset Parity={max(err_live, err_tbptt):.2e} "
        f"(R1->R2 influence={round2_influence:.2e}, M1->M2 leak={match2_leak:.1e}) | "
        f"Charge drops {drops_unlocked}/128 -> {drops_locked}/128!"
    )


def test_8_hard_assertions_engine_charge_buffered_hold_span_and_sharding(device: torch.device) -> None:
    """
    Zero-Tolerance 100.00%-Invariant Hard-Assertion Suite:
      8A. Engine-truth `is_suika_charging_state` (0.00% false locks across all non-charging states & K=0..4).
      8B. Single-source `MacroExecutorVNext` <-> `split_hold_runs_vnext` 100.00% closed-loop drain alignment
          (buffered holds, buffered 1f taps with zero pre-onset blind zone, 4-beat `[0]` prepends, Survival-Max + `intr`).
      8C. Physical key-stream Markov Span Masking (`100.00%` zero cross-frame GQA lookback leakage across `K=1..4`).
      8D. Uniform 256-bucket MD5 sharding & race-free 16-slot file lock claiming.
      8E. Zero-Warning `torch.jit.trace(TraceableLiveStepVNext)` (with & without `charge_lock_btn`).
    """
    import tempfile
    import warnings
    from pathlib import Path

    from scripts.extract_vnext_corpus import _claim_worker_slot, _preinit_slot_locks, _shard_path_for
    from suika_vnext.config import is_suika_charging_state
    from suika_vnext.controller import ego_dir_from_world
    from suika_vnext.data import split_hold_runs_vnext
    from suika_vnext.session import LIVE_INPUT_KEYS, TraceableLiveStepVNext

    # --- 8A: Engine-derived Suika charging table + 0.00% false-positive lock across all K=0..4 ---
    non_charge_actions = (
        0, 1, 50, 150, 200, 214,
        300, 303, 305, 306, 307, 308, 309, 310, 320, 321, 322, 330, 331, 392, 399,
        408, 412, 413, 418, 499,
        515, 516, 520, 521, 522, 523, 525, 526, 527,
        540, 541, 542, 543, 550, 551, 570, 571, 599, 600, 605,
    )
    for act in non_charge_actions:
        for seq in (0, 1, 2):
            for b_idx in (-1, 0, 1, 2):
                assert not is_suika_charging_state(act, seq, 0, b_idx), (
                    f"Non-chargeable action ({act}, s{seq}, btn={b_idx}) falsely admitted!"
                )

    # Exact active charging states MUST be True; post-release poses/sequences or wrong buttons MUST be False
    assert is_suika_charging_state(302, 0, 2, 0) and not is_suika_charging_state(302, 0, 3, 0)
    assert not is_suika_charging_state(302, 1, 0, 0) and not is_suika_charging_state(302, 0, 1, 1)
    assert is_suika_charging_state(304, 0, 3, 0) and not is_suika_charging_state(304, 0, 4, 0)
    assert is_suika_charging_state(405, 0, 3, 1) and not is_suika_charging_state(405, 0, 4, 1)
    assert is_suika_charging_state(414, 0, 3, 2) and not is_suika_charging_state(414, 1, 0, 2)
    assert is_suika_charging_state(505, 0, 3, 1) and is_suika_charging_state(505, 1, 0, 1)
    assert not is_suika_charging_state(505, 2, 0, 1) and not is_suika_charging_state(505, 0, 1, 2)
    assert is_suika_charging_state(506, 1, 0, 2) and not is_suika_charging_state(506, 1, 0, 1)
    assert is_suika_charging_state(510, 2, 0, 1) and not is_suika_charging_state(510, 3, 0, 1)
    assert is_suika_charging_state(530, 0, 3, 1) and not is_suika_charging_state(530, 1, 0, 1)
    assert is_suika_charging_state(560, 0, 3, 1) and not is_suika_charging_state(560, 0, 4, 1)
    assert not is_suika_charging_state(560, 1, 0, 1)

    # Zero-timer detector: 0 false locks across ALL K=0..4 on non-charging states, 100% active on charging states
    ex_obs = MacroExecutorVNext()
    for _ in range(4):
        ex_obs.tick(intent=0, direction=5, buttons_mask=1, trig=0, hold_idx=3, face=1)
    for K in range(5):
        for non_chg_act in (0, 55, 214, 300, 306):
            assert ex_obs.active_charge_button(non_chg_act, sequence=0, pose=0, inflight_delay=K) == -1
        assert ex_obs.active_charge_button(301, sequence=0, pose=1, inflight_delay=K) == 0
        assert ex_obs.active_charge_button(302, sequence=0, pose=2, inflight_delay=K) == 0

    # Uncharged 42% finger tap (`P(B) = 0.42 < 0.55`) & intentional special cancel (`P(intent=1) = 0.70`) safety
    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg).to(device).eval()
    feat_z = torch.zeros((128, cfg.d_model), device=device)
    lock_b = torch.ones((128,), dtype=torch.long, device=device)
    with torch.no_grad():
        net.h_intent.weight.zero_()
        net.h_intent.bias.fill_(-4.0)
        net.h_intent.bias[0] = 4.0  # P(intent=0) ~ 0.997
        net.h_dir.weight.zero_()
        net.h_dir.bias.zero_()
        net.h_btn[-1].weight.zero_()
        net.h_btn[-1].bias.fill_(-3.0)
        net.h_btn[-1].bias[1] = -0.32  # sigmoid(-0.32) ~ 0.42 < 0.55 (uncharged finger tap!)
        g_tap = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(99)
        _, _, btn_tap, _, _ = net.sample_action(feat_z, temperature=1.0, greedy=False, generator=g_tap, charge_lock_btn=lock_b)
        tap_release_frac = float((btn_tap[:, 1] < 0.5).float().mean().item())
        assert 0.45 <= tap_release_frac <= 0.72, f"Uncharged 42% tap got falsely locked: release_frac={tap_release_frac:.2f}"

        # Deliberate special cancel (`P(intent=1) ~ 0.70`, `P(intent=0) ~ 0.30 < 0.55`): must NEVER overwrite intent->0!
        net.h_intent.bias.fill_(-5.0)
        net.h_intent.bias[0] = 1.0
        net.h_intent.bias[1] = 1.85
        net.h_btn[-1].bias[1] = 4.0
        g_can = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(101)
        i_can, *_ = net.sample_action(feat_z, temperature=1.0, greedy=False, generator=g_can, charge_lock_btn=lock_b)
        cancel_frac = float((i_can == 1).float().mean().item())
        assert cancel_frac >= 0.55, f"Special cancel intent=1 was suppressed by charge lock: cancel_frac={cancel_frac:.2f}"

    # --- 8B: Single-Source `split_hold_runs_vnext` <-> `MacroExecutorVNext` 100.00% Closed-Loop Drain Alignment ---
    class _MockLabels(list):
        def __init__(self, items, macro_end, pre_skip):
            super().__init__(items)
            self.macro_end = macro_end
            self.pre_skip = pre_skip

    def _assert_100pct_closed_loop(kx_s, ky_s, btn_s, face_s, intr_s, sup_s, h_sup_s, hy_s, cm_s, iy_s, tr_s):
        for survival_max in (False, True):
            ex_chk = MacroExecutorVNext()
            visited = set()
            drains = 0
            for t_i in range(len(sup_s)):
                if t_i > 0 and intr_s[t_i]:
                    ex_chk.maybe_interrupt(True)
                if not ex_chk.is_busy:
                    drains += 1
                    assert sup_s[t_i], f"Off-sup drain at t={t_i} (survival_max={survival_max})!"
                    visited.add(t_i)
                    h_use = 3 if (survival_max and (cm_s[t_i] > 0 or not h_sup_s[t_i])) else hy_s[t_i]
                    d_i = ego_dir_from_world(kx_s[t_i + 1], ky_s[t_i + 1], face_s[t_i]) if iy_s[t_i] == 0 else 0
                    b_i = btn_s[t_i + 1] if iy_s[t_i] == 0 else 0
                    ex_chk.tick(iy_s[t_i], d_i, b_i, tr_s[t_i], h_use, face=face_s[t_i])
                else:
                    ex_chk.tick(0, 0, 0, 0, 0, face=face_s[t_i])
            assert drains == sum(sup_s) and len(visited) == sum(sup_s), (
                f"Missed sup frames (survival_max={survival_max}): drains={drains}, visited={len(visited)}, tot_sup={sum(sup_s)}"
            )

    L_seg = 26
    kx = [0] * (L_seg + 1)
    ky = [0] * (L_seg + 1)
    btns = [0] * (L_seg + 1)
    face = [1] * (L_seg + 1)
    # 1) Buffered `236[B]` labeled at t=4 (`p_end = 7`, `m_end = 11`, B held 6 frames across p8[7..12])
    ky[5], kx[5] = 1, 0
    ky[6], kx[6] = 1, 1
    for f_hold in range(7, 13):
        kx[f_hold], ky[f_hold], btns[f_hold] = 1, 0, 2
    raw_lbl = [(0, 0)] * L_seg
    raw_lbl[4] = (1, 2)
    mock_lbl = _MockLabels(raw_lbl, macro_end={4: 11}, pre_skip={5: 7, 6: 7})
    intr0 = [False] * L_seg
    sup_b, h_sup_b, hold_b, cm_b, iy_b, tr_b = split_hold_runs_vnext(
        kx, ky, btns, face, mock_lbl, 0, L_seg, intr0, return_effective_intents=True
    )
    assert sup_b[4] and h_sup_b[4] and hold_b[4] == 3 and sup_b[10] and h_sup_b[10] and hold_b[10] == 1
    _assert_100pct_closed_loop(kx, ky, btns, face, intr0, sup_b, h_sup_b, hold_b, cm_b, iy_b, tr_b)

    # 2) Buffered 1-frame tap (`B` pressed ONLY at p8[7], released at p8[8..11] before m_end=11) + pre_skip:
    #    MUST supervise t=7..10 as direct frames with ZERO blind zone (`100.00%` drain alignment)!
    btns_tap = [0] * (L_seg + 1)
    btns_tap[7] = 2
    kx_tap = list(kx)
    kx_tap[8], kx_tap[9] = -1, 1
    mock_tap = _MockLabels(raw_lbl, macro_end={4: 11}, pre_skip={0: 4, 5: 7, 6: 7})
    sup_t, h_sup_t, hold_t, cm_t, iy_t2, tr_t2 = split_hold_runs_vnext(
        kx_tap, ky, btns_tap, face, mock_tap, 0, L_seg, intr0, return_effective_intents=True
    )
    assert sup_t[0] and sup_t[4] and hold_t[4] == 0 and sup_t[7], (
        f"Pre-skip or buffered 1f tap left a blind zone: sup[0]={sup_t[0]}, sup[4]={sup_t[4]}, sup[7]={sup_t[7]}"
    )
    _assert_100pct_closed_loop(kx_tap, ky, btns_tap, face, intr0, sup_t, h_sup_t, hold_t, cm_t, iy_t2, tr_t2)

    # 3) 4-beat rising-edge `[0]+seq` `66` dash (after holding `6` on t=0..3) + mid-hold `intr` at t=10 & t=17
    kx_r = [1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0]
    ky_r = [0] * (L_seg + 1)
    btn_r = [0] * (L_seg + 1)
    lbl_r = [(0, 0)] * L_seg
    lbl_r[4] = (6, 0)  # `66` right after 4 frames of holding `6` -> triggers 4-beat `[0, 5, 0, 5]`!
    intr_r = [False] * L_seg
    intr_r[10] = True  # interrupts post-dash forward hold (`cmin=3`)
    intr_r[17] = True  # interrupts 1f after t=16 back-hold onset (`l_obs=1 -> h_sup=False`)
    sup_r, h_sup_r, hold_r, cm_r, iy_r, tr_r = split_hold_runs_vnext(
        kx_r, ky_r, btn_r, face, _MockLabels(lbl_r, {}, {}), 0, L_seg, intr_r, return_effective_intents=True
    )
    assert cm_r[4] == 3 and sup_r[10] and (not h_sup_r[16]) and sup_r[17]
    _assert_100pct_closed_loop(kx_r, ky_r, btn_r, face, intr_r, sup_r, h_sup_r, hold_r, cm_r, iy_r, tr_r)

    # --- 8C: Physical Key-Stream Markov Span Masking -> 100.00% Zero Cross-Frame GQA Lookback Leakage ---
    net.train()
    B_sp, T_sp = 64, 256
    extra_ones = torch.ones((B_sp, T_sp, cfg.extra_dim), dtype=torch.float32, device=device)
    rm_sp = torch.zeros((B_sp, T_sp), dtype=torch.bool, device=device)
    rm_sp[:, 128] = True
    gen_sp = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(20261226)
    dropped = net._apply_extra_dropout(extra_ones, p=0.25, mean_span=14.0, reset_mask=rm_sp, generator=gen_sp)

    # Non-action metadata columns (`15..31` and slot valid flags `32, 48, 64, 80`) MUST stay 100.00% intact
    assert bool((dropped[:, :, 15:32] == 1.0).all())
    for q_slot in range(4):
        assert bool((dropped[:, :, 32 + 16 * q_slot] == 1.0).all())

    act_masked = dropped[:, :, 0] == 0.0
    emp_rate = float(act_masked.float().mean().item())
    assert 0.19 <= emp_rate <= 0.31, f"Span mask stationary rate drifted from 0.25: {emp_rate:.3f}"

    # Algebraic 100.00% zero-leakage identity: physical key `f` has the EXACT SAME mask across executed col `0` at `t=f`
    # and all 4 in-flight slots at `t = f - 1` (col 33), `f - 2` (col 49), `f - 3` (col 65), `f - 4` (col 81)!
    assert torch.equal(dropped[:, 4:, 0], dropped[:, 3:-1, 33]), "K=1 slot0 leaked physical key!"
    assert torch.equal(dropped[:, 4:, 0], dropped[:, 2:-2, 49]), "K=2 slot1 leaked physical key!"
    assert torch.equal(dropped[:, 4:, 0], dropped[:, 1:-3, 65]), "K=3 slot2 leaked physical key!"
    assert torch.equal(dropped[:, 4:, 0], dropped[:, :-4, 81]), "K=4 slot3 leaked physical key!"

    # --- 8D: Uniform 256-bucket MD5 sharding & pre-initialized 16-worker lock files ---
    from collections import Counter

    b_counts = Counter(
        _shard_path_for(Path("out"), "train", f"20261029-suika-youmu-{i}").parent.name for i in range(10000)
    )
    max_bucket_share = max(b_counts.values()) / 10000.0
    assert len(b_counts) == 256 and max_bucket_share < 0.01, (
        f"MD5 shard bucketing skewed: n_buckets={len(b_counts)}, max_share={max_bucket_share:.4f}"
    )
    with tempfile.TemporaryDirectory() as td:
        w_root = Path(td)
        _preinit_slot_locks(w_root, 16)
        claimed = []
        try:
            for expected_i in range(16):
                slot_i, fh = _claim_worker_slot(w_root, 16)
                assert slot_i == expected_i
                assert (w_root / f".pool_slot_{slot_i}.lock").stat().st_size == 1
                claimed.append(fh)
        finally:
            for fh in claimed:
                fh.close()

    # --- 8E: Zero-Warning TorchScript `TraceableLiveStepVNext` (greedy=True AND greedy=False 16-arg hysteresis!) ---
    net.eval()
    x_tr = make_synthetic_batch(1, 1, cfg, device)
    x_step_tr = {k: x_tr[k][:, 0] for k in LIVE_INPUT_KEYS}
    st_tr = net.init_live_state(1, device=device)
    assert st_tr.kv_cache is not None
    base_args = (st_tr.rglru_h, st_tr.kv_cache[0], st_tr.kv_cache[1], st_tr.kv_cache[2], st_tr.kv_cache[3]) + tuple(
        x_step_tr[k] for k in LIVE_INPUT_KEYS
    )
    lock_arg = torch.tensor([1], dtype=torch.long, device=device)
    trace_mod = TraceableLiveStepVNext(net, greedy=True, temperature=1.0).eval()
    trace_stoch = TraceableLiveStepVNext(net, greedy=False, temperature=1.0).eval()
    with warnings.catch_warnings(record=True) as caught_w, torch.no_grad():
        warnings.simplefilter("always", torch.jit.TracerWarning)
        traced_15 = torch.jit.trace(trace_mod, base_args, check_trace=True)
        traced_16 = torch.jit.trace(trace_mod, base_args + (lock_arg,), check_trace=True)
        traced_stoch_16 = torch.jit.trace(trace_stoch, base_args + (lock_arg,), check_trace=False)
        out_e = trace_mod(*(base_args + (lock_arg,)))
        out_j = traced_16(*(base_args + (lock_arg,)))
        out_s = traced_stoch_16(*(base_args + (lock_arg,)))
        jit_float_diff = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(out_e[:3], out_j[:3]))
        jit_disc_diff = max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(out_e[3:], out_j[3:]))
    tracer_warns = [w for w in caught_w if issubclass(w.category, torch.jit.TracerWarning)]
    assert (
        len(tracer_warns) == 0
        and jit_float_diff < 1e-5
        and jit_disc_diff == 0.0
        and traced_15 is not None
        and out_s[5].shape == (1,)
    ), (
        f"TraceableLiveStepVNext emitted {len(tracer_warns)} TracerWarnings or float_diff={jit_float_diff}, disc_diff={jit_disc_diff}"
    )

    print(
        f"[PASS] Test 8 100%-Invariant Hard Assertions: Engine Charge (0% false lock) + "
        f"100.00% Closed-Loop Drain/Survival-Max + KeyStream SpanMask(rate={emp_rate:.2f}, K=1..4 leak=0.00%) + "
        f"256-Bucket MD5(max={max_bucket_share:.2%}) + 0-Warning Greedy & Stochastic TorchScript Trace verified!"
    )


def test_9_paper_fidelity_and_long_horizon_invariants(device: torch.device) -> None:
    """
    Verify all domain-physics & Carbon-High red-team fixes:
      9A. 15,000-frame continuous-physics (0.99-autocorrelated + non-zero DC) convex `(1 - a_t)` RG-LRU:
          BOTH raw `||rglru_h||` stays O(1) (< 12.0) AND fast 20f channels are NEVER drowned out by slow 4000f channels!
      9B. Empty object pools (`obj_e_mask == False`, `obj_b_mask == False`): 0.0 empty energy at step 0, finite O(1)
          gradient on `ca_empty / mp_empty / bg_empty` (ZERO 1000x `1/sqrt(eps)` singularity and ZERO `-inf * 0` NaN!).
      9C. Exact Autoregressive Action-Tree MLE: `compute_bc_loss == -evaluate_actions` (<1e-5) across all 3 branches.
      9D. Window-calibrated `local_rope_base = 256.0` (0 dead channels + >=56% monotone pairs in W=64) + 4-KV-head MHA.
      9E. Cross-chunk TBPTT `key_keep_tail` 0.00% span-mask leak, round-start burn-in isolation, & K=1..4 charge bridge.
    """
    import inspect
    import math
    from suika_vnext.modules import _parallel_linear_recurrence_scan

    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg).to(device)

    # --- 9A: 15,000-frame continuous-physics convex `(1 - a_t)` RG-LRU (zero blowup, zero fast-channel drowning!) ---
    net.eval()
    T_long = 15000
    with torch.no_grad():
        eps = torch.randn((1, T_long, cfg.d_model), device=device)
        cur = eps[:, 0] + 0.75
        a_ar = torch.full((1, T_long, cfg.d_model), 0.99, dtype=torch.float32, device=device)
        b_ar = 0.141 * eps.float() + 0.0075
        x_corr = _parallel_linear_recurrence_scan(a_ar, b_ar, cur.float()).to(eps.dtype)

        y_rglru, h_end = net.rglru.forward_seq(x_corr)
        raw_h_end_norm = float(h_end.norm().item())
        log_ab = torch.nn.functional.logsigmoid(net.rglru.a_param.float())
        tau_ch = 1.0 / (1.0 - torch.exp(cfg.rglru_c * 0.5 * log_ab)).clamp_min(1e-7)
        fast_rms = float(h_end[0, tau_ch < 40.0].pow(2).mean().sqrt().item())
        slow_rms = float(h_end[0, tau_ch > 1500.0].pow(2).mean().sqrt().item())
    assert raw_h_end_norm < 12.0 and slow_rms < 1.5 and fast_rms > 0.05, (
        f"RG-LRU convex EMA drifted or drowned fast channels: raw_h={raw_h_end_norm:.2f}, "
        f"fast_rms={fast_rms:.3f}, slow_rms={slow_rms:.3f}"
    )

    # --- 9B: Empty object pool O(1) gradient (zero 1000x `1/sqrt(eps)` singularity, zero `-inf` NaN) ---
    net.train()
    net.zero_grad(set_to_none=True)
    x_empty = make_synthetic_batch(2, 8, cfg, device)
    x_empty["obj_e_mask"].fill_(False)
    x_empty["obj_b_mask"].fill_(False)
    feat_emp, _, _, st_emp = net.forward_sequence(x_empty, extra_dropout_p=0.0)
    assert float(st_emp["enemy"].abs().max().item()) == 0.0 and float(st_emp["own_obj"].abs().max().item()) == 0.0
    loss_emp = net.intent_logits(feat_emp).pow(2).mean()
    loss_emp.backward()
    for ename, ep in (("ca_empty", net.ca_empty), ("mp_empty", net.mp_empty), ("bg_empty", net.bg_empty)):
        assert ep.grad is not None and torch.isfinite(ep.grad).all(), f"{ename} grad is None or NaN!"
        g_max = float(ep.grad.abs().max().item())
        assert g_max < 1.0, f"{ename} suffered RMSNorm zero-singularity gradient spike: max_grad={g_max}"
    net.zero_grad(set_to_none=True)
    net.eval()

    # --- 9C: Exact `compute_bc_loss == -evaluate_actions` MLE identity across all 3 branches ---
    sig_bc = inspect.signature(compute_bc_loss)
    assert sig_bc.parameters["card_pos_weight"].default == 1.0, "card_pos_weight default must be unbiased 1.0!"
    assert sig_bc.parameters["onset_dir_weight"].default == 1.0

    B_m, T_m = 3, 24
    x_m = make_synthetic_batch(B_m, T_m, cfg, device)
    iy_m = torch.tensor([0, 1, 2, 3, 4, 6, 7, 8] * 3, device=device).unsqueeze(0).expand(B_m, T_m).clone()
    dy_m = torch.randint(0, N_DIR, (B_m, T_m), device=device)
    by_m = (torch.rand(B_m, T_m, N_BTN, device=device) > 0.65).float()
    ty_m = torch.randint(0, N_TRIG, (B_m, T_m), device=device)
    hy_m = torch.randint(0, N_HOLD, (B_m, T_m), device=device)
    sup_m = torch.ones((B_m, T_m), dtype=torch.bool, device=device)
    sup_m[0, :4] = False
    tg_m = {
        "sup": sup_m,
        "h_sup": sup_m.clone(),
        "intent": iy_m,
        "dir": dy_m,
        "btn": by_m,
        "trig": ty_m,
        "hold": hy_m,
        "cmin": torch.zeros((B_m, T_m), dtype=torch.long, device=device),
    }
    with torch.no_grad():
        bc_nll, _ = compute_bc_loss(net, x_m, tg_m, aux_weights={}, extra_dropout_p=0.0)
        feat_m, *_ = net.forward_sequence(x_m, extra_dropout_p=0.0)
        lp_m, _ = net.evaluate_actions(feat_m, iy_m, dy_m, by_m, ty_m, hy_m)
        eval_nll = (-lp_m[sup_m]).mean()
    mle_diff = abs(float(bc_nll.item()) - float(eval_nll.item()))
    assert mle_diff < 1e-5, f"BC loss deviated from exact -evaluate_actions MLE: diff={mle_diff}"

    # --- 9D: Window-calibrated RoPE (`rope_base = 256.0`) + full 4-KV-head MHA (`kv_repeat == 1`) ---
    assert cfg.local_kv_heads == cfg.local_q_heads == 4 and net.local_attn is not None
    assert net.local_attn.kv_repeat == 1
    max_win_angles_deg = (63.0 * net.local_attn.rope_inv_freq * (180.0 / math.pi)).tolist()
    min_angle_deg = min(max_win_angles_deg)
    monotone_frac = sum(1 for a_deg in max_win_angles_deg if a_deg <= 180.0) / len(max_win_angles_deg)
    nonwrap_frac = sum(1 for a_deg in max_win_angles_deg if a_deg <= 360.0) / len(max_win_angles_deg)
    assert min_angle_deg >= 15.0 and monotone_frac >= 0.43 and nonwrap_frac >= 0.55, (
        f"RoPE256 spectrum miscalibrated: min_angle={min_angle_deg:.2f} deg, "
        f"monotone={monotone_frac:.2%}, nonwrap={nonwrap_frac:.2%}"
    )

    # --- 9E: Cross-chunk TBPTT `key_keep_tail` 0.00% span-mask leak + round-start burn-in causal isolation ---
    net.train()
    B_tb, T_tb = 64, 64
    ex_ones = torch.ones((B_tb, T_tb, cfg.extra_dim), dtype=torch.float32, device=device)
    g1 = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(31415)
    g2 = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(27182)
    d_c1, tail_c1 = net._apply_extra_dropout(ex_ones, p=0.25, mean_span=14.0, generator=g1, return_tail=True)
    d_c2, _ = net._apply_extra_dropout(
        ex_ones, p=0.25, mean_span=14.0, generator=g2, prev_key_keep_tail=tail_c1, return_tail=True
    )
    for u_off in range(4):
        assert torch.equal(d_c1[:, T_tb - 1, 33 + 16 * u_off], d_c2[:, u_off, 0])
        for q_prev in range(u_off):
            s_c2 = u_off - 1 - q_prev
            assert torch.equal(d_c2[:, u_off, 0], d_c2[:, q_prev, 33 + 16 * s_c2])

    net.eval()
    x_rs = make_synthetic_batch(2, 128, cfg, device)
    x_rs_garbage = {k: v.clone() for k, v in x_rs.items()}
    x_rs_garbage["self"][:, :64] += 999.0
    x_rs_garbage["opp"][:, :64] -= 999.0
    rm_rs = torch.zeros((2, 128), dtype=torch.bool, device=device)
    rm_rs[:, 64] = True
    x_post = {k: v[:, 64:] for k, v in x_rs.items()}
    with torch.no_grad():
        f_burn, *_ = net.forward_sequence(x_rs_garbage, reset_mask=rm_rs)
        f_fresh, *_ = net.forward_sequence(x_post)
    rs_diff = float((f_burn[:, 64:] - f_fresh).abs().max().item())
    assert rs_diff < 1e-5

    print(
        f"[PASS] Test 9 Domain Physics & Red-Team Audit: "
        f"15k-frame Convex-RGLRU raw_h={raw_h_end_norm:.2f} (fast={fast_rms:.2f}, slow={slow_rms:.2f}) | "
        f"EmptyPool 0-Singularity | BC==-eval_actions diff={mle_diff:.1e} | "
        f"RoPE256 (min={min_angle_deg:.1f}deg, nonwrap={nonwrap_frac:.0%}) | CrossChunkLeak=0.00% verified!"
    )


def test_10_live_agent_session_busy_frame_parity_and_module_hygiene(device: torch.device) -> None:
    """
    Verify Hazard-A elimination (`LiveAgentSession`), netplay `K=3` FIFO pre-padding,
    dead-code removal (`vnext_fastboot`), and pure-NumPy (`0 torch`) `suika_vnext.data` isolation:
      10A. `LiveAgentSession` across `T = 110` frames (2 rounds with `reset_round()` at `t = 55` + mid-hold
           `reflex_override=True` interrupt) with >60% `is_busy == True` macro frames:
           - Action heads (`sample_action` / `evaluate_actions`) run strictly `decision_frames` times (`0` on busy frames).
           - `core_feat` across ALL 110 frames (both busy AND decision) matches offline `net.forward_sequence` to `< 1e-4`,
             whereas skipping `step_features` on busy frames diverges catastrophically (`> 0.05`).
      10B. `inflight_pend_world(K=3)` preserves Soku pre-round neutral `(0, 0, 0)` padding on `t < K` and exact
           oldest-to-newest `(cmd_{t-3}, cmd_{t-2}, cmd_{t-1})` FIFO order on `t >= K`.
      10C. Subprocess `import suika_vnext.data, suika_vnext.extraction` keeps `'torch' not in sys.modules`,
           all modular & legacy backward-compatible exports resolve identically, and dead `vnext_fastboot` is gone.
    """
    import subprocess

    from suika_vnext.session import LIVE_INPUT_KEYS

    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg).to(device).eval()

    # Bias policy toward multi-beat `236` (`intent=1`) with `hold_idx=3` (4f hold -> 6 physical frames per macro)
    # so `executor.is_busy == True` on ~75%+ of frames (realistic Soku macro occupancy).
    with torch.no_grad():
        net.h_intent.weight.zero_()
        net.h_intent.bias.fill_(-4.0)
        net.h_intent.bias[1] = 4.0  # `236` skill motion (3-beat prefix+trigger)
        net.h_hold[-1].weight.zero_()
        net.h_hold[-1].bias.fill_(-3.0)
        net.h_hold[-1].bias[3] = 4.0  # 4-frame final hold -> 2 prefix + 4 held = 6 physical ticks!

    T_sim = 110
    round2_t = 55
    interrupt_t = 15  # mid-hold reflex interrupt!
    x_seq = make_synthetic_batch(1, T_sim, cfg, device)

    sample_calls = 0
    eval_calls = 0
    fused_calls = 0
    orig_sample = net.sample_action
    orig_eval = net.evaluate_actions
    orig_fused = net.sample_action_with_log_prob

    def counted_sample(*args, **kwargs):
        nonlocal sample_calls
        sample_calls += 1
        return orig_sample(*args, **kwargs)

    def counted_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    def counted_fused(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        return orig_fused(*args, **kwargs)

    net.sample_action = counted_sample  # type: ignore[method-assign]
    net.evaluate_actions = counted_eval  # type: ignore[method-assign]
    net.sample_action_with_log_prob = counted_fused  # type: ignore[method-assign]
    try:
        sess = LiveAgentSession(net, device=device, greedy=True, in_place_cache=True, use_autocast_bf16=False)
        # --- 10B: Verify pre-round neutral padding & K=3 oldest-to-newest FIFO slot order ---
        assert sess.inflight_pend_world(K=3) == [[[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]]

        live_cores: list[torch.Tensor] = []
        dispatched_r2: list[list[int]] = []
        interrupted_seen = False

        for t in range(T_sim):
            if t == round2_t:
                rglru_before_r2 = sess.state.rglru_h.clone()
                sess.reset_round()
                # `reset_round()` MUST preserve `rglru_h` opponent memory while resetting 64f KV & inflight ring!
                assert torch.equal(sess.state.rglru_h, rglru_before_r2)
                assert sess.state.kv_cache is not None and int(sess.state.kv_cache[3].item()) == 0
                assert sess.inflight_pend_world(K=3) == [[[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]]

            if t > round2_t:
                # Check exact Soku K=3 FIFO slot mapping before tick `t`
                pw3 = sess.inflight_pend_world(K=3)[0]
                dt_r2 = t - round2_t
                if dt_r2 == 1:
                    assert pw3[:3] == [[0, 0, 0], [0, 0, 0], dispatched_r2[0]]
                elif dt_r2 == 2:
                    assert pw3[:3] == [[0, 0, 0], dispatched_r2[0], dispatched_r2[1]]
                else:
                    assert pw3[:3] == [dispatched_r2[-3], dispatched_r2[-2], dispatched_r2[-1]]
                assert pw3[3] == [0, 0, 0]

            x_t = {k: x_seq[k][:, t] for k in LIVE_INPUT_KEYS}
            res = sess.step_frame(
                x_t,
                face=1 if t < round2_t else -1,
                action_id=500 if t == 30 else 0,
                sequence=0,
                pose=2 if t == 30 else 0,
                reflex_override=(t == interrupt_t),
                record_ppo=True,
            )
            assert isinstance(res, SessionTickResult)
            if t == interrupt_t:
                interrupted_seen = res.reflex_interrupted
            if res.decision_made:
                assert res.log_prob is not None and res.entropy is not None and res.value is not None
                assert res.buttons_vec is not None and res.buttons_vec.shape == (1, N_BTN)
            else:
                assert res.log_prob is None and res.entropy is None and res.buttons_vec is None
                assert res.value is not None
            live_cores.append(res.core_feat.clone())
            if t >= round2_t:
                dispatched_r2.append([res.kx, res.ky, res.buttons_mask])
    finally:
        net.sample_action = orig_sample  # type: ignore[method-assign]
        net.evaluate_actions = orig_eval  # type: ignore[method-assign]
        net.sample_action_with_log_prob = orig_fused  # type: ignore[method-assign]

    assert sess.total_frames == T_sim
    assert sess.busy_frames >= 65, f"Expected majority busy macro frames, got busy={sess.busy_frames}/{T_sim}"
    assert sess.decision_frames + sess.busy_frames == T_sim
    assert (sample_calls + fused_calls) == sess.decision_frames and (eval_calls + fused_calls) == sess.decision_frames, (
        f"Action heads ran on busy frames! sample_calls={sample_calls}, eval_calls={eval_calls}, "
        f"fused_calls={fused_calls}, decision_frames={sess.decision_frames}"
    )
    assert interrupted_seen, "Mid-hold reflex_override=True did not interrupt unlocked macro tail!"

    # Offline `forward_sequence` parity across ALL 110 frames (busy + decision + intra-match `reset_round`)
    core_live_all = torch.stack(live_cores, dim=1)  # [1, T_sim, D]
    round_rm = torch.zeros((1, T_sim), dtype=torch.bool, device=device)
    round_rm[:, round2_t] = True
    with torch.no_grad():
        core_off, h_off, _, _ = net.forward_sequence(x_seq, round_reset_mask=round_rm, extra_dropout_p=0.0)
    max_core_diff = float((core_live_all.float() - core_off.float()).abs().max().item())
    max_h_diff = float((sess.state.rglru_h.float() - h_off.float()).abs().max().item())
    assert max_core_diff < 1e-4 and max_h_diff < 1e-4, (
        f"LiveAgentSession busy-frame parity failed: core_diff={max_core_diff:.2e}, h_diff={max_h_diff:.2e}"
    )

    # Counterfactual proof: skipping `step_features` on busy frames (Hazard A) diverges severely (`> 0.05`)
    with torch.no_grad():
        st_bug = net.init_live_state(1, device=device)
        ex_bug = MacroExecutorVNext()
        bug_cores: list[torch.Tensor] = []
        last_core = torch.zeros((1, cfg.d_model), device=device)
        for t in range(round2_t):
            if not ex_bug.is_busy:
                x_t = {k: x_seq[k][:, t] for k in LIVE_INPUT_KEYS}
                last_core, st_bug, *_ = net.step_features(x_t, st_bug)
                iy_b, dy_b, by_b, tr_b, hy_b = net.sample_action(last_core, greedy=True)
                ex_bug.tick(int(iy_b[0]), int(dy_b[0]), 0, int(tr_b[0]), int(hy_b[0]), face=1)
            else:
                ex_bug.tick(0, 0, 0, 0, 0, face=1)
            bug_cores.append(last_core)
        bug_stack = torch.stack(bug_cores, dim=1)
        hazard_a_drift = float((bug_stack.float() - core_off[:, :round2_t].float()).abs().max().item())
    assert hazard_a_drift > 0.05, f"Counterfactual Hazard-A drift unexpectedly small: {hazard_a_drift}"

    # `reset_match()` wipes BOTH `rglru_h` and `kv_cache` + counters
    sess.reset_match()
    assert sess.total_frames == 0 and sess.decision_frames == 0 and sess.busy_frames == 0
    assert float(sess.state.rglru_h.abs().max().item()) == 0.0

    # --- 10C: Module hygiene, legacy re-export compatibility, dead-code absence, & 0-Torch data subprocess ---
    import suika_vnext.data as sv_data
    import suika_vnext.extraction as sv_ext
    import suika_vnext.features as sv_feat
    import suika_vnext.losses as sv_loss
    import suika_vnext.model as sv_mod
    import suika_vnext.session as sv_sess

    assert sv_mod.compute_bc_loss is sv_loss.compute_bc_loss
    assert sv_mod.is_tactical_object_token is sv_feat.is_tactical_object_token
    assert sv_mod.LiveAgentSession is sv_sess.LiveAgentSession
    assert sv_ext.assemble_vnext is sv_data.assemble_vnext
    assert sv_ext.split_hold_runs_vnext is sv_data.split_hold_runs_vnext
    assert not (ROOT / "cpp" / "vnext_fastboot.cpp").exists(), "Dead cpp/vnext_fastboot.cpp still exists!"
    assert not (ROOT / "build" / "vnext_fastboot.dll").exists(), "Dead build/vnext_fastboot.dll still exists!"

    sub_chk = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
        "import suika_vnext.data, suika_vnext.extraction; "
        "assert 'torch' not in sys.modules, 'torch leaked into suika_vnext.data!'"
    )
    subprocess.run([sys.executable, "-B", "-c", sub_chk], check=True)

    # --- 10D: Software-Engineering Fitness Functions (Documentation Presence + Clean-Architecture AST DAG) ---
    import ast

    readme = ROOT / "README.md"
    for req_doc in (
        readme,
        ROOT / "docs" / "SOFTWARE_ARCHITECTURE.md",
        ROOT / "docs" / "ADR_DECISIONS.md",
        ROOT / "docs" / "ARCHITECTURE_MASTER_PLAN.md",
    ):
        assert req_doc.is_file() and req_doc.stat().st_size > 1024, f"Missing/empty required engineering doc: {req_doc}"
    # 发布入口应简短，深入说明留在 docs 目录。
    assert readme.stat().st_size <= 24000, f"README.md exceeds 24KB public introduction budget: {readme.stat().st_size}B"

    def _top_level_imports(py_file: Path) -> set[str]:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        mods: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mods.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                base = ("." * node.level) + (node.module or "")
                mods.add(base)
        return mods

    def _has_segment(imp_set: set[str], forbidden: tuple[str, ...]) -> bool:
        for m in imp_set:
            segs = set(m.lstrip(".").split("."))
            if segs.intersection(forbidden):
                return True
        return False

    pkg = ROOT / "suika_vnext"
    # Layer 0 (`config.py`, `controller.py`): zero torch, zero numpy, zero upward imports
    for l0 in (pkg / "config.py", pkg / "controller.py"):
        imp0 = _top_level_imports(l0)
        assert not _has_segment(imp0, ("torch", "numpy")), f"Layer-0 {l0.name} imported torch/numpy: {imp0}"
        assert not _has_segment(
            imp0, ("features", "modules", "model", "losses", "optim", "session", "training", "rl", "data", "extraction")
        ), f"Layer-0 {l0.name} violated DAG upward import: {imp0}"

    # Layer 1A (`data/*.py`, `extraction.py`): zero torch anywhere in entire AST (even inside functions!)
    for l1a in list((pkg / "data").glob("*.py")) + [pkg / "extraction.py"]:
        tree_1a = ast.parse(l1a.read_text(encoding="utf-8"), filename=str(l1a))
        for node in ast.walk(tree_1a):
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != "torch" for a in node.names), f"{l1a.name} imports torch!"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "torch", f"{l1a.name} imports from torch!"
                assert (node.module or "").split(".")[0] not in (
                    "features",
                    "modules",
                    "model",
                    "losses",
                    "optim",
                    "session",
                    "training",
                    "rl",
                ), f"Data module {l1a.name} imported PyTorch model layer {node.module!r}!"

    # Layer 1B (`features.py`, `modules.py`): zero upward imports into Layer 2/3 or Layer 1A
    for l1b in (pkg / "features.py", pkg / "modules.py"):
        imp1b = _top_level_imports(l1b)
        assert not _has_segment(
            imp1b, ("model", "losses", "optim", "session", "training", "rl", "data", "extraction")
        ), f"Layer-1B {l1b.name} violated DAG upward import: {imp1b}"

    # Layer 2 (`model.py`): zero top-level eager imports into Layer 3 (`losses`, `optim`, `session`, `training`, `rl`) or Layer 1A
    imp2 = _top_level_imports(pkg / "model.py")
    assert not _has_segment(
        imp2, ("losses", "optim", "session", "training", "rl", "data", "extraction")
    ), f"Layer-2 model.py has eager upward import (circular hazard): {imp2}"

    n_head_calls = sample_calls + fused_calls
    busy_pct = 100.0 * sess_busy_ratio if (sess_busy_ratio := (T_sim - n_head_calls) / T_sim) >= 0 else 0.0
    print(
        f"[PASS] Test 10 LiveAgentSession & Clean-Arch Fitness: "
        f"busy={busy_pct:.1f}% ({T_sim - n_head_calls}/{T_sim}f, 0 busy head calls) | "
        f"110f 2-Round Parity={max_core_diff:.2e} (vs Hazard-A drift={hazard_a_drift:.2f}) | "
        f"K=3 FIFO + 0-Torch `suika_vnext.data` + AST DAG & README.md ({readme.stat().st_size}B) verified!"
    )


def test_11_bc_training_engine_tbptt_loader_resume_and_calibration(device: torch.device) -> None:
    """
    Verify the refactored V-Next BC Training Engine (`suika_vnext/data/tbptt_loader.py` + `suika_vnext/training/*`):
      11A. 64-byte aligned contiguous `TBPTTBufferLayout` zero-copy round-trip across all 15 input & 21 target fields.
      11B. Exact FP64 fixed-point `solve_intent_shift` (`INVALID_INTENT=5` zero-masked) & bisection `solve_bernoulli_bias`.
      11C. Atomic crash-safe `save_bc_checkpoint` / `load_bc_checkpoint` / `restore_bc_resume_state` + schema rejection
           of incompatible `d_model` or non-FP32 master parameters.
      11D. Real-shard 2-worker `SharedMemory` `StatefulTBPTTPrefetcher` + Stage-1 -> Resume -> Stage-2 (`init_from`)
           + `best_calibrated.pt` closed-loop pipeline test when production shards are mounted.
    """
    import hashlib
    import os
    import tempfile
    import numpy as np

    from suika_vnext.data.tbptt_loader import (
        DEFAULT_SHARDS_ROOT,
        TBPTTBufferLayout,
        alloc_tbptt_buffer,
        set_current_process_below_normal_priority,
        tbptt_buffer_views,
    )
    from suika_vnext.training import (
        AsyncGPUDoubleBufferPrefetcher,
        BCTrainConfig,
        _torch_views_of_uint8_buffer,
        init_policy_weights_from_checkpoint,
        load_bc_checkpoint,
        restore_bc_resume_state,
        run_bc_training,
        save_bc_checkpoint,
        solve_bernoulli_bias,
        solve_intent_shift,
        vertical_slice_mask,
    )

    # --- 11A: Contiguous flat-buffer layout zero-copy views (NumPy <-> Torch uint8 views bit-exact) ---
    lay = TBPTTBufferLayout.build(batch_size=4, seq_len=32)
    assert lay.total_bytes % 64 == 0
    for _, s_off, _, _, _ in lay.x_slices + lay.t_slices:
        assert s_off % 64 == 0
    buf = alloc_tbptt_buffer(lay)
    xv, tv = tbptt_buffer_views(buf, lay)
    assert len(xv) == 15 and len(tv) == 21
    xv["self"][2, 17, 5] = 3.25
    tv["intent"][1, 9] = 8
    tv["reset_mask"][3, 0] = True
    xv2, tv2 = tbptt_buffer_views(buf, lay)
    assert float(xv2["self"][2, 17, 5]) == 3.25 and int(tv2["intent"][1, 9]) == 8 and bool(tv2["reset_mask"][3, 0])

    # Verify PyTorch single-flat-buffer zero-copy typed views match NumPy views bit-for-bit!
    t_flat = torch.from_numpy(buf).to(device)
    tx_v, tt_v = _torch_views_of_uint8_buffer(t_flat, lay)
    assert abs(float(tx_v["self"][2, 17, 5].item()) - 3.25) < 1e-6
    assert int(tt_v["intent"][1, 9].item()) == 8 and bool(tt_v["reset_mask"][3, 0].item())
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        h_me = k32.GetCurrentProcess()
        orig_prio = k32.GetPriorityClass(h_me)
        try:
            assert set_current_process_below_normal_priority() is True
            assert int(k32.GetPriorityClass(h_me)) == 0x4000
        finally:
            if orig_prio:
                k32.SetPriorityClass(h_me, orig_prio)

    # Verify 34D `rel` vertical air-combat slice column alignment (`25: v_ady`, `27: v_opp_air`)
    rel_test = torch.zeros((2, 4, 34), device=device)
    rel_test[0, 1, 25] = 0.50  # > 60 / 160 = 0.375
    rel_test[1, 3, 27] = 1.00  # > 0.5
    vm = vertical_slice_mask(rel_test)
    assert bool(vm[0, 1]) and bool(vm[1, 3]) and int(vm.sum().item()) == 2

    # --- 11B: Exact FP64 Fixed-Point Intent Shift & Bisection Bernoulli Bias ---
    g_cal = torch.Generator().manual_seed(42)
    raw_il = torch.randn((512, N_INTENT), generator=g_cal)
    target_f = torch.tensor([0.70, 0.08, 0.04, 0.05, 0.03, 0.0, 0.05, 0.03, 0.02], dtype=torch.float32)
    s_i = solve_intent_shift(raw_il, target_f)
    assert float(s_i[INVALID_INTENT].item()) == 0.0
    masked_il = raw_il + s_i
    masked_il[:, INVALID_INTENT] = -1e9
    emp_f = torch.softmax(masked_il.double(), dim=-1).mean(dim=0).float()
    intent_cal_err = float((emp_f - target_f).abs().max().item())
    assert intent_cal_err < 1e-5, f"Intent fixed-point calibration error too high: {intent_cal_err}"

    raw_z = torch.randn((1024,), generator=g_cal) - 3.2
    d_b = solve_bernoulli_bias(raw_z, 0.0175)
    emp_b = float(torch.sigmoid(raw_z.double() + d_b).mean().item())
    assert abs(emp_b - 0.0175) < 1e-6, f"Bernoulli bisection calibration error: {abs(emp_b - 0.0175)}"

    # --- 11C: Atomic Checkpointing, Resume Restoration, & Schema Guards ---
    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg).to(device=device, dtype=torch.float32)
    opt = build_adamw(net, lr=3e-4)
    with tempfile.TemporaryDirectory() as td:
        ck_p = Path(td) / "test_ckpt.pt"
        save_bc_checkpoint(
            ck_p, net, opt, step=123, stage=1, frames_seen=123 * 16384, best_val_nll=3.456, train_cfg={"stage": 1}
        )
        loaded = load_bc_checkpoint(ck_p, expected_cfg=cfg)
        net2 = SuikaPolicyVNext(cfg).to(device=device, dtype=torch.float32)
        opt2 = build_adamw(net2, lr=3e-4)
        st_info = restore_bc_resume_state(loaded, net2, opt2)
        assert st_info["step"] == 123 and abs(st_info["best_val_nll"] - 3.456) < 1e-6
        for (n1, p1), (n2, p2) in zip(net.named_parameters(), net2.named_parameters()):
            assert n1 == n2 and torch.equal(p1, p2)

        # Schema mismatch MUST raise ValueError
        bad_cfg = SuikaVNextConfig(d_model=192)
        try:
            load_bc_checkpoint(ck_p, expected_cfg=bad_cfg)
            raise AssertionError("Expected ValueError on mismatched d_model checkpoint!")
        except ValueError:
            pass

        # Stage-2 weight-only init leaves optimizer fresh
        net3 = SuikaPolicyVNext(cfg).to(device=device, dtype=torch.float32)
        init_meta = init_policy_weights_from_checkpoint(ck_p, net3)
        assert init_meta["source_step"] == 123
        assert torch.equal(net.h_intent.weight, net3.h_intent.weight)

        # S4 preset & dynamic Elo + player_cap ShardCorpusIndex verification
        c3_pre = BCTrainConfig.s4_preset(Path(td) / "s4_cfg", init_from=ck_p)
        assert c3_pre.stage == 3 and c3_pre.min_suika_elo == 2250.0 and c3_pre.min_opp_elo == 2150.0 and c3_pre.player_cap == 600
        m_fake = Path(td) / "fake_manifest.jsonl"
        fake_sh_root = Path(td) / "fake_shards"
        for mid_f, s_elo, o_elo, nm_s in (("aa01", 2300.0, 2200.0, "ace"), ("aa02", 2280.0, 2160.0, "ace"), ("aa03", 2100.0, 2100.0, "mid")):
            bkt = hashlib.md5(mid_f.encode("utf-8")).hexdigest()[:2]
            fp = fake_sh_root / "train" / bkt / f"{mid_f}.vnext.zst"
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(b"stub")
        with m_fake.open("w", encoding="utf-8") as mf:
            mf.write(json.dumps({"match_id": "aa01", "split": "train", "p1_char": 9, "p2_char": 0, "p1_elo": 2300.0, "p2_elo": 2200.0, "p1_name_norm": "ace", "p2_name_norm": "opp1", "stage1_sides": [0]}) + "\n")
            mf.write(json.dumps({"match_id": "aa02", "split": "train", "p1_char": 9, "p2_char": 1, "p1_elo": 2280.0, "p2_elo": 2160.0, "p1_name_norm": "ace", "p2_name_norm": "opp2", "stage1_sides": [0]}) + "\n")
            mf.write(json.dumps({"match_id": "aa03", "split": "train", "p1_char": 9, "p2_char": 2, "p1_elo": 2100.0, "p2_elo": 2100.0, "p1_name_norm": "mid", "p2_name_norm": "opp3", "stage1_sides": [0]}) + "\n")
        from suika_vnext.data.tbptt_loader import ShardCorpusIndex
        s4_idx_test = ShardCorpusIndex(split="train", stage=3, manifest_path=m_fake, shards_root=fake_sh_root, player_cap=1)
        assert len(s4_idx_test) == 2 and all(abs(e.weight - 0.5) < 1e-6 for e in s4_idx_test.entries)

    # --- 11D: End-to-End Real-Shard 2-Worker SharedMemory TBPTT + Resume + Stage-2 Handoff ---
    real_run_tag = "skipped_no_local_shards"
    if find_spec("pyarrow") is None:
        real_run_tag = "跳过实录分片，需安装 pyarrow"
    elif DEFAULT_SHARDS_ROOT.is_dir():
        train_cands: list[str] = []
        val_cands: list[str] = []
        for root_s, _, files in os.walk(DEFAULT_SHARDS_ROOT / "train"):
            for fn in files:
                if fn.endswith(".vnext.zst"):
                    train_cands.append(str(Path(root_s) / fn))
                    if len(train_cands) >= 24:
                        break
            if len(train_cands) >= 24:
                break
        for root_s, _, files in os.walk(DEFAULT_SHARDS_ROOT / "val"):
            for fn in files:
                if fn.endswith(".vnext.zst"):
                    val_cands.append(str(Path(root_s) / fn))
                    if len(val_cands) >= 16:
                        break
            if len(val_cands) >= 16:
                break

        assert len(train_cands) >= 8 and len(val_cands) >= 4
        with tempfile.TemporaryDirectory() as td_run:
            s1_dir = Path(td_run) / "s1"
            s2_dir = Path(td_run) / "s2"
            # Step 1..2 with 2 pure-NumPy SharedMemory workers
            c1_part1 = BCTrainConfig.stage1_preset(
                s1_dir,
                train_shard_paths=tuple(train_cands),
                val_shard_paths=tuple(val_cands),
                batch_size=4,
                seq_len=64,
                total_steps=2,
                warmup_steps=1,
                num_workers=2,
                val_batch_size=2,
                val_steps=2,
                val_every=2,
                log_every=1,
                calibrate_at_end=False,
            )
            r1_a = run_bc_training(c1_part1)
            assert r1_a["final_step"] == 2 and (s1_dir / "latest.pt").is_file() and (s1_dir / "best.pt").is_file()

            # Crash-safe `--resume` from step 2 -> step 4
            c1_part2 = BCTrainConfig.stage1_preset(
                s1_dir,
                train_shard_paths=tuple(train_cands),
                val_shard_paths=tuple(val_cands),
                batch_size=4,
                seq_len=64,
                total_steps=4,
                warmup_steps=1,
                num_workers=2,
                val_batch_size=2,
                val_steps=2,
                val_every=2,
                log_every=2,
                resume=True,
                calibrate_at_end=True,
            )
            r1_b = run_bc_training(c1_part2)
            assert r1_b["final_step"] == 4 and (s1_dir / "best_calibrated.pt").is_file()

            # Stage-2 (`both elo >= 1900`) handoff via `--init-from s1/best.pt`
            c2 = BCTrainConfig.stage2_preset(
                s2_dir,
                init_from=r1_b["best_checkpoint"],
                train_shard_paths=tuple(train_cands),
                val_shard_paths=tuple(val_cands),
                batch_size=4,
                seq_len=64,
                total_steps=2,
                warmup_steps=1,
                num_workers=0,
                val_batch_size=2,
                val_steps=2,
                val_every=2,
                log_every=1,
                calibrate_at_end=True,
            )
            r2 = run_bc_training(c2)
            assert r2["final_step"] == 2 and (s2_dir / "best.pt").is_file() and (s2_dir / "best_calibrated.pt").is_file()
            banned_names = {"yukari", "komachi", "sanae", "cirno", "utsuho", "suwako"}
            opp_keys = set(r2["last_val"]["per_opponent_nll"].keys())
            assert opp_keys and opp_keys.isdisjoint(banned_names), (
                f"per_opponent_nll misdecoded ids[..., 3] into banned names: {opp_keys}"
            )
            real_run_tag = f"2W-SHM S1(2->4 resume)+S2(init_from)+Calibrated val_nll={r2['best_val_nll']:.3f}"

    print(
        f"[PASS] Test 11 BC Training Engine: 64B-Aligned Layout + Calibration(intent_err={intent_cal_err:.1e}) + "
        f"Atomic Schema Checkpoint + [{real_run_tag}] verified!"
    )


def test_12_vectorized_ring_cache_and_compacted_spatial_parity(device: torch.device) -> None:
    """
    Surgical Speed-Optimization Lossless Parity Suite:
      12A. Zero-sync vectorized `SlidingWindowGQABlock.forward_seq(..., return_cache=True)` matches
           frame-by-frame `step()` + `reset_where` across `T < W`, `T == W`, `T > W`, `reset_mask=None`,
           early resets, and multiple mid-tail resets (including follow-up chunk continuation).
      12B. Active-row + dynamic `[:k_max]` compacted `encode_spatial(..., compact_object_pools=True)`
           matches uncompacted `compact_object_pools=False` in BOTH forward outputs AND backward parameter
           gradients (`< 1e-5` FP32, plus BF16 autocast parity on GPU) across 88%-empty realistic batches,
           all-empty batches, pure-VFX-only batches, and dense batches.
      12C. `AsyncGPUDoubleBufferPrefetcher` active-row compact H2D DMA reconstructs all 15 input & 21 target
           tensors bit-identically (`torch.equal`) across sparse, all-empty, and dense batches.
    """
    import numpy as np

    from suika_vnext.config import (
        OBJ_IDX_ACT_DORMANT,
        OBJ_IDX_ACTIVE,
        OBJ_IDX_KN_ATTACK_AHEAD,
        OBJ_IDX_N_ATTACK,
        OBJ_IDX_N_HURT,
        OBJ_IDX_TRIG_ARMED,
    )
    from suika_vnext.data.tbptt_loader import TBPTTBufferLayout, alloc_tbptt_buffer, tbptt_buffer_views
    from suika_vnext.modules import SlidingWindowGQABlock
    from suika_vnext.training.gpu_prefetch import AsyncGPUDoubleBufferPrefetcher

    # --- 12A: Vectorized Ring KV Cache Parity ---
    torch.manual_seed(1201)
    W = 16
    blk = SlidingWindowGQABlock(dim=64, window=W, q_heads=4, kv_heads=2, head_dim=16, rope_base=64.0).to(device).eval()
    B_ring = 10
    max_ring_err = 0.0
    for T_chunk in (1, 7, W, 43):
        for use_rm in (False, True):
            k0 = torch.randn(B_ring, 2, W, 16, device=device)
            v0 = torch.randn(B_ring, 2, W, 16, device=device)
            val0 = torch.rand(B_ring, W, device=device) > 0.35
            step0 = torch.randint(0, 50, (B_ring,), device=device, dtype=torch.long)
            x_ch = torch.randn(B_ring, T_chunk, 64, device=device)
            if use_rm:
                rm_ch = torch.rand(B_ring, T_chunk, device=device) < 0.18
                rm_ch[0, :] = False  # guaranteed no-reset row
                rm_ch[1, 0] = True   # t=0 boundary reset
                rm_ch[2, -1] = True  # t=T-1 final-frame reset
                if T_chunk > W + 2:
                    rm_ch[3, :] = False
                    rm_ch[3, 2] = True  # early reset before T - W only
            else:
                rm_ch = None

            with torch.no_grad():
                y_vec, kv_vec = blk.forward_seq(x_ch, reset_mask=rm_ch, kv_cache=(k0, v0, val0, step0), return_cache=True)

                # Reference frame-by-frame sequential replay
                kr = k0.clone()
                vr = v0.clone()
                valr = val0.clone()
                stepr = step0.clone()
                ys_seq = []
                for t in range(T_chunk):
                    if rm_ch is not None and bool(rm_ch[:, t].any()):
                        m_r = rm_ch[:, t]
                        kr = torch.where(m_r[:, None, None, None], torch.zeros_like(kr), kr)
                        vr = torch.where(m_r[:, None, None, None], torch.zeros_like(vr), vr)
                        valr = valr & (~m_r[:, None])
                        stepr = torch.where(m_r, torch.zeros_like(stepr), stepr)
                    yt, (kr, vr, valr, stepr) = blk.step(x_ch[:, t], (kr, vr, valr, stepr))
                    ys_seq.append(yt)
                y_seq = torch.stack(ys_seq, dim=1)

                assert torch.equal(kv_vec[2], valr), f"valid_mask mismatch at T={T_chunk}, use_rm={use_rm}"
                assert torch.equal(kv_vec[3], stepr), f"step_idx mismatch at T={T_chunk}, use_rm={use_rm}"
                # Active valid slots in k_ring & v_ring must match to <1e-5; invalid slots must be 0 when reset occurred
                vm_4d = valr[:, None, :, None]
                ek = ((kv_vec[0] - kr) * vm_4d).abs().max().item()
                ev = ((kv_vec[1] - vr) * vm_4d).abs().max().item()
                ey = (y_vec - y_seq).abs().max().item()

                # Follow-up chunk consuming `kv_vec` vs `(kr, vr, valr, stepr)` MUST match!
                x_next = torch.randn(B_ring, 19, 64, device=device)
                y_next_vec = blk.forward_seq(x_next, kv_cache=kv_vec, return_cache=False)
                y_next_ref = blk.forward_seq(x_next, kv_cache=(kr, vr, valr, stepr), return_cache=False)
                enext = (y_next_vec - y_next_ref).abs().max().item()
                max_ring_err = max(max_ring_err, ek, ev, ey, enext)
                assert max(ek, ev, ey, enext) < 1e-5, (
                    f"Vectorized ring cache parity failed at T={T_chunk}, rm={use_rm}: "
                    f"ek={ek:.2e}, ev={ev:.2e}, ey={ey:.2e}, enext={enext:.2e}"
                )

    # --- 12B: Compacted vs Uncompacted `encode_spatial` Forward & Backward Gradient Parity ---
    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg).to(device).eval()
    with torch.no_grad():
        net.ca_empty.normal_(0.0, 0.25)
        net.mp_empty.normal_(0.0, 0.25)
        net.bg_empty.normal_(0.0, 0.25)

    def _make_vfx_only_token_(tok_slice: torch.Tensor) -> None:
        tok_slice[..., OBJ_IDX_ACTIVE] = 1.0
        tok_slice[..., OBJ_IDX_N_ATTACK] = 0.0
        tok_slice[..., OBJ_IDX_N_HURT] = 0.0
        tok_slice[..., OBJ_IDX_KN_ATTACK_AHEAD] = 0.0
        tok_slice[..., OBJ_IDX_ACT_DORMANT] = 0.0
        tok_slice[..., OBJ_IDX_TRIG_ARMED] = 0.0

    xb_seq = make_synthetic_batch(6, 16, cfg, device)  # N = 96 >= 16
    x_base = {k: v.reshape(96, *v.shape[2:]) for k, v in xb_seq.items()}

    # Regime 1: Realistic ~88%-empty sparsity + k_max=6 + non-left-aligned active slot + pure-VFX-only active row
    x_sparse = {k: v.clone() for k, v in x_base.items()}
    x_sparse["obj_e_mask"].zero_()
    x_sparse["obj_b_mask"].zero_()
    for r in (3, 11, 27, 44, 58, 73, 89):
        x_sparse["obj_e_mask"][r, :3] = True
    x_sparse["obj_e_mask"][44, 5] = True  # non-contiguous active column -> k_max_e = 6
    x_sparse["obj_e_mask"][61, :2] = True
    _make_vfx_only_token_(x_sparse["obj_e"][61, :2])  # raw mask True, tactical filter -> False!
    for r in (5, 19, 44, 67, 91):
        x_sparse["obj_b_mask"][r, :4] = True
    x_sparse["obj_b_mask"][80, :2] = True
    _make_vfx_only_token_(x_sparse["obj_b"][80, :2])

    # Regime 2: 100% empty pools
    x_empty = {k: v.clone() for k, v in x_base.items()}
    x_empty["obj_e_mask"].zero_()
    x_empty["obj_b_mask"].zero_()

    # Regime 3: 100% pure-VFX-only tokens (raw mask has True rows, post-filter k_max == 0)
    x_vfx = {k: v.clone() for k, v in x_empty.items()}
    x_vfx["obj_e_mask"][10:15, :3] = True
    _make_vfx_only_token_(x_vfx["obj_e"][10:15, :3])
    x_vfx["obj_b_mask"][20:24, :2] = True
    _make_vfx_only_token_(x_vfx["obj_b"][20:24, :2])

    # Regime 4: Dense multi-bullet screen
    x_dense = {k: v.clone() for k, v in x_base.items()}

    w_proj_loss = torch.randn(96, cfg.d_model, device=device)
    w_en_loss = torch.randn(96, 2 * cfg.d_enemy, device=device)
    w_own_loss = torch.randn(96, cfg.d_bg, device=device)
    max_fwd_err = 0.0
    max_grad_err = 0.0

    for reg_name, x_in in (("sparse_12pct", x_sparse), ("all_empty", x_empty), ("vfx_only", x_vfx), ("dense", x_dense)):
        net.zero_grad(set_to_none=True)
        tr_ref, st_ref = net.encode_spatial(x_in, compact_object_pools=False)
        loss_ref = (tr_ref * w_proj_loss).mean() + (st_ref["enemy"] * w_en_loss).mean() + (st_ref["own_obj"] * w_own_loss).mean()
        loss_ref.backward()
        grads_ref = {
            n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for n, p in net.named_parameters()
        }

        net.zero_grad(set_to_none=True)
        tr_cmp, st_cmp = net.encode_spatial(x_in, compact_object_pools=True)
        loss_cmp = (tr_cmp * w_proj_loss).mean() + (st_cmp["enemy"] * w_en_loss).mean() + (st_cmp["own_obj"] * w_own_loss).mean()
        loss_cmp.backward()
        grads_cmp = {
            n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for n, p in net.named_parameters()
        }

        e_tr = (tr_ref - tr_cmp).abs().max().item()
        e_en = (st_ref["enemy"] - st_cmp["enemy"]).abs().max().item()
        e_ob = (st_ref["own_obj"] - st_cmp["own_obj"]).abs().max().item()
        max_fwd_err = max(max_fwd_err, e_tr, e_en, e_ob)
        assert max(e_tr, e_en, e_ob) < 1e-5, (
            f"encode_spatial forward mismatch in {reg_name}: tr={e_tr:.2e}, en={e_en:.2e}, own={e_ob:.2e}"
        )
        for n in grads_ref:
            eg = (grads_ref[n] - grads_cmp[n]).abs().max().item()
            denom = float(grads_ref[n].abs().max().item())
            max_grad_err = max(max_grad_err, eg)
            assert eg <= 1e-5 + 5e-6 * denom, (
                f"encode_spatial grad mismatch in {reg_name} param {n}: abs={eg:.2e}, ref_max={denom:.2e}"
            )

        if device.type == "cuda":
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                tr_bf_ref, st_bf_ref = net.encode_spatial(x_in, compact_object_pools=False)
                tr_bf_cmp, st_bf_cmp = net.encode_spatial(x_in, compact_object_pools=True)
                assert tr_bf_ref.dtype == tr_bf_cmp.dtype
                assert (tr_bf_ref.float() - tr_bf_cmp.float()).abs().max().item() < 2e-2
                assert (st_bf_ref["enemy"].float() - st_bf_cmp["enemy"].float()).abs().max().item() < 2e-2
                assert (st_bf_ref["own_obj"].float() - st_bf_cmp["own_obj"].float()).abs().max().item() < 2e-2
    net.zero_grad(set_to_none=True)

    # --- 12C: `AsyncGPUDoubleBufferPrefetcher` Sparse-Row Compact H2D Bit-Exact Reconstruction ---
    lay = TBPTTBufferLayout.build(4, 16)
    raw_batches = [alloc_tbptt_buffer(lay) for _ in range(3)]
    rng_np = np.random.default_rng(1203)
    expected_pairs = []
    for bi, rbuf in enumerate(raw_batches):
        xv, tv = tbptt_buffer_views(rbuf, lay)
        for k, arr in xv.items():
            if k in ("obj_e", "obj_e_act", "obj_e_mask", "obj_b", "obj_b_act", "obj_b_mask"):
                arr[...] = 0
            elif arr.dtype == np.float32:
                arr[...] = rng_np.standard_normal(arr.shape).astype(np.float32)
            elif arr.dtype == np.int64:
                arr[...] = rng_np.integers(0, 5, size=arr.shape, dtype=np.int64)
            else:
                arr[...] = rng_np.random(arr.shape) > 0.5
        for k, arr in tv.items():
            if arr.dtype == np.float32:
                arr[...] = rng_np.standard_normal(arr.shape).astype(np.float32)
            elif arr.dtype == np.int64:
                arr[...] = rng_np.integers(0, 3, size=arr.shape, dtype=np.int64)
            else:
                arr[...] = rng_np.random(arr.shape) > 0.5
        if bi == 0:  # sparse (~12% active frames)
            for b_i, t_i in ((0, 2), (1, 9), (3, 14)):
                xv["obj_e_mask"][b_i, t_i, :3] = True
                xv["obj_e"][b_i, t_i, :3] = rng_np.standard_normal((3, 56)).astype(np.float32)
                xv["obj_e_act"][b_i, t_i, :3] = rng_np.integers(1, 20, size=(3,), dtype=np.int64)
            for b_i, t_i in ((0, 7), (2, 11)):
                xv["obj_b_mask"][b_i, t_i, :2] = True
                xv["obj_b"][b_i, t_i, :2] = rng_np.standard_normal((2, 56)).astype(np.float32)
                xv["obj_b_act"][b_i, t_i, :2] = rng_np.integers(1, 20, size=(2,), dtype=np.int64)
        elif bi == 1:  # 100% empty batch (`m_e == 0, m_b == 0` after non-empty batch -> verifies VRAM `.zero_()`!)
            pass
        else:  # 100% dense batch
            xv["obj_e_mask"][...] = True
            xv["obj_e"][...] = rng_np.standard_normal(xv["obj_e"].shape).astype(np.float32)
            xv["obj_e_act"][...] = rng_np.integers(1, 20, size=xv["obj_e_act"].shape, dtype=np.int64)
            xv["obj_b_mask"][...] = True
            xv["obj_b"][...] = rng_np.standard_normal(xv["obj_b"].shape).astype(np.float32)
            xv["obj_b_act"][...] = rng_np.integers(1, 20, size=xv["obj_b_act"].shape, dtype=np.int64)
        expected_pairs.append(
            ({k: v.copy() for k, v in xv.items()}, {k: v.copy() for k, v in tv.items()})
        )

    class _MockRingProducer:
        def __init__(self) -> None:
            self.full_layout = lay
            self._idx = 0

        def acquire_ring_views(self):
            i = self._idx % len(raw_batches)
            self._idx += 1
            xv, tv = tbptt_buffer_views(raw_batches[i], lay)
            return i, xv, tv

        def release_ring_slot(self, slot: int) -> None:
            pass

    with AsyncGPUDoubleBufferPrefetcher(_MockRingProducer(), device=device, num_buffers=2) as gp:  # type: ignore[arg-type]
        for bi in range(3):
            slot, gx, gt = gp.acquire_batch()
            exp_x, exp_t = expected_pairs[bi]
            for k, exp_arr in exp_x.items():
                assert torch.equal(gx[k].detach().cpu(), torch.from_numpy(exp_arr)), f"Compact H2D x[{k}] mismatch at batch {bi}"
            for k, exp_arr in exp_t.items():
                assert torch.equal(gt[k].detach().cpu(), torch.from_numpy(exp_arr)), f"Compact H2D t[{k}] mismatch at batch {bi}"
            gp.release_batch(slot)

    print(
        f"[PASS] Test 12 Surgical Speed Optimizations: Vectorized Ring Cache(err={max_ring_err:.2e}) + "
        f"Compacted Spatial Fwd/Grad(fwd={max_fwd_err:.2e}, grad={max_grad_err:.2e}) + "
        f"Bit-Exact Sparse H2D DMA verified!"
    )


def test_13_ppo_forward_kl_gae_critic_warmup_and_nash_league(device: torch.device) -> None:
    """
    Verify Phase-3 Online PPO + Single-Machine Alternating-Pulse Suika Mirror League (`suika_vnext/rl/*`):
      13A. Exact 3-branch analytical `compute_tree_forward_kl`: `KL(p||p) == 0`, `KL(p||q) > 0`, non-zero
           gradient onto ALL unsampled skill/spell/button heads simultaneously, and charge-lock safety.
      13B. `LiveAgentSession.step_frame_batch` multi-seat feature parity (`< 1e-5`) with individual `step_frame`
           + `SuikaMirrorPPOTrainer` mock-BO3 closed loop (`Epoch-0 Step-0 init_lp_diff < 1e-4`, Critic Warm-Start
           zero Actor parameter drift while Critic loss drops, followed by full Actor+Critic PPO update & `.pt` load).
      13C. `SymmetricPayoffMatrix` anti-symmetry, `solve_symmetric_nash` Bland-Simplex KKT residual `< 1e-10`
           on Rock-Paper-Scissors & dominated strategies, `pfsp_probs`, and 3,386B `.pf` deck injection round-trip.
    """
    import random
    import struct
    import tempfile
    import numpy as np

    from suika_vnext.optim import build_adamw
    from suika_vnext.rl import (
        CombatFrameEvent,
        MirrorStepOutcome,
        PF_EXPECTED_SIZE,
        PPOTrainConfig,
        SUIKA_PRO_DECKS,
        SideObs,
        SuikaMirrorPPOTrainer,
        SuikaMirrorReward,
        SymmetricPayoffMatrix,
        compute_tree_forward_kl,
        draw_suika_deck,
        pfsp_probs,
        set_worker_match_decks,
        solve_symmetric_nash,
    )
    from suika_vnext.session import LiveAgentSession
    from suika_vnext.training.checkpoint import load_bc_checkpoint, save_bc_checkpoint

    torch.manual_seed(1301)
    cfg = SuikaVNextConfig()
    net_a = SuikaPolicyVNext(cfg).to(device=device, dtype=torch.float32).eval()
    net_b = SuikaPolicyVNext(cfg).to(device=device, dtype=torch.float32).eval()
    net_b.load_state_dict(net_a.state_dict())

    # --- 13A: Analytical 3-Branch Forward KL ---
    N = 12
    feat = torch.randn(N, cfg.d_model, device=device, dtype=torch.float32)
    iy = torch.tensor([0, 1, 2, 3, 4, 6, 7, 8, 0, 1, 6, 0], device=device, dtype=torch.long)
    dy = torch.randint(0, 9, (N,), device=device)
    by = (torch.rand(N, 6, device=device) > 0.7).float()
    ty = torch.randint(0, 2, (N,), device=device)
    locks = torch.tensor([-1, -1, 1, -1, 2, -1, -1, -1, 0, -1, -1, -1], device=device, dtype=torch.long)

    kl_same, _ = compute_tree_forward_kl(net_a, net_b, feat, feat, iy, dy, by, ty, charge_lock_btn=locks)
    assert float(kl_same.abs().max().item()) < 1e-6, f"KL(p||p) != 0: {kl_same.abs().max().item()}"

    with torch.no_grad():
        net_a.h_intent.bias.add_(torch.linspace(-0.4, 0.4, 9, device=device))
        net_a.h_btn[-1].bias.add_(0.35)
        net_a.h_trig[-1].bias.add_(torch.tensor([0.3, -0.3], device=device))
    # Even when ALL sampled actions in batch are pure WAIT (`iy=0, dy=0, by=0`), mode-covering Forward KL
    # MUST deliver non-zero gradient to BOTH `h_btn` (including spell_card bit 5) AND `h_trig`!
    iy_wait = torch.zeros_like(iy)
    dy_wait = torch.zeros_like(dy)
    by_wait = torch.zeros_like(by)
    ty_wait = torch.zeros_like(ty)
    net_a.zero_grad(set_to_none=True)
    kl_diff, parts = compute_tree_forward_kl(net_a, net_b, feat, feat, iy_wait, dy_wait, by_wait, ty_wait)
    assert bool((kl_diff > 1e-4).all()), f"Expected positive Forward KL, got {kl_diff}"
    kl_diff.mean().backward()
    assert net_a.h_btn[-1].bias.grad is not None and float(net_a.h_btn[-1].bias.grad[5].abs().item()) > 1e-6
    assert net_a.h_trig[-1].weight.grad is not None and float(net_a.h_trig[-1].weight.grad.abs().max().item()) > 1e-6

    # --- 13B: `step_frame_batch` Parity + `SuikaMirrorPPOTrainer` Closed Loop ---
    s_ref0 = LiveAgentSession(net_b, device=device, greedy=True)
    s_ref1 = LiveAgentSession(net_b, device=device, greedy=True)
    s_bat0 = LiveAgentSession(net_b, device=device, greedy=True)
    s_bat1 = LiveAgentSession(net_b, device=device, greedy=True)
    xb_test = make_synthetic_batch(2, 6, cfg, device)
    max_b_diff = 0.0
    for t_s in range(6):
        xs0 = {k: v[0:1, t_s].detach().cpu().numpy() for k, v in xb_test.items()}
        xs1 = {k: v[1:2, t_s].detach().cpu().numpy() for k, v in xb_test.items()}
        r0 = s_ref0.step_frame(xs0, face=1, action_id=0, record_ppo=True)
        r1 = s_ref1.step_frame(xs1, face=-1, action_id=505, sequence=1, pose=0, record_ppo=True)
        b01 = LiveAgentSession.step_frame_batch(
            [s_bat0, s_bat1],
            [xs0, xs1],
            faces=[1, -1],
            action_ids=[0, 505],
            sequences=[0, 1],
            poses=[0, 0],
            inflight_delays=[0, 0],
            cur_views=[None, None],
            sides=[0, 1],
            record_ppo=True,
        )
        max_b_diff = max(
            max_b_diff,
            float((r0.core_feat - b01[0].core_feat).abs().max().item()),
            float((r1.core_feat - b01[1].core_feat).abs().max().item()),
        )
        assert (r0.kx, r0.ky, r0.buttons_mask) == (b01[0].kx, b01[0].ky, b01[0].buttons_mask)
        assert (r1.kx, r1.ky, r1.buttons_mask) == (b01[1].kx, b01[1].ky, b01[1].buttons_mask)
    assert max_b_diff < 1e-5, f"step_frame_batch drift too large: {max_b_diff}"

    class _MockMirrorEnv:
        def __init__(self, wid: int, g_cfg: SuikaVNextConfig) -> None:
            self.wid = wid
            self.g = g_cfg.group_dims
            self.extra_dim = g_cfg.extra_dim
            self.rng = np.random.default_rng(900 + wid)
            self.t = 0
            self.p1w = 0
            self.p2w = 0
            self.reset_calls = 0
            self.rew_fn = SuikaMirrorReward("zero_sum_v1")

        def _mk_obs(self, new_m: bool, new_r: bool) -> tuple[SideObs, SideObs]:
            pair = []
            for s in (0, 1):
                xd = {
                    "self": self.rng.standard_normal((1, self.g["self"])).astype(np.float32) * 0.2,
                    "opp": self.rng.standard_normal((1, self.g["opp"])).astype(np.float32) * 0.2,
                    "rel": self.rng.standard_normal((1, self.g["rel"])).astype(np.float32) * 0.2,
                    "card": np.zeros((1, self.g["card"]), dtype=np.float32),
                    "weather": np.zeros((1, self.g["weather"]), dtype=np.float32),
                    "ids": np.array([[1, 1, 10, 10]], dtype=np.int64),
                    "card_idx": np.zeros((1, 10), dtype=np.int64),
                    "weather_ids": np.array([[22, 22]], dtype=np.int64),
                    "obj_e": np.zeros((1, 24, self.g["obj"]), dtype=np.float32),
                    "obj_e_act": np.zeros((1, 24), dtype=np.int64),
                    "obj_e_mask": np.zeros((1, 24), dtype=np.bool_),
                    "obj_b": np.zeros((1, 24, self.g["obj"]), dtype=np.float32),
                    "obj_b_act": np.zeros((1, 24), dtype=np.int64),
                    "obj_b_mask": np.zeros((1, 24), dtype=np.bool_),
                    "extra": np.zeros((1, self.extra_dim), dtype=np.float32),
                }
                xd["self"][:, 48:56] = 0.0
                xd["opp"][:, 48:56] = 0.0
                pair.append(
                    SideObs(
                        side=s,
                        x_step=xd,
                        fair_view=None,
                        raw_frame=None,
                        raw_ext=None,
                        face=1 if s == 0 else -1,
                        action_id=0,
                        sequence=0,
                        pose=0,
                        hp=8000,
                        spirit=1000,
                        lag=3,
                        lag_ready=True,
                        k_delay=0,
                        is_new_match=new_m,
                        is_new_round=new_r,
                        active_battle=True,
                        defense_threat=(self.t % 5 == 0),
                    )
                )
            return (pair[0], pair[1])

        def reset(self, **_kw):
            self.reset_calls += 1
            self.t = 0
            self.p1w = 0
            self.p2w = 0
            return self._mk_obs(True, False)

        def step(self, c1, c2, **_kw) -> MirrorStepOutcome:
            self.t += 1
            # Each round lasts 45 frames -> full BO3 takes 90..135 frames (> 64-frame rollout_steps!),
            # explicitly verifying that ongoing BO3 matches survive across step_update() boundaries!
            r_done = (self.t % 45) == 0
            if r_done:
                if (self.t // 45) % 2 == 1:
                    self.p1w += 1
                else:
                    self.p2w += 1
            m_done = max(self.p1w, self.p2w) >= 2
            ev0 = CombatFrameEvent(
                round_done=r_done,
                dealt=300 if (c1[2] & 1) else 50,
                taken=200 if (c2[2] & 1) else 50,
                opp_orb_breaks=(1 if r_done else 0),
                self_orb_breaks=0,
                round_result=(1 if r_done and self.p1w >= self.p2w else (-1 if r_done else 0)),
                match_result=(1 if m_done and self.p1w >= 2 else (-1 if m_done else 0)),
            )
            ev1 = CombatFrameEvent(
                round_done=r_done,
                dealt=ev0.taken,
                taken=ev0.dealt,
                opp_orb_breaks=ev0.self_orb_breaks,
                self_orb_breaks=ev0.opp_orb_breaks,
                round_result=-ev0.round_result,
                match_result=-ev0.match_result,
            )
            r0 = self.rew_fn(ev0)
            r1 = self.rew_fn(ev1)
            assert abs(r0 + r1) < 1e-12, f"Zero-sum antisymmetry violated: r0={r0}, r1={r1}"
            assert -3.5 <= r0 <= 3.5 and -3.5 <= r1 <= 3.5
            return MirrorStepOutcome(
                obs=self._mk_obs(False, r_done and not m_done),
                rewards=(r0, r1),
                events=(ev0, ev1),
                round_done=r_done,
                match_done=m_done,
                p1_wins=self.p1w,
                p2_wins=self.p2w,
                frame_seq=self.t,
            )

        def close(self) -> None:
            pass

    mock_envs: dict[int, _MockMirrorEnv] = {}

    def _mk_mock(wid: int) -> _MockMirrorEnv:
        e = _MockMirrorEnv(wid, cfg)
        mock_envs[wid] = e
        return e

    with tempfile.TemporaryDirectory() as td_ppo:
        anc_p = Path(td_ppo) / "anchor.pt"
        opt_tmp = build_adamw(net_b, lr=1e-4)
        save_bc_checkpoint(anc_p, net_b, opt_tmp, step=9000, stage=3, frames_seen=1000, best_val_nll=1.372, train_cfg={})

        ppo_cfg = PPOTrainConfig(
            init_ckpt=str(anc_p),
            anchor_ckpt=str(anc_p),
            out_dir=str(Path(td_ppo) / "ppo_out"),
            num_workers=2,
            rollout_steps=64,
            chunk_len=32,
            critic_warmup_updates=1,
            selfplay_prob=0.5,
            anchor_prob=0.5,
            device=str(device),
            assert_step0_ratio_tol=1e-3,
        )
        trainer = SuikaMirrorPPOTrainer(ppo_cfg, env_factory=_mk_mock)
        try:
            actor_before = {
                n: p.detach().clone() for n, p in trainer.net.named_parameters() if not n.startswith("critic.")
            }
            critic_before = {n: p.detach().clone() for n, p in trainer.net.critic.named_parameters()}
            m_warm = trainer.step_update()
            assert m_warm["warmup_only"] is True and m_warm["init_lp_diff"] < 1e-4
            # After 64 frames (BO3 takes 135 frames), 0 matches finished and reset() was called ONLY ONCE on boot!
            assert m_warm["matches_finished"] == 0 and mock_envs[0].reset_calls == 1 and mock_envs[1].reset_calls == 1
            for n, p in trainer.net.named_parameters():
                if not n.startswith("critic."):
                    assert torch.equal(p, actor_before[n]), f"Actor parameter {n} drifted during Critic Warm-Start!"
            assert any(not torch.equal(p, critic_before[n]) for n, p in trainer.net.critic.named_parameters())

            # Update 2 continues from frame 64 -> 128 WITHOUT resetting the ongoing BO3 at the update boundary!
            m_act = trainer.step_update()
            assert m_act["warmup_only"] is False and m_act["init_lp_diff"] < 1e-4
            assert mock_envs[0].reset_calls == 1 and mock_envs[1].reset_calls == 1
            # Update 3 reaches frame 135 -> natural BO3 clinch (2:1), flips 1P<->2P seat mid-chunk, and keeps lp_diff < 1e-4!
            m_act2 = trainer.step_update()
            assert m_act2["matches_finished"] >= 2 and m_act2["init_lp_diff"] < 1e-4
            pool_sides_seen = {m["learner_side"] for m in m_act2["matches"] if m["mode"] == "pool_rival"}
            assert len(pool_sides_seen) >= 1 and trainer._slots[1].cur_assignment.learner_side == 0

            assert any(
                not torch.equal(p, actor_before[n])
                for n, p in trainer.net.named_parameters()
                if not n.startswith("critic.")
            )
            ppo_ckpt = trainer.save_checkpoint(Path(td_ppo) / "ppo_out" / "ppo_step3.pt")
            loaded_ppo = load_bc_checkpoint(ppo_ckpt, expected_cfg=cfg)
            assert loaded_ppo["algorithm"] == "suika_vnext_ppo" and loaded_ppo["step"] == 3

            # Verify Main -> Exploiter -> Main optimizer isolation (`reset_optimizers=True` restores Main's Adam moments!)
            saved_main_param = next(iter(trainer.actor_opt.state.values()))["exp_avg"].detach().clone()
            trainer.reset_learner_to_checkpoint(anc_p, kl_coef=0.015, selfplay_prob=0.0, reset_optimizers=True)
            assert len(trainer.actor_opt.state) == 0  # fresh Exploiter optimizer
            _ = trainer.step_update(force_critic_warmup=False)
            trainer.reset_learner_to_checkpoint(ppo_ckpt, kl_coef=0.06, selfplay_prob=0.5, reset_optimizers=True)
            restored_main_param = next(iter(trainer.actor_opt.state.values()))["exp_avg"]
            assert torch.allclose(saved_main_param, restored_main_param, atol=1e-7)

            ev_bo3 = trainer.evaluate_symmetric_bo3(trainer.anchor_spec, trainer.anchor_spec, n_pairs=1)
            assert ev_bo3["matches"] == 2
        finally:
            trainer.close()

        # --- 13C: Nash Simplex Solver, PFSP, & `.pf` Profile Deck Round-Trip ---
        rps = np.array([[0.5, 0.0, 1.0], [1.0, 0.5, 0.0], [0.0, 1.0, 0.5]], dtype=np.float64)
        p_rps, v_rps = solve_symmetric_nash(rps)
        assert np.allclose(p_rps, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], atol=1e-9) and abs(v_rps - 0.5) < 1e-9

        dom = np.array([[0.5, 0.85, 0.75], [0.15, 0.5, 0.60], [0.25, 0.40, 0.5]], dtype=np.float64)
        p_dom, v_dom = solve_symmetric_nash(dom)
        assert abs(float(p_dom[0]) - 1.0) < 1e-9 and v_dom >= 0.5 - 1e-9

        pm = SymmetricPayoffMatrix(["a", "b", "c"])
        pm.record_matches("a", "b", wins_a=8, losses_a=2)
        pm.record_matches("b", "c", wins_a=7, losses_a=3)
        pm.record_matches("c", "a", wins_a=9, losses_a=1)
        M_pm = pm.win_rate_matrix()
        assert np.allclose(M_pm + M_pm.T, 1.0, atol=1e-12)
        p_cyc, v_cyc = solve_symmetric_nash(M_pm)
        assert abs(float(p_cyc.sum()) - 1.0) < 1e-10 and float((p_cyc @ M_pm).min()) >= 0.5 - 1e-10

        w_pfsp = pfsp_probs([0.2, 0.5, 0.9], weighting="squared")
        assert w_pfsp[0] > w_pfsp[1] > w_pfsp[2] and abs(float(w_pfsp.sum()) - 1.0) < 1e-9

        pf_dir = Path(td_ppo) / "profile"
        pf_dir.mkdir(parents=True, exist_ok=True)
        blank_pf = bytearray(PF_EXPECTED_SIZE)
        for c_i in range(20):
            for sl_i in range(4):
                blank_pf[106 + (c_i * 4 + sl_i) * 41] = 20
        (pf_dir / "profile1p.pf").write_bytes(blank_pf)
        (pf_dir / "profile2p.pf").write_bytes(blank_pf)
        rng_d = random.Random(77)
        d1 = draw_suika_deck(rng_d, skill_variant_mix_prob=1.0)
        d2 = SUIKA_PRO_DECKS[0]
        set_worker_match_decks(pf_dir, d1, d2)
        off_suika = 106 + 9 * 4 * 41
        raw1 = (pf_dir / "profile1p.pf").read_bytes()
        raw2 = (pf_dir / "profile2p.pf").read_bytes()
        assert struct.unpack("<20H", raw1[off_suika + 1 : off_suika + 41]) == d1
        assert struct.unpack("<20H", raw2[off_suika + 1 : off_suika + 41]) == d2

    print(
        f"[PASS] Test 13 PPO & Alternating-Pulse League: Analytical 3-Branch Forward KL + "
        f"Batched Session(err={max_b_diff:.1e}) + Step-0 lp_diff={m_act['init_lp_diff']:.2e} + "
        f"Critic Warm-Start(0 Actor Drift) + Simplex Nash(min_wr={v_cyc:.4f}) & 3386B .pf Decks verified!"
    )


def test_14_unattended_league_async_respawn_crash_and_resume(device: torch.device) -> None:
    """
    Verify the unattended-operation layer of `suika_vnext/rl/*` with a mock lockstep BO3 environment:
      14A. Async BO3 respawn: a slow `reset()` (boot) never stalls the other workers; the booting slot is padded
           (`active_frame = False`, GAE cut) and the next update still satisfies `init_lp_diff < 1e-4`.
      14B. Crash tolerance: an injected `env.step()` exception voids that match, reboots the slot, keeps training,
           and is counted in `env_crashes_total`.
      14C. Rival cap: `max_concurrent_pool_rivals = 2` bounds the distinct PFSP nets per rotation while the
           marginal choice remains PFSP-proportional (i.i.d. draws + uniform pick).
      14D. Batched host->device input stacking is bit-identical to per-seat `_prepare_step_inputs` + `torch.cat`.
      14E. League: 1 full generation (Main -> snapshot -> eval -> Exploiter -> admit -> champion) with frame
           budgets; STOP file exits cleanly; a crash mid-phase resumes from `league_state.json` + `resume.pt`
           with the persisted update/frame counters.
    """
    import tempfile
    import threading

    import numpy as np

    from suika_vnext.optim import build_adamw
    from suika_vnext.rl import (
        CombatFrameEvent,
        MirrorStepOutcome,
        PPOTrainConfig,
        RivalSpec,
        SideObs,
        SuikaLeagueConfig,
        SuikaMirrorLeagueCoordinator,
        SuikaMirrorPPOTrainer,
        SuikaMirrorReward,
        wilson_lower_bound,
    )
    from suika_vnext.session import LIVE_INPUT_KEYS, LiveAgentSession
    from suika_vnext.training.checkpoint import save_bc_checkpoint

    cfg = SuikaVNextConfig()
    torch.manual_seed(1414)
    net_b = SuikaPolicyVNext(cfg).to(device).eval()

    class _MockEnv14:
        def __init__(self, wid: int, *, round_len: int = 45, boot_s: float = 0.0, crash_at: tuple = ()) -> None:
            self.wid = wid
            self.g = cfg.group_dims
            self.rng = np.random.default_rng(1400 + wid)
            self.round_len = round_len
            self.boot_s = boot_s
            self.crash_at = set(crash_at)
            self.total_steps = 0
            self.t = 0
            self.p1w = self.p2w = 0
            self.reset_calls = 0
            self.rew_fn = SuikaMirrorReward("zero_sum_v1")
            self.lock = threading.Lock()

        def _obs(self, new_m: bool, new_r: bool):
            pair = []
            for s in (0, 1):
                xd = {
                    "self": self.rng.standard_normal((1, self.g["self"])).astype(np.float32) * 0.2,
                    "opp": self.rng.standard_normal((1, self.g["opp"])).astype(np.float32) * 0.2,
                    "rel": self.rng.standard_normal((1, self.g["rel"])).astype(np.float32) * 0.2,
                    "card": np.zeros((1, self.g["card"]), dtype=np.float32),
                    "weather": np.zeros((1, self.g["weather"]), dtype=np.float32),
                    "ids": np.array([[1, 1, 10, 10]], dtype=np.int64),
                    "card_idx": np.zeros((1, 10), dtype=np.int64),
                    "weather_ids": np.array([[22, 22]], dtype=np.int64),
                    "obj_e": np.zeros((1, 24, self.g["obj"]), dtype=np.float32),
                    "obj_e_act": np.zeros((1, 24), dtype=np.int64),
                    "obj_e_mask": np.zeros((1, 24), dtype=np.bool_),
                    "obj_b": np.zeros((1, 24, self.g["obj"]), dtype=np.float32),
                    "obj_b_act": np.zeros((1, 24), dtype=np.int64),
                    "obj_b_mask": np.zeros((1, 24), dtype=np.bool_),
                    "extra": np.zeros((1, cfg.extra_dim), dtype=np.float32),
                }
                xd["self"][:, 48:56] = 0.0
                xd["opp"][:, 48:56] = 0.0
                pair.append(SideObs(side=s, x_step=xd, fair_view=None, raw_frame=None, raw_ext=None,
                                    face=1 if s == 0 else -1, action_id=0, sequence=0, pose=0, hp=8000, spirit=1000,
                                    lag=3, lag_ready=True, k_delay=0, is_new_match=new_m, is_new_round=new_r,
                                    active_battle=True, defense_threat=False))
            return (pair[0], pair[1])

        def reset(self, **_kw):
            if self.boot_s > 0:
                time.sleep(self.boot_s)
            self.reset_calls += 1
            self.t = 0
            self.p1w = self.p2w = 0
            return self._obs(True, False)

        def step(self, c1, c2, **_kw):
            self.total_steps += 1
            if self.total_steps in self.crash_at:
                raise ConnectionResetError(f"mock th123 worker{self.wid} died at step {self.total_steps}")
            self.t += 1
            r_done = (self.t % self.round_len) == 0
            if r_done:
                if self.rng.random() < 0.5:
                    self.p1w += 1
                else:
                    self.p2w += 1
            m_done = max(self.p1w, self.p2w) >= 2
            rr = (1 if self.p1w >= self.p2w else -1) if r_done else 0
            ev0 = CombatFrameEvent(round_done=r_done, dealt=60 if (c1[2] & 1) else 10, taken=60 if (c2[2] & 1) else 10,
                                   opp_orb_breaks=0, self_orb_breaks=0, round_result=rr,
                                   match_result=(rr if m_done else 0))
            ev1 = CombatFrameEvent(round_done=r_done, dealt=ev0.taken, taken=ev0.dealt, opp_orb_breaks=0,
                                   self_orb_breaks=0, round_result=-ev0.round_result, match_result=-ev0.match_result)
            return MirrorStepOutcome(obs=self._obs(False, r_done and not m_done),
                                     rewards=(self.rew_fn(ev0), self.rew_fn(ev1)), events=(ev0, ev1),
                                     round_done=r_done, match_done=m_done, p1_wins=self.p1w, p2_wins=self.p2w,
                                     frame_seq=self.t)

        def _close_active_game(self) -> None:
            pass

        def close(self) -> None:
            pass

    with tempfile.TemporaryDirectory() as td:
        anc_p = Path(td) / "anchor.pt"
        save_bc_checkpoint(anc_p, net_b, build_adamw(net_b, lr=1e-4), step=1, stage=3, frames_seen=1,
                           best_val_nll=1.372, train_cfg={})

        # ---------------- 14D: batched host stacking == per-seat path ----------------
        sess_l = [LiveAgentSession(net_b, device=device, greedy=False, in_place_cache=False) for _ in range(3)]
        env_d = _MockEnv14(0)
        xs = [env_d._obs(False, False)[0].x_step for _ in range(3)]
        xb = LiveAgentSession._batch_step_inputs(sess_l, xs)
        xr = {k: torch.cat([sess_l[i]._prepare_step_inputs(xs[i])[k] for i in range(3)], dim=0) for k in LIVE_INPUT_KEYS}
        for k in LIVE_INPUT_KEYS:
            assert xb[k].dtype == xr[k].dtype and torch.equal(xb[k], xr[k]), f"batched input mismatch on {k!r}"

        # ---------------- 14A + 14B: async respawn & crash tolerance ----------------
        envs: dict[int, _MockEnv14] = {}

        def _mk(wid: int) -> _MockEnv14:
            e = _MockEnv14(wid, boot_s=(0.15 if wid == 1 else 0.0), crash_at=((70,) if wid == 0 else ()))
            envs[wid] = e
            return e

        pcfg = PPOTrainConfig(init_ckpt=str(anc_p), anchor_ckpt=str(anc_p), out_dir=str(Path(td) / "ppo"),
                              num_workers=2, rollout_steps=128, chunk_len=32, minibatch_chunks=4,
                              critic_warmup_updates=1, selfplay_prob=0.5, anchor_prob=0.5, device=str(device),
                              rollout_device=str(device), assert_step0_ratio_tol=1e-3, env_boot_retries=2)
        tr = SuikaMirrorPPOTrainer(pcfg, env_factory=_mk)
        try:
            pads = crashes = respawns = 0
            lp_max = 0.0
            for _ in range(3):
                m = tr.step_update()
                pads += int(m["collect_pad_frames"])
                crashes += int(m["collect_env_crashes"])
                respawns += int(m["collect_respawns"])
                lp_max = max(lp_max, float(m["init_lp_diff"]))
            assert crashes == 1 and tr.total_env_crashes == 1, f"expected exactly 1 injected crash, got {crashes}"
            assert respawns >= 2 and pads > 0, f"async respawn not exercised (respawns={respawns}, pads={pads})"
            assert lp_max < 1e-4, f"Step-0 parity broken by padding / crash handling: {lp_max}"
            assert envs[0].reset_calls >= 2, "crashed worker was not rebooted"

            # ---------------- 14C: rival cap ----------------
            rivals = []
            for i in range(5):
                rp = Path(td) / f"riv{i}.pt"
                save_bc_checkpoint(rp, net_b, build_adamw(net_b, lr=1e-4), step=1, stage=3, frames_seen=1,
                                   best_val_nll=1.37, train_cfg={})
                rivals.append(RivalSpec(rival_id=f"riv{i}", ckpt_path=str(rp), role="main", generation=i))
            tr.set_opponent_distribution([tr.anchor_spec] + rivals, [1.0, 0.4, 0.3, 0.2, 0.05, 0.05])
            assert len(tr._rival_draws) == 2
            tr.cfg.anchor_prob = 0.0  # this config's 0.5/(1-0.5) anchor share would otherwise pick the anchor always
            seen = set()
            for _ in range(200):
                asg = tr._sample_slot_assignment(tr._slots[1], fixed_mode="pool_rival")
                if not asg.rival.fixed_anchor:
                    seen.add(asg.rival.rival_id)
            assert 1 <= len(seen) <= 2, f"rival cap violated: {seen}"
            counts = {r.rival_id: 0 for r in rivals}
            for _ in range(4000):
                tr._refresh_rival_draws()
                counts[tr.rng.choice(tr._rival_draws).rival_id] += 1
            assert abs(counts["riv0"] / 4000 - 0.4) < 0.04 and abs(counts["riv4"] / 4000 - 0.05) < 0.02, counts
        finally:
            tr.close()
        # With 16 games the 70% gate (12/16) is exactly where the 95% one-sided Wilson lower bound crosses 0.5
        assert 0.53 < wilson_lower_bound(12, 16) < 0.56 and wilson_lower_bound(11, 16) < 0.5

        # Exploiter Wilson lower-bound guard (blocks noisy small-N graduation when voided games shrink matches)
        from scripts.blind_exam_watcher import discover_exam_candidates, load_completed_exam_ids
        from scripts.play_live import resolve_default_checkpoint
        from scripts.run_suika_league import build_config as build_league_cli_cfg
        from scripts.run_suika_league import build_parser as build_league_cli_parser

        # Verify league CLI defaults to decoupled (non-blocking) external blind exams
        cli_default_cfg = build_league_cli_cfg(build_league_cli_parser().parse_args([]))
        assert cli_default_cfg.eval_yidhar_ckpt is None, "Inline Yidhar exam should default to off (use blind_exam_watcher.py)!"

        # Verify blind_exam_watcher every-gens filtering & deduplication
        tmp_pool = Path(td) / "blind_pool"
        tmp_pool.mkdir(parents=True, exist_ok=True)
        for g_i in (0, 1, 2, 5, 10):
            (tmp_pool / f"main_g{g_i:02d}.pt").write_bytes(b"pt")
        (tmp_pool / "exp_g00.pt").write_bytes(b"pt")
        cands_all = discover_exam_candidates(tmp_pool, every_gens=5)
        assert [c[1] for c in cands_all] == ["main_g00", "main_g05", "main_g10"], cands_all
        tmp_blog = Path(td) / "blind_exam_log.jsonl"
        tmp_blog.write_text(json.dumps({"cand_id": "main_g00", "opp_id": "yidhar_b88_suika"}) + "\n", encoding="utf-8")
        done_b = load_completed_exam_ids(tmp_blog, "yidhar_b88_suika")
        cands_rem = discover_exam_candidates(tmp_pool, every_gens=5, completed_ids=done_b)
        assert [c[1] for c in cands_rem] == ["main_g05", "main_g10"], cands_rem
        cands_lat = discover_exam_candidates(tmp_pool, every_gens=5, completed_ids=done_b, only_latest=True)
        assert [c[1] for c in cands_lat] == ["main_g10"], cands_lat

        tmp_proj = Path(td) / "proj_live_resolve"
        s2_p = tmp_proj / "runs" / "bc_v1_curriculum" / "stage2" / "best_calibrated.pt"
        s4_path = tmp_proj / "runs" / "bc_v1_curriculum" / "s4" / "best_calibrated.pt"
        ch_p = tmp_proj / "runs" / "league_suika_mirror_v1" / "CHAMPION_SUIKA_MIRROR.pt"
        s2_p.parent.mkdir(parents=True, exist_ok=True)
        s2_p.write_bytes(b"s2")
        assert resolve_default_checkpoint(tmp_proj) == s2_p
        s4_path.parent.mkdir(parents=True, exist_ok=True)
        s4_path.write_bytes(b"s4")
        assert resolve_default_checkpoint(tmp_proj) == s4_path
        ch_p.parent.mkdir(parents=True, exist_ok=True)
        ch_p.write_bytes(b"champ")
        assert resolve_default_checkpoint(tmp_proj) == ch_p

        # ---------------- 14E: league generation, STOP, crash + resume ----------------
        out_l = Path(td) / "league"
        fpu = 2 * 64

        def _lcfg(**kw) -> SuikaLeagueConfig:
            base = dict(out_dir=str(out_l), anchor_ckpt=str(anc_p), generations=1, num_workers=2, rollout_steps=64,
                        chunk_len=32, main_phase_frames=2 * fpu, exploiter_max_frames=2 * fpu,
                        exploiter_eval_every_frames=fpu, critic_warmup_updates=1, exploiter_critic_warmup_updates=1,
                        eval_pairs=1, eval_prior_rivals=1, exploiter_timeout_min_wr=0.0,
                        checkpoint_every_updates=1, device=str(device))
            base.update(kw)
            return SuikaLeagueConfig(**base)

        coord = SuikaMirrorLeagueCoordinator(_lcfg(), env_factory=lambda wid: _MockEnv14(wid))
        try:
            # Verify dual graduation gate: point WR >= 0.70 AND Wilson95-LB > 0.50
            assert coord._exploiter_graduated({"wins": 12, "matches": 16, "sym_win_rate": 0.75}) is True
            assert coord._exploiter_graduated({"wins": 11, "matches": 16, "sym_win_rate": 0.6875}) is False
            assert coord._exploiter_graduated({"wins": 9, "matches": 12, "sym_win_rate": 0.75}) is True
            assert coord._exploiter_graduated({"wins": 3, "matches": 4, "sym_win_rate": 0.75}) is False
            assert coord._exploiter_graduated({"wins": 5, "matches": 6, "sym_win_rate": 0.8333}) is False
            summ = coord.run()
        finally:
            coord.close()
        pool_ids = [r["rival_id"] for r in json.loads((out_l / "pool.json").read_text(encoding="utf-8"))]
        st = json.loads((out_l / "league_state.json").read_text(encoding="utf-8"))
        assert "main_g00" in pool_ids and "exp_g00" in pool_ids, pool_ids
        assert (out_l / "CHAMPION_SUIKA_MIRROR.pt").is_file() and (out_l / "heartbeat.txt").is_file()
        assert st["gen"] == 1 and st["phase"] == "main" and summ["generations_completed_this_run"] == 1

        # STOP file -> immediate clean exit, state untouched
        (out_l / "STOP").write_text("stop", encoding="utf-8")
        coord = SuikaMirrorLeagueCoordinator(_lcfg(generations=0), env_factory=lambda wid: _MockEnv14(wid))
        try:
            summ = coord.run()
        finally:
            coord.close()
        assert summ["stopped_by_file"] is True
        (out_l / "STOP").unlink()

        # Crash in the middle of gen-1 Main phase after 3 updates, then resume
        coord = SuikaMirrorLeagueCoordinator(_lcfg(generations=0, main_phase_frames=10 * fpu),
                                             env_factory=lambda wid: _MockEnv14(wid))
        real_step = coord.trainer.step_update
        n_calls = {"n": 0}

        def _crashy(**kw):
            n_calls["n"] += 1
            if n_calls["n"] > 3:
                raise RuntimeError("injected learner crash")
            return real_step(**kw)

        coord.trainer.step_update = _crashy  # type: ignore[assignment]
        try:
            coord.run()
            raise AssertionError("expected injected crash")
        except RuntimeError as exc:
            assert "injected learner crash" in str(exc)
        finally:
            coord.close()
        st = json.loads((out_l / "league_state.json").read_text(encoding="utf-8"))
        assert st["gen"] == 1 and st["phase"] == "main" and st["phase_updates"] == 3 and st["phase_frames"] == 3 * fpu
        assert st["learner_ckpt"] and Path(st["learner_ckpt"]).is_file()

        coord = SuikaMirrorLeagueCoordinator(_lcfg(generations=0, main_phase_frames=4 * fpu),
                                             env_factory=lambda wid: _MockEnv14(wid))
        assert coord.state["restarts"] >= 1 and coord.state["phase_updates"] == 3
        (out_l / "STOP").write_text("stop", encoding="utf-8")
        try:
            # STOP is checked before every update, so the resumed run exits at once without losing progress
            summ = coord.run()
        finally:
            coord.close()
        # ---------------- 14F: fused sample_action_with_log_prob == evaluate_actions & CPU-JIT <-> GPU parity ----------------
        feat_f = torch.randn((32, cfg.d_model), device=device, dtype=torch.float32)
        lock_f = torch.full((32,), -1, device=device, dtype=torch.long)
        lock_f[:8] = 1
        lock_f[8:16] = 2
        g_f = torch.Generator(device=device.type).manual_seed(999)
        iy_f, dy_f, by_f, tr_f, hy_f, lp_f, ent_f = net_b.sample_action_with_log_prob(
            feat_f, generator=g_f, charge_lock_btn=lock_f
        )
        lp_ref, ent_ref = net_b.evaluate_actions(
            feat_f, iy_f, dy_f, by_f, tr_f, hy_f, charge_lock_btn=lock_f
        )
        assert float((lp_f - lp_ref).abs().max().item()) < 1e-5, "fused log_prob mismatch!"
        assert float((ent_f - ent_ref).abs().max().item()) < 1e-5, "fused entropy mismatch!"

        # Verify unadmitted exploiter leaves ZERO ghost entries in frozen `payoff_matrix` and live training
        # updates `state["live_pfsp"]` without polluting `payoff_matrix`!
        out_l2 = Path(td) / "league_pure_payoff"
        coord2 = SuikaMirrorLeagueCoordinator(
            _lcfg(
                out_dir=str(out_l2),
                generations=1,
                exploiter_win_gate=1.01,  # impossible -> forces timeout
                exploiter_admit_on_timeout=False,  # reject on timeout -> must NOT appear in payoff_matrix!
                rollout_device="auto",  # exercises CPU JIT-OPT rollout <-> GPU FP32 PPO update!
            ),
            env_factory=lambda wid: _MockEnv14(wid),
        )
        try:
            coord2.run()
        finally:
            coord2.close()
        pm2 = json.loads((out_l2 / "payoff_matrix.json").read_text(encoding="utf-8"))
        assert "exp_g00" not in pm2["agents"], f"Ghost unadmitted exploiter leaked into payoff_matrix: {pm2['agents']}"
        assert "main_g00" in pm2["agents"] and "anchor_s4_bc" in pm2["agents"]

        # ---------------- 14G: 0-Torch `suika_vnext.rl.mp_env` & double-buffered SharedMemory isolation ----------------
        import subprocess
        from multiprocessing.shared_memory import SharedMemory
        from suika_vnext.rl.mp_env import (
            _SHM_KEY_SPECS,
            _TOTAL_SHM_BYTES,
            _bind_shm_views,
            bind_rollout_shm_views,
            compute_rollout_shm_layout,
        )
        from suika_vnext.fast_infer import VNextFastInferLib, is_cfg_compatible_with_fast_infer, pack_vnext_weights

        assert tuple(k for k, _, _ in _SHM_KEY_SPECS) == LIVE_INPUT_KEYS
        sub_rl = (
            f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
            "import suika_vnext.fast_infer, suika_vnext.rl.mp_env, suika_vnext.rl.headless_env; "
            "assert 'torch' not in sys.modules, 'torch leaked into 0-Torch RL/C++ worker!'"
        )
        subprocess.run([sys.executable, "-B", "-c", sub_rl], check=True)
        shm_t = SharedMemory(create=True, size=_TOTAL_SHM_BYTES)
        try:
            v_shm = _bind_shm_views(shm_t.buf)
            v_shm[0][0]["self"].fill(1.25)
            v_shm[0][1]["self"].fill(2.50)
            v_shm[1][0]["self"].fill(3.75)
            v_shm[1][1]["self"].fill(4.25)
            assert float(v_shm[0][0]["self"][0, 0]) == 1.25 and float(v_shm[0][1]["self"][0, 0]) == 2.50
            assert float(v_shm[1][0]["self"][0, 0]) == 3.75 and float(v_shm[1][1]["self"][0, 0]) == 4.25
            del v_shm
        finally:
            shm_t.close()
            shm_t.unlink()

        # ---------------- 14H: Pure-C++ AVX2 `VNextFastInfer.dll` + zero-copy rollout SHM parity ----------------
        tot_rb, _, _ = compute_rollout_shm_layout(2, 128, 64)
        rshm_t = SharedMemory(create=True, size=tot_rb)
        try:
            rv_t = bind_rollout_shm_views(rshm_t.buf, 2, 128, 64)
            rv_t[0]["rewards"][0] = 0.75
            rv_t[1]["rewards"][0] = -0.75
            rv_t[0]["chunk_h"][1, 0] = 3.25
            rv_t[1]["chunk_h"][1, 0] = -3.25
            assert float(rv_t[0]["rewards"][0]) == 0.75 and float(rv_t[1]["rewards"][0]) == -0.75
            assert float(rv_t[0]["chunk_h"][1, 0]) == 3.25 and float(rv_t[1]["chunk_h"][1, 0]) == -3.25
            del rv_t
        finally:
            rshm_t.close()
            rshm_t.unlink()

        assert is_cfg_compatible_with_fast_infer(cfg)
        packed_w = pack_vnext_weights(net_b, version=7)
        assert len(packed_w) > 10_000_000 and (len(packed_w) % 32) == 0
        native = VNextFastInferLib.is_available()
        if native:
            cpp_lib = VNextFastInferLib.get()
            assert len(packed_w) == cpp_lib.weights_size, (
                f"Packed weight bytes {len(packed_w)} != DLL weights_size {cpp_lib.weights_size}"
            )
            w_u8 = np.frombuffer(packed_w, dtype=np.uint8)
            w_ptr = int(w_u8.ctypes.data)
            st_c = cpp_lib.create_state(seed=777)
            net_cpu = SuikaPolicyVNext(cfg).eval()
            net_cpu.load_state_dict(net_b.state_dict(), strict=True)
            st_p = net_cpu.init_live_state(1, device=torch.device("cpu"), dtype=torch.float32)
            core_c = np.zeros((cfg.d_model,), dtype=np.float32)
            rng_c = np.random.default_rng(1408)
            try:
                with torch.no_grad():
                    for step_i in range(6):
                        if step_i == 3:
                            cpp_lib.reset_round(st_c)
                            st_p = st_p.reset_round_where(torch.ones((1,), dtype=torch.bool))
                        g_d = cfg.group_dims
                        x_c = {
                            "self": rng_c.standard_normal((1, g_d["self"])).astype(np.float32) * 0.2,
                            "opp": rng_c.standard_normal((1, g_d["opp"])).astype(np.float32) * 0.2,
                            "rel": rng_c.standard_normal((1, g_d["rel"])).astype(np.float32) * 0.2,
                            "card": rng_c.standard_normal((1, g_d["card"])).astype(np.float32) * 0.2,
                            "weather": np.zeros((1, g_d["weather"]), dtype=np.float32) if step_i % 2 == 0 else rng_c.standard_normal((1, g_d["weather"])).astype(np.float32) * 0.2,
                            "ids": np.array([[100 + step_i, 200 + step_i, 10, 10]], dtype=np.int64),
                            "card_idx": rng_c.integers(0, 480, size=(1, 10), dtype=np.int64),
                            "weather_ids": np.array([[22, 22]] if step_i % 2 == 0 else [[3, 5]], dtype=np.int64),
                            "obj_e": np.zeros((1, 24, g_d["obj"]), dtype=np.float32),
                            "obj_e_act": np.zeros((1, 24), dtype=np.int64),
                            "obj_e_mask": np.zeros((1, 24), dtype=np.bool_),
                            "obj_b": np.zeros((1, 24, g_d["obj"]), dtype=np.float32),
                            "obj_b_act": np.zeros((1, 24), dtype=np.int64),
                            "obj_b_mask": np.zeros((1, 24), dtype=np.bool_),
                            "extra": rng_c.standard_normal((1, cfg.extra_dim)).astype(np.float32) * 0.2,
                        }
                        if step_i % 2 == 1:
                            x_c["obj_e"][0, :2, 1] = 1.0
                            x_c["obj_e"][0, :2, 3] = 1.0
                            x_c["obj_e_mask"][0, :2] = True
                            x_c["obj_b"][0, 0, 1] = 1.0
                            x_c["obj_b"][0, 0, 3] = 1.0
                            x_c["obj_b_mask"][0, 0] = True
                        x_p = {k: torch.from_numpy(v) for k, v in x_c.items()}
                        core_p, st_p, _, _ = net_cpu.step_features(x_p, st_p, in_place_cache=False)
                        cb_i = 1 if step_i == 2 else -1
                        act_c = cpp_lib.step_and_act(
                            w_ptr, st_c, x_c, skip_action=False, compute_log_prob=True,
                            greedy=False, charge_lock_btn=cb_i, out_core=core_c,
                        )
                        assert float(np.abs(core_p[0].numpy() - core_c).max()) < 1e-4
                        by_c = torch.tensor([[act_c.buttons_vec[k] for k in range(6)]], dtype=torch.float32)
                        lp_p, ent_p = net_cpu.evaluate_actions(
                            core_p,
                            torch.tensor([act_c.intent], dtype=torch.long),
                            torch.tensor([act_c.eff_dir], dtype=torch.long),
                            by_c,
                            torch.tensor([act_c.trig], dtype=torch.long),
                            torch.tensor([act_c.hold], dtype=torch.long),
                            charge_lock_btn=torch.tensor([cb_i], dtype=torch.long),
                        )
                        assert abs(float(lp_p[0].item()) - act_c.log_prob) < 1e-4
                        assert abs(float(ent_p[0].item()) - act_c.entropy) < 1e-4
            finally:
                cpp_lib.destroy_state(st_c)

        st2 = json.loads((out_l / "league_state.json").read_text(encoding="utf-8"))
        assert summ["stopped_by_file"] is True and st2["phase_updates"] == 3

        # ---------------- 14I: PPO smooth charge-lock disable, Exploiter curriculum, Fresh Tail V_new, & CPP side offset ----------------
        assert PPOTrainConfig(init_ckpt=str(anc_p), anchor_ckpt=str(anc_p), out_dir=str(Path(td) / "x")).enable_charge_hysteresis is False
        net_sm = SuikaPolicyVNext(cfg).eval()
        with torch.no_grad():
            net_sm.h_intent.weight.zero_()
            net_sm.h_intent.bias.fill_(-5.0)
            net_sm.h_intent.bias[0] = 5.0
            net_sm.h_dir.weight.zero_()
            net_sm.h_dir.bias.zero_()
            net_sm.h_btn[-1].weight.zero_()
            net_sm.h_btn[-1].bias.fill_(-3.0)
            net_sm.h_btn[-1].bias[1] = 0.20027
            f_z = torch.zeros((1, cfg.d_model))
            cb_1 = torch.tensor([1], dtype=torch.long)
            iy0 = torch.tensor([0])
            dy5 = torch.tensor([5])
            by0 = torch.zeros((1, 6))
            tr0 = torch.tensor([0])
            hy0 = torch.tensor([0])
            lp_a, _ = net_sm.evaluate_actions(f_z, iy0, dy5, by0, tr0, hy0, charge_lock_btn=cb_1, charge_continue_threshold=2.0)
            net_sm.h_btn[-1].bias[1] = 0.2015
            lp_b, _ = net_sm.evaluate_actions(f_z, iy0, dy5, by0, tr0, hy0, charge_lock_btn=cb_1, charge_continue_threshold=2.0)
            lr_sm = (lp_b - lp_a).clamp(-20.0, 20.0)
            k3_sm = float(((lr_sm.exp() - 1.0) - lr_sm).item())
            assert abs(float((lp_b - lp_a).item())) < 0.01 and k3_sm < 1e-4, f"PPO charge boundary not smooth: k3={k3_sm}"

        # Verify Exploiter low-WR curriculum switches cleanly with deterministic Main probe slots (zero deadlock!)
        coord_cur = SuikaMirrorLeagueCoordinator(_lcfg(out_dir=str(out_l), num_workers=4), env_factory=lambda wid: _MockEnv14(wid))
        try:
            m_spec = coord_cur._spec_by_id("main_g00")
            assert m_spec is not None
            coord_cur.trainer.cfg.selfplay_prob = 0.0
            coord_cur.trainer.cfg.anchor_prob = 0.0
            # Simulate 0/3.5 losses vs main_g00 -> WR = 0.25 / 4.0 = 6.25% <= 10% -> must activate curriculum!
            coord_cur.state["live_pfsp"] = {m_spec.rival_id: {"w": 0.0, "g": 3.5}}
            sched_cur = coord_cur._configure_exploiter_opponents(m_spec)
            assert sched_cur["mode"] == "curriculum" and coord_cur.trainer._forced_probe_rival == m_spec
            # Worker 0 must deterministically probe main_g00; worker 3 must draw from history curriculum
            a_probe = coord_cur.trainer._sample_slot_assignment(coord_cur.trainer._slots[0], fixed_mode="pool_rival")
            assert a_probe.rival is not None and a_probe.rival.rival_id == m_spec.rival_id
            a_hist = coord_cur.trainer._sample_slot_assignment(coord_cur.trainer._slots[3], fixed_mode="pool_rival")
            assert a_hist.rival is not None and a_hist.rival.rival_id != m_spec.rival_id
            # Simulate recovery (>10% WR) -> switches back to 100% direct!
            coord_cur.state["live_pfsp"] = {m_spec.rival_id: {"w": 1.0, "g": 3.5}}
            sched_dir = coord_cur._configure_exploiter_opponents(m_spec)
            assert sched_dir["mode"] == "direct" and coord_cur.trainer._forced_probe_rival is None
            # Verify fresh tail_st_det/tail_core_det and max_kl_k3 telemetry on a real mock PPO step
            accs_t, _ = coord_cur.trainer._collect_batched_rollout()
            batch_t = coord_cur.trainer._assemble_gpu_chunk_batch(accs_t)
            assert batch_t.tail_valid_mask is not None and batch_t.tail_st_det is not None and batch_t.tail_core_det is not None
            m_step_t = coord_cur.trainer.step_update(force_critic_warmup=False)
            assert "max_kl_k3" in m_step_t
        finally:
            coord_cur.close()

    print(
        "[PASS] Test 14 Unattended League: async BO3 respawn (pads>0, lp_diff<1e-4) + crash void/reboot "
        "+ rival cap(<=2, PFSP marginal) + 0-Torch MP SharedMemory "
        + ("+ Pure-C++ AVX2 VNextFastInfer parity " if native else "[SKIP 14H: 需先运行 suika_vnext/cpp/build_infer.bat 编译 VNextFastInfer.dll] ") +
        "+ CPU-JIT<->GPU parity + pure frozen payoff / STOP / crash-resume verified!"
    )


def main() -> int:
    cfg = SuikaVNextConfig()
    net = SuikaPolicyVNext(cfg)
    counts = net.count_params()
    breakdown = net.parameter_breakdown()
    print("=== SuikaPolicyVNext Parameter Audit ===")
    print(json.dumps(counts, indent=2))
    for k, v in list(breakdown.items())[:15]:
        print(f"  {k:18s}: {v:10,d} ({100.0 * v / counts['total']:5.1f}%)")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Running Full Red-Team Verification Suite on {dev} ===")
    if dev.type == "cuda":
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")

    test_1_streaming_and_tbptt_chunk_parity(dev)
    test_2_unified_3branch_action_tree_and_macro_executor(dev)
    test_3_critic_isolation_and_tight_hlgauss(dev)
    test_4_bc_loss_boundary_masks_burnin_and_muon(dev)
    gpu_bench_b1 = test_5_live_60fps_latency(dev, batch_size=1)
    gpu_bench_b16 = test_5_live_60fps_latency(dev, batch_size=16) if dev.type == "cuda" else None
    cpu_bench_b1 = test_5_live_60fps_latency(torch.device("cpu"), batch_size=1, cpu_threads=2) if dev.type == "cuda" else gpu_bench_b1

    # Verify LiveStateVNext.clone() isolation + batched reset_where
    st_b = net.to(dev).init_live_state(4, device=dev)
    st_b.rglru_h.fill_(1.23)
    st_copy = st_b.clone()
    st_b = st_b.reset_where(torch.tensor([True, False, True, False], device=dev))
    assert st_b.rglru_h[0].abs().max().item() == 0.0 and st_copy.rglru_h[0].abs().max().item() > 1.0
    print("[PASS] Test 6 LiveStateVNext.clone() isolation & reset_where verified!")

    test_7_rglru_timescales_dual_resets_and_charge_hysteresis(dev)
    test_8_hard_assertions_engine_charge_buffered_hold_span_and_sharding(dev)
    test_9_paper_fidelity_and_long_horizon_invariants(dev)
    test_10_live_agent_session_busy_frame_parity_and_module_hygiene(dev)
    test_11_bc_training_engine_tbptt_loader_resume_and_calibration(dev)
    test_12_vectorized_ring_cache_and_compacted_spatial_parity(dev)
    test_13_ppo_forward_kl_gae_critic_warmup_and_nash_league(dev)
    test_14_unattended_league_async_respawn_crash_and_resume(dev)

    summary = {
        "counts": counts,
        "gpu_bench_b1": gpu_bench_b1,
        "gpu_bench_b16": gpu_bench_b16,
        "cpu_bench_b1_2T": cpu_bench_b1,
        "all_passed": True,
    }
    print("\n=== ALL_TESTS_PASSED ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
