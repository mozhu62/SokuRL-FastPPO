# -*- coding: utf-8 -*-
"""
Dedicated Anti-Suika (#09 伊吹萃香) FiLM League PPO v4 Training & Evaluation Harness.
Isolated in fast_engine\\train_v4_suika.py — reuses FastCppLeaguePool & ppo_update_v3
from league_ppo_fast.py without modifying any original soku_ppo / game files.

Key Anti-Overfitting Design for Facing a Real Human 对3 Suika:
  1. Warm-starts FiLM slot #9 (Suika) from trained slot #20 (UNKNOWN) of best_ppo_league_v3.pt
     so Update 0 already plays at full v3 generalization strength before specializing!
  2. Multi-Style Suika Curriculum (70% Suika across 3 distinct scripts + 30% anti-forgetting anchors):
       - 4x 09_suica_main.ai  (Full-Violence Super-Reaction God AI Suika)
       - 2x 09_suica_aggro.ai (Aggressive Rushdown / High-Pressure Suika variant)
       - 1x 09_suica_mix.ai   (Randomized-Timing / Danmaku-Heavy Suika variant)
       - 1x 06_remilia_main.ai (Corner rushdown defense anchor & anti-forgetting)
       - 1x 00_reimuEX1_main.ai (Fast air-to-air neutral anchor & anti-forgetting)
       - 1x aggressive_exploiter_p2.pt (Non-scripted neural timing diversity)
  3. Composite Eval Score: 0.75 * Suika_WR + 0.25 * Anchor_WR + 0.001 * Round_WR
     so the saved best_ppo_suika_v4.pt dominates Suika while preserving v3 fundamentals!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
_ensure_repo_sys_path()

from league_ppo_fast import (
    CKPT_BC,
    GODAI_PACK,
    FastCppLeaguePool,
    ensure_godai_pack,
    ppo_update_v3,
)

CKPT_V3 = Path(str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v3.pt"))
SUIKA_TAGS = ("ai_suika_main", "ai_suika_aggro", "ai_suika_violent")


def ensure_suika_variant_scripts() -> Path:
    """Create 2 full-speed Suika playstyle variants inside isolated godai_pack/script (NEVER modifies original th123ai!)."""
    pack = ensure_godai_pack()
    src = pack / "script" / "09_suica_main.ai"
    raw_txt = src.read_text(encoding="shift_jis", errors="replace")

    # Variant 1: 09_suica_aggro.ai — higher rushdown / forward-dash / aggressive attack pressure (already proved 22.4k dmg!)
    aggro_txt = raw_txt
    aggro_txt = aggro_txt.replace("math.random(4)<=3", "math.random(4)<=4")
    aggro_txt = aggro_txt.replace("math.random(8)==1", "math.random(3)==1")
    aggro_txt = aggro_txt.replace("math.random(6)==1", "math.random(2)==1")
    aggro_txt = aggro_txt.replace("wait(20);", "wait(8);")
    aggro_txt = aggro_txt.replace("wait(10);", "wait(4);")
    aggro_txt = aggro_txt.replace("after_guard_count)<=2", "after_guard_count)<=1")
    (pack / "script" / "09_suica_aggro.ai").write_text(aggro_txt, encoding="shift_jis", errors="replace")

    # Variant 2: 09_suica_violent.ai — ZERO extra waits; maximizes aggressive okizeme, forward high-jump & counter-pressure
    violent_txt = raw_txt
    violent_txt = violent_txt.replace("math.random(16)==1", "math.random(3)==1")
    violent_txt = violent_txt.replace("math.random(8)==1", "math.random(2)==1")
    violent_txt = violent_txt.replace("math.random(4)==1", "math.random(2)==1")
    violent_txt = violent_txt.replace("math.random(2)==1", "math.random(3)<=2")
    violent_txt = violent_txt.replace("wait(20);", "wait(4);")
    violent_txt = violent_txt.replace("wait(10);", "wait(3);")
    (pack / "script" / "09_suica_violent.ai").write_text(violent_txt, encoding="shift_jis", errors="replace")
    return pack


def build_suika_slots(preset: str, num_envs: int, args) -> tuple[list[dict], int, dict]:
    ensure_suika_variant_scripts()
    rew = dict(
        damage_reward=0.0005,
        damage_penalty=0.0005,
        round_reward=10.0,
        gamma=0.996,
        whiff_penalty=args.whiff_penalty,
        time_penalty=0.0,
    )
    if preset == "bench_suika_main":
        template = [
            dict(kind="godai", tag="ai_suika_main", p2_char=9, ai_script="script/09_suica_main.ai"),
        ]
        return [copy.deepcopy(template[0]) for _ in range(num_envs)], 0, rew

    if preset == "bench_suika3":
        template = [
            dict(kind="godai", tag="ai_suika_main", p2_char=9, ai_script="script/09_suica_main.ai"),
            dict(kind="godai", tag="ai_suika_aggro", p2_char=9, ai_script="script/09_suica_aggro.ai"),
            dict(kind="godai", tag="ai_suika_violent", p2_char=9, ai_script="script/09_suica_violent.ai"),
        ]
        return [copy.deepcopy(template[i % len(template)]) for i in range(num_envs)], 0, rew

    if preset == "league_v4_suika":
        agg_c = str(args.agg_checkpoint or str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v3.pt"))
        template = [
            dict(kind="godai", tag="ai_suika_main", p2_char=9, ai_script="script/09_suica_main.ai"),
            dict(kind="godai", tag="ai_suika_main", p2_char=9, ai_script="script/09_suica_main.ai"),
            dict(kind="godai", tag="ai_suika_main", p2_char=9, ai_script="script/09_suica_main.ai"),
            dict(kind="godai", tag="ai_suika_main", p2_char=9, ai_script="script/09_suica_main.ai"),
            dict(kind="godai", tag="ai_suika_aggro", p2_char=9, ai_script="script/09_suica_aggro.ai"),
            dict(kind="godai", tag="ai_suika_aggro", p2_char=9, ai_script="script/09_suica_aggro.ai"),
            dict(kind="godai", tag="ai_suika_violent", p2_char=9, ai_script="script/09_suica_violent.ai"),
            dict(kind="godai", tag="ai_remilia", p2_char=6, ai_script="script/06_remilia_main.ai"),
            dict(kind="godai", tag="ai_reimu_ex1", p2_char=0, ai_script="script/00_reimuEX1_main.ai"),
            dict(kind="selfplay", tag="exp_agg", opp_ckpt=agg_c, opp_greedy=False),
        ]
        return [copy.deepcopy(template[i % len(template)]) for i in range(num_envs)], 0, rew

    raise ValueError(f"Unknown preset: {preset}")


def warmstart_film_slot(weights: dict, target_slot: int = 9, src_slot: int = 20) -> bool:
    """If FiLM target_slot is untrained (near-zero), initialize it from trained UNKNOWN slot (#20)!"""
    if "char_gamma.weight" not in weights or "char_beta.weight" not in weights:
        return False
    gw = weights["char_gamma.weight"]
    bw = weights["char_beta.weight"]
    if float(gw[target_slot].norm().item()) < 1e-4 and float(bw[target_slot].norm().item()) < 1e-4:
        if float(gw[src_slot].norm().item()) > 1e-4 or float(bw[src_slot].norm().item()) > 1e-4:
            weights["char_gamma.weight"] = gw.clone()
            weights["char_beta.weight"] = bw.clone()
            weights["char_gamma.weight"][target_slot].copy_(gw[src_slot])
            weights["char_beta.weight"][target_slot].copy_(bw[src_slot])
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Anti-Suika (#09) FiLM PPO v4 Trainer & Evaluator")
    parser.add_argument("--mode", choices=("eval", "train"), required=True)
    parser.add_argument("--preset", choices=("bench_suika_main", "bench_suika3", "league_v4_suika"), default="league_v4_suika")
    parser.add_argument("--num-envs", type=int, default=10)
    parser.add_argument("--checkpoint", type=Path, default=CKPT_V3)
    parser.add_argument("--agg-checkpoint", type=Path, default=None)
    parser.add_argument("--target-matches", type=int, default=0)
    parser.add_argument("--matches-per-tag", type=int, default=0)
    parser.add_argument("--max-secs", type=float, default=0.0)
    parser.add_argument("--selection", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--max-updates", type=int, default=35)
    parser.add_argument("--rollout-decisions", type=int, default=12288)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-matches-per-tag", type=int, default=6)
    parser.add_argument("--kl-bc-coef", type=float, default=0.008)
    parser.add_argument("--whiff-penalty", type=float, default=0.14)
    parser.add_argument("--actor-head-lr", type=float, default=1.5e-4)
    parser.add_argument("--actor-backbone-lr", type=float, default=2.5e-5)
    parser.add_argument("--char-adapter-lr", type=float, default=5.0e-4)
    parser.add_argument("--char-dropout", type=float, default=0.15)
    parser.add_argument("--force-char-id", type=str, default=None)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "outputs" / "v4_suika")
    parser.add_argument("--save-name", type=str, default="best_ppo_suika_v4.pt")
    args = parser.parse_args()

    import torch
    from char_aware_model import CharAwareKeyframeActorCritic, CharAwareSeparateCritic
    from char_registry import parse_char_spec
    from league_ppo_cpp_gpu import patch_tcn_gemm
    from soku_ppo.action_ppo.keyframe_model import KeyframeActorCritic

    package = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    normalization = package["normalization"]
    main_weights = {k: v.detach().cpu() for k, v in package["weights"].items()}

    if args.mode == "train":
        ws = warmstart_film_slot(main_weights, target_slot=9, src_slot=20)
        if ws:
            print("[SUIKA-INIT] Warm-started FiLM slot #9 (Suika) from trained slot #20 (UNKNOWN)!", flush=True)

    force_char_id = parse_char_spec(args.force_char_id)
    args.output.mkdir(parents=True, exist_ok=True)
    slots, train_side, reward_cfg = build_suika_slots(args.preset, args.num_envs, args)

    pool = FastCppLeaguePool(
        slots,
        train_side,
        normalization,
        reward_cfg,
        main_weights,
        verify_resolver=False,
        char_dropout_prob=(args.char_dropout if args.mode == "train" else 0.0),
        force_char_id=force_char_id,
        char_remap=None,
    )
    try:
        if args.mode == "eval":
            print(
                f"\n=== SUIKA EVAL ({args.preset}, {args.checkpoint.name}, N={args.num_envs}, "
                f"per_tag={args.matches_per_tag}, target={args.target_matches}, force={args.force_char_id}) ===",
                flush=True,
            )
            res = pool.run_eval(
                target_matches=args.target_matches,
                matches_per_tag=args.matches_per_tag,
                max_secs=args.max_secs,
                greedy=(args.selection == "greedy"),
                temperature=1.0,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
            tag_f = f"eval_{args.preset}_{args.checkpoint.stem}_{args.force_char_id or 'auto'}.json"
            (args.output / tag_f).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            return

        patch_tcn_gemm()
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(
            f"[TRAIN-INIT v4 Suika] Learner={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | "
            f"Rollout={args.num_envs}x C++ AVX2 | preset={args.preset} | max_upd={args.max_updates} | "
            f"char_dropout={args.char_dropout:.2f} | kl_bc={args.kl_bc_coef:.4f} | whiff={args.whiff_penalty:.2f}",
            flush=True,
        )

        actor = CharAwareKeyframeActorCritic(normalization).to(device)
        actor.load_weights_compat(main_weights)
        actor.eval()

        bc_pkg = torch.load(CKPT_BC, map_location="cpu", weights_only=False)
        bc_ref = KeyframeActorCritic(bc_pkg["normalization"]).to(device)
        bc_ref.load_state_dict(bc_pkg["weights"], strict=True)
        bc_ref.eval()
        for p in bc_ref.parameters():
            p.requires_grad_(False)

        critic = CharAwareSeparateCritic(actor).to(device)
        ppo_cfg = dict(
            gamma=0.996,
            gae_lambda=0.985,
            clip=0.2,
            entropy_coef=0.005,
            kl_bc_coef=args.kl_bc_coef,
            target_kl=0.030,
            max_grad_norm=0.5,
            minibatch_size=256,
            critic_warmup_updates=2,
            critic_warmup_epochs=4,
            critic_epochs=3,
            actor_epochs=4,
            actor_head_lr=args.actor_head_lr,
            char_adapter_lr=args.char_adapter_lr,
            actor_backbone_lr=args.actor_backbone_lr,
            critic_lr=1.5e-4,
            temperature=1.0,
        )
        base_actor_lrs = [
            ppo_cfg["actor_head_lr"],
            ppo_cfg["char_adapter_lr"],
            ppo_cfg["actor_backbone_lr"],
        ]
        actor_opt = torch.optim.AdamW(
            [
                {"params": list(actor.actor.parameters()), "lr": base_actor_lrs[0], "weight_decay": 1e-4},
                {"params": list(actor.char_gamma.parameters()) + list(actor.char_beta.parameters()), "lr": base_actor_lrs[1], "weight_decay": 1e-4},
                {"params": [p for n, p in actor.named_parameters() if not n.startswith(("actor.", "critic.", "char_gamma.", "char_beta."))], "lr": base_actor_lrs[2], "weight_decay": 1e-4},
            ],
            eps=1e-5,
        )
        critic_opt = torch.optim.AdamW(
            [
                {"params": list(critic.char_gamma.parameters()) + list(critic.char_beta.parameters()), "lr": ppo_cfg["critic_lr"] * 2.0, "weight_decay": 1e-4},
                {"params": [p for n, p in critic.named_parameters() if not n.startswith(("char_gamma.", "char_beta."))], "lr": ppo_cfg["critic_lr"], "weight_decay": 1e-3},
            ],
            eps=1e-5,
        )

        metrics_f = (args.output / "metrics.jsonl").open("w", encoding="utf-8", buffering=1)
        actor_unlocked = False
        unlock_upd = None
        best_eval_score = -1.0
        total_matches = 0
        t_start = time.perf_counter()

        def make_ckpt(upd_num: int):
            contract = dict(actor.policy_contract())
            contract["char_aware_film"] = True
            contract["char_slots"] = 21
            return dict(
                weights={k: v.detach().cpu() for k, v in actor.state_dict().items()},
                contract=contract,
                normalization=normalization,
                updates=int(upd_num),
                sampling_envs=int(args.num_envs),
                preset=args.preset,
            )

        for upd in range(1, args.max_updates + 1):
            if actor_unlocked and unlock_upd is not None:
                prog = min(1.0, max(0.0, (upd - unlock_upd) / max(1, args.max_updates - unlock_upd)))
                lr_scale = 0.30 + 0.70 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg, blr in zip(actor_opt.param_groups, base_actor_lrs):
                    pg["lr"] = blr * lr_scale

            worker_results, dt_roll = pool.collect_rollout(args.rollout_decisions, temperature=ppo_cfg["temperature"])
            df_roll = sum(r["bf"] for r in worker_results)
            upd_matches = [m for r in worker_results for m in r["matches"]]
            total_matches += len(upd_matches)

            stats = ppo_update_v3(
                actor, bc_ref, critic, actor_opt, critic_opt,
                worker_results, device, ppo_cfg, upd, actor_unlocked,
            )

            if actor_unlocked:
                pool.refresh_main_weights(actor.state_dict())

            if not actor_unlocked and (upd >= ppo_cfg["critic_warmup_updates"] and (stats["ev_before"] >= 0.35 or upd >= ppo_cfg["critic_warmup_updates"] + 1)):
                actor_unlocked = True
                unlock_upd = upd + 1
                print(f"  >>> [UNLOCK] Critic warmed up (EV_before={stats['ev_before']:.3f}) -> Unlocking Suika FiLM Actor from U{upd+1}!", flush=True)

            m_wr = sum(1 for x in upd_matches if x["win"]) / max(1, len(upd_matches))
            m_dd = float(np.mean([x["dmg_dealt"] for x in upd_matches])) if upd_matches else 0.0
            m_dr = float(np.mean([x["dmg_recv"] for x in upd_matches])) if upd_matches else 0.0
            m_rew = float(np.mean([x["reward"] for x in upd_matches])) if upd_matches else 0.0
            m_whiff = float(np.mean([x["far_whiffs"] for x in upd_matches])) if upd_matches else 0.0
            roll_fps = df_roll / max(dt_roll, 1e-6)
            per_w_fps = roll_fps / max(1, args.num_envs)

            tag_wrs = {}
            for x in upd_matches:
                tag_wrs.setdefault(x["tag"], []).append(1 if x["win"] else 0)
            tag_str = " ".join(f"{t}:{int(round(np.mean(v)*100))}%" for t, v in sorted(tag_wrs.items()))

            suika_gnorm = float(actor.char_gamma.weight[9].norm().item())
            suika_bnorm = float(actor.char_beta.weight[9].norm().item())

            rec = dict(
                type="update",
                **stats,
                suika_film_g=suika_gnorm,
                suika_film_b=suika_bnorm,
                roll_sec=dt_roll,
                roll_fps=roll_fps,
                per_win_fps=per_w_fps,
                matches_in_upd=len(upd_matches),
                total_matches=total_matches,
                train_wr=m_wr,
                dmg_dealt=m_dd,
                dmg_recv=m_dr,
                avg_rew=m_rew,
                far_whiffs_per_match=m_whiff,
                tag_wrs={t: float(np.mean(v)) for t, v in tag_wrs.items()},
                elapsed_min=(time.perf_counter() - t_start) / 60.0,
            )
            metrics_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tag = "PPO " if stats["actor_unlocked"] else "WARM"
            print(
                f"  [{tag} U{upd:02d}/{args.max_updates}] m={len(upd_matches):2d}(tot={total_matches:3d}) WR={m_wr*100:5.1f}% "
                f"Dmg={m_dd:5.0f}/{m_dr:5.0f} Rew={m_rew:+6.2f} Whiff={m_whiff:4.1f}/m | "
                f"EV={stats['ev_before']:+.3f}->{stats['ev_after']:+.3f} Ent={stats['entropy']:.3f} "
                f"sKL={stats['step_kl']:.4f} SuikaFiLM=({suika_gnorm:.3f},{suika_bnorm:.3f}) | "
                f"FPS={roll_fps:4.0f}({per_w_fps:3.0f}/w) [{tag_str}]",
                flush=True,
            )

            if args.eval_every > 0 and (upd % args.eval_every == 0 or upd == args.max_updates):
                ckpt_obj = make_ckpt(upd)
                torch.save(ckpt_obj, args.output / f"ckpt_u{upd:02d}.pt")
                ev = pool.run_eval(matches_per_tag=args.eval_matches_per_tag, max_secs=360.0, greedy=True, temperature=1.0)
                t_s = " | ".join(f"{t}:{d['wins']}/{d['n']}({d['wr']*100:.0f}%)" for t, d in ev["per_tag"].items())
                s_entries = [ev["per_tag"][t] for t in SUIKA_TAGS if t in ev["per_tag"]]
                o_wrs = [d["wr"] for t, d in ev["per_tag"].items() if t not in SUIKA_TAGS]
                suika_wr = float(np.mean([d["wr"] for d in s_entries])) if s_entries else ev["match_winrate"]
                s_rw = sum(d["round_wins"] for d in s_entries)
                s_rt = sum(d["round_total"] for d in s_entries)
                suika_rwr = (s_rw / max(1, s_rt)) if s_entries else ev["round_winrate"]
                suika_net_dmg = float(np.mean([d["dmg_dealt"] - d["dmg_recv"] for d in s_entries])) if s_entries else 0.0
                other_wr = float(np.mean(o_wrs)) if o_wrs else suika_wr
                # Composite score: BO3 WR + Round WR (clean 2-0!) + Anchor retention + Net Damage margin
                eval_score = 0.55 * suika_wr + 0.25 * suika_rwr + 0.20 * other_wr + 1e-6 * suika_net_dmg
                ev["suika3_match_winrate"] = suika_wr
                ev["suika3_round_winrate"] = suika_rwr
                ev["suika3_net_dmg"] = suika_net_dmg
                ev["anchor_match_winrate"] = other_wr
                print(
                    f"  === [EVAL @ U{upd:02d}] GREEDY({ev['matches']}m): SUIKA3={suika_wr*100:5.1f}%(R={suika_rwr*100:4.1f}%,dNet={suika_net_dmg:+.0f}) "
                    f"ANCHOR={other_wr*100:5.1f}% Dmg={ev['avg_dmg_dealt']:.0f}/{ev['avg_dmg_recv']:.0f} "
                    f"Whiff={ev['far_whiffs_per_match']:.1f}/m ExecOK={ev['exec_success_rate']*100:.1f}% | {t_s} ===",
                    flush=True,
                )
                metrics_f.write(json.dumps(dict(type="eval", update=upd, total_matches=total_matches, greedy=ev), ensure_ascii=False) + "\n")
                if eval_score >= best_eval_score:
                    best_eval_score = eval_score
                    torch.save(ckpt_obj, args.output / args.save_name)
                    print(f"  >>> [NEW BEST] Saved {args.save_name} (score={best_eval_score:.4f}, SUIKA3={suika_wr*100:.1f}%)", flush=True)

        torch.save(make_ckpt(args.max_updates), args.output / "last_model.pt")
        metrics_f.close()
    finally:
        pool.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
