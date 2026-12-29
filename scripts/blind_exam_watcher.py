"""
Layer 4 (`scripts/blind_exam_watcher.py`): Decoupled asynchronous external blind-exam daemon.

Runs completely in parallel with `scripts/run_suika_league.py` without blocking a single millisecond of
PPO training:
  - Uses dedicated headless worker directories & TCP ports (`worker16..17`, ports `17336..17337` by default),
    physically isolated from the league training workers (`worker0..15`, ports `17320..17335`).
  - Runs at low CPU priority (`qos="gaming"`, `torch.set_num_threads(2)`, CPU only) and evaluates the V-Next
    candidate via pure-C++ AVX2 `VNextFastInfer.dll` when available so it never contends for GPU or high-priority
    training cores.
  - 按 league_state.json 中的系列前缀筛选冻结 Main，默认每 5 代盲测一次，
    using symmetric paired `1P + 2P` BO3 matches (`--pairs 4` -> 8 BO3 by default), deduplicates against
    `<out>/blind_exam_log.jsonl`, atomically updates `<out>/blind_exam_summary.json`, and exits cleanly when
    `<out>/STOP` appears (or immediately after pending exams with `--once`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from suika_vnext.config import SuikaVNextConfig
from suika_vnext.controller import MacroExecutorVNext, should_interrupt_vnext
from suika_vnext.data.types import ensure_soku_ref_path
from suika_vnext.fast_infer import VNextActionOut, VNextFastInferLib, is_cfg_compatible_with_fast_infer, pack_vnext_weights
from suika_vnext.model import SuikaPolicyVNext
from suika_vnext.rl.decks import draw_suika_deck
from suika_vnext.rl.evaluation import Behavior, PairedResults
from suika_vnext.rl.headless_env import (
    DEFAULT_RL_BASE_PORT,
    DEFAULT_WORKERS_ROOT,
    HeadlessSuikaMirrorEnv,
    SideObs,
    YidharV13SuikaRival,
)
from suika_vnext.rl.league import wilson_lower_bound
from suika_vnext.session import LiveAgentSession
from suika_vnext.training.checkpoint import load_bc_checkpoint

DEFAULT_YIDHAR_B88 = Path(os.environ.get("SOKU_BLIND_OPPONENT_CKPT", Path(__file__).resolve().parents[1]/"external/yidhar_b88.pt"))
_MAIN_SNAP_RE = re.compile(r"^main_([a-z])(\d+)\.pt$")


def discover_exam_candidates(
    pool_dir: Path,
    *,
    every_gens: int = 5,
    completed_ids: Optional[set[str]] = None,
    only_latest: bool = False,
) -> List[Tuple[int, str, Path]]:
    """
    只考当前系列，按系列内编号计算间隔，避免新档重考继承来的旧 Main。
    """
    if not pool_dir.is_dir():
        return []
    done = completed_ids or set()
    state_path = pool_dir.parent/"league_state.json"
    prefix = (json.loads(state_path.read_text(encoding="utf-8-sig")).get("agent_prefix","g")
              if state_path.is_file() else "g")
    step = max(1, int(every_gens))
    found: List[Tuple[int, str, Path]] = []
    for p in pool_dir.iterdir():
        if not p.is_file():
            continue
        m = _MAIN_SNAP_RE.match(p.name)
        if not m or m[1] != prefix:
            continue
        gen = int(m[2])
        if (gen % step) != 0:
            continue
        aid = p.stem
        if aid in done:
            continue
        found.append((gen, aid, p))
    found.sort(key=lambda x: x[0])
    if only_latest and len(found) > 1:
        return [found[-1]]
    return found


def load_completed_exam_ids(log_path: Path, opp_id: str) -> set[str]:
    done: set[str] = set()
    if not log_path.is_file():
        return done
    for line in log_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("opp_id") == opp_id and rec.get("cand_id"):
            done.add(str(rec["cand_id"]))
    return done


class _CppVNextSeat:
    """Fast pure-C++ AVX2 seat controller using a shared packed weights buffer."""

    def __init__(
        self,
        lib: VNextFastInferLib,
        weights_arr: np.ndarray,
        *,
        seed: int,
        temps: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        charge_thresh: float = 0.55,
    ) -> None:
        self.lib = lib
        self._w_arr = weights_arr
        self._w_ptr = int(weights_arr.ctypes.data)
        self.temps = temps
        self.charge_thresh = float(charge_thresh)
        self._st = lib.create_state(seed=seed)
        self.ex = MacroExecutorVNext()
        self._act = VNextActionOut()
        self._prev_view: Any = None

    def reset_match(self) -> None:
        self.lib.reset_match(self._st)
        self.ex.clear()
        self._prev_view = None

    def reset_round(self) -> None:
        self.lib.reset_round(self._st)
        self.ex.clear()
        self._prev_view = None

    def step_obs(self, obs: SideObs) -> Tuple[int, int, int]:
        if obs.is_new_match:
            self.reset_match()
        elif obs.is_new_round:
            self.reset_round()
        cv = obs.fair_view
        if cv is not None:
            reflex = bool(should_interrupt_vnext(self._prev_view, cv, obs.side))
            self._prev_view = cv
        else:
            reflex = False
        self.ex.maybe_interrupt(reflex)

        skip_inactive = not bool(obs.active_battle)
        need_action = (not skip_inactive) and (not self.ex.is_busy)
        c_btn = (
            self.ex.active_charge_button(obs.action_id, sequence=obs.sequence, pose=obs.pose, inflight_delay=obs.k_delay)
            if (need_action and self.charge_thresh <= 1.0)
            else -1
        )
        t_act, t_btn, t_int, t_hld = self.temps
        self.lib.step_and_act(
            self._w_ptr,
            self._st,
            obs.x_step,
            skip_action=(not need_action),
            compute_log_prob=False,
            greedy=False,
            charge_lock_btn=c_btn,
            temperature=t_act,
            btn_temp=t_btn,
            intent_temp=t_int,
            hold_temp=t_hld,
            charge_continue_threshold=self.charge_thresh,
            out_action=self._act,
        )
        if need_action:
            return self.ex.tick(
                int(self._act.intent),
                int(self._act.eff_dir),
                int(self._act.buttons_mask),
                int(self._act.trig),
                int(self._act.hold),
                face=obs.face,
            )
        if skip_inactive:
            return (0, 0, 0)
        return self.ex.tick(0, 0, 0, 0, 0, face=obs.face)

    def close(self) -> None:
        st = self._st
        self._st = 0
        if st:
            with contextlib.suppress(Exception):
                self.lib.destroy_state(st)


class _PyTorchVNextSeat:
    """Fallback CPU PyTorch seat controller when `VNextFastInfer.dll` is unavailable."""

    def __init__(
        self,
        net: SuikaPolicyVNext,
        *,
        temps: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        charge_thresh: float = 0.55,
    ) -> None:
        t_act, t_btn, t_int, t_hld = temps
        self.sess = LiveAgentSession(
            net,
            device=torch.device("cpu"),
            greedy=False,
            temperature=t_act,
            btn_temp=t_btn,
            intent_temp=t_int,
            hold_temp=t_hld,
            charge_continue_threshold=float(charge_thresh),
            in_place_cache=False,
            use_autocast_bf16=False,
        )

    def step_obs(self, obs: SideObs) -> Tuple[int, int, int]:
        if obs.is_new_match:
            self.sess.reset_match()
        elif obs.is_new_round:
            self.sess.reset_round()
        if not obs.active_battle:
            self.sess.step_frame(
                obs.x_step,
                face=obs.face,
                action_id=obs.action_id,
                sequence=obs.sequence,
                pose=obs.pose,
                inflight_delay=obs.k_delay,
                cur_view=obs.fair_view,
                side=obs.side,
            )
            return (0, 0, 0)
        tk = self.sess.step_frame(
            obs.x_step,
            face=obs.face,
            action_id=obs.action_id,
            sequence=obs.sequence,
            pose=obs.pose,
            inflight_delay=obs.k_delay,
            cur_view=obs.fair_view,
            side=obs.side,
        )
        return (tk.kx, tk.ky, tk.buttons_mask)

    def close(self) -> None:
        pass


class _EvalWorkerSlot:
    """Owns one isolated `HeadlessSuikaMirrorEnv(worker_id=wid, qos='gaming')` and an opponent controller."""

    def __init__(
        self,
        worker_id: int,
        *,
        workers_root: Path,
        base_port: int,
        opp_ckpt: Path,
        opp_kind: str,
        seed: int,
        existing_env: Optional[HeadlessSuikaMirrorEnv] = None,
    ) -> None:
        self.worker_id = int(worker_id)
        self.env = existing_env if existing_env is not None else HeadlessSuikaMirrorEnv(
            worker_id=self.worker_id,
            workers_root=workers_root,
            base_port=base_port,
            qos="gaming",
            seed=seed,
        )
        self.opp_kind = str(opp_kind)
        self.opp_ckpt = opp_ckpt
        self._opp_yidhar: Optional[YidharV13SuikaRival] = None
        self._opp_vnext_arr: Optional[np.ndarray] = None
        self._opp_vnext_net: Optional[SuikaPolicyVNext] = None
        if self.opp_kind == "yidhar_v13":
            self._opp_yidhar = YidharV13SuikaRival(opp_ckpt, temperature=1.0, greedy=False)
        else:
            pkg = load_bc_checkpoint(opp_ckpt, map_location="cpu")
            cfg = SuikaVNextConfig(**pkg["model_cfg"])
            net = SuikaPolicyVNext(cfg).eval()
            net.load_state_dict(pkg["model"], strict=True)
            if VNextFastInferLib.is_available() and is_cfg_compatible_with_fast_infer(cfg):
                lib = VNextFastInferLib.get()
                buf = pack_vnext_weights(net, version=1, expected_size=lib.weights_size)
                self._opp_vnext_arr = np.frombuffer(buf, dtype=np.uint8).copy()
            else:
                self._opp_vnext_net = net

    def _make_opp_seat(self, seed: int) -> Any:
        if self.opp_kind == "yidhar_v13":
            assert self._opp_yidhar is not None
            self._opp_yidhar.reset_match()
            return self._opp_yidhar
        if self._opp_vnext_arr is not None:
            return _CppVNextSeat(VNextFastInferLib.get(), self._opp_vnext_arr, seed=seed)
        assert self._opp_vnext_net is not None
        return _PyTorchVNextSeat(self._opp_vnext_net)

    def play_bo3(
        self,
        cand_seat: Any,
        *,
        cand_side: int,
        p1_deck: Sequence[int],
        p2_deck: Sequence[int],
        delay_range: Tuple[int, int] = (4, 2),
        k_delay: int = 0,
        max_round_frames: int = 18000,
        seed: int = 2026,
    ) -> Dict[str, Any]:
        opp_seat = self._make_opp_seat(seed=seed ^ 0x55AA55AA)
        seats = [cand_seat, opp_seat] if cand_side == 0 else [opp_seat, cand_seat]
        try:
            obs = self.env.reset(
                p1_delay_range=delay_range,
                p2_delay_range=delay_range,
                k_delays=(k_delay, k_delay), max_round_frames=max_round_frames,
                p1_deck=p1_deck,
                p2_deck=p2_deck,
            )
            hp_dealt = [0, 0]
            frames = 0
            behavior = Behavior()
            while True:
                c0 = seats[0].step_obs(obs[0])
                c1 = seats[1].step_obs(obs[1])
                out = self.env.step(c0, c1, frame_timeout_s=20.0)
                behavior.step(obs, (c0, c1), out)
                hp_dealt[0] += int(out.events[0].dealt)
                hp_dealt[1] += int(out.events[1].dealt)
                frames += 1
                if out.match_done:
                    return dict(p1_wins=out.p1_wins, p2_wins=out.p2_wins, hp_dealt=hp_dealt,
                                frames=frames, truncated=out.truncated, voided=out.voided,
                                behavior=behavior.export())
                obs = out.obs
        finally:
            if opp_seat is not self._opp_yidhar and hasattr(opp_seat, "close"):
                opp_seat.close()

    def close(self) -> None:
        self.env.close()


def run_symmetric_blind_exam(
    slots: Sequence[_EvalWorkerSlot],
    *,
    cand_id: str,
    cand_ckpt: Path,
    opp_id: str,
    n_pairs: int = 4,
    seed: int = 2026,
    max_job_retries: int = 2,
    skill_variant_mix_prob: float = 0.0,
    delay_range: Tuple[int, int] = (4, 2),
    k_delay: int = 0,
    max_round_frames: int = 18000,
) -> Dict[str, Any]:
    """Run `2 * n_pairs` symmetric 1P/2P BO3 matches concurrently across `slots`."""
    t0 = time.perf_counter()
    pkg = load_bc_checkpoint(cand_ckpt, map_location="cpu")
    cfg = SuikaVNextConfig(**pkg["model_cfg"])
    net = SuikaPolicyVNext(cfg).eval()
    net.load_state_dict(pkg["model"], strict=True)
    is_ppo_ckpt = pkg.get("algorithm") == "suika_vnext_ppo"
    tcfg = pkg.get("train_cfg") or {}
    cand_charge_thresh = (
        2.0
        if (is_ppo_ckpt and not bool(tcfg.get("enable_charge_hysteresis", False)))
        else (float(tcfg.get("charge_continue_threshold", 0.55)) if is_ppo_ckpt else 0.55)
    )

    use_cpp = VNextFastInferLib.is_available() and is_cfg_compatible_with_fast_infer(cfg)
    cand_w_arr: Optional[np.ndarray] = None
    if use_cpp:
        lib = VNextFastInferLib.get()
        packed = pack_vnext_weights(net, version=1, expected_size=lib.weights_size)
        cand_w_arr = np.frombuffer(packed, dtype=np.uint8).copy()

    # 独立于进程哈希、线程完成顺序和候选代号，保证不同代使用相同的卡组抽样条件。
    rng = random.Random(int(seed))
    jobs: List[Dict[str, Any]] = []
    for p_i in range(max(1, int(n_pairs))):
        d_c = draw_suika_deck(rng, skill_variant_mix_prob=skill_variant_mix_prob)
        d_o = draw_suika_deck(rng, skill_variant_mix_prob=skill_variant_mix_prob)
        jobs.append({"pair": p_i, "cand_side": 0, "p1_deck": d_c, "p2_deck": d_o, "retries": 0})
        jobs.append({"pair": p_i, "cand_side": 1, "p1_deck": d_o, "p2_deck": d_c, "retries": 0})
    scheduled = len(jobs)

    lock = threading.Lock()
    ledger = PairedResults(scheduled, max_job_retries)

    def _worker_loop(slot_idx: int, slot: _EvalWorkerSlot) -> None:

        while True:
            with lock:
                if not jobs:
                    return
                jb = jobs.pop(0)
            s_seed = (seed * 1315423911 + jb["pair"] * 31337 + jb["retries"] * 9176) & 0xFFFFFFFFFFFFFFFF
            if cand_w_arr is not None:
                c_seat: Any = _CppVNextSeat(
                    VNextFastInferLib.get(), cand_w_arr, seed=s_seed, charge_thresh=cand_charge_thresh
                )
            else:
                c_seat = _PyTorchVNextSeat(net, charge_thresh=cand_charge_thresh)
            try:
                res = slot.play_bo3(
                    c_seat,
                    cand_side=int(jb["cand_side"]),
                    p1_deck=jb["p1_deck"],
                    p2_deck=jb["p2_deck"],
                    seed=int(s_seed & 0x7FFFFFFF),
                    delay_range=delay_range, k_delay=k_delay, max_round_frames=max_round_frames,
                )
                with lock:
                    if ledger.finish(jb, res):
                        jobs.insert(0, jb)
            except Exception as exc:  # noqa: BLE001
                with contextlib.suppress(Exception):
                    slot.env._close_active_game()
                with lock:
                    retry = ledger.finish(jb, error=repr(exc))
                    print(
                        f"[BLIND-EXAM-RETRY] worker{slot.worker_id} {cand_id} pair={jb['pair']} "
                        f"side={jb['cand_side']}: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if retry:
                        jobs.insert(0, jb)
            finally:
                c_seat.close()

    with ThreadPoolExecutor(max_workers=len(slots)) as ex:
        futs = [ex.submit(_worker_loop, idx, sl) for idx, sl in enumerate(slots)]
        for f in futs:
            f.result()

    elapsed_s = time.perf_counter() - t0
    stats = ledger.summary()
    # 跨代对比的飞行率只计完整换边配对，不能把失败重试的帧混入分母。
    combat = [row["behavior"]["combat"][side] for pair in ledger.valid.values() if len(pair) == 2
              for side, row in pair.items() if "combat" in row["behavior"]]
    active = sum(c.get("frames", 0) for c in combat)
    stats["flight_rate"] = (round(sum(c.get("flight_frames", 0) for c in combat)/active, 6)
                            if active else None)

    return {
        "ts": round(time.time(), 3),
        "cand_id": cand_id,
        "cand_ckpt": str(cand_ckpt.resolve()),
        "cand_step": int(pkg.get("step", 0)),
        "opp_id": opp_id,
        **stats,
        "seed": seed, "delay_range": delay_range, "k_delay": k_delay,
        "skill_variant_mix_prob": skill_variant_mix_prob, "round_limit": max_round_frames,
        "wilson_lb95": round(wilson_lower_bound(stats["wins"], stats["matches"]), 4),
        "elapsed_s": round(elapsed_s, 1),
        "backend": "cpp_avx2" if use_cpp else "pytorch_cpu",
    }


def _atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Decoupled background blind-exam watcher for Suika Mirror League")
    p.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "league_suika_mirror_v1"), help="League run directory")
    p.add_argument("--opp-ckpt", default=str(DEFAULT_YIDHAR_B88), help="Read-only external benchmark checkpoint")
    p.add_argument("--opp-kind", choices=("yidhar_v13", "vnext"), default="yidhar_v13")
    p.add_argument("--opp-id", default="yidhar_b88_suika")
    p.add_argument("--every-gens", type=int, default=5, help="按当前系列编号每隔 N 代盲测一次，默认 5 代")
    p.add_argument("--pairs", type=int, default=4, help="换边配对数，4 对为 8 场，8 对为 16 场")
    p.add_argument("--benchmark", nargs=3, action="append", metavar=("ID", "KIND", "CKPT"),
                   help="额外只读基准，支持重复指定，使用同一组隔离槽位顺序运行")
    p.add_argument("--skill-variant-mix-prob", type=float, default=0.0)
    p.add_argument("--delay-range", type=int, nargs=2, default=(4, 2))
    p.add_argument("--k-delay", type=int, choices=range(5), default=0)
    p.add_argument("--eval-round-frames", type=int, default=18000)
    p.add_argument("--workers", type=int, default=2, help="Dedicated low-priority headless eval workers")
    p.add_argument(
        "--worker-id-start",
        type=int,
        default=16,
        help="First worker ID (default: 16 -> worker16..17 on ports 17336..17337, isolated from training worker0..15)",
    )
    p.add_argument("--workers-root", default=str(DEFAULT_WORKERS_ROOT))
    p.add_argument("--base-port", type=int, default=DEFAULT_RL_BASE_PORT)
    p.add_argument("--poll-seconds", type=float, default=30.0)
    p.add_argument("--only-latest", action="store_true", help="If multiple unexamined snapshots exist, only examine the latest")
    p.add_argument("--once", action="store_true", help="Run pending exams once and exit")
    p.add_argument("--seed", type=int, default=20260)
    return p


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()

    # Keep CPU footprint tiny so the main 16-worker PPO league never notices this watcher
    torch.set_num_threads(2)
    ensure_soku_ref_path()

    out_dir = Path(args.out)
    pool_dir = out_dir / "pool"
    stop_file = out_dir / "STOP"
    log_path = out_dir / "blind_exam_log.jsonl"
    summary_path = out_dir / "blind_exam_summary.json"
    benchmarks = [(args.opp_id, args.opp_kind, args.opp_ckpt), *(args.benchmark or [])]
    if len({row[0] for row in benchmarks}) != len(benchmarks):
        raise ValueError("Duplicate benchmark ID")
    if args.pairs <= 0 or min(args.delay_range) < 0 or not 0 <= args.skill_variant_mix_prob <= 1:
        raise ValueError("Invalid blind exam configuration")
    for _, kind, path in benchmarks:
        if kind not in ("yidhar_v13", "vnext") or not Path(path).is_file():
            raise ValueError(f"Set SOKU_BLIND_OPPONENT_CKPT or --opp-ckpt. Invalid benchmark {kind}: {path}")

    if (out_dir/".lineage-repair-pending.json").exists():
        raise RuntimeError("离线修复尚未完成，禁止启动盲测")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "blind_exam_watcher.pid").write_text(str(os.getpid()), encoding="utf-8")

    w_ids = [int(args.worker_id_start) + i for i in range(max(1, int(args.workers)))]
    print(
        f"[BLIND-WATCHER] out={out_dir} opp={args.opp_id} ({args.opp_kind}) | "
        f"every_gens={args.every_gens} pairs={args.pairs} ({2 * args.pairs} BO3) | "
        f"isolated workers={w_ids} ports={[int(args.base_port) + w for w in w_ids]}",
        flush=True,
    )

    slots: List[_EvalWorkerSlot] = []
    history: List[Dict[str, Any]] = []
    if log_path.is_file():
        for ln in log_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if ln.strip():
                with contextlib.suppress(json.JSONDecodeError):
                    history.append(json.loads(ln))
    while not stop_file.is_file():
        for opp_id, kind, path in benchmarks:
            if stop_file.is_file():
                break
            done_ids = load_completed_exam_ids(log_path, str(opp_id))
            pending = discover_exam_candidates(
                pool_dir,
                every_gens=int(args.every_gens),
                completed_ids=done_ids,
                only_latest=bool(args.only_latest),
            )
            if not pending:
                continue
            slots = []
            try:
                for wid in w_ids:
                    slots.append(
                        _EvalWorkerSlot(
                            wid,
                            workers_root=Path(args.workers_root),
                            base_port=int(args.base_port),
                            opp_ckpt=Path(path),
                            opp_kind=str(kind),
                            seed=int(args.seed) + wid * 131,
                        )
                    )
                for gen, aid, ckpt_p in pending:
                    if stop_file.is_file():
                        break
                    print(
                        f"[BLIND-WATCHER] Starting exam gen={gen:02d} {aid} vs {opp_id} ({2 * args.pairs} BO3)...",
                        flush=True,
                    )
                    rec = run_symmetric_blind_exam(
                        slots,
                        cand_id=aid,
                        cand_ckpt=ckpt_p,
                        opp_id=str(opp_id),
                        n_pairs=int(args.pairs),
                        seed=int(args.seed), skill_variant_mix_prob=args.skill_variant_mix_prob,
                        k_delay=args.k_delay, delay_range=tuple(args.delay_range),
                        max_round_frames=args.eval_round_frames,
                    )
                    rec["gen"] = gen
                    with open(log_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    history.append(rec)
                    _atomic_write_json(
                        summary_path,
                        {
                            "opp_id": str(opp_id),
                            "every_gens": int(args.every_gens),
                            "pairs": int(args.pairs),
                            "updated_ts": round(time.time(), 3),
                            "exams": history,
                        },
                    )
                    print(
                        f"[BLIND-WATCHER] {aid} vs {opp_id}: WR={rec['sym_win_rate']:.1%} "
                        f"({rec['wins']}/{rec['matches']}, Wilson95-LB={rec['wilson_lb95']:.1%}) "
                        f"1P={rec['p1_win_rate']:.0%} 2P={rec['p2_win_rate']:.0%} "
                        f"rounds={rec['round_score']} dHP={rec['mean_hp_diff']:+.0f} "
                        f"trunc={rec['trunc_rate']:.1%} voided={rec['voided']} "
                        f"time={rec['elapsed_s']:.1f}s ({rec['backend']})",
                        flush=True,
                    )
            finally:
                for sl in slots:
                    with contextlib.suppress(Exception):
                        sl.close()
        if args.once:
            break
        time.sleep(max(1.0, float(args.poll_seconds)))
    if stop_file.is_file():
        print("[BLIND-WATCHER] STOP file detected -> exiting cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
