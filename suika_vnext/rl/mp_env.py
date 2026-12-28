"""
Layer 3 (`suika_vnext.rl.mp_env`): Zero-PyTorch Multi-Process Double-Buffered SharedMemory Wrapper
& Autonomous Pure-C++ AVX2 Rollout Worker around `HeadlessSuikaMirrorEnv`.

Two zero-Torch execution modes inside the same lightweight subprocess (`~45 MB` base RAM, ZERO PyTorch/ROCm):
  1. **Step-by-step Mode (`send_step` / `recv_step`)**:
     Ping-pong 2-slot SharedMemory (`56 KB`/worker) for fallback PyTorch rollout or Yidhar v13 blind exams.
  2. **Autonomous Pure-C++ AVX2 Rollout Mode (`send_cpp_rollout` / `recv_cpp_rollout` + `send_cpp_eval_bo3`)**:
     Loads `VNextFastInfer.dll` (~30 KB, 0 PyTorch!) and maps the trainer's L3-shared read-only weight
     SharedMemories (`~10.46 MB` each). Each worker autonomously executes an ENTIRE `T_roll = 1024`-frame
     rollout (both 1P & 2P inference + `MacroExecutorVNext` + `should_interrupt_vnext` + `th123.exe` +
     `LiveFeatureBuilderVNext` + natural BO3 respawns) across all CPU cores with ZERO per-frame IPC and
     ZERO pickle copies (writing learner transitions & pre-chunk snapshots straight into a per-worker
     rollout SharedMemory buffer!).
"""
from __future__ import annotations

import contextlib
import multiprocessing as mp
from multiprocessing.connection import Connection
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import DEFAULT_EXTRA_DIM, DEFAULT_GROUP_DIMS, MAX_ENEMY_OBJS, MAX_OWN_OBJS
from ..controller import MacroExecutorVNext, should_interrupt_vnext
from ..data.types import ensure_soku_ref_path
from ..fast_infer import VNextActionOut, VNextFastInferLib
from .headless_env import (
    DEFAULT_RL_BASE_PORT,
    DEFAULT_WORKERS_ROOT,
    HeadlessSuikaMirrorEnv,
    MirrorStepOutcome,
    SideObs,
)
from .rewards import CombatFrameEvent

# Canonical 15-key layout matching `suika_vnext.session.LIVE_INPUT_KEYS` (kept 0-Torch here!)
_SHM_KEY_SPECS: Tuple[Tuple[str, Tuple[int, ...], np.dtype], ...] = (
    ("self", (1, DEFAULT_GROUP_DIMS["self"]), np.dtype(np.float32)),
    ("opp", (1, DEFAULT_GROUP_DIMS["opp"]), np.dtype(np.float32)),
    ("rel", (1, DEFAULT_GROUP_DIMS["rel"]), np.dtype(np.float32)),
    ("card", (1, DEFAULT_GROUP_DIMS["card"]), np.dtype(np.float32)),
    ("weather", (1, DEFAULT_GROUP_DIMS["weather"]), np.dtype(np.float32)),
    ("ids", (1, 4), np.dtype(np.int64)),
    ("card_idx", (1, 10), np.dtype(np.int64)),
    ("weather_ids", (1, 2), np.dtype(np.int64)),
    ("obj_e", (1, MAX_ENEMY_OBJS, DEFAULT_GROUP_DIMS["obj"]), np.dtype(np.float32)),
    ("obj_e_act", (1, MAX_ENEMY_OBJS), np.dtype(np.int64)),
    ("obj_e_mask", (1, MAX_ENEMY_OBJS), np.dtype(np.bool_)),
    ("obj_b", (1, MAX_OWN_OBJS, DEFAULT_GROUP_DIMS["obj"]), np.dtype(np.float32)),
    ("obj_b_act", (1, MAX_OWN_OBJS), np.dtype(np.int64)),
    ("obj_b_mask", (1, MAX_OWN_OBJS), np.dtype(np.bool_)),
    ("extra", (1, DEFAULT_EXTRA_DIM), np.dtype(np.float32)),
)

from .evaluation import Behavior
from .combat_diagnostics import CombatDiagnostics, fighter_info

_D_MODEL = 256
_LOCAL_HEADS = 4
_LOCAL_WIN = 64
_LOCAL_HD = 64


def _compute_shm_layout() -> Tuple[int, List[Tuple[str, Tuple[int, ...], np.dtype, int]]]:
    """Compute 8-byte aligned offsets for one `(side 0, side 1)` frame; double-buffered across 2 slots."""
    entries: List[Tuple[str, Tuple[int, ...], np.dtype, int]] = []
    off = 0
    for key, shape, dt in _SHM_KEY_SPECS:
        nbytes = int(np.prod(shape)) * dt.itemsize
        off = (off + 7) & ~7
        entries.append((key, shape, dt, off))
        off += nbytes
    side_stride = (off + 63) & ~63
    return side_stride, entries


_SIDE_STRIDE, _LAYOUT_ENTRIES = _compute_shm_layout()
_SLOT_STRIDE = 2 * _SIDE_STRIDE
_TOTAL_SHM_BYTES = 2 * _SLOT_STRIDE  # 2 alternating slots (ping-pong) x 2 sides


def _bind_shm_views(
    buf: memoryview,
) -> Tuple[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]], Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]]:
    """Return `views[slot][side][key]` zero-copy NumPy views into the ping-pong SharedMemory buffer."""
    slots: List[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = []
    for slot in (0, 1):
        sides: List[Dict[str, np.ndarray]] = []
        for side in (0, 1):
            base = slot * _SLOT_STRIDE + side * _SIDE_STRIDE
            d: Dict[str, np.ndarray] = {}
            for key, shape, dt, rel_off in _LAYOUT_ENTRIES:
                d[key] = np.ndarray(shape, dtype=dt, buffer=buf, offset=base + rel_off)
            sides.append(d)
        slots.append((sides[0], sides[1]))
    return (slots[0], slots[1])


# ------------------------------------------------------------------
# Zero-Copy Per-Worker Rollout SharedMemory Layout (for C++ Rollout)
# ------------------------------------------------------------------

def compute_rollout_shm_layout(
    n_streams: int, T_roll: int, chunk_len: int
) -> Tuple[int, int, List[Tuple[str, Tuple[int, ...], np.dtype, int]]]:
    """Compute 64-byte aligned rollout SharedMemory layout for `[n_streams]` learner trajectories."""
    K_c = int(T_roll) // int(chunk_len)
    specs: List[Tuple[str, Tuple[int, ...], np.dtype]] = []
    # 15 input tensors [T_roll, ...]
    for key, shape1, dt in _SHM_KEY_SPECS:
        specs.append((f"x_{key}", (T_roll, *shape1[1:]), dt))
    # 15 tail bootstrap input tensors [1, ...]
    for key, shape1, dt in _SHM_KEY_SPECS:
        specs.append((f"tail_x_{key}", shape1, dt))
    # Pre-chunk recurrent state snapshots [K_c, ...]
    specs.extend(
        [
            ("chunk_h", (K_c, _D_MODEL), np.dtype(np.float32)),
            ("chunk_k", (K_c, _LOCAL_HEADS, _LOCAL_WIN, _LOCAL_HD), np.dtype(np.float32)),
            ("chunk_v", (K_c, _LOCAL_HEADS, _LOCAL_WIN, _LOCAL_HD), np.dtype(np.float32)),
            ("chunk_valid", (K_c, _LOCAL_WIN), np.dtype(np.uint8)),
            ("chunk_step", (K_c,), np.dtype(np.int64)),
            # Tail bootstrap recurrent state snapshot
            ("tail_h", (_D_MODEL,), np.dtype(np.float32)),
            ("tail_k", (_LOCAL_HEADS, _LOCAL_WIN, _LOCAL_HD), np.dtype(np.float32)),
            ("tail_v", (_LOCAL_HEADS, _LOCAL_WIN, _LOCAL_HD), np.dtype(np.float32)),
            ("tail_valid", (_LOCAL_WIN,), np.dtype(np.uint8)),
            ("tail_step", (1,), np.dtype(np.int64)),
            # Per-frame RL transition fields [T_roll, ...]
            ("reset_mask", (T_roll,), np.dtype(np.bool_)),
            ("round_reset_mask", (T_roll,), np.dtype(np.bool_)),
            ("round_done", (T_roll,), np.dtype(np.bool_)),
            ("active_frame", (T_roll,), np.dtype(np.bool_)),
            ("active_decision", (T_roll,), np.dtype(np.bool_)),
            ("defense_threat", (T_roll,), np.dtype(np.bool_)),
            ("rewards", (T_roll,), np.dtype(np.float32)),
            ("intent", (T_roll,), np.dtype(np.int64)),
            ("direction", (T_roll,), np.dtype(np.int64)),
            ("buttons", (T_roll, 6), np.dtype(np.float32)),
            ("trig", (T_roll,), np.dtype(np.int64)),
            ("hold", (T_roll,), np.dtype(np.int64)),
            ("charge_lock_btn", (T_roll,), np.dtype(np.int64)),
            ("old_log_prob", (T_roll,), np.dtype(np.float32)),
        ]
    )
    entries: List[Tuple[str, Tuple[int, ...], np.dtype, int]] = []
    off = 0
    for name, shape, dt in specs:
        nbytes = int(np.prod(shape)) * dt.itemsize
        off = (off + 7) & ~7
        entries.append((name, shape, dt, off))
        off += nbytes
    stream_stride = (off + 63) & ~63
    total_bytes = int(n_streams) * stream_stride
    return total_bytes, stream_stride, entries


def bind_rollout_shm_views(
    buf: memoryview, n_streams: int, T_roll: int, chunk_len: int
) -> List[Dict[str, np.ndarray]]:
    """Return `views[stream_slot][field_name]` zero-copy NumPy views into a rollout SharedMemory."""
    _, stream_stride, entries = compute_rollout_shm_layout(n_streams, T_roll, chunk_len)
    out: List[Dict[str, np.ndarray]] = []
    for s in range(int(n_streams)):
        base = s * stream_stride
        d: Dict[str, np.ndarray] = {}
        for name, shape, dt, rel_off in entries:
            d[name] = np.ndarray(shape, dtype=dt, buffer=buf, offset=base + rel_off)
        out.append(d)
    return out


def _pack_side_meta(obs: SideObs, reflex: bool, include_raw: bool) -> Tuple[Any, ...]:
    return (
        obs.side,
        obs.face,
        obs.action_id,
        obs.sequence,
        obs.pose,
        obs.hp,
        obs.spirit,
        obs.lag,
        obs.lag_ready,
        obs.k_delay,
        obs.is_new_match,
        obs.is_new_round,
        obs.active_battle,
        obs.defense_threat,
        bool(reflex),
        obs.fair_view if include_raw else None,
        obs.raw_frame if include_raw else None,
        obs.raw_ext if include_raw else None,
        obs.world_x,
        fighter_info(obs) if not include_raw else None,
    )


def _unpack_side_obs(meta: Tuple[Any, ...], x_view: Dict[str, np.ndarray]) -> SideObs:
    obs = SideObs(
        side=meta[0],
        x_step=x_view,
        fair_view=meta[15],
        raw_frame=meta[16],
        raw_ext=meta[17],
        face=meta[1],
        action_id=meta[2],
        sequence=meta[3],
        pose=meta[4],
        hp=meta[5],
        spirit=meta[6],
        lag=meta[7],
        lag_ready=meta[8],
        k_delay=meta[9],
        is_new_match=meta[10],
        is_new_round=meta[11],
        active_battle=meta[12],
        defense_threat=meta[13],
        reflex_override=meta[14],
        world_x=meta[18] if len(meta) > 18 else None,
    )
    if len(meta) > 19 and meta[19] is not None:
        obs.combat_info = meta[19]
    return obs


def _worker_main(conn: Connection, shm_name: str, init_kwargs: Dict[str, Any]) -> None:
    """0-Torch child process loop hosting one `HeadlessSuikaMirrorEnv` + optional pure-C++ AVX2 inference."""
    shm = SharedMemory(name=shm_name)
    views = _bind_shm_views(shm.buf)
    env: Optional[HeadlessSuikaMirrorEnv] = None
    prev_views: List[Any] = [None, None]
    need_raw = False
    cur_slot = 0

    # Lazy C++ AVX2 rollout resources (allocated ONLY when CPP_ROLLOUT / CPP_EVAL_BO3 is invoked)
    cpp_lib: Optional[VNextFastInferLib] = None
    w_shms: Dict[str, Tuple[SharedMemory, np.ndarray, int]] = {}
    roll_shm: Optional[SharedMemory] = None
    roll_shm_name: Optional[str] = None
    roll_shm_spec: Optional[Tuple[int, int, int]] = None
    roll_views: Optional[List[Dict[str, np.ndarray]]] = None

    learner_states: List[int] = []
    learner_execs: List[MacroExecutorVNext] = []
    rival_state: int = 0
    rival_exec: Optional[MacroExecutorVNext] = None
    cpp_cur_obs: Optional[Tuple[SideObs, SideObs]] = None
    cpp_cur_asg: Optional[Dict[str, Any]] = None
    cpp_hp_dealt: List[int] = [0, 0]
    cpp_combat = CombatDiagnostics()
    act_scratch = VNextActionOut()
    wid = int(init_kwargs.get("worker_id", 0))
    base_seed = int(init_kwargs.get("seed", 2026))

    def _ensure_cpp_ready() -> VNextFastInferLib:
        nonlocal cpp_lib, learner_states, learner_execs, rival_state, rival_exec
        if cpp_lib is None:
            cpp_lib = VNextFastInferLib.get()
            s_base = ((base_seed + 1) * 1000003 + (wid + 1) * 9176) & 0xFFFFFFFFFFFFFFFF
            learner_states = [cpp_lib.create_state(s_base ^ 0xA5A5A5A511111111), cpp_lib.create_state(s_base ^ 0x5A5A5A5A22222222)]
            learner_execs = [MacroExecutorVNext(), MacroExecutorVNext()]
            rival_state = cpp_lib.create_state(s_base ^ 0x3C3C3C3C33333333)
            rival_exec = MacroExecutorVNext()
        return cpp_lib

    def _get_weight_ptr(name: str) -> int:
        ent = w_shms.get(name)
        if ent is not None:
            return ent[2]
        wshm = SharedMemory(name=name)
        arr = np.ndarray((wshm.size,), dtype=np.uint8, buffer=wshm.buf)
        ptr = int(arr.ctypes.data)
        w_shms[name] = (wshm, arr, ptr)
        return ptr

    def _retain_weights(keep: set[str]) -> None:
        # 仅在任务边界关闭本进程的映射。共享内存的名称和生命周期由主进程管理。
        for name in w_shms.keys() - keep:
            w_shms.pop(name)[0].close()

    def _close_roll_shm() -> None:
        nonlocal roll_shm, roll_shm_name, roll_shm_spec, roll_views
        roll_views = None
        roll_shm_name = None
        roll_shm_spec = None
        if roll_shm is not None:
            with contextlib.suppress(Exception):
                roll_shm.close()
            roll_shm = None

    def _ensure_roll_views(name: str, n_streams: int, T_roll: int, chunk_len: int) -> List[Dict[str, np.ndarray]]:
        nonlocal roll_shm, roll_shm_name, roll_shm_spec, roll_views
        spec = (int(n_streams), int(T_roll), int(chunk_len))
        if roll_shm_name != name or roll_shm_spec != spec or roll_views is None:
            _close_roll_shm()
            roll_shm = SharedMemory(name=name)
            roll_views = bind_rollout_shm_views(roll_shm.buf, *spec)
            roll_shm_name = name
            roll_shm_spec = spec
        return roll_views

    def _reset_env_with_retry(asg: Dict[str, Any], n_try: int) -> Tuple[SideObs, SideObs]:
        assert env is not None
        last_exc: Optional[Exception] = None
        for attempt in range(max(1, int(n_try))):
            try:
                k_d = int(asg["k_delay"])
                return env.reset(
                    p1_delay_range=tuple(asg["p1_delay_range"]),
                    p2_delay_range=tuple(asg["p2_delay_range"]),
                    k_delays=(k_d, k_d),
                    p1_deck=asg.get("p1_deck"),
                    p2_deck=asg.get("p2_deck"),
                    max_round_frames=asg.get("max_round_frames"),
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                with contextlib.suppress(Exception):
                    env._close_active_game()
                time.sleep(min(15.0, 1.5 ** attempt))
        raise RuntimeError(f"worker{wid} failed to boot th123 after {n_try} attempts") from last_exc

    def _cpp_step_seat(
        lib: VNextFastInferLib,
        w_ptr: int,
        st_ptr: int,
        ex: MacroExecutorVNext,
        obs: SideObs,
        side_idx: int,
        *,
        compute_lp: bool,
        greedy: bool,
        temps: Tuple[float, float, float, float],
        charge_thresh: float,
    ) -> Tuple[int, int, int, bool, int, VNextActionOut]:
        if obs.is_new_match:
            lib.reset_match(st_ptr)
            ex.clear()
            prev_views[side_idx] = None
        elif obs.is_new_round:
            lib.reset_round(st_ptr)
            ex.clear()
            prev_views[side_idx] = None

        cv = obs.fair_view
        if cv is not None:
            reflex = bool(should_interrupt_vnext(prev_views[side_idx], cv, side_idx))
            prev_views[side_idx] = cv
        else:
            reflex = False
        ex.maybe_interrupt(reflex)

        skip_inactive = not bool(obs.active_battle)
        exec_busy = ex.is_busy
        need_action = (not skip_inactive) and (not exec_busy)
        c_btn = (
            ex.active_charge_button(obs.action_id, sequence=obs.sequence, pose=obs.pose, inflight_delay=obs.k_delay)
            if (need_action and charge_thresh <= 1.0)
            else -1
        )
        t_act, t_btn, t_int, t_hld = temps
        lib.step_and_act(
            w_ptr,
            st_ptr,
            obs.x_step,
            skip_action=(not need_action),
            compute_log_prob=compute_lp,
            greedy=greedy,
            charge_lock_btn=c_btn,
            temperature=t_act,
            btn_temp=t_btn,
            intent_temp=t_int,
            hold_temp=t_hld,
            charge_continue_threshold=charge_thresh,
            out_action=act_scratch,
        )
        if need_action:
            kx, ky, bmask = ex.tick(
                int(act_scratch.intent),
                int(act_scratch.eff_dir),
                int(act_scratch.buttons_mask),
                int(act_scratch.trig),
                int(act_scratch.hold),
                face=obs.face,
            )
            return kx, ky, bmask, True, c_btn, act_scratch
        if skip_inactive:
            return 0, 0, 0, False, -1, act_scratch
        kx, ky, bmask = ex.tick(0, 0, 0, 0, 0, face=obs.face)
        return kx, ky, bmask, False, -1, act_scratch

    def _write_obs(slot: int, obs_pair: Tuple[SideObs, SideObs]) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
        metas = []
        for s in (0, 1):
            o = obs_pair[s]
            dst = views[slot][s]
            for key, _, _, _ in _LAYOUT_ENTRIES:
                np.copyto(dst[key], o.x_step[key])
            if o.is_new_match or o.is_new_round:
                prev_views[s] = None
            cv = o.fair_view
            if cv is not None:
                reflex = bool(should_interrupt_vnext(prev_views[s], cv, s))
                prev_views[s] = cv
            else:
                reflex = False
            metas.append(_pack_side_meta(o, reflex, need_raw))
        return (metas[0], metas[1])

    try:
        env = HeadlessSuikaMirrorEnv(**init_kwargs)
        conn.send(("READY", None))
        while True:
            try:
                msg = conn.recv()
            except (EOFError, BrokenPipeError, OSError):
                break
            op = msg[0]
            if op == "CLOSE":
                break
            if op == "CLOSE_GAME":
                with contextlib.suppress(Exception):
                    env._close_active_game()
                prev_views = [None, None]
                cpp_cur_obs = None
                cpp_cur_asg = None
                conn.send(("OK", None))
                continue
            if op == "CPP_RESET_SESSION":
                cpp_combat = CombatDiagnostics()
                with contextlib.suppress(Exception):
                    env._close_active_game()
                prev_views = [None, None]
                cpp_cur_obs = None
                cpp_cur_asg = None
                cpp_hp_dealt = [0, 0]
                _retain_weights(set())
                if cpp_lib is not None:
                    for st_p in learner_states:
                        cpp_lib.reset_match(st_p)
                    for ex_p in learner_execs:
                        ex_p.clear()
                    cpp_lib.reset_match(rival_state)
                    if rival_exec is not None:
                        rival_exec.clear()
                conn.send(("OK", None))
                continue
            if op == "RELEASE_WEIGHT_SHMS":
                # 兼容升级前已启动的主进程，新版调度器不再单独发送释放命令。
                _retain_weights(set(msg[1]))
                conn.send(("OK", None))
                continue
            if op == "RESET":
                kw = dict(msg[1])
                need_raw = bool(kw.pop("need_raw_frame", False))
                prev_views = [None, None]
                cur_slot = 0
                try:
                    obs_pair = env.reset(**kw)
                    m0, m1 = _write_obs(cur_slot, obs_pair)
                    conn.send(("OBS", cur_slot, m0, m1))
                except Exception as exc:  # noqa: BLE001
                    conn.send(("ERR", type(exc).__name__, str(exc)))
                continue
            if op == "STEP":
                c0, c1, timeout_s = msg[1], msg[2], msg[3]
                cur_slot ^= 1
                try:
                    out = env.step(c0, c1, frame_timeout_s=timeout_s)
                    m0, m1 = _write_obs(cur_slot, out.obs)
                    conn.send(
                        (
                            "STEP_OK",
                            cur_slot,
                            m0,
                            m1,
                            out.rewards,
                            (int(out.events[0].dealt), int(out.events[1].dealt)),
                            out.round_done,
                            out.match_done,
                            out.p1_wins,
                            out.p2_wins,
                            out.frame_seq,
                            out.truncated, out.voided,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    with contextlib.suppress(Exception):
                        env._close_active_game()
                    conn.send(("ERR", type(exc).__name__, str(exc)))
                continue
            if op == "CPP_ROLLOUT":
                req = msg[1]
                try:
                    lib = _ensure_cpp_ready()
                    assert rival_exec is not None
                    T_roll = int(req["T_roll"])
                    C = int(req["chunk_len"])
                    target_mode = str(req["target_mode"])
                    n_streams = 2 if target_mode == "selfplay" else 1
                    rviews = _ensure_roll_views(str(req["rollout_shm_name"]), n_streams, T_roll, C)
                    learner_w_ptr = _get_weight_ptr(str(req["learner_shm_name"]))
                    learner_temps = tuple(float(x) for x in req["learner_temps"])
                    charge_thresh = float(req["charge_thresh"])
                    asg_queue: List[Dict[str, Any]] = list(req["assignment_queue"])
                    n_try = int(req["env_boot_retries"])
                    asg_pos = 0

                    def _next_asg() -> Dict[str, Any]:
                        nonlocal asg_pos
                        a = asg_queue[asg_pos % len(asg_queue)]
                        asg_pos += 1
                        return a

                    def _boot_match(asg: Dict[str, Any]) -> None:
                        nonlocal cpp_cur_obs, cpp_cur_asg, cpp_hp_dealt
                        cpp_combat.reset_round()
                        cpp_cur_asg = asg
                        cpp_hp_dealt = [0, 0]
                        prev_views[0] = None
                        prev_views[1] = None
                        cpp_cur_obs = _reset_env_with_retry(asg, n_try)

                    if cpp_cur_obs is None or cpp_cur_asg is None or cpp_cur_asg["mode"] != target_mode:
                        _boot_match(_next_asg())

                    match_records: List[Dict[str, Any]] = []
                    matches_finished = 0
                    trunc_snapshots = []
                    truncations = 0
                    respawns = 0
                    crashes = 0
                    pad_frames = 0
                    infer_s = 0.0
                    env_s = 0.0
                    last_round_done = False

                    for t in range(T_roll):
                        assert cpp_cur_obs is not None and cpp_cur_asg is not None
                        asg = cpp_cur_asg
                        is_sp = asg["mode"] == "selfplay"
                        l_side = 0 if is_sp else int(asg["learner_side"])
                        t_inf0 = time.perf_counter()

                        cmds: List[Tuple[int, int, int]] = [(0, 0, 0), (0, 0, 0)]
                        # Recorded learner action snapshots for tick t (1 or 2 streams)
                        l_recs: List[Tuple[int, bool, int, int, int, int, int, Tuple[float, ...], float]] = []

                        for st_slot in range(n_streams):
                            phys_side = st_slot if is_sp else l_side
                            obs_s = cpp_cur_obs[phys_side]
                            rv = rviews[st_slot]
                            # Record pre-step chunk init state BEFORE match/round reset (exact parity with ppo_trainer!)
                            if (t % C) == 0:
                                ck = t // C
                                rv["chunk_step"][ck] = lib.get_snapshot(
                                    learner_states[st_slot],
                                    rv["chunk_h"][ck],
                                    rv["chunk_k"][ck],
                                    rv["chunk_v"][ck],
                                    rv["chunk_valid"][ck],
                                )
                            kx, ky, bmask, dec, c_btn, act_o = _cpp_step_seat(
                                lib,
                                learner_w_ptr,
                                learner_states[st_slot],
                                learner_execs[st_slot],
                                obs_s,
                                phys_side,
                                compute_lp=True,
                                greedy=False,
                                temps=learner_temps,
                                charge_thresh=charge_thresh,
                            )
                            cmds[phys_side] = (kx, ky, bmask)
                            if dec:
                                b_tuple = (
                                    float(act_o.buttons_vec[0]),
                                    float(act_o.buttons_vec[1]),
                                    float(act_o.buttons_vec[2]),
                                    float(act_o.buttons_vec[3]),
                                    float(act_o.buttons_vec[4]),
                                    float(act_o.buttons_vec[5]),
                                )
                                l_recs.append(
                                    (
                                        phys_side,
                                        True,
                                        c_btn,
                                        int(act_o.intent),
                                        int(act_o.eff_dir),
                                        int(act_o.trig),
                                        int(act_o.hold),
                                        b_tuple,
                                        float(act_o.log_prob),
                                    )
                                )
                            else:
                                l_recs.append((phys_side, False, -1, 0, 0, 0, 0, (0.0,) * 6, 0.0))

                        if not is_sp:
                            r_side = 1 - l_side
                            r_w_ptr = _get_weight_ptr(str(asg["rival_shm_name"]))
                            r_temps = tuple(float(x) for x in asg["rival_temps"])
                            rkx, rky, rbmask, _, _, _ = _cpp_step_seat(
                                lib,
                                r_w_ptr,
                                rival_state,
                                rival_exec,
                                cpp_cur_obs[r_side],
                                r_side,
                                compute_lp=False,
                                greedy=False,
                                temps=r_temps,
                                charge_thresh=charge_thresh,
                            )
                            cmds[r_side] = (rkx, rky, rbmask)

                        t_env0 = time.perf_counter()
                        infer_s += t_env0 - t_inf0

                        try:
                            out = env.step(cmds[0], cmds[1], frame_timeout_s=15.0)
                        except Exception:  # noqa: BLE001
                            crashes += 1
                            with contextlib.suppress(Exception):
                                env._close_active_game()
                            for st_slot in range(n_streams):
                                rv = rviews[st_slot]
                                for key, _, _, _ in _LAYOUT_ENTRIES:
                                    rv[f"x_{key}"][t] = 0
                                rv["reset_mask"][t] = False
                                rv["round_reset_mask"][t] = False
                                rv["active_frame"][t] = False
                                rv["round_done"][t] = True
                                rv["rewards"][t] = 0.0
                                rv["defense_threat"][t] = False
                                rv["active_decision"][t] = False
                                rv["old_log_prob"][t] = 0.0
                                if t > 0:
                                    rv["round_done"][t - 1] = True
                                pad_frames += 1
                            last_round_done = True
                            _boot_match(_next_asg())
                            respawns += 1
                            env_s += time.perf_counter() - t_env0
                            continue

                        env_s += time.perf_counter() - t_env0

                        cpp_hp_dealt[0] += int(out.events[0].dealt)
                        cpp_hp_dealt[1] += int(out.events[1].dealt)
                        cpp_combat.step(cpp_cur_obs, out, rollout=True, learner_side=None if is_sp else l_side)
                        last_round_done = bool(out.round_done)

                        for st_slot in range(n_streams):
                            phys_side, dec, c_btn, iy, dy, tr, hy, b_tup, lp = l_recs[st_slot]
                            obs_s = cpp_cur_obs[phys_side]
                            rv = rviews[st_slot]
                            for key, _, _, _ in _LAYOUT_ENTRIES:
                                rv[f"x_{key}"][t] = obs_s.x_step[key][0]
                            rv["reset_mask"][t] = bool(obs_s.is_new_match)
                            rv["round_reset_mask"][t] = bool(obs_s.is_new_round and not obs_s.is_new_match)
                            rv["active_frame"][t] = bool(obs_s.active_battle)
                            rv["round_done"][t] = bool(out.round_done or (not obs_s.active_battle))
                            rv["rewards"][t] = float(out.rewards[phys_side])
                            rv["defense_threat"][t] = bool(obs_s.defense_threat)
                            is_dec = bool(dec and obs_s.active_battle)
                            rv["active_decision"][t] = is_dec
                            if is_dec:
                                rv["intent"][t] = iy
                                rv["direction"][t] = dy
                                rv["buttons"][t] = b_tup
                                rv["trig"][t] = tr
                                rv["hold"][t] = hy
                                rv["charge_lock_btn"][t] = c_btn
                                rv["old_log_prob"][t] = lp
                            else:
                                rv["old_log_prob"][t] = 0.0

                            if out.truncated and obs_s.active_battle:
                                # 先复制末帧观测及动作执行后的记忆，防止重开覆盖。罕见截断使用稀疏传输。
                                snap = {f"tail_x_{k}": out.obs[phys_side].x_step[k].copy()
                                        for k, _, _, _ in _LAYOUT_ENTRIES}
                                for name in ("h", "k", "v", "valid", "step"):
                                    key = "tail_" + name
                                    snap[key] = np.empty_like(rv[key])
                                snap["tail_step"][0] = lib.get_snapshot(
                                    learner_states[st_slot], snap["tail_h"], snap["tail_k"],
                                    snap["tail_v"], snap["tail_valid"])
                                trunc_snapshots.append((st_slot, t, snap))

                        if out.match_done:
                            p1w, p2w = int(out.p1_wins), int(out.p2_wins)
                            winner_side = int(p2w > p1w)
                            if out.truncated:
                                truncations += 1
                            elif (not is_sp) and asg.get("rival_id"):
                                ls = int(asg["learner_side"])
                                match_records.append(
                                    {
                                        "mode": "pool_rival",
                                        "rival_id": str(asg["rival_id"]),
                                        "learner_side": ls,
                                        "won": bool(winner_side == ls),
                                        "p1_wins": p1w,
                                        "p2_wins": p2w,
                                        "hp_diff": int(cpp_hp_dealt[ls] - cpp_hp_dealt[1 - ls]),
                                    }
                                )
                            else:
                                match_records.append(
                                    {
                                        "mode": "selfplay",
                                        "winner_side": winner_side,
                                        "p1_wins": p1w,
                                        "p2_wins": p2w,
                                    }
                                )
                            matches_finished += 1
                            _boot_match(_next_asg())
                            respawns += 1
                        else:
                            cpp_cur_obs = out.obs

                    # Export tail bootstrap state + observation into rollout SHM (1 tiny GPU pass in main process!)
                    tail_meta: List[Tuple[bool, bool, bool]] = []  # (needs_boot, is_new_match, is_new_round)
                    assert cpp_cur_obs is not None and cpp_cur_asg is not None
                    is_sp_end = cpp_cur_asg["mode"] == "selfplay"
                    l_side_end = 0 if is_sp_end else int(cpp_cur_asg["learner_side"])
                    for st_slot in range(n_streams):
                        phys_side = st_slot if is_sp_end else l_side_end
                        obs_end = cpp_cur_obs[phys_side]
                        rv = rviews[st_slot]
                        if last_round_done or (not obs_end.active_battle):
                            tail_meta.append((False, False, False))
                        else:
                            for key, _, _, _ in _LAYOUT_ENTRIES:
                                np.copyto(rv[f"tail_x_{key}"], obs_end.x_step[key])
                            rv["tail_step"][0] = lib.get_snapshot(
                                learner_states[st_slot],
                                rv["tail_h"],
                                rv["tail_k"],
                                rv["tail_v"],
                                rv["tail_valid"],
                            )
                            tail_meta.append((True, bool(obs_end.is_new_match), bool(obs_end.is_new_round)))

                    # 最后一帧也可能刚好重开 BO3，此时新对手的权重可能还未映射。
                    active_rival = cpp_cur_asg.get("rival_shm_name")
                    keep = {str(req["learner_shm_name"])}
                    if active_rival is not None:
                        keep.add(active_rival)
                    _retain_weights(keep)
                    conn.send(
                        (
                            "CPP_ROLLOUT_OK",
                            {
                                "active_rival_shm_name": active_rival,
                                "trunc_snapshots": trunc_snapshots,
                                "truncations": truncations,
                                "match_records": match_records,
                                "combat": cpp_combat.drain(),
                                "matches_finished": matches_finished,
                                "respawns": respawns,
                                "crashes": crashes,
                                "pad_frames": pad_frames,
                                "infer_s": infer_s,
                                "env_s": env_s,
                                "tail_meta": tail_meta,
                            },
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    with contextlib.suppress(Exception):
                        env._close_active_game()
                    cpp_cur_obs = None
                    cpp_cur_asg = None
                    conn.send(("ERR", type(exc).__name__, str(exc)))
                continue
            if op == "CPP_EVAL_BO3":
                req = msg[1]
                try:
                    lib = _ensure_cpp_ready()
                    assert rival_exec is not None
                    _retain_weights({str(req["p1_shm_name"]), str(req["p2_shm_name"])})
                    p1_w_ptr = _get_weight_ptr(str(req["p1_shm_name"]))
                    p2_w_ptr = _get_weight_ptr(str(req["p2_shm_name"]))
                    p1_temps = tuple(float(x) for x in req["p1_temps"])
                    p2_temps = tuple(float(x) for x in req["p2_temps"])
                    p1_greedy = bool(req.get("p1_greedy", False))
                    p2_greedy = bool(req.get("p2_greedy", False))
                    charge_thresh = float(req["charge_thresh"])
                    obs_pair = _reset_env_with_retry(req, int(req.get("env_boot_retries", 5)))
                    prev_views = [None, None]
                    eval_st = [learner_states[0], rival_state]
                    eval_ex = [learner_execs[0], rival_exec]
                    for s_i in (0, 1):
                        lib.reset_match(eval_st[s_i])
                        eval_ex[s_i].clear()
                    hp_dealt = [0, 0]
                    frames = 0
                    behavior = Behavior()
                    while True:
                        c0 = _cpp_step_seat(
                            lib, p1_w_ptr, eval_st[0], eval_ex[0], obs_pair[0], 0,
                            compute_lp=False, greedy=p1_greedy, temps=p1_temps, charge_thresh=charge_thresh,
                        )[:3]
                        c1 = _cpp_step_seat(
                            lib, p2_w_ptr, eval_st[1], eval_ex[1], obs_pair[1], 1,
                            compute_lp=False, greedy=p2_greedy, temps=p2_temps, charge_thresh=charge_thresh,
                        )[:3]
                        out = env.step(c0, c1, frame_timeout_s=15.0)
                        behavior.step(obs_pair, (c0, c1), out)
                        hp_dealt[0] += int(out.events[0].dealt)
                        hp_dealt[1] += int(out.events[1].dealt)
                        frames += 1
                        if out.match_done:
                            conn.send(
                                (
                                    "CPP_EVAL_OK",
                                    {
                                        "p1_wins": int(out.p1_wins),
                                        "p2_wins": int(out.p2_wins),
                                        "hp_dealt": (int(hp_dealt[0]), int(hp_dealt[1])),
                                        "frames": int(frames),
                                        "truncated": out.truncated, "voided": out.voided,
                                        "behavior": behavior.export(),
                                    },
                                )
                            )
                            break
                        obs_pair = out.obs
                except Exception as exc:  # noqa: BLE001
                    with contextlib.suppress(Exception):
                        env._close_active_game()
                    conn.send(("ERR", type(exc).__name__, str(exc)))
                continue
    except Exception as exc:  # noqa: BLE001
        with contextlib.suppress(Exception):
            conn.send(("ERR", type(exc).__name__, str(exc)))
    finally:
        _close_roll_shm()
        for nm in list(w_shms.keys()):
            wshm, _, _ = w_shms.pop(nm)
            with contextlib.suppress(Exception):
                wshm.close()
        if cpp_lib is not None:
            for st_p in learner_states:
                with contextlib.suppress(Exception):
                    cpp_lib.destroy_state(st_p)
            if rival_state:
                with contextlib.suppress(Exception):
                    cpp_lib.destroy_state(rival_state)
        if env is not None:
            with contextlib.suppress(Exception):
                env.close()
        with contextlib.suppress(Exception):
            conn.close()
        with contextlib.suppress(Exception):
            shm.close()


class SubprocSuikaMirrorEnv:
    """
    Drop-in zero-Torch multiprocessing wrapper for `HeadlessSuikaMirrorEnv`, supporting BOTH
    step-by-step ping-pong SharedMemory execution AND full autonomous C++ AVX2 rollout execution.
    """

    def __init__(
        self,
        worker_id: int = 0,
        *,
        workers_root: Path | str = DEFAULT_WORKERS_ROOT,
        base_port: int = DEFAULT_RL_BASE_PORT,
        reward_profile: str = "zero_sum_v1",
        skill_variant_mix_prob: float = 0.20,
        max_round_frames: int = 9600,
        qos: str = "max",
        seed: int = 2026,
    ) -> None:
        self.worker_id = int(worker_id)
        self._init_kwargs: Dict[str, Any] = {
            "worker_id": self.worker_id,
            "workers_root": str(workers_root),
            "base_port": int(base_port),
            "reward_profile": str(reward_profile),
            "skill_variant_mix_prob": float(skill_variant_mix_prob),
            "max_round_frames": int(max_round_frames),
            "qos": str(qos),
            "seed": int(seed),
        }
        self._ctx = mp.get_context("spawn")
        self._shm = SharedMemory(create=True, size=_TOTAL_SHM_BYTES)
        self._views = _bind_shm_views(self._shm.buf)
        self._roll_shm: Optional[SharedMemory] = None
        self._roll_spec: Optional[Tuple[int, int, int]] = None
        self._roll_views: Optional[List[Dict[str, np.ndarray]]] = None
        self._conn: Optional[Connection] = None
        self._pending_cpp: Optional[str] = None
        self._proc: Optional[mp.Process] = None
        self._closed = False
        self._spawn_worker()

    def _release_roll_shm(self) -> None:
        self._roll_views = None
        self._roll_spec = None
        rshm = self._roll_shm
        self._roll_shm = None
        if rshm is not None:
            with contextlib.suppress(Exception):
                rshm.close()
            with contextlib.suppress(Exception):
                rshm.unlink()

    def ensure_rollout_shm(self, n_streams: int, T_roll: int, chunk_len: int) -> Tuple[str, List[Dict[str, np.ndarray]]]:
        spec = (int(n_streams), int(T_roll), int(chunk_len))
        if self._roll_shm is None or self._roll_spec != spec or self._roll_views is None:
            self._release_roll_shm()
            total_b, _, _ = compute_rollout_shm_layout(*spec)
            self._roll_shm = SharedMemory(create=True, size=total_b)
            self._roll_views = bind_rollout_shm_views(self._roll_shm.buf, *spec)
            self._roll_spec = spec
        return self._roll_shm.name, self._roll_views

    def _kill_worker(self) -> None:
        self._pending_cpp = None
        conn = self._conn
        self._conn = None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.send(("CLOSE",))
            with contextlib.suppress(Exception):
                conn.close()
        proc = self._proc
        self._proc = None
        if proc is not None:
            with contextlib.suppress(Exception):
                proc.join(timeout=3.0)
            if proc.is_alive():
                with contextlib.suppress(Exception):
                    proc.terminate()
                with contextlib.suppress(Exception):
                    proc.join(timeout=2.0)

    def _spawn_worker(self) -> None:
        self._kill_worker()
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=_worker_main,
            args=(child_conn, self._shm.name, self._init_kwargs),
            name=f"suika_env_w{self.worker_id}",
            daemon=True,
        )
        proc.start()
        child_conn.close()
        self._conn = parent_conn
        self._proc = proc
        if not parent_conn.poll(30.0):
            self._kill_worker()
            raise TimeoutError(f"0-Torch env worker{self.worker_id} startup timed out")
        reply = parent_conn.recv()
        if reply[0] != "READY":
            self._kill_worker()
            raise RuntimeError(f"0-Torch env worker{self.worker_id} failed to initialize: {reply}")

    def _require_idle(self) -> None:
        # 采样和评估共用一条管道，未收回上次结果时不得插入控制命令或下一批任务。
        if self._pending_cpp is not None:
            raise RuntimeError(f"worker{self.worker_id} still awaiting {self._pending_cpp}")

    def _ensure_alive(self) -> Connection:
        self._require_idle()
        if self._closed:
            raise RuntimeError(f"SubprocSuikaMirrorEnv(worker{self.worker_id}) is already closed")
        if self._conn is None or self._proc is None or not self._proc.is_alive():
            self._spawn_worker()
        assert self._conn is not None
        return self._conn

    def _control(self, op: str, timeout_s: float) -> None:
        self._require_idle()
        if self._closed or self._conn is None or self._proc is None or not self._proc.is_alive():
            return
        try:
            self._conn.send((op,))
            if not self._conn.poll(timeout_s) or self._conn.recv() != ("OK", None):
                self._kill_worker()
        except Exception:
            self._kill_worker()

    def _close_active_game(self) -> None:
        self._control("CLOSE_GAME", 10.0)

    def cpp_reset_session(self) -> None:
        self._control("CPP_RESET_SESSION", 15.0)

    def _send_cpp(self, op: str, req: Dict[str, Any]) -> None:
        conn = self._ensure_alive()
        self._pending_cpp = op
        try:
            conn.send((op, req))
        except Exception:
            self._kill_worker()
            raise

    def _recv_cpp(self, op: str, expected: str, timeout_s: float) -> Dict[str, Any]:
        conn = self._conn
        if conn is None or self._pending_cpp != op:
            raise RuntimeError(f"worker{self.worker_id} cannot receive {op}, pending={self._pending_cpp}")
        try:
            if not conn.poll(float(timeout_s)):
                raise TimeoutError(f"worker{self.worker_id} {op} timed out after {timeout_s}s")
            reply = conn.recv()
            self._pending_cpp = None
            if isinstance(reply, tuple) and len(reply) == 3 and reply[0] == "ERR":
                raise RuntimeError(f"worker{self.worker_id} {op} failed ({reply[1]}): {reply[2]}")
            tag = reply[0] if isinstance(reply, tuple) and reply else None
            if tag != expected or len(reply) != 2 or not isinstance(reply[1], dict):
                raise RuntimeError(f"worker{self.worker_id} expected ({expected}, dict), got tag={tag!r}")
            return reply[1]
        except Exception:
            # 超时或回包错位后废弃整条管道，避免迟到的结果被下一个任务误收。
            self._kill_worker()
            raise

    def send_cpp_rollout(self, req: Dict[str, Any]) -> None:
        self._send_cpp("CPP_ROLLOUT", req)

    def recv_cpp_rollout(self, *, timeout_s: float = 180.0) -> Dict[str, Any]:
        return self._recv_cpp("CPP_ROLLOUT", "CPP_ROLLOUT_OK", timeout_s)

    def send_cpp_eval_bo3(self, req: Dict[str, Any]) -> None:
        self._send_cpp("CPP_EVAL_BO3", req)

    def recv_cpp_eval_bo3(self, *, timeout_s: float = 180.0) -> Dict[str, Any]:
        return self._recv_cpp("CPP_EVAL_BO3", "CPP_EVAL_OK", timeout_s)

    def reset(
        self,
        *,
        p1_delay_range: Tuple[int, int] = (4, 2),
        p2_delay_range: Tuple[int, int] = (4, 2),
        k_delays: Tuple[int, int] = (0, 0),
        p1_deck: Optional[Sequence[int]] = None,
        p2_deck: Optional[Sequence[int]] = None,
        startup_timeout_s: float = 25.0,
        need_raw_frame: bool = False,
        max_round_frames: Optional[int] = None,
    ) -> Tuple[SideObs, SideObs]:
        if need_raw_frame:
            # Parent process must have read-only `soku_ai` on `sys.path` before unpickling `FrameData` from pipe!
            ensure_soku_ref_path()
        conn = self._ensure_alive()
        kw = {
            "p1_delay_range": p1_delay_range,
            "p2_delay_range": p2_delay_range,
            "k_delays": k_delays,
            "p1_deck": None if p1_deck is None else tuple(p1_deck),
            "p2_deck": None if p2_deck is None else tuple(p2_deck),
            "startup_timeout_s": float(startup_timeout_s),
            "max_round_frames": max_round_frames,
            "need_raw_frame": bool(need_raw_frame),
        }
        try:
            conn.send(("RESET", kw))
            if not conn.poll(float(startup_timeout_s) + 15.0):
                self._kill_worker()
                raise TimeoutError(f"Subproc worker{self.worker_id} reset timed out")
            reply = conn.recv()
        except Exception:
            self._kill_worker()
            raise
        if reply[0] == "ERR":
            raise RuntimeError(f"worker{self.worker_id} reset failed ({reply[1]}): {reply[2]}")
        _, slot, m0, m1 = reply
        return (
            _unpack_side_obs(m0, self._views[slot][0]),
            _unpack_side_obs(m1, self._views[slot][1]),
        )

    def send_step(
        self,
        cmd_p1: Tuple[int, int, int],
        cmd_p2: Tuple[int, int, int],
        *,
        frame_timeout_s: float = 15.0,
    ) -> None:
        conn = self._ensure_alive()
        self._pending_step_timeout = float(frame_timeout_s)
        try:
            conn.send(("STEP", cmd_p1, cmd_p2, self._pending_step_timeout))
        except Exception:
            self._kill_worker()
            raise

    def recv_step(self) -> MirrorStepOutcome:
        conn = self._conn
        if conn is None:
            raise RuntimeError(f"Subproc worker{self.worker_id} connection lost before recv_step")
        timeout_s = getattr(self, "_pending_step_timeout", 15.0)
        try:
            if not conn.poll(timeout_s + 10.0):
                self._kill_worker()
                raise TimeoutError(f"Subproc worker{self.worker_id} step timed out after {timeout_s}s")
            reply = conn.recv()
        except Exception:
            self._kill_worker()
            raise
        if reply[0] == "ERR":
            raise RuntimeError(f"worker{self.worker_id} step failed ({reply[1]}): {reply[2]}")
        _, slot, m0, m1, rewards, dealt_pair, round_done, match_done, p1_w, p2_w, fseq, truncated, voided = reply
        obs_pair = (
            _unpack_side_obs(m0, self._views[slot][0]),
            _unpack_side_obs(m1, self._views[slot][1]),
        )
        ev0 = CombatFrameEvent(round_done=round_done, dealt=dealt_pair[0], taken=dealt_pair[1])
        ev1 = CombatFrameEvent(round_done=round_done, dealt=dealt_pair[1], taken=dealt_pair[0])
        return MirrorStepOutcome(
            obs=obs_pair,
            rewards=(float(rewards[0]), float(rewards[1])),
            events=(ev0, ev1),
            round_done=bool(round_done),
            match_done=bool(match_done),
            p1_wins=int(p1_w),
            p2_wins=int(p2_w),
            frame_seq=int(fseq),
            truncated=truncated, voided=voided,
        )

    def step(
        self,
        cmd_p1: Tuple[int, int, int],
        cmd_p2: Tuple[int, int, int],
        *,
        pend_worlds: Tuple[Optional[Sequence[Sequence[int]]], Optional[Sequence[Sequence[int]]]] = (None, None),
        frame_timeout_s: float = 15.0,
    ) -> MirrorStepOutcome:
        del pend_worlds
        self.send_step(cmd_p1, cmd_p2, frame_timeout_s=frame_timeout_s)
        return self.recv_step()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._kill_worker()
        finally:
            self._release_roll_shm()
            self._views = None  # type: ignore[assignment]
            with contextlib.suppress(Exception):
                self._shm.close()
            with contextlib.suppress(Exception):
                self._shm.unlink()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
