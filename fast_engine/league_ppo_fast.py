"""
Ultra-Fast Pure-C++ AVX2+FMA3 Rollout/Eval + RX 9070 XT BF16 PPO League Engine.

Architecture:
  1. ZERO `import torch` in Worker Processes!
       Workers load ONLY SokuFastObs.dll (1.37 us/frame) + SokuFastInfer.dll (0.28 ms/decision, AVX2+FMA3).
       10-16 workers boot in ~12 seconds and use ~45 MB RAM each!
  2. Unified Shared-Memory 12 MB Weight Buffer pinned in Ryzen 7 9800X3D 96 MB L3 3D V-Cache:
       All workers read the EXACT same 12 MB read-only Shared Memory ActorWeights buffer.
       PPO weight refresh after GPU update = ONE 0.5ms memcpy + atomic version bump (zero IPC!).
  3. ZERO GPU RPC Lock / ZERO Serialization Bottleneck:
       Every worker runs 0.28ms local C++ streaming inference completely independently!
  4. Dedicated RX 9070 XT BF16 PPO Learner (B=256, T=64 rocBLAS 2-GEMM).
  5. Automatic Full-Violence Super-Reaction God AI Enforcement + Frame-0 Char-ID Verification!
"""

from __future__ import annotations

import argparse
import copy
import ctypes
from dataclasses import replace
import json
import math
import multiprocessing as mp
from multiprocessing import shared_memory
from multiprocessing.connection import wait as conn_wait
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
_ensure_repo_sys_path()

CKPT_BC = Path(str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_pretrained.pt"))
CKPT_V1 = Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v2.pt"
CKPT_V2 = Path(str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v2.pt"))
GRAPH_PATH = Path(str(Path(__file__).resolve().parent.parent / "configs" / "reimu_noncard_graph.json"))
GODAI_SRC = Path(os.environ.get("SOKU_GODAI_SRC", str(Path(__file__).resolve().parent / "godai_pack")))
GODAI_EXE = Path(os.environ.get("SOKU_GODAI_EXE", str(Path(__file__).resolve().parent / "godai_pack" / "th123_ai_fast_lockstep.exe")))
GODAI_PACK = Path(os.environ.get("SOKU_GODAI_PACK_DIR", str(Path(__file__).resolve().parent / "godai_pack")))
OBS_DLL_PATH = str(Path(__file__).resolve().parent / "SokuFastObs.dll")
INFER_DLL_PATH = str(Path(__file__).resolve().parent / "SokuFastInfer.dll")
GAME_DIR = r"C:\FXTZ_FAST_GAME"
GAME_EXE = r"C:\FXTZ_FAST_GAME\th123.exe"
FRAME_HISTORY = 128
NUM_ACTIONS = 93
GAME_ACTION_PAD = 2048

SHORT_MELEE_NAMES = frozenset({"5A", "5AA", "5AAA", "5AAAA", "4A", "2A", "JA", "J2A", "J8A"})
LONG_MELEE_NAMES = frozenset({"6A", "CHARGE_6A", "3A", "CHARGE_3A", "J6A"})

OBS_DTYPE = np.dtype([
    ("state_continuous", np.float32, (18,)),
    ("state_optional_continuous", np.float32, (4,)),
    ("self_object_numerical", np.float32, (3, 8)),
    ("opponent_object_numerical", np.float32, (3, 8)),
    ("tactical_state", np.float32, (9,)),
    ("game_action_age", np.float32, (1,)),
    ("state_categorical", np.int64, (5,)),
    ("self_object_categorical", np.int64, (3, 2)),
    ("opponent_object_categorical", np.int64, (3, 2)),
    ("self_skill_categorical", np.int64, (4,)),
    ("opponent_skill_categorical", np.int64, (4,)),
    ("previous_game_action", np.int64),
    ("state_optional_mask", np.bool_, (4,)),
    ("self_object_mask", np.bool_, (3,)),
    ("opponent_object_mask", np.bool_, (3,)),
    ("self_skill_mask", np.bool_, (4,)),
    ("opponent_skill_mask", np.bool_, (4,)),
    ("opponent_char_id", np.uint8),
    ("_pad", np.uint8, (5,)),
], align=False)

OBS_FIELD_NAMES = tuple(n for n in OBS_DTYPE.names if n != "_pad")
assert OBS_DTYPE.itemsize == 552


class NormParams(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("state_mean", ctypes.c_float * 18),
        ("state_std", ctypes.c_float * 18),
        ("obj_mean", ctypes.c_float * 8),
        ("obj_std", ctypes.c_float * 8),
        ("opt_mean", ctypes.c_float * 4),
        ("opt_std", ctypes.c_float * 4),
        ("opt_enabled", ctypes.c_uint8 * 4),
        ("_pad", ctypes.c_uint8 * 4),
    ]


def build_norm_params(normalization: dict) -> NormParams:
    from soku_iql.bc_core.resources import normalization_arrays
    na = normalization_arrays(normalization)
    p = NormParams()
    for i in range(18):
        p.state_mean[i], p.state_std[i] = float(na["state"][0][i]), float(na["state"][1][i])
    for i in range(8):
        p.obj_mean[i], p.obj_std[i] = float(na["objects"][0][i]), float(na["objects"][1][i])
    for i in range(4):
        p.opt_mean[i], p.opt_std[i] = float(na["optional_state"][0][i]), float(na["optional_state"][1][i])
        p.opt_enabled[i] = 1 if normalization["optional_state"]["counts"][i] > 0 else 0
    return p


def ensure_godai_pack() -> Path:
    if not (GODAI_PACK / "script" / "05_youmu_main.ai").exists():
        if GODAI_PACK.exists():
            shutil.rmtree(GODAI_PACK)
        GODAI_PACK.mkdir(parents=True)
        shutil.copytree(GODAI_SRC / "script", GODAI_PACK / "script")
        for item in GODAI_SRC.glob("*.txt"):
            shutil.copy2(item, GODAI_PACK / item.name)
    try:
        import unlock_godai_super_reaction as _unlocker
        _unlocker.patch_dir(GODAI_PACK / "script")
    except Exception as e:
        print(f"[WARN] unlock_godai_super_reaction failed: {e}", flush=True)
    shutil.copy2(GODAI_EXE, GODAI_PACK / "th123_ai_fast_lockstep.exe")
    (GODAI_PACK / "dev.ini").write_text("[Option]\nPlayer=2\nMyWindowActive=0\nAppDownExit=0\n", encoding="ascii")
    return GODAI_PACK


class FastCppSideHistory:
    """Zero-dict C++ AVX2 frame history for one side (0 or 1)."""

    def __init__(self, obs_dll, norm_params: NormParams, side: int):
        self.dll = obs_dll
        self.norm_ptr = ctypes.byref(norm_params)
        self.norm_params = norm_params
        self.side = side

        self.ring = np.zeros(FRAME_HISTORY, dtype=OBS_DTYPE)
        self.ring_len = 0
        self.ring_head = 0
        self.total_pushed_in_seg = 0
        self.committed_fid = -1

        self.recording = False
        self.roll_buf = np.zeros(4096, dtype=OBS_DTYPE)
        self.roll_len = 1
        self.roll_idx_ring = np.zeros(FRAME_HISTORY, dtype=np.int64)

        self.last_key = None
        self.last_action = None
        self.last_action_frame = 0
        self.previous = GAME_ACTION_PAD
        self.started = 0

    def clear(self):
        self.ring_len = 0
        self.ring_head = 0
        self.total_pushed_in_seg = 0
        self.committed_fid = -1
        self.last_key = None
        self.last_action = None
        self.last_action_frame = 0

    def start_recording(self):
        self.recording = True
        self.roll_buf[0] = 0
        self.roll_len = 1
        if self.ring_len > 0:
            cur_frames = self._get_last_k_frames(self.ring_len)
            L = len(cur_frames)
            self._ensure_roll_cap(1 + L)
            self.roll_buf[1 : 1 + L] = cur_frames
            self.roll_len = 1 + L
            start_pos = (self.ring_head - self.ring_len) % FRAME_HISTORY
            for i in range(L):
                self.roll_idx_ring[(start_pos + i) % FRAME_HISTORY] = 1 + i

    def stop_recording(self) -> np.ndarray:
        self.recording = False
        out = self.roll_buf[: self.roll_len].copy()
        self.roll_len = 1
        return out

    def _ensure_roll_cap(self, need: int):
        if need > len(self.roll_buf):
            new_cap = max(len(self.roll_buf) * 2, need + 1024)
            new_buf = np.zeros(new_cap, dtype=OBS_DTYPE)
            new_buf[: self.roll_len] = self.roll_buf[: self.roll_len]
            self.roll_buf = new_buf

    def _get_last_k_frames(self, k: int) -> np.ndarray:
        k = min(k, self.ring_len)
        start = (self.ring_head - k) % FRAME_HISTORY
        if start + k <= FRAME_HISTORY:
            return self.ring[start : start + k]
        first = FRAME_HISTORY - start
        out = np.empty(k, dtype=OBS_DTYPE)
        out[:first] = self.ring[start:]
        out[first:] = self.ring[: k - first]
        return out

    def get_current_roll_indices(self) -> np.ndarray:
        k = self.ring_len
        if k == 0:
            return np.empty(0, dtype=np.int64)
        start = (self.ring_head - k) % FRAME_HISTORY
        if start + k <= FRAME_HISTORY:
            return self.roll_idx_ring[start : start + k].copy()
        first = FRAME_HISTORY - start
        out = np.empty(k, dtype=np.int64)
        out[:first] = self.roll_idx_ring[start:]
        out[first:] = self.roll_idx_ring[: k - first]
        return out

    def push(self, state, payload, opp_char_id: int = 20):
        from soku_ppo.action_ppo.keyframe_events import restarted
        key = (state.pid, state.round, state.frame)
        if key == self.last_key:
            return
        contiguous = self.last_key is not None and key[:2] == self.last_key[:2] and key[2] == self.last_key[2] + 1
        if not contiguous:
            self.clear()

        if self.last_action is None:
            self.previous, self.started = GAME_ACTION_PAD, state.frame
        elif state.action != self.last_action or restarted(
            state.action, state.action_block, state.action_frame, self.last_action, self.last_action_frame
        ):
            self.previous, self.started = self.last_action, state.frame
        self.last_action = state.action
        self.last_action_frame = state.action_frame

        age = float(min(60, state.frame - self.started) / 60.0)
        slot = self.ring_head
        dst_ptr = self.ring.ctypes.data + slot * OBS_DTYPE.itemsize
        rc = self.dll.soku_obs_build_frame(
            ctypes.addressof(payload),
            ctypes.addressof(payload.resources_frame),
            self.side,
            int(self.previous),
            age,
            self.norm_ptr,
            dst_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"soku_obs_build_frame failed rc={rc}")
        self.ring[slot]["opponent_char_id"] = int(opp_char_id)

        if self.recording:
            self._ensure_roll_cap(self.roll_len + 1)
            self.roll_buf[self.roll_len] = self.ring[slot]
            self.roll_idx_ring[slot] = self.roll_len
            self.roll_len += 1

        self.ring_head = (slot + 1) % FRAME_HISTORY
        if self.ring_len < FRAME_HISTORY:
            self.ring_len += 1
        self.total_pushed_in_seg += 1
        self.last_key = key

    def get_incremental_frames(self) -> tuple[np.ndarray | None, int]:
        """Return (contiguous_new_frames_or_None, reset_cache_int)."""
        cur_fid = self.total_pushed_in_seg - 1
        if self.committed_fid < 0 or (cur_fid - self.committed_fid) >= FRAME_HISTORY:
            frames = self._get_last_k_frames(self.ring_len)
            self.committed_fid = cur_fid
            return frames, 1
        delta = cur_fid - self.committed_fid
        if delta == 0:
            return None, 0
        if delta > self.ring_len:
            frames = self._get_last_k_frames(self.ring_len)
            self.committed_fid = cur_fid
            return frames, 1
        frames = self._get_last_k_frames(delta)
        self.committed_fid = cur_fid
        return frames, 0


# ---------------------------------------------------------------------------
# ZERO-TORCH Pure-C++ AVX2+FMA3 Worker Process! (Boots in ~2s, ~45 MB RAM!)
# ---------------------------------------------------------------------------
def worker_main_cpp_infer(env_id: int, conn, cfg_init: dict):
    from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
    _ensure_repo_sys_path()

    from test_fast_soku import open_shm, close_shm
    from char_registry import CharIdMapper, UNKNOWN_CHAR_ID
    from soku_ppo.action_level.actions import ACTION_ORDER, RawKeyState
    from soku_ppo.action_level.gate import DecisionGate
    from soku_ppo.action_level.graph import ActionGraph
    from soku_ppo.action_level.live import LiveSession
    from soku_ppo.action_level.patterns import PatternLockReader
    from fast_resolver import FastLegalActionResolver
    from soku_ppo.action_level.resolver import LegalActionResolver
    from soku_ppo.action_level.state import from_payload
    from soku_ppo.action_ppo.buffered_executor import BufferedActionExecutor
    from soku_ppo.opponent_bridge import OpponentBridge

    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass

    k32 = ctypes.windll.kernel32
    k32.OpenEventW.restype = ctypes.c_void_p
    k32.OpenEventW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetEvent.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]

    obs_dll = ctypes.CDLL(OBS_DLL_PATH)
    obs_dll.soku_obs_build_frame.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
    ]
    obs_dll.soku_obs_build_frame.restype = ctypes.c_int

    infer_dll = ctypes.CDLL(INFER_DLL_PATH)
    infer_dll.soku_infer_create_state.restype = ctypes.c_void_p
    infer_dll.soku_infer_destroy_state.argtypes = [ctypes.c_void_p]
    infer_dll.soku_infer_reset_state.argtypes = [ctypes.c_void_p]
    infer_dll.soku_infer_step.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    infer_dll.soku_infer_step.restype = ctypes.c_int

    short_melee_ids = frozenset(i for i, a in enumerate(ACTION_ORDER) if a.value in SHORT_MELEE_NAMES)
    long_melee_ids = frozenset(i for i, a in enumerate(ACTION_ORDER) if a.value in LONG_MELEE_NAMES)
    far_melee_ids = short_melee_ids | long_melee_ids

    game = ai_proc = live = opp_bridge = opp_patterns = None
    h = ptr = shm = obs_ev = act_ev = None
    w_shms = {}
    w_views = {}
    infer_states = {}

    try:
        slot = cfg_init["slot"]
        tag = slot["tag"]
        kind = slot["kind"]
        train_side = int(cfg_init["train_side"])
        p2_char = 0 if kind == "selfplay" else int(slot["p2_char"])
        reward_cfg = cfg_init["reward_cfg"]
        norm_params = build_norm_params(cfg_init["normalization"])

        # Map Shared-Memory ActorWeights (ZERO copy, pinned in 9800X3D L3 V-Cache!)
        main_w_shm = shared_memory.SharedMemory(name=cfg_init["main_w_shm"], create=False)
        w_shms[train_side] = main_w_shm
        w_views[train_side] = np.ndarray((len(main_w_shm.buf),), dtype=np.uint8, buffer=main_w_shm.buf)
        infer_states[train_side] = infer_dll.soku_infer_create_state()

        opp_side = (1 - train_side) if kind == "selfplay" else None
        opp_greedy = bool(slot.get("opp_greedy", False))
        opp_temp = float(slot.get("opp_temperature", 1.0))
        if kind == "selfplay":
            opp_w_shm = shared_memory.SharedMemory(name=cfg_init["opp_w_shm"], create=False)
            w_shms[opp_side] = opp_w_shm
            w_views[opp_side] = np.ndarray((len(opp_w_shm.buf),), dtype=np.uint8, buffer=opp_w_shm.buf)
            infer_states[opp_side] = infer_dll.soku_infer_create_state()

        graph = ActionGraph(GRAPH_PATH)
        active_sides = (0, 1) if kind == "selfplay" else (0,)
        verify_resolver = bool(cfg_init.get("verify_resolver", False))
        resolvers = {s: FastLegalActionResolver(graph) for s in active_sides}
        ref_resolvers = {s: LegalActionResolver(graph) for s in active_sides} if verify_resolver else None
        gates = {s: DecisionGate(resolvers[s], free_selection=False) for s in active_sides}
        executors = {s: BufferedActionExecutor() for s in active_sides}
        histories = {s: FastCppSideHistory(obs_dll, norm_params, s) for s in active_sides}
        rng_states = {s: ctypes.c_uint64((os.getpid() * 0x9E3779B97F4A7C15 + (env_id + 1) * 1000003 + s * 7919) & 0xFFFFFFFFFFFFFFFF) for s in active_sides}
        c_act = ctypes.c_int(0)
        c_lp = ctypes.c_float(0.0)
        mask_u8_buf = np.zeros(NUM_ACTIONS, dtype=np.uint8)

        def cpp_infer(s_idx: int, mask_vals: np.ndarray, greedy: bool, temp: float) -> tuple[int, float]:
            new_f, rst_c = histories[s_idx].get_incremental_frames()
            n_f = len(new_f) if new_f is not None else 0
            f_ptr = new_f.ctypes.data if n_f > 0 else 0
            mask_u8_buf[:] = mask_vals
            rc = infer_dll.soku_infer_step(
                infer_states[s_idx],
                w_views[s_idx].ctypes.data,
                f_ptr,
                n_f,
                rst_c,
                mask_u8_buf.ctypes.data,
                1 if greedy else 0,
                float(temp),
                ctypes.byref(rng_states[s_idx]),
                ctypes.byref(c_act),
                ctypes.byref(c_lp),
                0,
            )
            if rc != 0:
                raise RuntimeError(f"soku_infer_step failed rc={rc}")
            return int(c_act.value), float(c_lp.value)

        env = os.environ.copy()
        env.update({
            "SOKU_FAST_PASSTHROUGH": "1",
            "SOKU_FAST_LOCKSTEP": "1",
            "SOKU_FAST_AI_LOCKSTEP": "0",
            "SOKU_FAST_INTERVAL": "1",
            "SOKU_FAST_MODE": "0",
            "SOKU_FAST_P1": "0",
            "SOKU_FAST_P2": str(p2_char),
            "SOKU_FAST_HIDE": "1",
            "SOKU_PATCH_NORENDER": "1",
            "SOKU_PATCH_UNCAP": "1",
        })
        game = subprocess.Popen([GAME_EXE], cwd=GAME_DIR, env=env)
        h, ptr, shm = open_shm(game.pid, timeout=25.0)
        if not shm:
            raise RuntimeError(f"worker {env_id} ({tag}): failed to open SHM (pid={game.pid})")
        obs_ev = k32.OpenEventW(0x00100002, 0, f"Local\\SokuFastTrain.Obs.{game.pid}")
        act_ev = k32.OpenEventW(0x00100002, 0, f"Local\\SokuFastTrain.Act.{game.pid}")

        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 40.0:
            if game.poll() is not None:
                raise RuntimeError(f"worker {env_id} ({tag}): game exited before Frame 0 ({game.returncode})")
            if shm.obsSeq >= 1:
                break
            time.sleep(0.05)
        if shm.obsSeq < 1:
            raise TimeoutError(f"worker {env_id} ({tag}): timed out waiting for Battle Frame 0")

        # Control-layer character-ID safety verification & FiLM mapping!
        obs_p1_char = int(shm.p1.characterId)
        obs_p2_char = int(shm.p2.characterId)
        if obs_p1_char != 0 or obs_p2_char != p2_char:
            raise RuntimeError(f"worker {env_id} ({tag}): char mismatch! expected (0, {p2_char}), got ({obs_p1_char}, {obs_p2_char})")

        char_dropout_prob = float(cfg_init.get("char_dropout_prob", 0.0))
        force_char_id = cfg_init.get("force_char_id", None)
        char_remap = cfg_init.get("char_remap", None)
        char_mappers = {
            s_idx: CharIdMapper(
                remap=char_remap,
                force_id=force_char_id if s_idx == train_side else None,
                expected_raw_id=(p2_char if s_idx == 0 else 0),
                strict_expected=True,
            )
            for s_idx in active_sides
        }
        dropout_rng = np.random.default_rng((os.getpid() * 10007 + env_id * 997 + 17) & 0xFFFFFFFF)
        round_opp_chars = {
            s_idx: char_mappers[s_idx].resolve(obs_p2_char if s_idx == 0 else obs_p1_char)
            for s_idx in active_sides
        }

        cur_seq = int(shm.obsSeq)
        live = LiveSession(game.pid, control_opponent=False)

        if kind == "selfplay":
            opp_patterns = PatternLockReader(game.pid)
            opp_bridge = OpponentBridge(game.pid)
        else:
            pack = Path(cfg_init["pack"])
            ai_proc = subprocess.Popen(
                [
                    str(pack / "th123_ai_fast_lockstep.exe"),
                    "--pid", str(game.pid),
                    "--player", "2",
                    "--input-backend", "bridge",
                    "--script", slot["ai_script"],
                    "--start-gate", cfg_init["gate_name"],
                    "--lockstep",
                ],
                cwd=str(pack),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 20.0:
                if ai_proc.poll() is not None:
                    raise RuntimeError(f"worker {env_id} ({tag}): lockstep God AI exited early ({ai_proc.returncode})")
                if shm.aiLockstepEnabled == 1:
                    break
                time.sleep(0.02)
            if shm.aiLockstepEnabled != 1:
                raise TimeoutError(f"worker {env_id} ({tag}): lockstep God AI failed to attach")

        conn.send(("READY", env_id, tag, game.pid, obs_p2_char))

        round_active = False
        previous = None
        current_raws = {s: RawKeyState() for s in active_sides}
        last_rematch = int(shm.rematchCount)
        match_dmg_dealt = match_dmg_recv = match_frames = match_rw = match_rl = 0
        match_far_whiffs = match_melee_attempts = missed_terminals = 0
        match_reward = 0.0

        def read_bridge_states():
            live.control.heartbeat = time.monotonic()
            frames, _ = live.stream.read(require_resources=False)
            if not frames:
                return None, None
            payload = frames[-1][1]
            if payload.resources_frame is None:
                payload.resources_frame = live.stream._read_matching_resources(payload)
            if payload.resources_frame is None:
                for _ in range(10):
                    payload.resources_frame = live.stream._read_matching_resources(payload)
                    if payload.resources_frame is not None:
                        break
                    time.sleep(0.0005)
            states = {}
            for s_idx in active_sides:
                st = from_payload(payload, live.debug.read_matching(payload, s_idx), s_idx)
                if st.in_battle and st.combat_valid:
                    reader = live.patterns if s_idx == 0 else opp_patterns
                    addr = int(payload.combat.players[s_idx].address)
                    st = replace(st, pattern_locks=reader.read(addr, st.round))
                    seqs, height, grav, pose_f = reader.input_phase_data(
                        addr, st.action, st.action_block, st.x, st.pose, st.action_frame,
                        snapshot_pose_frame=st.pose_frame,
                    )
                    st = replace(st, loaded_sequences=seqs, ground_height=height, gravity_y=grav, pose_frame=pose_f)
                states[s_idx] = st
            other_score = int(payload.right.score) if train_side == 0 else int(payload.left.score)
            return (states, other_score), payload

        def send_inputs():
            live.send(current_raws[0])
            if opp_bridge is not None:
                h_k, v_k, a_k, b_k, c_k, d_k = current_raws[1].signature
                opp_bridge.send(horizontal=h_k, vertical=v_k, buttons=a_k | (b_k << 1) | (c_k << 2) | (d_k << 3))

        def wait_next_frame():
            nonlocal cur_seq
            tgt = cur_seq + 1
            t_w = time.perf_counter()
            while shm.obsSeq < tgt:
                if game.poll() is not None:
                    raise RuntimeError(f"worker {env_id} ({tag}): game exited ({game.returncode})")
                if ai_proc is not None and ai_proc.poll() is not None:
                    raise RuntimeError(f"worker {env_id} ({tag}): God AI exited ({ai_proc.returncode})")
                if time.perf_counter() - t_w > 25.0:
                    raise TimeoutError(f"worker {env_id} ({tag}): lockstep timeout obs={shm.obsSeq} act={shm.actSeq}")
                k32.WaitForSingleObject(obs_ev, 5)
            cur_seq = int(shm.obsSeq)

        def reset_round_executors():
            for s_idx in active_sides:
                executors[s_idx] = BufferedActionExecutor()
                current_raws[s_idx] = RawKeyState()

        def run_phase(mode: str, target_decisions: int, greedy: bool, temperature: float, max_secs: float = 0.0):
            nonlocal round_active, previous, last_rematch, missed_terminals
            nonlocal match_dmg_dealt, match_dmg_recv, match_reward, match_frames
            nonlocal match_rw, match_rl, match_far_whiffs, match_melee_attempts

            is_rollout = (mode == "ROLLOUT")
            for s_idx in active_sides:
                raw_opp = int(shm.p2.characterId) if s_idx == 0 else int(shm.p1.characterId)
                mapped_cid = char_mappers[s_idx].resolve(raw_opp)
                if not is_rollout or not round_active:
                    round_opp_chars[s_idx] = mapped_cid
            for h_s in histories.values():
                h_s.committed_fid = -1
            for st_ptr in infer_states.values():
                infer_dll.soku_infer_reset_state(st_ptr)
            if is_rollout:
                histories[train_side].start_recording()

            rows = []
            matches = []
            pending = None
            rw = rl = wd = td = 0
            es = {s: 0 for s in active_sides}
            et = {s: 0 for s in active_sides}
            act_counts = np.zeros(len(ACTION_ORDER), dtype=np.int64)
            bf0 = int(shm.totalBattleFrames)
            step_iter = 0
            t_phase0 = time.perf_counter()
            whiff_pen = float(reward_cfg.get("whiff_penalty", 0.0))
            time_pen = float(reward_cfg.get("time_penalty", 0.0))

            t_bridge = t_obs = t_infer = t_game = t_exec = t_gate = t_send = 0.0
            n_infer_calls = non_battle_steps = resolver_checks = resolver_mismatches = 0
            no_dmg_frames = 0
            stalemate_breaks = 0

            def record_exec(s_idx):
                ex = executors[s_idx]
                if ex.record is not None and not ex.busy:
                    et[s_idx] += 1
                    if str(ex.record.result) == "SUCCESS":
                        es[s_idx] += 1
                    ex.record = None

            def close_pending(frame_num: int, terminal: bool):
                nonlocal pending, match_far_whiffs, match_reward
                if pending is None:
                    return None
                row = pending
                pending = None
                df = frame_num - row.pop("start_frame")
                if df <= 0:
                    return None
                far_whiff = bool(
                    row.pop("is_far_melee")
                    and row["damage_dealt"] == 0
                    and not row.pop("had_contact")
                )
                if far_whiff:
                    match_far_whiffs += 1
                    if whiff_pen > 0.0:
                        row["reward"] -= whiff_pen
                        match_reward -= whiff_pen
                row["far_whiff"] = far_whiff
                row["delta_frames"] = int(df)
                row["terminated"] = bool(terminal)
                row["boundary"] = bool(terminal)
                row["next_obs_override"] = None
                return row

            def drop_pending_with_override():
                nonlocal pending
                if pending is not None:
                    if rows and not rows[-1]["terminated"] and not rows[-1]["boundary"]:
                        rows[-1]["boundary"] = True
                        rows[-1]["next_obs_override"] = (pending["frame_indices"], pending["mask"])
                    pending = None

            while True:
                step_iter += 1
                if not is_rollout:
                    if max_secs > 0.0 and (step_iter & 15) == 0 and (time.perf_counter() - t_phase0) >= max_secs:
                        break
                    if (step_iter & 15) == 0 and conn.poll(0):
                        if conn.recv()[0] == "STOP":
                            break
                else:
                    if len(rows) >= target_decisions:
                        break
                    if (step_iter & 63) == 0 and conn.poll(0):
                        if conn.recv()[0] == "STOP":
                            break

                rem = int(shm.rematchCount)
                if rem > last_rematch:
                    if round_active:
                        missed_terminals += 1
                    mw_p1 = int(shm.lastMatchWinner)
                    train_won = (mw_p1 > 0) if train_side == 0 else (mw_p1 < 0)
                    md = dict(
                        env=env_id, tag=tag, win=train_won,
                        dmg_dealt=match_dmg_dealt, dmg_recv=match_dmg_recv,
                        reward=match_reward, frames=match_frames,
                        round_wins=match_rw, round_losses=match_rl,
                        far_whiffs=match_far_whiffs, melee_attempts=match_melee_attempts,
                    )
                    matches.append(md)
                    if not is_rollout:
                        conn.send(("MATCH", env_id, md))
                    match_dmg_dealt = match_dmg_recv = match_frames = match_rw = match_rl = 0
                    match_far_whiffs = match_melee_attempts = 0
                    match_reward = 0.0
                    last_rematch = rem

                tb0 = time.perf_counter()
                pair, payload = read_bridge_states()
                t_bridge += time.perf_counter() - tb0

                if pair is None or payload is None or payload.resources_frame is None:
                    non_battle_steps += 1
                    for s_idx in active_sides:
                        current_raws[s_idx] = RawKeyState()
                    ts0 = time.perf_counter()
                    send_inputs()
                    t_send += time.perf_counter() - ts0
                    shm.actSeq = cur_seq
                    k32.SetEvent(act_ev)
                    tg0 = time.perf_counter()
                    wait_next_frame()
                    t_game += time.perf_counter() - tg0
                    continue

                states, other_score = pair
                s = states[train_side]
                prev = previous
                contiguous = (
                    prev is not None
                    and (s.pid, s.round) == (prev[0].pid, prev[0].round)
                    and s.frame == prev[0].frame + 1
                )
                terminal = bool(
                    round_active and prev is not None and s.pid == prev[0].pid and s.scene == 5
                    and (s.hp <= 0 or s.opponent_hp <= 0 or s.score > prev[0].score or other_score > prev[1])
                )
                reset_terminal = bool(
                    terminal and prev[0].in_battle
                    and (s.round != prev[0].round or s.frame <= prev[0].frame)
                )
                reward_adjacent = contiguous or reset_terminal
                frame_for_close = (prev[0].frame + 1) if reset_terminal else s.frame

                if prev is not None and not reward_adjacent and round_active:
                    drop_pending_with_override()
                    reset_round_executors()
                    if (s.pid, s.round) != (prev[0].pid, prev[0].round):
                        for h_s in histories.values():
                            h_s.clear()
                        for st_ptr in infer_states.values():
                            infer_dll.soku_infer_reset_state(st_ptr)

                winner = 0
                if terminal:
                    winner = int(s.opponent_hp <= 0) - int(s.hp <= 0)
                    if not winner:
                        winner = int(s.score > prev[0].score) - int(other_score > prev[1])

                if round_active and reward_adjacent:
                    dd = max(0, prev[0].opponent_hp - s.opponent_hp)
                    dr = max(0, prev[0].hp - s.hp)
                    if dd > 0 or dr > 0:
                        no_dmg_frames = 0
                    else:
                        no_dmg_frames += 1
                    match_dmg_dealt += dd
                    match_dmg_recv += dr
                    match_frames += 1
                    rew = dd * reward_cfg["damage_reward"] - dr * reward_cfg["damage_penalty"] - time_pen
                    if terminal:
                        rew += winner * reward_cfg["round_reward"]
                    match_reward += rew
                    if pending is not None:
                        offset = max(0, frame_for_close - pending["start_frame"] - 1)
                        pending["reward"] += (reward_cfg["gamma"] ** offset) * rew
                        pending["damage_dealt"] += dd
                        pending["damage_received"] += dr
                        if s.contact or s.hitstop > 0 or dd > 0:
                            pending["had_contact"] = True

                if terminal:
                    row = close_pending(frame_for_close, True)
                    if row is not None and is_rollout:
                        rows.append(row)
                    if winner > 0:
                        rw += 1
                        match_rw += 1
                    elif winner < 0:
                        rl += 1
                        match_rl += 1
                    round_active = False
                    reset_round_executors()
                    previous = (s, other_score)
                    send_inputs()
                    shm.actSeq = cur_seq
                    k32.SetEvent(act_ev)
                    tg0 = time.perf_counter()
                    wait_next_frame()
                    t_game += time.perf_counter() - tg0
                    continue

                if not s.in_battle or s.hp <= 0 or s.opponent_hp <= 0:
                    non_battle_steps += 1
                    round_active = False
                    drop_pending_with_override()
                    reset_round_executors()
                    previous = (s, other_score)
                    ts0 = time.perf_counter()
                    send_inputs()
                    t_send += time.perf_counter() - ts0
                    shm.actSeq = cur_seq
                    k32.SetEvent(act_ev)
                    tg0 = time.perf_counter()
                    wait_next_frame()
                    t_game += time.perf_counter() - tg0
                    continue

                if not round_active:
                    round_active = True
                    no_dmg_frames = 0
                    drop_pending_with_override()
                    reset_round_executors()
                    for s_idx in active_sides:
                        raw_opp = int(shm.p2.characterId) if s_idx == 0 else int(shm.p1.characterId)
                        cid = char_mappers[s_idx].resolve(raw_opp)
                        if is_rollout and s_idx == train_side and char_dropout_prob > 0.0 and dropout_rng.random() < char_dropout_prob:
                            cid = UNKNOWN_CHAR_ID
                        round_opp_chars[s_idx] = cid

                decorated_train = None
                for s_idx in active_sides:
                    ex = executors[s_idx]
                    resv = resolvers[s_idx]
                    gt = gates[s_idx]
                    hist = histories[s_idx]

                    te0 = time.perf_counter()
                    st = ex.decorate_state(states[s_idx])
                    t_exec += time.perf_counter() - te0

                    to0 = time.perf_counter()
                    hist.push(st, payload, round_opp_chars[s_idx])
                    t_obs += time.perf_counter() - to0

                    te1 = time.perf_counter()
                    if ex.busy and ex.awaiting_activation and ex._pending is None:
                        reason = resv.update_executor_permission(ex, st)
                        if reason:
                            ex.interrupt(reason)

                    raw_k = ex.tick(st)
                    st = ex.decorate_state(st)
                    record_exec(s_idx)
                    t_exec += time.perf_counter() - te1

                    tg_req0 = time.perf_counter()
                    req_act = gt.should_request_action(st, ex)
                    t_gate += time.perf_counter() - tg_req0
                    if verify_resolver and req_act and (resolver_checks < 400):
                        resolver_checks += 1
                        ref_m = ref_resolvers[s_idx].resolve_legal_actions(st).values
                        if gt.mask.values != ref_m:
                            resolver_mismatches += 1
                            diffs = [ACTION_ORDER[i].value for i in range(len(ref_m)) if gt.mask.values[i] != ref_m[i]]
                            raise RuntimeError(f"FastLegalActionResolver PARITY MISMATCH on act={st.action} blk={st.action_block} frm={st.action_frame} air={st.airborne} dis={st.disabled}: diffs={diffs[:10]}")

                    if req_act:
                        skip_dec = False
                        if ex.busy:
                            ex.finish_verification(st)
                            raw_k = ex.output
                            record_exec(s_idx)
                            if ex.input_recovery_active(st):
                                raw_k = RawKeyState()
                                skip_dec = True
                        if not skip_dec:
                            mask_vals = np.asarray(gt.mask.values, dtype=bool)
                            use_g = greedy if s_idx == train_side else opp_greedy
                            use_t = temperature if s_idx == train_side else opp_temp
                            if not is_rollout and s_idx == train_side and use_g and no_dmg_frames >= 1800:
                                use_g = False
                                use_t = 0.8
                                no_dmg_frames = 1500
                                stalemate_breaks += 1
                            ti0 = time.perf_counter()
                            act_idx, logp = cpp_infer(s_idx, mask_vals, use_g, use_t)
                            t_infer += time.perf_counter() - ti0
                            n_infer_calls += 1

                            if s_idx == train_side:
                                td += 1
                                act_counts[act_idx] += 1
                                if act_idx == 0:
                                    wd += 1
                                is_far_melee = False
                                if act_idx in far_melee_ids:
                                    match_melee_attempts += 1
                                    dist_xy = math.hypot(st.x - st.opponent_x, st.y - st.opponent_y)
                                    thr = 210.0 if act_idx in short_melee_ids else 270.0
                                    if dist_xy > thr:
                                        is_far_melee = True
                                closed = close_pending(st.frame, False)
                                if closed is not None and is_rollout:
                                    rows.append(closed)

                            action = ACTION_ORDER[act_idx]
                            ex.start(action, st, resv.execution_context(action, st))
                            reason = resv.update_executor_permission(ex, st)
                            if reason:
                                ex.interrupt(reason)
                            raw_k = ex.tick(st)

                            if s_idx == train_side:
                                pending = dict(
                                    frame_indices=hist.get_current_roll_indices() if is_rollout else None,
                                    mask=mask_vals.copy() if is_rollout else None,
                                    action=act_idx,
                                    log_prob=logp,
                                    reward=0.0,
                                    start_frame=int(st.frame),
                                    damage_dealt=0,
                                    damage_received=0,
                                    is_far_melee=is_far_melee,
                                    had_contact=False,
                                )

                    current_raws[s_idx] = raw_k
                    if s_idx == train_side:
                        decorated_train = st

                previous = (decorated_train, other_score)
                ts0 = time.perf_counter()
                send_inputs()
                t_send += time.perf_counter() - ts0
                shm.actSeq = cur_seq
                k32.SetEvent(act_ev)
                tg0 = time.perf_counter()
                wait_next_frame()
                t_game += time.perf_counter() - tg0

            delta_bf = int(shm.totalBattleFrames) - bf0
            phase_dt = time.perf_counter() - t_phase0
            opp_es = es[opp_side] if opp_side is not None else 0
            opp_et = et[opp_side] if opp_side is not None else 0
            prof = dict(
                steps=step_iter, bf=delta_bf, non_battle=non_battle_steps, phase_dt=phase_dt,
                t_game=t_game, t_bridge=t_bridge, t_obs=t_obs, t_exec=t_exec, t_gate=t_gate, t_infer=t_infer, t_send=t_send,
                n_infer=n_infer_calls, resolver_checks=resolver_checks, resolver_mismatches=resolver_mismatches,
                stalemate_breaks=stalemate_breaks,
            )
            if not is_rollout:
                conn.send(("EVAL_DONE", env_id, dict(
                    tag=tag, rw=rw, rl=rl,
                    es=es[train_side], et=et[train_side],
                    opp_es=opp_es, opp_et=opp_et,
                    wd=wd, td=td, bf=delta_bf, missed=missed_terminals,
                    act_counts=act_counts.tolist(), prof=prof,
                )))
            else:
                tail_obs = None
                if rows and not rows[-1]["terminated"] and not rows[-1]["boundary"]:
                    rows[-1]["boundary"] = True
                    if pending is not None:
                        tail_obs = (pending["frame_indices"], pending["mask"])
                pending = None
                roll_arr = histories[train_side].stop_recording()
                conn.send(("ROLLOUT_DONE", env_id, dict(
                    tag=tag,
                    roll_arr=roll_arr,
                    rows=rows,
                    tail_obs=tail_obs,
                    matches=matches,
                    rw=rw, rl=rl,
                    es=es[train_side], et=et[train_side],
                    opp_es=opp_es, opp_et=opp_et,
                    wd=wd, td=td, bf=delta_bf, missed=missed_terminals,
                    prof=prof,
                )))

        while True:
            cmd = conn.recv()
            op = cmd[0]
            if op == "START_EVAL":
                _, greedy, temp, max_secs = cmd
                run_phase("EVAL", 0, greedy, temp, max_secs=max_secs)
            elif op == "ROLLOUT":
                _, target_dec, temp = cmd
                run_phase("ROLLOUT", target_dec, False, temp)
            elif op == "STOP":
                pass
            elif op == "SHUTDOWN":
                break
    except BaseException:
        try:
            conn.send(("ERROR", env_id, traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            if shm is not None:
                shm.lockstepEnabled = 0
                shm.aiLockstepEnabled = 0
                if act_ev:
                    k32.SetEvent(act_ev)
        except Exception:
            pass
        for st_ptr in infer_states.values():
            try: infer_dll.soku_infer_destroy_state(st_ptr)
            except Exception: pass
        for s_obj in w_shms.values():
            try: s_obj.close()
            except Exception: pass
        if opp_bridge is not None:
            try:
                opp_bridge.send(enabled=False)
                opp_bridge.close()
            except Exception:
                pass
        if opp_patterns is not None:
            try: opp_patterns.close()
            except Exception: pass
        if live is not None:
            try: live.close()
            except Exception: pass
        if obs_ev: k32.CloseHandle(obs_ev)
        if act_ev: k32.CloseHandle(act_ev)
        if h is not None:
            close_shm(h, ptr)
        for p in (ai_proc, game):
            if p and p.poll() is None:
                try: p.terminate()
                except Exception: pass
        for p in (ai_proc, game):
            if p:
                try: p.wait(timeout=2)
                except Exception:
                    try: p.kill()
                    except Exception: pass


class FastCppLeaguePool:
    def __init__(
        self,
        slots: list[dict],
        train_side: int,
        normalization: dict,
        reward_cfg: dict,
        main_state_dict: dict,
        verify_resolver: bool = False,
        char_dropout_prob: float = 0.0,
        force_char_id: int | None = None,
        char_remap: dict[int, int] | None = None,
    ):
        import torch
        from pack_infer_weights import pack_actor_weights

        self.slots = slots
        self.num_envs = len(slots)
        self.train_side = train_side
        self.pack = ensure_godai_pack()
        self._pack_fn = pack_actor_weights

        k32 = ctypes.windll.kernel32
        k32.CreateEventW.restype = ctypes.c_void_p
        k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        self._k32 = k32

        tag_id = f"{os.getpid()}.{time.time_ns()}"
        self.gate_name = f"Local\\SokuCppFastGate.{tag_id}"
        self.gate_ev = k32.CreateEventW(None, 1, 1, self.gate_name)

        # Shared Memory weight buffers (12 MB each, shared across ALL workers -> pinned in 9800X3D L3!)
        self._w_ver = 1
        main_blob = pack_actor_weights(main_state_dict, version=self._w_ver)
        self._w_size = len(main_blob)
        self.w_shms: dict[str, shared_memory.SharedMemory] = {}

        def make_w_shm(key: str, blob: bytes) -> str:
            sname = f"SokuFastW_{os.getpid()}_{key}_{time.time_ns() & 0xFFFF}"
            sh = shared_memory.SharedMemory(name=sname, create=True, size=len(blob))
            sh.buf[:len(blob)] = blob
            self.w_shms[key] = sh
            return sname

        self.main_w_name = make_w_shm("main", main_blob)
        self._snap_ver = 1
        self.snap_w_name = None

        opp_shm_by_ckpt: dict[str, str] = {}
        for i, sl in enumerate(slots):
            if sl["kind"] == "selfplay":
                if sl.get("opp_is_self"):
                    if self.snap_w_name is None:
                        self.snap_w_name = make_w_shm("snap", main_blob)
                    sl["_opp_w_shm"] = self.snap_w_name
                else:
                    ck = str(sl["opp_ckpt"])
                    if ck not in opp_shm_by_ckpt:
                        pkg = torch.load(ck, map_location="cpu", weights_only=False)
                        sd = pkg["weights"] if isinstance(pkg, dict) and "weights" in pkg else pkg
                        opp_shm_by_ckpt[ck] = make_w_shm(f"opp{len(opp_shm_by_ckpt)}", pack_actor_weights(sd, version=1))
                    sl["_opp_w_shm"] = opp_shm_by_ckpt[ck]

        self.ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        try:
            for i, slot in enumerate(slots):
                cfg_init = dict(
                    slot=slot,
                    train_side=train_side,
                    normalization=normalization,
                    reward_cfg=reward_cfg,
                    gate_name=self.gate_name,
                    pack=str(self.pack),
                    main_w_shm=self.main_w_name,
                    opp_w_shm=slot.get("_opp_w_shm"),
                    verify_resolver=verify_resolver,
                    char_dropout_prob=char_dropout_prob,
                    force_char_id=force_char_id,
                    char_remap=char_remap,
                )
                parent_conn, child_conn = self.ctx.Pipe()
                p = self.ctx.Process(target=worker_main_cpp_infer, args=(i, child_conn, cfg_init), daemon=False)
                p.start()
                child_conn.close()
                self.conns.append(parent_conn)
                self.procs.append(p)
                time.sleep(0.15)

            ready = 0
            pending = set(self.conns)
            t0 = time.perf_counter()
            while pending:
                if time.perf_counter() - t0 > 75.0:
                    raise TimeoutError(f"Only {ready}/{self.num_envs} C++ AVX2 workers READY within 75s")
                for c in conn_wait(list(pending), timeout=2.0):
                    msg = c.recv()
                    if msg[0] == "READY":
                        ready += 1
                        pending.remove(c)
                    elif msg[0] == "ERROR":
                        raise RuntimeError(f"Worker {msg[1]} init error:\n{msg[2]}")
            tags_summary = {}
            for s in slots:
                tags_summary[s["tag"]] = tags_summary.get(s["tag"], 0) + 1
            boot_s = time.perf_counter() - t0
            print(f"[CPP-AVX2-POOL] {self.num_envs}/{self.num_envs} ZERO-TORCH C++ Obs+Infer workers READY in {boot_s:.1f}s | L3-Shared 12MB Weights | slots={tags_summary}", flush=True)
        except BaseException:
            self.close()
            raise

    def refresh_main_weights(self, state_dict: dict):
        self._w_ver += 1
        blob = self._pack_fn(state_dict, version=self._w_ver)
        self.w_shms["main"].buf[:len(blob)] = blob

    def refresh_snap_weights(self, state_dict: dict):
        if "snap" in self.w_shms:
            self._snap_ver += 1
            blob = self._pack_fn(state_dict, version=self._snap_ver)
            self.w_shms["snap"].buf[:len(blob)] = blob

    def run_eval(self, target_matches: int = 0, matches_per_tag: int = 0, max_secs: float = 0.0, greedy: bool = True, temperature: float = 1.0) -> dict:
        t0 = time.perf_counter()
        unique_tags = sorted({s["tag"] for s in self.slots})
        for c in self.conns:
            c.send(("START_EVAL", greedy, temperature, max_secs))

        matches_by_tag: dict[str, list] = {t: [] for t in unique_tags}
        all_matches = []
        stopped_envs = set()
        done_stats = []
        active = set(self.conns)
        last_hb = time.perf_counter()

        while active:
            for c in conn_wait(list(active), timeout=3.0):
                msg = c.recv()
                op = msg[0]
                if op == "MATCH":
                    md = msg[2]
                    all_matches.append(md)
                    matches_by_tag[md["tag"]].append(md)
                    if matches_per_tag > 0:
                        if len(matches_by_tag[md["tag"]]) >= matches_per_tag:
                            for idx, sl in enumerate(self.slots):
                                if sl["tag"] == md["tag"] and idx not in stopped_envs:
                                    stopped_envs.add(idx)
                                    self.conns[idx].send(("STOP",))
                    elif target_matches > 0 and len(all_matches) >= target_matches:
                        for idx in range(self.num_envs):
                            if idx not in stopped_envs:
                                stopped_envs.add(idx)
                                self.conns[idx].send(("STOP",))
                elif op == "EVAL_DONE":
                    done_stats.append(msg[2])
                    active.remove(c)
                elif op == "ERROR":
                    raise RuntimeError(f"Worker {msg[1]} error during EVAL:\n{msg[2]}")
            if time.perf_counter() - last_hb >= 10.0:
                last_hb = time.perf_counter()
                per_s = " ".join(f"{t}:{len(matches_by_tag[t])}" for t in unique_tags)
                print(f"  [HB] t={last_hb-t0:.1f}s matches={len(all_matches)} [{per_s}] active={len(active)}/{self.num_envs}", flush=True)

        dt = time.perf_counter() - t0
        if matches_per_tag > 0:
            m = []
            for t in unique_tags:
                m.extend(matches_by_tag[t][:matches_per_tag])
        elif target_matches > 0:
            m = all_matches[:target_matches]
        else:
            m = all_matches

        mw = sum(1 for x in m if x["win"])
        rw = sum(x["round_wins"] for x in m)
        rl = sum(x["round_losses"] for x in m)
        es = sum(d["es"] for d in done_stats)
        et = sum(d["et"] for d in done_stats)
        wd = sum(d["wd"] for d in done_stats)
        td = sum(d["td"] for d in done_stats)
        df = sum(d["bf"] for d in done_stats)
        missed = sum(d.get("missed", 0) for d in done_stats)

        tot_steps = max(1, sum(d["prof"]["steps"] for d in done_stats))
        tot_inf_n = max(1, sum(d["prof"]["n_infer"] for d in done_stats))
        prof_summary = dict(
            steps=tot_steps,
            bf=df,
            non_battle=sum(d["prof"].get("non_battle", 0) for d in done_stats),
            game_ms_per_f=round(sum(d["prof"]["t_game"] for d in done_stats) * 1000.0 / tot_steps, 3),
            bridge_ms_per_f=round(sum(d["prof"]["t_bridge"] for d in done_stats) * 1000.0 / tot_steps, 3),
            obs_ms_per_f=round(sum(d["prof"]["t_obs"] for d in done_stats) * 1000.0 / tot_steps, 4),
            exec_ms_per_f=round(sum(d["prof"].get("t_exec", 0.0) for d in done_stats) * 1000.0 / tot_steps, 3),
            gate_ms_per_f=round(sum(d["prof"].get("t_gate", 0.0) for d in done_stats) * 1000.0 / tot_steps, 3),
            infer_ms_per_f=round(sum(d["prof"]["t_infer"] for d in done_stats) * 1000.0 / tot_steps, 4),
            send_ms_per_f=round(sum(d["prof"].get("t_send", 0.0) for d in done_stats) * 1000.0 / tot_steps, 3),
            infer_ms_per_dec=round(sum(d["prof"]["t_infer"] for d in done_stats) * 1000.0 / tot_inf_n, 3),
            resolver_checks=sum(d["prof"].get("resolver_checks", 0) for d in done_stats),
            resolver_mismatches=sum(d["prof"].get("resolver_mismatches", 0) for d in done_stats),
            stalemate_breaks=sum(d["prof"].get("stalemate_breaks", 0) for d in done_stats),
            per_window_fps=round(float(np.mean([d["bf"] / max(d["prof"]["phase_dt"], 1e-6) for d in done_stats])), 1),
        )

        per_tag = {}
        for x in m:
            per_tag.setdefault(x["tag"], []).append(x)
        tag_stats = {
            t: dict(
                n=len(xs),
                wins=sum(1 for a in xs if a["win"]),
                wr=round(sum(1 for a in xs if a["win"]) / max(1, len(xs)), 4),
                round_wins=sum(a["round_wins"] for a in xs),
                round_total=sum(a["round_wins"] + a["round_losses"] for a in xs),
                far_whiffs=round(float(np.mean([a["far_whiffs"] for a in xs])), 2),
                dmg_dealt=round(float(np.mean([a["dmg_dealt"] for a in xs])), 0),
                dmg_recv=round(float(np.mean([a["dmg_recv"] for a in xs])), 0),
            )
            for t, xs in sorted(per_tag.items())
        }
        tot_melee = sum(x["melee_attempts"] for x in m)
        tot_whiffs = sum(x["far_whiffs"] for x in m)

        return dict(
            matches=len(m),
            match_wins=mw,
            match_winrate=mw / max(1, len(m)),
            round_wins=rw,
            round_total=rw + rl,
            round_winrate=rw / max(1, rw + rl),
            missed_terminals=missed,
            avg_dmg_dealt=float(np.mean([x["dmg_dealt"] for x in m])) if m else 0.0,
            avg_dmg_recv=float(np.mean([x["dmg_recv"] for x in m])) if m else 0.0,
            avg_reward=float(np.mean([x["reward"] for x in m])) if m else 0.0,
            far_whiffs_per_match=float(tot_whiffs) / max(1, len(m)),
            far_whiff_pct_of_melee=100.0 * tot_whiffs / max(1, tot_melee),
            exec_success_rate=es / max(1, et),
            wait_pct=100.0 * wd / max(1, td),
            per_tag=tag_stats,
            battle_frames=df,
            fps=round(df / max(dt, 1e-6), 1),
            per_window_fps=prof_summary["per_window_fps"],
            elapsed_s=round(dt, 2),
            profile=prof_summary,
        )

    def collect_rollout(self, total_decisions: int, temperature: float = 1.0):
        per_worker = max(32, math.ceil(total_decisions / self.num_envs))
        t0 = time.perf_counter()
        for c in self.conns:
            c.send(("ROLLOUT", per_worker, temperature))
        results = [None] * self.num_envs
        pending = set(self.conns)
        while pending:
            for c in conn_wait(list(pending), timeout=5.0):
                msg = c.recv()
                if msg[0] == "ROLLOUT_DONE":
                    results[msg[1]] = msg[2]
                    pending.remove(c)
                elif msg[0] == "ERROR":
                    raise RuntimeError(f"Worker {msg[1]} error during ROLLOUT:\n{msg[2]}")
        dt = time.perf_counter() - t0
        return results, dt

    def close(self):
        for c in self.conns:
            try: c.send(("SHUTDOWN",))
            except Exception: pass
        for p in self.procs:
            try: p.join(timeout=5.0)
            except Exception: pass
            if p.is_alive():
                try: p.terminate()
                except Exception: pass
        for c in self.conns:
            try: c.close()
            except Exception: pass
        for sh in self.w_shms.values():
            try: sh.close()
            except Exception: pass
            try: sh.unlink()
            except Exception: pass
        if self.gate_ev:
            self._k32.CloseHandle(self.gate_ev)


# ---------------------------------------------------------------------------
# Self-Contained FiLM-Aware PPO v3 Update (Includes opponent_char_id!)
# ---------------------------------------------------------------------------
def gather_obs_tensors_v3(roll_arr: np.ndarray, index_arrays: list[np.ndarray], masks: list[np.ndarray]):
    import torch
    M = len(index_arrays)
    idx_mat = np.zeros((M, FRAME_HISTORY), dtype=np.int64)
    valid = np.zeros((M, FRAME_HISTORY), dtype=bool)
    for i, idxs in enumerate(index_arrays):
        L = min(len(idxs), FRAME_HISTORY)
        if L > 0:
            idx_mat[i, FRAME_HISTORY - L :] = idxs[-L:]
            valid[i, FRAME_HISTORY - L :] = True
    gathered = roll_arr[idx_mat]
    out = {k: torch.from_numpy(np.ascontiguousarray(gathered[k])) for k in OBS_FIELD_NAMES}
    out["frame_valid"] = torch.from_numpy(valid)
    out["mask"] = torch.from_numpy(np.stack(masks))
    return out


def compute_frame_gae_v3(rows: list[dict], gamma: float, lam: float):
    adv = np.zeros(len(rows), dtype=np.float32)
    vals = np.asarray([r["value"] for r in rows], dtype=np.float32)
    following = 0.0
    for i in range(len(rows) - 1, -1, -1):
        r = rows[i]
        disc = gamma ** r["delta_frames"]
        delta = r["reward"] + disc * (not r["terminated"]) * r["next_value"] - r["value"]
        following = delta + disc * (lam ** r["delta_frames"]) * (not r["boundary"]) * following
        adv[i] = following
    return adv, adv + vals


def ppo_update_v3(actor, bc_ref, critic, actor_opt, critic_opt, worker_results, device, cfg, update_idx, actor_unlocked):
    import torch
    from torch.nn import functional as F

    t_upd0 = time.perf_counter()
    mb_size = cfg["minibatch_size"]
    critic.eval()
    obs_chunks, all_rows, all_adv, all_ret = [], [], [], []

    for res in worker_results:
        rows = res["rows"]
        if not rows:
            continue
        roll_arr = res["roll_arr"]
        M = len(rows)
        extra_idxs, extra_masks, extra_map = [], [], {}
        for i, r in enumerate(rows):
            if r["next_obs_override"] is not None:
                extra_map[i] = M + len(extra_idxs)
                extra_idxs.append(r["next_obs_override"][0])
                extra_masks.append(r["next_obs_override"][1])
        tail_pos = None
        if res["tail_obs"] is not None:
            tail_pos = M + len(extra_idxs)
            extra_idxs.append(res["tail_obs"][0])
            extra_masks.append(res["tail_obs"][1])

        w_obs_cpu = gather_obs_tensors_v3(
            roll_arr,
            [r["frame_indices"] for r in rows] + extra_idxs,
            [r["mask"] for r in rows] + extra_masks,
        )
        total_w = M + len(extra_idxs)
        vals_list = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, total_w, mb_size * 2):
                e = min(s + mb_size * 2, total_w)
                vals_list.append(critic({k: v[s:e].to(device, non_blocking=True) for k, v in w_obs_cpu.items()}).float().cpu().numpy())
        vals_all = np.concatenate(vals_list, axis=0)

        for i, r in enumerate(rows):
            r["value"] = float(vals_all[i])
            if r["terminated"]:
                r["next_value"] = 0.0
            elif i in extra_map:
                r["next_value"] = float(vals_all[extra_map[i]])
            elif i + 1 < M:
                r["next_value"] = float(vals_all[i + 1])
            elif tail_pos is not None:
                r["next_value"] = float(vals_all[tail_pos])
            else:
                r["next_value"] = 0.0
        rows[-1]["boundary"] = True

        adv_w, ret_w = compute_frame_gae_v3(rows, cfg["gamma"], cfg["gae_lambda"])
        all_rows.extend(rows)
        all_adv.append(adv_w)
        all_ret.append(ret_w)
        obs_chunks.append({k: v[:M] for k, v in w_obs_cpu.items()})

    all_obs_cpu = {k: torch.cat([ch[k] for ch in obs_chunks], dim=0) for k in obs_chunks[0]}
    del obs_chunks

    rows = all_rows
    N = len(rows)
    adv_np = np.concatenate(all_adv)
    ret_np = np.concatenate(all_ret)
    val_np = np.asarray([r["value"] for r in rows], dtype=np.float32)
    ev_before = float(1.0 - np.var(ret_np - val_np) / max(np.var(ret_np), 1e-8))

    last_cids = all_obs_cpu["opponent_char_id"][:, -1].numpy()
    unknown_pct = float((last_cids == 20).mean() * 100.0)

    deltas_np = np.asarray([r["delta_frames"] for r in rows], dtype=np.float32)
    weights_np = np.sqrt(np.clip(deltas_np, 1.0, 25.0))
    weights_np = weights_np / weights_np.mean()
    w_mean = float(np.sum(weights_np * adv_np) / np.sum(weights_np))
    w_var = float(np.sum(weights_np * (adv_np - w_mean) ** 2) / np.sum(weights_np))
    adv_norm_np = (adv_np - w_mean) / max(math.sqrt(w_var), 1e-6)

    is_wait = np.asarray([r["action"] == 0 for r in rows], dtype=bool)
    far_whiffs = sum(1 for r in rows if r.get("far_whiff"))

    def slice_batch(idx_c):
        return {k: v[idx_c].to(device, non_blocking=True) for k, v in all_obs_cpu.items()}

    actions_t = torch.tensor([r["action"] for r in rows], device=device, dtype=torch.long)
    old_logp_t = torch.tensor([r["log_prob"] for r in rows], device=device, dtype=torch.float32)
    adv_t = torch.tensor(adv_norm_np, device=device, dtype=torch.float32)
    ret_t = torch.tensor(ret_np, device=device, dtype=torch.float32)
    w_t = torch.tensor(weights_np, device=device, dtype=torch.float32)

    actor.eval()
    bc_ref.eval()
    bc_probs_list, old_probs_list, init_lp_list = [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, N, mb_size * 2):
            e = min(s + mb_size * 2, N)
            b = slice_batch(slice(s, e))
            bc_probs_list.append(bc_ref.distribution(b)[0].probs.float())
            a_dist = actor.distribution(b)[0]
            old_probs_list.append(a_dist.probs.float())
            init_lp_list.append(a_dist.log_prob(actions_t[s:e]).float())
    bc_probs_all = torch.cat(bc_probs_list, dim=0)
    old_probs_all = torch.cat(old_probs_list, dim=0)
    init_lp_diff = float((torch.cat(init_lp_list, dim=0) - old_logp_t).abs().mean().item())

    critic.train()
    c_epochs = cfg["critic_warmup_epochs"] if not actor_unlocked else cfg["critic_epochs"]
    for _ in range(c_epochs):
        perm = torch.randperm(N)
        for s in range(0, N, mb_size):
            idx_c = perm[s : s + mb_size]
            idx_g = idx_c.to(device, non_blocking=True)
            critic_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_loss = F.smooth_l1_loss(critic(slice_batch(idx_c)).float(), ret_t[idx_g], beta=5.0)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()

    critic.eval()
    preds_after = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, N, mb_size * 2):
            e = min(s + mb_size * 2, N)
            preds_after.append(critic(slice_batch(slice(s, e))).float().cpu().numpy())
    ev_after = float(1.0 - np.var(ret_np - np.concatenate(preds_after)) / max(np.var(ret_np), 1e-8))

    actor_epochs_done = 0
    step_kl = bc_kl_mean = ent_mean = 0.0
    if actor_unlocked:
        actor.train()
        ents, bc_kls = [], []
        for ep in range(cfg["actor_epochs"]):
            snap_w = {k: v.detach().clone() for k, v in actor.state_dict().items()}
            perm = torch.randperm(N)
            for s in range(0, N, mb_size):
                idx_c = perm[s : s + mb_size]
                idx_g = idx_c.to(device, non_blocking=True)
                actor_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    dist, _ = actor.distribution(slice_batch(idx_c))
                    new_logp = dist.log_prob(actions_t[idx_g]).float()
                    ratio = (new_logp - old_logp_t[idx_g]).exp()
                    clipped = ratio.clamp(1.0 - cfg["clip"], 1.0 + cfg["clip"])
                    pol_loss = (-torch.minimum(ratio * adv_t[idx_g], clipped * adv_t[idx_g]) * w_t[idx_g]).mean()
                    ent = dist.entropy().float().mean()
                    p_cur = dist.probs.float()
                    p_bc = bc_probs_all[idx_g]
                    kl_bc = torch.where(
                        p_cur > 1e-8,
                        p_cur * (p_cur.clamp_min(1e-8).log() - p_bc.clamp_min(1e-8).log()),
                        torch.zeros_like(p_cur),
                    ).sum(-1).clamp_min(0.0).mean()
                    loss = pol_loss + cfg["kl_bc_coef"] * kl_bc - cfg["entropy_coef"] * ent
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg["max_grad_norm"])
                actor_opt.step()
                ents.append(float(ent.item()))
                bc_kls.append(float(kl_bc.item()))

            actor.eval()
            cur_kls = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for s in range(0, N, mb_size * 2):
                    e = min(s + mb_size * 2, N)
                    p_new = actor.distribution(slice_batch(slice(s, e)))[0].probs.float()
                    p_old = old_probs_all[s:e]
                    cur_kls.append(torch.where(
                        p_old > 1e-8,
                        p_old * (p_old.clamp_min(1e-8).log() - p_new.clamp_min(1e-8).log()),
                        torch.zeros_like(p_old),
                    ).sum(-1).clamp_min(0.0))
            step_kl = float(torch.cat(cur_kls).mean().item())
            actor.train()
            if step_kl > cfg["target_kl"] * 2.5:
                actor.load_state_dict(snap_w, strict=True)
                break
            actor_epochs_done = ep + 1
            if step_kl >= cfg["target_kl"]:
                break
        ent_mean = float(np.mean(ents)) if ents else 0.0
        bc_kl_mean = float(np.mean(bc_kls)) if bc_kls else 0.0

    actor.eval()
    active_ids = [0, 1, 2, 5, 6, 20]
    with torch.no_grad():
        g_norm = float(actor.char_gamma.weight[active_ids].norm(dim=-1).mean().item())
        b_norm = float(actor.char_beta.weight[active_ids].norm(dim=-1).mean().item())
    return dict(
        update=update_idx,
        samples=N,
        actor_unlocked=actor_unlocked,
        ev_before=ev_before,
        ev_after=ev_after,
        entropy=ent_mean,
        step_kl=step_kl,
        bc_kl=bc_kl_mean,
        actor_epochs=actor_epochs_done,
        wait_pct=float(is_wait.mean() * 100.0),
        far_whiffs_in_upd=far_whiffs,
        init_lp_diff=init_lp_diff,
        unknown_pct=unknown_pct,
        film_g_norm=g_norm,
        film_b_norm=b_norm,
        upd_sec=time.perf_counter() - t_upd0,
    )


GODAI5_TAGS = ("ai_youmu", "ai_marisa", "ai_sakuya", "ai_remilia", "ai_reimu_ex1")


def build_slots(preset: str, num_envs: int, args) -> tuple[list[dict], int, dict]:
    rew = dict(
        damage_reward=0.0005, damage_penalty=0.0005, round_reward=10.0,
        gamma=0.996, whiff_penalty=args.whiff_penalty, time_penalty=0.0,
    )
    if preset == "bench_godai5":
        template = [
            dict(kind="godai", tag="ai_youmu", p2_char=5, ai_script="script/05_youmu_main.ai"),
            dict(kind="godai", tag="ai_marisa", p2_char=1, ai_script="script/01_marisa_main.ai"),
            dict(kind="godai", tag="ai_sakuya", p2_char=2, ai_script="script/02_sakuya_main.ai"),
            dict(kind="godai", tag="ai_remilia", p2_char=6, ai_script="script/06_remilia_main.ai"),
            dict(kind="godai", tag="ai_reimu_ex1", p2_char=0, ai_script="script/00_reimuEX1_main.ai"),
        ]
        return [copy.deepcopy(template[i % len(template)]) for i in range(num_envs)], 0, rew

    if preset == "bench_sp":
        opp = str(args.opp_checkpoint or CKPT_BC)
        slots = [dict(kind="selfplay", tag="sp_opp", opp_ckpt=opp, opp_greedy=False) for _ in range(num_envs)]
        return slots, 0, rew

    if preset == "league_v3_violent":
        def_c = str(args.def_checkpoint or str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v2.pt"))
        template = [
            dict(kind="godai", tag="ai_reimu_ex1", p2_char=0, ai_script="script/00_reimuEX1_main.ai"),
            dict(kind="godai", tag="ai_reimu_ex1", p2_char=0, ai_script="script/00_reimuEX1_main.ai"),
            dict(kind="godai", tag="ai_reimu_ex1", p2_char=0, ai_script="script/00_reimuEX1_main.ai"),
            dict(kind="godai", tag="ai_remilia", p2_char=6, ai_script="script/06_remilia_main.ai"),
            dict(kind="godai", tag="ai_remilia", p2_char=6, ai_script="script/06_remilia_main.ai"),
            dict(kind="godai", tag="ai_remilia", p2_char=6, ai_script="script/06_remilia_main.ai"),
            dict(kind="godai", tag="ai_sakuya", p2_char=2, ai_script="script/02_sakuya_main.ai"),
            dict(kind="godai", tag="ai_youmu", p2_char=5, ai_script="script/05_youmu_main.ai"),
            dict(kind="godai", tag="ai_marisa", p2_char=1, ai_script="script/01_marisa_main.ai"),
            dict(kind="selfplay", tag="exp_def", opp_ckpt=def_c, opp_greedy=False),
        ]
        return [copy.deepcopy(template[i % len(template)]) for i in range(num_envs)], 0, rew

    if preset == "league_v3_super":
        def_c = str(args.def_checkpoint or str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v2.pt"))
        agg_c = str(args.agg_checkpoint or str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v3.pt"))
        bc_c = str(CKPT_BC)
        template = [
            dict(kind="godai", tag="ai_reimu_ex1", p2_char=0, ai_script="script/00_reimuEX1_main.ai"),
            dict(kind="godai", tag="ai_youmu", p2_char=5, ai_script="script/05_youmu_main.ai"),
            dict(kind="godai", tag="ai_marisa", p2_char=1, ai_script="script/01_marisa_main.ai"),
            dict(kind="godai", tag="ai_sakuya", p2_char=2, ai_script="script/02_sakuya_main.ai"),
            dict(kind="godai", tag="ai_remilia", p2_char=6, ai_script="script/06_remilia_main.ai"),
            dict(kind="godai", tag="ai_remilia", p2_char=6, ai_script="script/06_remilia_main.ai"),
            dict(kind="selfplay", tag="exp_def", opp_ckpt=def_c, opp_greedy=True),
            dict(kind="selfplay", tag="exp_def", opp_ckpt=def_c, opp_greedy=False),
            dict(kind="selfplay", tag="exp_agg", opp_ckpt=agg_c, opp_greedy=True),
            dict(kind="selfplay", tag="exp_agg", opp_ckpt=agg_c, opp_greedy=False),
            dict(kind="selfplay", tag="human_bc", opp_ckpt=bc_c, opp_greedy=False),
            dict(kind="selfplay", tag="self_snap", opp_is_self=True, opp_greedy=False),
        ]
        return [copy.deepcopy(template[i % len(template)]) for i in range(num_envs)], 0, rew

    raise ValueError(f"Unknown preset: {preset}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("speedtest", "eval", "train"), required=True)
    parser.add_argument("--preset", choices=("bench_godai5", "bench_sp", "league_v3_violent", "league_v3_super"), default="bench_godai5")
    parser.add_argument("--num-envs", type=int, default=10)
    parser.add_argument("--checkpoint", type=Path, default=CKPT_V2)
    parser.add_argument("--opp-checkpoint", type=Path, default=None)
    parser.add_argument("--def-checkpoint", type=Path, default=None)
    parser.add_argument("--agg-checkpoint", type=Path, default=None)
    parser.add_argument("--target-matches", type=int, default=0)
    parser.add_argument("--matches-per-tag", type=int, default=0)
    parser.add_argument("--max-secs", type=float, default=0.0)
    parser.add_argument("--selection", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--max-updates", type=int, default=60)
    parser.add_argument("--rollout-decisions", type=int, default=12288)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-matches-per-tag", type=int, default=6)
    parser.add_argument("--kl-bc-coef", type=float, default=0.008)
    parser.add_argument("--whiff-penalty", type=float, default=0.12)
    parser.add_argument("--actor-head-lr", type=float, default=1.8e-4)
    parser.add_argument("--actor-backbone-lr", type=float, default=3.5e-5)
    parser.add_argument("--char-adapter-lr", type=float, default=4.0e-4)
    parser.add_argument("--char-dropout", type=float, default=0.15)
    parser.add_argument("--force-char-id", type=str, default=None)
    parser.add_argument("--char-remap", type=str, default=None)
    parser.add_argument("--output", type=Path, default=Path(r"fast_engine\fast_engine_out"))
    parser.add_argument("--verify-resolver", action="store_true")
    parser.add_argument("--save-name", type=str, default="best_ppo_league_v3.pt")
    args = parser.parse_args()

    import torch
    from char_aware_model import CharAwareKeyframeActorCritic, CharAwareSeparateCritic
    from char_registry import parse_char_spec, parse_remap_str
    from soku_ppo.action_ppo.keyframe_model import KeyframeActorCritic
    from league_ppo_cpp_gpu import patch_tcn_gemm

    package = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    normalization = package["normalization"]
    main_weights = {k: v.detach().cpu() for k, v in package["weights"].items()}

    force_char_id = parse_char_spec(args.force_char_id)
    char_remap = parse_remap_str(args.char_remap)

    args.output.mkdir(parents=True, exist_ok=True)
    slots, train_side, reward_cfg = build_slots(args.preset, args.num_envs, args)

    pool = FastCppLeaguePool(
        slots, train_side, normalization, reward_cfg, main_weights,
        verify_resolver=args.verify_resolver,
        char_dropout_prob=(args.char_dropout if args.mode == "train" else 0.0),
        force_char_id=force_char_id,
        char_remap=char_remap,
    )
    try:
        if args.mode == "speedtest":
            secs = args.max_secs if args.max_secs > 0 else 25.0
            print(f"\n=== C++ AVX2 SPEEDTEST ({args.preset}, N={args.num_envs}, {secs:.0f}s) ===", flush=True)
            res = pool.run_eval(max_secs=secs, greedy=(args.selection == "greedy"), temperature=1.0)
            print(
                f"  >>> RESULT N={args.num_envs}: TOTAL_FPS={res['fps']:.1f} | PER_WIN_FPS={res['per_window_fps']:.1f} | "
                f"frames={res['battle_frames']} in {res['elapsed_s']:.1f}s | profile={res['profile']}",
                flush=True,
            )
            (args.output / f"speedtest_{args.preset}_N{args.num_envs}.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return

        if args.mode == "eval":
            print(f"\n=== C++ AVX2 EVAL ({args.preset}, {args.checkpoint.name}, N={args.num_envs}, per_tag={args.matches_per_tag}, target={args.target_matches}) ===", flush=True)
            res = pool.run_eval(
                target_matches=args.target_matches,
                matches_per_tag=args.matches_per_tag,
                max_secs=args.max_secs,
                greedy=(args.selection == "greedy"),
                temperature=1.0,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
            (args.output / f"eval_{args.preset}_{args.checkpoint.stem}_{args.selection}.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return

        # Train mode: RX 9070 XT dedicated to BF16 FiLM-Aware PPO v3 gradient updates!
        patch_tcn_gemm()
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(
            f"[TRAIN-INIT v3 FiLM] Learner={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | "
            f"Rollout={args.num_envs}x Zero-Torch C++ AVX2 Obs+Infer | preset={args.preset} | "
            f"char_dropout={args.char_dropout:.2f} | kl_bc={args.kl_bc_coef:.4f} | "
            f"lrs=(head={args.actor_head_lr:.1e}, film={args.char_adapter_lr:.1e}, bb={args.actor_backbone_lr:.1e})",
            flush=True,
        )

        actor = CharAwareKeyframeActorCritic(normalization).to(device)
        had_film = actor.load_weights_compat(main_weights)
        actor.eval()
        print(f"[TRAIN-INIT v3 FiLM] Loaded {args.checkpoint.name} (existing_film={had_film}; zero-init continuity active if False)", flush=True)

        bc_pkg = torch.load(CKPT_BC, map_location="cpu", weights_only=False)
        bc_ref = KeyframeActorCritic(bc_pkg["normalization"]).to(device)
        bc_ref.load_state_dict(bc_pkg["weights"], strict=True)
        bc_ref.eval()
        for p in bc_ref.parameters():
            p.requires_grad_(False)

        critic = CharAwareSeparateCritic(actor).to(device)
        ppo_cfg = dict(
            gamma=0.996, gae_lambda=0.985, clip=0.2,
            entropy_coef=0.005, kl_bc_coef=args.kl_bc_coef, target_kl=0.030,
            max_grad_norm=0.5, minibatch_size=256,
            critic_warmup_updates=3, critic_warmup_epochs=4,
            critic_epochs=3, actor_epochs=4,
            actor_head_lr=args.actor_head_lr,
            char_adapter_lr=args.char_adapter_lr,
            actor_backbone_lr=args.actor_backbone_lr,
            critic_lr=1.5e-4, temperature=1.0,
        )
        base_actor_lrs = [
            ppo_cfg["actor_head_lr"],
            ppo_cfg["char_adapter_lr"],
            ppo_cfg["actor_backbone_lr"],
        ]
        actor_opt = torch.optim.AdamW([
            {"params": list(actor.actor.parameters()), "lr": base_actor_lrs[0], "weight_decay": 1e-4},
            {"params": list(actor.char_gamma.parameters()) + list(actor.char_beta.parameters()), "lr": base_actor_lrs[1], "weight_decay": 1e-4},
            {"params": [p for n, p in actor.named_parameters() if not n.startswith(("actor.", "critic.", "char_gamma.", "char_beta."))], "lr": base_actor_lrs[2], "weight_decay": 1e-4},
        ], eps=1e-5)
        critic_opt = torch.optim.AdamW([
            {"params": list(critic.char_gamma.parameters()) + list(critic.char_beta.parameters()), "lr": ppo_cfg["critic_lr"] * 2.0, "weight_decay": 1e-4},
            {"params": [p for n, p in critic.named_parameters() if not n.startswith(("char_gamma.", "char_beta."))], "lr": ppo_cfg["critic_lr"], "weight_decay": 1e-3},
        ], eps=1e-5)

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
                lr_scale = 0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * prog))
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
                sd_now = actor.state_dict()
                pool.refresh_main_weights(sd_now)
                if args.preset == "league_v3_super" and upd % 10 == 0:
                    pool.refresh_snap_weights(sd_now)

            if not actor_unlocked and (upd >= ppo_cfg["critic_warmup_updates"] and (stats["ev_before"] >= 0.40 or upd >= ppo_cfg["critic_warmup_updates"] + 1)):
                actor_unlocked = True
                unlock_upd = upd + 1
                print(f"  >>> [UNLOCK] Out-of-sample Char-Aware Critic warmed up (EV_before={stats['ev_before']:.3f}) -> Unlocking FiLM Actor from U{upd+1}!", flush=True)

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

            rec = dict(
                type="update", **stats, roll_sec=dt_roll, roll_fps=roll_fps, per_win_fps=per_w_fps,
                matches_in_upd=len(upd_matches), total_matches=total_matches,
                train_wr=m_wr, dmg_dealt=m_dd, dmg_recv=m_dr, avg_rew=m_rew,
                far_whiffs_per_match=m_whiff, tag_wrs={t: float(np.mean(v)) for t, v in tag_wrs.items()},
                elapsed_min=(time.perf_counter() - t_start) / 60.0,
            )
            metrics_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tag = "PPO " if stats["actor_unlocked"] else "WARM"
            print(
                f"  [{tag} U{upd:02d}/{args.max_updates}] m={len(upd_matches):2d}(tot={total_matches:3d}) WR={m_wr*100:5.1f}% "
                f"Dmg={m_dd:5.0f}/{m_dr:5.0f} Rew={m_rew:+6.2f} Whiff={m_whiff:4.1f}/m | "
                f"EV={stats['ev_before']:+.3f}->{stats['ev_after']:+.3f} Ent={stats['entropy']:.3f} "
                f"sKL={stats['step_kl']:.4f} bcKL={stats['bc_kl']:.4f} FiLM=({stats['film_g_norm']:.3f},{stats['film_b_norm']:.3f}) "
                f"unk={stats['unknown_pct']:4.1f}% lpD={stats['init_lp_diff']:.4f} | "
                f"FPS={roll_fps:4.0f}({per_w_fps:3.0f}/w) roll={dt_roll:4.1f}s upd={stats['upd_sec']:4.1f}s [{tag_str}]",
                flush=True,
            )

            if args.eval_every > 0 and (upd % args.eval_every == 0 or upd == args.max_updates):
                ckpt_obj = make_ckpt(upd)
                torch.save(ckpt_obj, args.output / f"ckpt_u{upd:02d}.pt")
                ev = pool.run_eval(matches_per_tag=args.eval_matches_per_tag, max_secs=420.0, greedy=True, temperature=1.0)
                t_s = " | ".join(f"{t}:{d['wins']}/{d['n']}({d['wr']*100:.0f}%)" for t, d in ev["per_tag"].items())
                has_g5 = all(t in ev["per_tag"] for t in GODAI5_TAGS)
                if has_g5:
                    g5_wr = float(np.mean([ev["per_tag"][t]["wr"] for t in GODAI5_TAGS]))
                    g5_rw = sum(ev["per_tag"][t]["round_wins"] for t in GODAI5_TAGS)
                    g5_rt = sum(ev["per_tag"][t]["round_total"] for t in GODAI5_TAGS)
                    g5_rwr = g5_rw / max(1, g5_rt)
                    ev["godai5_match_winrate"] = g5_wr
                    ev["godai5_round_winrate"] = g5_rwr
                    eval_score = g5_wr + 0.001 * g5_rwr
                    g5_str = f"GODAI5={g5_wr*100:5.1f}%(R={g5_rwr*100:4.1f}%) "
                else:
                    eval_score = ev["match_winrate"] + 0.001 * ev["round_winrate"]
                    g5_str = ""
                print(
                    f"  === [EVAL @ U{upd:02d}] GREEDY({ev['matches']}m): {g5_str}ALL={ev['match_winrate']*100:5.1f}% RoundWR={ev['round_winrate']*100:5.1f}% "
                    f"Dmg={ev['avg_dmg_dealt']:.0f}/{ev['avg_dmg_recv']:.0f} Whiff={ev['far_whiffs_per_match']:.1f}/m "
                    f"ExecOK={ev['exec_success_rate']*100:.1f}% FPS={ev['fps']:.0f}({ev['per_window_fps']:.0f}/w) | {t_s} ===",
                    flush=True,
                )
                metrics_f.write(json.dumps(dict(type="eval", update=upd, total_matches=total_matches, greedy=ev), ensure_ascii=False) + "\n")
                if eval_score >= best_eval_score:
                    best_eval_score = eval_score
                    torch.save(ckpt_obj, args.output / args.save_name)
                    print(f"  >>> [NEW BEST] Saved {args.save_name} (score={best_eval_score:.4f})", flush=True)

        torch.save(make_ckpt(args.max_updates), args.output / "last_model.pt")
        metrics_f.close()
    finally:
        pool.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
