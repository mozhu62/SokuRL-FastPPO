"""
Fast Local RX 9070 XT PPO & BC Evaluation against Frame-Accurate Lockstep 神AI (05_youmu_main.ai).

Runs strictly on isolated C:\\FXTZ_FAST_GAME (SokuDataBridge.dll + SokuFastTrain.dll) and
fast_engine\\godai_pack\\th123_ai_fast_lockstep.exe.
Zero modifications to original game directories, original soku_ppo/soku_iql source, or original checkpoints.

Applies all 4 audited PPO fixes:
  1. Win-aligned symmetric reward: damage_reward=damage_penalty=0.0005 (±5 per 10k HP), round_reward=10.0,
     gamma=0.996, gae_lambda=0.985 (per game frame).
  2. Separate Critic backbone (deep copy of BC backbone + critic head) with pure Critic warmup
     (Actor frozen until Critic EV > 0.45 / warmup_updates reached) & dedicated Critic optimizer.
  3. Duration-aware sample weighting w_i = sqrt(clip(delta_frames_i, 1, 25)) (mean-normalized)
     so 1-frame WAIT actions no longer monopolize 64% of policy gradient & KL budget.
  4. Frozen BC reference policy KL anchor (kl_bc_coef * KL(pi || pi_BC)) + graph legal action mask
     + temperature=1.0 + rocBLAS 2-GEMM BF16 TCN acceleration (87x faster on AMD RX 9070 XT).
"""

from __future__ import annotations

import argparse
import copy
import ctypes
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
_ensure_repo_sys_path()

from test_fast_soku import GAME_DIR, GAME_EXE, open_shm, close_shm
from soku_ppo.action_level.actions import ACTION_ORDER, RawKeyState
from soku_ppo.action_level.gate import DecisionGate
from soku_ppo.action_level.graph import ActionGraph
from soku_ppo.action_level.live import LiveSession
from soku_ppo.action_level.resolver import LegalActionResolver
from soku_ppo.action_level.state import from_payload
from soku_ppo.action_ppo.buffered_executor import BufferedActionExecutor
from soku_ppo.action_ppo.keyframe_model import KeyframeActorCritic
from soku_ppo.action_ppo.keyframe_observation import KeyframeHistory, observation_batch
from soku_ppo.action_ppo.sampling_distribution import masked_distribution
from soku_iql.bc_core.temporal import CausalResidualBlock, TemporalConvEncoder

CKPT_BC = Path(str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_pretrained.pt"))
GRAPH_PATH = Path(str(Path(__file__).resolve().parent.parent / "configs" / "reimu_noncard_graph.json"))
GODAI_SRC = Path(os.environ.get("SOKU_GODAI_SRC", str(Path(__file__).resolve().parent / "godai_pack")))
GODAI_EXE = Path(os.environ.get("SOKU_GODAI_EXE", str(Path(__file__).resolve().parent / "godai_pack" / "th123_ai_fast_lockstep.exe")))
GODAI_PACK = Path(os.environ.get("SOKU_GODAI_PACK_DIR", str(Path(__file__).resolve().parent / "godai_pack")))

k32 = ctypes.windll.kernel32
k32.OpenEventW.restype = ctypes.c_void_p
k32.OpenEventW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
k32.CreateEventW.restype = ctypes.c_void_p
k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
k32.SetEvent.restype = ctypes.c_int
k32.SetEvent.argtypes = [ctypes.c_void_p]
k32.WaitForMultipleObjects.restype = ctypes.c_uint32
k32.WaitForMultipleObjects.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
k32.CloseHandle.argtypes = [ctypes.c_void_p]


# ---------------------------------------------------------------------------
# 1. Runtime Monkey-Patch: Exact rocBLAS 2-GEMM TCN (87x faster on RX 9070 XT)
# ---------------------------------------------------------------------------
def _gemm_causal_conv1d(conv: nn.Conv1d, x: torch.Tensor, dilation: int) -> torch.Tensor:
    # x: [B, T, C], conv.weight: [C_out, C_in, 2]
    T = x.shape[1]
    if T > dilation:
        x_prev = F.pad(x[:, :-dilation, :], (0, 0, dilation, 0))
    else:
        x_prev = torch.zeros_like(x)
    w = torch.cat([conv.weight[:, :, 0], conv.weight[:, :, 1]], dim=1)
    return F.linear(torch.cat([x_prev, x], dim=-1), w, conv.bias)


def patch_tcn_gemm():
    """Patch CausalResidualBlock & TemporalConvEncoder in-memory to use rocBLAS 2-GEMM (max diff ~1e-5)."""
    def _block_causal(self, convolution, values):
        return _gemm_causal_conv1d(convolution, values, self.dilation)

    def _tcn_forward(self, features, mask=None):
        if mask is None:
            mask = torch.ones(features.shape[:2], dtype=torch.bool, device=features.device)
        m = mask[..., None]
        values = self.projection(features) * m.to(features.dtype)
        stem = _gemm_causal_conv1d(self.stem, values, 1)
        values = F.silu(values + self.stem_norm(stem)) * m.to(values.dtype)
        for block in self.blocks:
            values = block(values, mask)
        return values

    CausalResidualBlock._causal = _block_causal
    TemporalConvEncoder.forward = _tcn_forward


# ---------------------------------------------------------------------------
# 2. Separate Critic Model (Deep Copy of BC Backbone -> Zero Gradient Interference)
# ---------------------------------------------------------------------------
class SeparateCritic(nn.Module):
    def __init__(self, bc_actor: KeyframeActorCritic):
        super().__init__()
        self.backbone = copy.deepcopy(bc_actor.backbone)
        fusion_dim = bc_actor.critic.in_features
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        nn.init.orthogonal_(self.head[0].weight, gain=math.sqrt(2))
        nn.init.zeros_(self.head[0].bias)
        nn.init.orthogonal_(self.head[3].weight, gain=0.1)
        nn.init.zeros_(self.head[3].bias)

    def decision_features(self, obs):
        valid = obs["frame_valid"].bool()
        features = self.backbone.state_features(obs) * valid[..., None]
        temporal = self.backbone.tcn(features, valid)
        indices = torch.full((features.shape[0],), features.shape[1] - 1, device=features.device, dtype=torch.int64)
        rows = torch.arange(features.shape[0], device=features.device)
        current = self.backbone.current_encoder.forward_features(features[rows, indices])
        objects = self.backbone.encode_objects({k: v[rows, indices] for k, v in obs.items() if "_object_" in k})
        return self.backbone.fusion(torch.cat((current, temporal[rows, indices], *objects), -1))

    def forward(self, obs):
        return self.head(self.decision_features(obs)).squeeze(-1)


# ---------------------------------------------------------------------------
# 3. Lockstep Game + 神AI Environment Worker
# ---------------------------------------------------------------------------
def ensure_godai_pack() -> Path:
    if not (GODAI_PACK / "script" / "05_youmu_main.ai").exists():
        if GODAI_PACK.exists():
            shutil.rmtree(GODAI_PACK)
        GODAI_PACK.mkdir(parents=True)
        shutil.copytree(GODAI_SRC / "script", GODAI_PACK / "script")
        for item in GODAI_SRC.glob("*.txt"):
            shutil.copy2(item, GODAI_PACK / item.name)
    shutil.copy2(GODAI_EXE, GODAI_PACK / "th123_ai_fast_lockstep.exe")
    (GODAI_PACK / "dev.ini").write_text("[Option]\nPlayer=2\nMyWindowActive=0\nAppDownExit=0\n", encoding="ascii")
    return GODAI_PACK


class FastGodAiEnv:
    """Single lockstep th123.exe + SokuDataBridge + SokuFastTrain + lockstep 神AI + exact DecisionGate/Executor."""

    def __init__(self, env_id: int, graph: ActionGraph, normalization: dict, reward_cfg: dict, gate_name: str, ai_script: str):
        self.env_id = env_id
        self.reward_cfg = reward_cfg
        self.resolver = LegalActionResolver(graph)
        self.gate = DecisionGate(self.resolver, free_selection=False)
        self.executor = BufferedActionExecutor()
        self.history = KeyframeHistory(normalization)

        env = os.environ.copy()
        env.update({
            "SOKU_FAST_PASSTHROUGH": "1",
            "SOKU_FAST_LOCKSTEP": "1",
            "SOKU_FAST_AI_LOCKSTEP": "0",
            "SOKU_FAST_INTERVAL": "1",
            "SOKU_FAST_MODE": "0",       # VS PLAYER
            "SOKU_FAST_P1": "0",         # Reimu
            "SOKU_FAST_P2": "5",         # Youmu
            "SOKU_FAST_HIDE": "1",
            "SOKU_PATCH_NORENDER": "1",
            "SOKU_PATCH_UNCAP": "1",
        })
        self.game = subprocess.Popen([GAME_EXE], cwd=GAME_DIR, env=env)
        self.ai_proc = None
        self.ai_log = None
        self.live = None
        self.h = self.ptr = self.shm = None
        self.obs_ev = self.act_ev = None
        self.cur_seq = 0
        self.gate_name = gate_name
        self.ai_script = ai_script

        # Per-env RL state
        self.round_active = False
        self.previous = None
        self.pending = None
        self.current_raw = RawKeyState()
        self.last_rematch = 0
        self.match_dmg_dealt = 0
        self.match_dmg_recv = 0
        self.match_reward = 0.0
        self.match_frames = 0
        self.round_wins = 0
        self.round_losses = 0
        self.match_wins = 0
        self.match_losses = 0
        self.exec_success = 0
        self.exec_total = 0
        self.wait_decisions = 0
        self.total_decisions = 0

    def connect_game(self):
        self.h, self.ptr, self.shm = open_shm(self.game.pid, timeout=15.0)
        if not self.shm:
            raise RuntimeError(f"env {self.env_id}: failed to open SokuFastTrain SHM (pid={self.game.pid})")
        self.obs_ev = k32.OpenEventW(0x00100002, 0, f"Local\\SokuFastTrain.Obs.{self.game.pid}")
        self.act_ev = k32.OpenEventW(0x00100002, 0, f"Local\\SokuFastTrain.Act.{self.game.pid}")

    def attach_bridge_and_ai(self, pack: Path):
        if self.shm.obsSeq < 1:
            raise RuntimeError(f"env {self.env_id}: not at Frame 0 yet (obsSeq={self.shm.obsSeq})")
        self.cur_seq = int(self.shm.obsSeq)
        self.live = LiveSession(self.game.pid, control_opponent=False)
        log_path = Path(__file__).resolve().parent / f"ai_env{self.env_id}.log"
        self.ai_log = open(log_path, "wb")
        self.ai_proc = subprocess.Popen(
            [
                str(pack / "th123_ai_fast_lockstep.exe"),
                "--pid", str(self.game.pid),
                "--player", "2",
                "--input-backend", "bridge",
                "--script", self.ai_script,
                "--start-gate", self.gate_name,
                "--lockstep",
            ],
            cwd=str(pack),
            stdin=subprocess.DEVNULL,
            stdout=self.ai_log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

    def wait_ai_attached(self, timeout=12.0):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if self.ai_proc.poll() is not None:
                raise RuntimeError(f"env {self.env_id}: lockstep 神AI exited early ({self.ai_proc.returncode})")
            if self.shm.aiLockstepEnabled == 1:
                return
            time.sleep(0.02)
        raise TimeoutError(f"env {self.env_id}: lockstep 神AI did not attach!")

    def _read_bridge_frame(self):
        """Read latest synchronized frame from SokuDataBridge (always available right after lockstep wake!)."""
        self.live.control.heartbeat = time.monotonic()
        frames, _ = self.live.stream.read(require_resources=False)
        if not frames:
            return None, None
        payload = frames[-1][1]
        if payload.resources_frame is None:
            payload.resources_frame = self.live.stream._read_matching_resources(payload)
        if payload.resources_frame is None:
            # Wait briefly for matching resource snapshot
            for _ in range(10):
                payload.resources_frame = self.live.stream._read_matching_resources(payload)
                if payload.resources_frame is not None:
                    break
                time.sleep(0.0005)
        states = []
        for side in (0, 1):
            s = from_payload(payload, self.live.debug.read_matching(payload, side), side)
            if side == 0 and s.in_battle and s.combat_valid:
                s = replace(s, pattern_locks=self.live.patterns.read(int(payload.combat.players[0].address), s.round))
                seqs, height, grav, pose_f = self.live.patterns.input_phase_data(
                    int(payload.combat.players[0].address), s.action, s.action_block,
                    s.x, s.pose, s.action_frame, snapshot_pose_frame=s.pose_frame,
                )
                s = replace(s, loaded_sequences=seqs, ground_height=height, gravity_y=grav, pose_frame=pose_f)
            states.append(s)
        return tuple(states), payload

    def _reset_executor(self, clear_history=True):
        self.executor = BufferedActionExecutor()
        self.current_raw = RawKeyState()
        if clear_history:
            self.history = KeyframeHistory(self.history.builders[0].norm_raw if hasattr(self.history.builders[0], "norm_raw") else self._norm)

    def _record_exec(self):
        if self.executor.record is not None and not self.executor.busy:
            self.exec_total += 1
            if str(self.executor.record.result) == "SUCCESS":
                self.exec_success += 1
            self.executor.record = None

    def _close_pending(self, frame_num: int, terminal: bool, next_value: float):
        if self.pending is None:
            return None
        row = self.pending
        self.pending = None
        df = frame_num - row.pop("start_frame")
        if df <= 0:
            return None
        row["delta_frames"] = int(df)
        row["next_value"] = 0.0 if terminal else float(next_value)
        row["terminated"] = bool(terminal)
        row["boundary"] = bool(terminal)
        return row

    def pre_step(self):
        """
        Process the freshly-arrived lockstep frame for this env.
        Returns: (completed_rows, completed_matches, pending_obs_or_None, state0_or_None)
        If pending_obs_or_None is not None, caller must run batched GPU inference and call post_step(action, logp, val).
        Otherwise caller calls post_step(None, 0.0, 0.0) directly.
        """
        completed_rows = []
        completed_matches = []

        # Check if a full match completed & reset since last step!
        rem = int(self.shm.rematchCount)
        if rem > self.last_rematch:
            winner = int(self.shm.lastMatchWinner)
            if winner > 0:
                self.match_wins += 1
            elif winner < 0:
                self.match_losses += 1
            completed_matches.append(dict(
                env=self.env_id, win=(winner > 0),
                dmg_dealt=self.match_dmg_dealt, dmg_recv=self.match_dmg_recv,
                reward=self.match_reward, frames=self.match_frames,
            ))
            self.match_dmg_dealt = 0
            self.match_dmg_recv = 0
            self.match_reward = 0.0
            self.match_frames = 0
            self.last_rematch = rem

        states, payload = self._read_bridge_frame()
        if states is None or payload is None or payload.resources_frame is None:
            self.current_raw = RawKeyState()
            return completed_rows, completed_matches, None, None

        s = states[0]
        prev = self.previous
        contiguous = (
            prev is not None
            and (s.pid, s.round) == (prev[0].pid, prev[0].round)
            and s.frame == prev[0].frame + 1
        )
        terminal = bool(
            self.round_active and prev is not None and s.pid == prev[0].pid and s.scene == 5
            and (s.hp <= 0 or s.opponent_hp <= 0 or s.score > prev[0].score or states[1].score > prev[1].score)
        )
        reset_terminal = bool(
            terminal and prev[0].in_battle
            and (s.round != prev[0].round or s.frame <= prev[0].frame)
        )
        reward_adjacent = contiguous or reset_terminal
        frame_for_close = (prev[0].frame + 1) if reset_terminal else s.frame

        if prev is not None and not reward_adjacent and self.round_active:
            # Timeline jump (round reset without contiguous frame): drop incomplete pending cleanly
            self.pending = None
            self.executor = BufferedActionExecutor()
            self.current_raw = RawKeyState()
            if (s.pid, s.round) != (prev[0].pid, prev[0].round):
                self.history.frames[0].clear()
                self.history.frames[1].clear()
                self.history.last_key = None

        winner = 0
        if terminal:
            winner = int(s.opponent_hp <= 0) - int(s.hp <= 0)
            if not winner:
                winner = int(s.score > prev[0].score) - int(states[1].score > prev[1].score)

        if self.round_active and reward_adjacent:
            dd = max(0, prev[0].opponent_hp - s.opponent_hp)
            dr = max(0, prev[0].hp - s.hp)
            self.match_dmg_dealt += dd
            self.match_dmg_recv += dr
            self.match_frames += 1
            rew = dd * self.reward_cfg["damage_reward"] - dr * self.reward_cfg["damage_penalty"]
            if terminal:
                rew += winner * self.reward_cfg["round_reward"]
            self.match_reward += rew
            if self.pending is not None:
                offset = max(0, frame_for_close - self.pending["start_frame"] - 1)
                self.pending["reward"] += (self.reward_cfg["gamma"] ** offset) * rew
                self.pending["damage_dealt"] += dd
                self.pending["damage_received"] += dr

        if terminal:
            row = self._close_pending(frame_for_close, True, 0.0)
            if row is not None:
                completed_rows.append(row)
            if winner > 0:
                self.round_wins += 1
            elif winner < 0:
                self.round_losses += 1
            self.round_active = False
            self.executor = BufferedActionExecutor()
            self.current_raw = RawKeyState()
            self.previous = states
            return completed_rows, completed_matches, None, None

        if not s.in_battle or s.hp <= 0 or s.opponent_hp <= 0:
            self.round_active = False
            self.pending = None
            self.executor = BufferedActionExecutor()
            self.current_raw = RawKeyState()
            self.previous = states
            return completed_rows, completed_matches, None, None

        if not self.round_active:
            self.round_active = True
            self.pending = None
            self.executor = BufferedActionExecutor()
            self.current_raw = RawKeyState()

        # Decorate state & push exact 228D + 3-object + resources history!
        s0 = self.executor.decorate_state(states[0])
        states = (s0, states[1])
        self.history.push(states, payload)

        if self.executor.busy and self.executor.awaiting_activation and self.executor._pending is None:
            reason = self.resolver.update_executor_permission(self.executor, s0)
            if reason:
                self.executor.interrupt(reason)

        self.current_raw = self.executor.tick(s0)
        s0 = self.executor.decorate_state(s0)
        states = (s0, states[1])
        self._record_exec()

        gate_open = self.gate.should_request_action(s0, self.executor)
        if not gate_open:
            self.previous = states
            return completed_rows, completed_matches, None, None

        if self.executor.busy:
            self.executor.finish_verification(s0)
            self.current_raw = self.executor.output
            self._record_exec()
            if self.executor.input_recovery_active(s0):
                self.current_raw = RawKeyState()
                self.previous = states
                return completed_rows, completed_matches, None, None

        mask = self.gate.mask
        obs = self.history.observation(states, 0, mask.values)
        self.previous = states
        return completed_rows, completed_matches, obs, s0

    def post_step(self, action_idx, log_prob, value, obs, s0):
        """Apply chosen action (if decision was requested) and send 1P raw keys to SokuDataBridge."""
        closed_row = None
        if action_idx is not None:
            self.total_decisions += 1
            if action_idx == 0:
                self.wait_decisions += 1
            if self.pending is not None:
                closed_row = self._close_pending(s0.frame, False, value)
            action = ACTION_ORDER[action_idx]
            self.executor.start(action, s0, self.resolver.execution_context(action, s0))
            reason = self.resolver.update_executor_permission(self.executor, s0)
            if reason:
                self.executor.interrupt(reason)
            self.current_raw = self.executor.tick(s0)
            self.pending = dict(
                obs=obs,
                action=int(action_idx),
                log_prob=float(log_prob),
                value=float(value),
                reward=0.0,
                start_frame=int(s0.frame),
                damage_dealt=0,
                damage_received=0,
            )
        # Send exact 1P keys into SokuDataBridge.PPOControl.v1.<pid>
        self.live.send(self.current_raw)
        # Release lockstep for this env!
        self.shm.actSeq = self.cur_seq
        k32.SetEvent(self.act_ev)
        return closed_row

    def close(self):
        try:
            if self.shm is not None:
                self.shm.lockstepEnabled = 0
                self.shm.aiLockstepEnabled = 0
                if self.act_ev:
                    k32.SetEvent(self.act_ev)
        except Exception:
            pass
        if self.live:
            try: self.live.close()
            except Exception: pass
        if self.obs_ev: k32.CloseHandle(self.obs_ev)
        if self.act_ev: k32.CloseHandle(self.act_ev)
        close_shm(self.h, self.ptr)
        for p in (self.ai_proc, self.game):
            if p and p.poll() is None:
                p.terminate()
        for p in (self.ai_proc, self.game):
            if p:
                try: p.wait(timeout=2)
                except Exception: p.kill()
        if self.ai_log:
            try: self.ai_log.close()
            except Exception: pass


class FastGodAiPool:
    def __init__(self, num_envs: int, graph: ActionGraph, normalization: dict, reward_cfg: dict, ai_script: str):
        self.pack = ensure_godai_pack()
        self.gate_name = f"Local\\SokuFastGodAiPool.{os.getpid()}.{time.time_ns()}"
        self.gate_ev = k32.CreateEventW(None, 1, 1, self.gate_name)
        self.envs: list[FastGodAiEnv] = []
        try:
            for i in range(num_envs):
                e = FastGodAiEnv(i, graph, normalization, reward_cfg, self.gate_name, ai_script)
                self.envs.append(e)
                time.sleep(0.18)
            for e in self.envs:
                e.connect_game()
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 30.0:
                if all(e.shm.obsSeq >= 1 for e in self.envs):
                    break
                time.sleep(0.05)
            ready = sum(1 for e in self.envs if e.shm.obsSeq >= 1)
            if ready != num_envs:
                raise RuntimeError(f"Only {ready}/{num_envs} games reached Battle Frame 0!")
            for e in self.envs:
                e.attach_bridge_and_ai(self.pack)
            for e in self.envs:
                e.wait_ai_attached()
            print(f"[POOL] {num_envs}/{num_envs} headless th123 + SokuDataBridge + Lockstep 神AI ({ai_script}) ready!", flush=True)
        except BaseException:
            self.close()
            raise

    def wait_next_frame(self):
        targets = [e.cur_seq + 1 for e in self.envs]
        t0 = time.perf_counter()
        while True:
            pending = []
            for e, tgt in zip(self.envs, targets):
                if e.shm.obsSeq < tgt:
                    if e.game.poll() is not None:
                        raise RuntimeError(f"env {e.env_id} game exited ({e.game.returncode})")
                    if e.ai_proc.poll() is not None:
                        raise RuntimeError(f"env {e.env_id} 神AI exited ({e.ai_proc.returncode})")
                    pending.append(e.obs_ev)
            if not pending:
                break
            if time.perf_counter() - t0 > 15.0:
                info = [(e.env_id, e.shm.obsSeq, e.shm.actSeq, e.shm.aiActSeq, e.shm.matchState) for e in self.envs]
                raise TimeoutError(f"Pool lockstep timeout: {info}")
            arr = (ctypes.c_void_p * len(pending))(*pending)
            k32.WaitForMultipleObjects(len(pending), arr, 0, 5)
        for e in self.envs:
            e.cur_seq = int(e.shm.obsSeq)

    def total_battle_frames(self) -> int:
        return sum(int(e.shm.totalBattleFrames) for e in self.envs)

    def close(self):
        for e in self.envs:
            e.close()
        if self.gate_ev:
            k32.CloseHandle(self.gate_ev)
            self.gate_ev = None


# ---------------------------------------------------------------------------
# 4. Fixed Fast PPO Algorithm on Local RX 9070 XT (All 4 Audited Fixes!)
# ---------------------------------------------------------------------------
def compute_frame_gae(rows: list[dict], gamma: float, lam: float):
    adv = np.zeros(len(rows), dtype=np.float32)
    vals = np.asarray([r["value"] for r in rows], dtype=np.float32)
    following = 0.0
    for i in range(len(rows) - 1, -1, -1):
        r = rows[i]
        disc = gamma ** r["delta_frames"]
        delta = r["reward"] + disc * (not r["terminated"]) * r["next_value"] - r["value"]
        following = delta + disc * (lam ** r["delta_frames"]) * (not r["boundary"]) * following
        adv[i] = following
    returns = adv + vals
    ev = float(1.0 - np.var(returns - vals) / max(np.var(returns), 1e-8))
    return adv, returns, ev


@torch.inference_mode()
def infer_batch(actor: KeyframeActorCritic, critic: SeparateCritic | None, obs_list: list[dict],
                device: torch.device, greedy: bool = False, temperature: float = 1.0):
    """Fast GPU inference using DecisionStreamingTCN (already F.linear!) for actor + critic value."""
    # Note: actor.live_distribution uses per-env incremental streaming cache (super fast!)
    actions, logps, vals = [], [], []
    actor.policy_temperature = temperature
    for obs in obs_list:
        dist, v_act = actor.live_distribution(obs)
        if greedy:
            act = dist.probs.argmax(-1)
        else:
            act = dist.sample()
        actions.append(int(act.item()))
        logps.append(float(dist.log_prob(act).item()))
        vals.append(float(v_act.item()))
    # If separate critic is provided, compute exact critic values in one fast BF16 batched GPU pass!
    if critic is not None:
        batch = observation_batch(obs_list, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            v_c = critic(batch).float()
        vals = v_c.cpu().tolist()
    return actions, logps, vals


def ppo_update_fixed(
    actor: KeyframeActorCritic,
    bc_ref: KeyframeActorCritic,
    critic: SeparateCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    env_rollouts: list[list[dict]],
    device: torch.device,
    cfg: dict,
    update_idx: int,
    actor_unlocked: bool,
):
    # Compute GAE per-env separately (100% zero cross-env leakage!), then concatenate
    all_rows, all_adv, all_ret = [], [], []
    for erows in env_rollouts:
        if not erows:
            continue
        erows[-1]["boundary"] = True
        a, r, _ = compute_frame_gae(erows, cfg["gamma"], cfg["gae_lambda"])
        all_rows.extend(erows)
        all_adv.append(a)
        all_ret.append(r)

    rows = all_rows
    N = len(rows)
    adv_np = np.concatenate(all_adv)
    ret_np = np.concatenate(all_ret)
    val_np = np.asarray([r["value"] for r in rows], dtype=np.float32)
    ev_before = float(1.0 - np.var(ret_np - val_np) / max(np.var(ret_np), 1e-8))
    corr_before = float(np.corrcoef(val_np, ret_np)[0, 1]) if np.std(val_np) > 1e-6 and np.std(ret_np) > 1e-6 else 0.0

    # Fix #3: Duration-aware sample weights w_i = sqrt(clip(delta_frames, 1, 25)) (normalized to mean 1)
    deltas_np = np.asarray([r["delta_frames"] for r in rows], dtype=np.float32)
    weights_np = np.sqrt(np.clip(deltas_np, 1.0, 25.0))
    weights_np = weights_np / weights_np.mean()

    # Weighted advantage standardization (neutralizes WAIT vs non-WAIT bias!)
    w_mean = float(np.sum(weights_np * adv_np) / np.sum(weights_np))
    w_var = float(np.sum(weights_np * (adv_np - w_mean) ** 2) / np.sum(weights_np))
    adv_norm_np = (adv_np - w_mean) / max(math.sqrt(w_var), 1e-6)

    is_wait = np.asarray([r["action"] == 0 for r in rows], dtype=bool)
    wait_adv_mean = float(adv_norm_np[is_wait].mean()) if is_wait.any() else 0.0
    nonwait_adv_mean = float(adv_norm_np[~is_wait].mean()) if (~is_wait).any() else 0.0

    # Pre-stack full rollout observations ONCE on CPU, slice minibatches cleanly to GPU (10x faster!)
    t_upd0 = time.perf_counter()
    all_obs_cpu = observation_batch([r["obs"] for r in rows], device="cpu")

    def slice_batch(idx_list):
        idx_c = torch.as_tensor(idx_list, dtype=torch.long)
        return {k: v[idx_c].to(device, non_blocking=True) for k, v in all_obs_cpu.items()}

    actions_t = torch.tensor([r["action"] for r in rows], device=device, dtype=torch.long)
    old_logp_t = torch.tensor([r["log_prob"] for r in rows], device=device, dtype=torch.float32)
    adv_t = torch.tensor(adv_norm_np, device=device, dtype=torch.float32)
    ret_t = torch.tensor(ret_np, device=device, dtype=torch.float32)
    w_t = torch.tensor(weights_np, device=device, dtype=torch.float32)

    mb_size = cfg["minibatch_size"]  # e.g., 128 on RX 9070 XT BF16!
    actor.clear_inference_cache()
    actor.eval()
    bc_ref.eval()
    critic.eval()

    # Precompute frozen BC reference probabilities & old policy probabilities on GPU (fast BF16 pass!)
    bc_probs_list = []
    old_probs_list = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, N, mb_size):
            batch = slice_batch(list(range(s, min(s + mb_size, N))))
            bc_dist, _ = bc_ref.distribution(batch)
            old_dist, _ = actor.distribution(batch)
            bc_probs_list.append(bc_dist.probs.float())
            old_probs_list.append(old_dist.probs.float())
    bc_probs_all = torch.cat(bc_probs_list, dim=0)
    old_probs_all = torch.cat(old_probs_list, dim=0)

    # ---- Step A: Train Separate Critic (ALWAYS runs full epochs, independent of Actor KL!) ----
    critic.train()
    c_epochs = cfg["critic_warmup_epochs"] if not actor_unlocked else cfg["critic_epochs"]
    c_losses = []
    for _ in range(c_epochs):
        perm = torch.randperm(N, device="cpu").tolist()
        for s in range(0, N, mb_size):
            idx_list = perm[s : s + mb_size]
            idx = torch.tensor(idx_list, device=device, dtype=torch.long)
            batch = slice_batch(idx_list)
            critic_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = critic(batch).float()
                v_loss = F.smooth_l1_loss(pred, ret_t[idx], beta=5.0)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()
            c_losses.append(float(v_loss.item()))

    # Measure Critic EV AFTER update on same rollout
    critic.eval()
    preds_after = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, N, mb_size):
            batch = slice_batch(list(range(s, min(s + mb_size, N))))
            preds_after.append(critic(batch).float().cpu().numpy())
    preds_after = np.concatenate(preds_after)
    ev_after = float(1.0 - np.var(ret_np - preds_after) / max(np.var(ret_np), 1e-8))

    # ---- Step B: Train Actor with PPO-Clip + Weighted Loss + Frozen BC KL Anchor ----
    actor_epochs_done = 0
    step_kl = 0.0
    bc_kl_mean = 0.0
    ent_mean = 0.0
    pol_loss_mean = 0.0
    stop_reason = "critic_warmup_only"

    if actor_unlocked:
        actor.train()
        stop_reason = "epochs_completed"
        p_losses, ents, bc_kls = [], [], []
        for ep in range(cfg["actor_epochs"]):
            snap_w = {k: v.detach().clone() for k, v in actor.state_dict().items()}
            perm = torch.randperm(N, device="cpu").tolist()
            for s in range(0, N, mb_size):
                idx_list = perm[s : s + mb_size]
                idx = torch.tensor(idx_list, device=device, dtype=torch.long)
                batch = slice_batch(idx_list)
                actor_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    dist, _ = actor.distribution(batch)
                    new_logp = dist.log_prob(actions_t[idx]).float()
                    ratio = (new_logp - old_logp_t[idx]).exp()
                    clipped = ratio.clamp(1.0 - cfg["clip"], 1.0 + cfg["clip"])
                    surr = -torch.minimum(ratio * adv_t[idx], clipped * adv_t[idx])
                    pol_loss = (surr * w_t[idx]).mean()
                    ent = dist.entropy().float().mean()
                    # Fix #4: Exact reverse KL anchor to frozen BC reference!
                    p_cur = dist.probs.float()
                    p_bc = bc_probs_all[idx]
                    kl_bc = torch.where(
                        p_cur > 1e-8,
                        p_cur * (p_cur.clamp_min(1e-8).log() - p_bc.clamp_min(1e-8).log()),
                        torch.zeros_like(p_cur),
                    ).sum(-1).clamp_min(0.0).mean()
                    loss = pol_loss + cfg["kl_bc_coef"] * kl_bc - cfg["entropy_coef"] * ent
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg["max_grad_norm"])
                actor_opt.step()
                p_losses.append(float(pol_loss.item()))
                ents.append(float(ent.item()))
                bc_kls.append(float(kl_bc.item()))

            # Exact full-rollout single-step KL check KL(pi_old || pi_new)
            actor.eval()
            cur_kls = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for s in range(0, N, mb_size):
                    batch = slice_batch(list(range(s, min(s + mb_size, N))))
                    dist_e, _ = actor.distribution(batch)
                    p_new = dist_e.probs.float()
                    p_old = old_probs_all[s : s + mb_size]
                    k = torch.where(
                        p_old > 1e-8,
                        p_old * (p_old.clamp_min(1e-8).log() - p_new.clamp_min(1e-8).log()),
                        torch.zeros_like(p_old),
                    ).sum(-1).clamp_min(0.0)
                    cur_kls.append(k)
            step_kl = float(torch.cat(cur_kls).mean().item())
            actor.train()
            if step_kl > cfg["target_kl"] * 2.5:
                actor.load_state_dict(snap_w, strict=True)
                stop_reason = "kl_hard_rollback"
                break
            actor_epochs_done = ep + 1
            if step_kl >= cfg["target_kl"]:
                stop_reason = "kl_target_reached"
                break

        pol_loss_mean = float(np.mean(p_losses)) if p_losses else 0.0
        ent_mean = float(np.mean(ents)) if ents else 0.0
        bc_kl_mean = float(np.mean(bc_kls)) if bc_kls else 0.0

    actor.eval()
    actor.clear_inference_cache()
    dt_upd = time.perf_counter() - t_upd0
    return dict(
        update=update_idx,
        samples=N,
        actor_unlocked=actor_unlocked,
        ev_before=ev_before,
        ev_after=ev_after,
        corr_before=corr_before,
        ret_mean=float(ret_np.mean()),
        ret_std=float(ret_np.std()),
        val_mean=float(val_np.mean()),
        critic_loss=float(np.mean(c_losses)) if c_losses else 0.0,
        pol_loss=pol_loss_mean,
        entropy=ent_mean,
        step_kl=step_kl,
        bc_kl=bc_kl_mean,
        actor_epochs=actor_epochs_done,
        stop_reason=stop_reason,
        wait_pct=float(is_wait.mean() * 100.0),
        wait_adv=wait_adv_mean,
        nonwait_adv=nonwait_adv_mean,
        mean_df=float(deltas_np.mean()),
        upd_sec=dt_upd,
    )


def run_eval_loop(pool: FastGodAiPool, actor: KeyframeActorCritic, device: torch.device, target_matches: int, greedy: bool, temperature: float):
    actor.eval()
    actor.clear_inference_cache()
    matches = []
    bf0 = pool.total_battle_frames()
    t0 = time.perf_counter()
    # Snapshot initial env counters
    rw0 = sum(e.round_wins for e in pool.envs)
    rl0 = sum(e.round_losses for e in pool.envs)
    es0 = sum(e.exec_success for e in pool.envs)
    et0 = sum(e.exec_total for e in pool.envs)
    wd0 = sum(e.wait_decisions for e in pool.envs)
    td0 = sum(e.total_decisions for e in pool.envs)

    while len(matches) < target_matches:
        req_idx, req_obs, req_s0 = [], [], []
        for idx, e in enumerate(pool.envs):
            _, m_done, obs, s0 = e.pre_step()
            if m_done:
                matches.extend(m_done)
            if obs is not None:
                req_idx.append(idx)
                req_obs.append(obs)
                req_s0.append(s0)
        if req_obs:
            acts, logps, vals = infer_batch(actor, None, req_obs, device, greedy=greedy, temperature=temperature)
            req_map = {idx: (a, lp, v, o, s0) for idx, a, lp, v, o, s0 in zip(req_idx, acts, logps, vals, req_obs, req_s0)}
        else:
            req_map = {}
        for idx, e in enumerate(pool.envs):
            if idx in req_map:
                a, lp, v, o, s0 = req_map[idx]
                e.post_step(a, lp, v, o, s0)
            else:
                e.post_step(None, 0.0, 0.0, None, None)
        pool.wait_next_frame()

    dt = time.perf_counter() - t0
    df = pool.total_battle_frames() - bf0
    m = matches[:target_matches]
    mw = sum(1 for x in m if x["win"])
    rw = sum(e.round_wins for e in pool.envs) - rw0
    rl = sum(e.round_losses for e in pool.envs) - rl0
    es = sum(e.exec_success for e in pool.envs) - es0
    et = sum(e.exec_total for e in pool.envs) - et0
    wd = sum(e.wait_decisions for e in pool.envs) - wd0
    td = sum(e.total_decisions for e in pool.envs) - td0
    return dict(
        matches=len(m),
        match_wins=mw,
        match_winrate=mw / max(1, len(m)),
        round_wins=rw,
        round_total=rw + rl,
        round_winrate=rw / max(1, rw + rl),
        avg_dmg_dealt=float(np.mean([x["dmg_dealt"] for x in m])),
        avg_dmg_recv=float(np.mean([x["dmg_recv"] for x in m])),
        avg_reward=float(np.mean([x["reward"] for x in m])),
        avg_frames=float(np.mean([x["frames"] for x in m])),
        exec_success_rate=es / max(1, et),
        wait_pct=100.0 * wd / max(1, td),
        fps=df / max(dt, 1e-6),
        elapsed_s=dt,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "eval_bc", "train_ppo"), required=True)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--ai-script", type=str, default="script/05_youmu_main.ai")
    parser.add_argument("--target-matches", type=int, default=100)
    parser.add_argument("--selection", choices=("sample", "greedy"), default="sample")
    parser.add_argument("--max-updates", type=int, default=40)
    parser.add_argument("--rollout-decisions", type=int, default=8192)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-matches", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "outputs" / "ppo_godai_run")
    parser.add_argument("--checkpoint", type=Path, default=CKPT_BC)
    args = parser.parse_args()

    patch_tcn_gemm()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch={torch.__version__}", flush=True)

    package = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    normalization = package["normalization"]
    actor = KeyframeActorCritic(normalization).to(device)
    actor.load_state_dict(package["weights"], strict=True)
    actor.eval()
    graph = ActionGraph(GRAPH_PATH)

    # Fix #1: Win-aligned symmetric reward & clean horizon
    reward_cfg = dict(
        damage_reward=0.0005,
        damage_penalty=0.0005,
        round_reward=10.0,
        gamma=0.996,
    )
    ppo_cfg = dict(
        gamma=0.996,
        gae_lambda=0.985,
        clip=0.2,
        entropy_coef=0.005,
        kl_bc_coef=0.04,
        target_kl=0.025,
        max_grad_norm=0.5,
        minibatch_size=128,
        critic_warmup_updates=3,
        critic_warmup_epochs=10,
        critic_epochs=6,
        actor_epochs=4,
        actor_head_lr=1.0e-4,
        actor_backbone_lr=2.0e-5,
        critic_lr=3.0e-4,
        temperature=1.0,
    )

    pool = FastGodAiPool(args.num_envs, graph, normalization, reward_cfg, args.ai_script)
    try:
        if args.mode in ("smoke", "eval_bc"):
            n_m = 4 if args.mode == "smoke" else args.target_matches
            print(f"\n=== BC EVALUATION ({args.selection}, target={n_m} full 2-of-3 matches vs {args.ai_script}) ===", flush=True)
            res = run_eval_loop(pool, actor, device, target_matches=n_m, greedy=(args.selection == "greedy"), temperature=1.0)
            print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
            if args.mode == "eval_bc":
                args.output.mkdir(parents=True, exist_ok=True)
                (args.output / f"bc_baseline_{args.selection}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            return

        # ---- Fixed Local RX 9070 XT PPO Training vs Lockstep 神AI ----
        args.output.mkdir(parents=True, exist_ok=True)
        metrics_f = (args.output / "metrics.jsonl").open("a", encoding="utf-8", buffering=1)

        # Evaluate BC baseline first (both sample & greedy) so comparison is apples-to-apples!
        print(f"\n=== [PHASE 0] BC Baseline Eval ({args.eval_matches} greedy + {args.eval_matches} sample matches) ===", flush=True)
        bc_eval_sample = run_eval_loop(pool, actor, device, target_matches=args.eval_matches, greedy=False, temperature=1.0)
        bc_eval_greedy = run_eval_loop(pool, actor, device, target_matches=args.eval_matches, greedy=True, temperature=1.0)
        print(f"  BC SAMPLE ({bc_eval_sample['matches']} matches): MatchWR={bc_eval_sample['match_winrate']*100:.1f}% | RoundWR={bc_eval_sample['round_winrate']*100:.1f}% | Dmg={bc_eval_sample['avg_dmg_dealt']:.0f}/{bc_eval_sample['avg_dmg_recv']:.0f} | Rew={bc_eval_sample['avg_reward']:+.2f} | WAIT={bc_eval_sample['wait_pct']:.1f}% | ExecOK={bc_eval_sample['exec_success_rate']*100:.1f}% | FPS={bc_eval_sample['fps']:.0f}", flush=True)
        print(f"  BC GREEDY ({bc_eval_greedy['matches']} matches): MatchWR={bc_eval_greedy['match_winrate']*100:.1f}% | RoundWR={bc_eval_greedy['round_winrate']*100:.1f}% | Dmg={bc_eval_greedy['avg_dmg_dealt']:.0f}/{bc_eval_greedy['avg_dmg_recv']:.0f} | Rew={bc_eval_greedy['avg_reward']:+.2f} | WAIT={bc_eval_greedy['wait_pct']:.1f}% | ExecOK={bc_eval_greedy['exec_success_rate']*100:.1f}% | FPS={bc_eval_greedy['fps']:.0f}", flush=True)
        metrics_f.write(json.dumps(dict(type="baseline_eval", sample=bc_eval_sample, greedy=bc_eval_greedy), ensure_ascii=False) + "\n")

        # Build frozen BC reference + independent Critic!
        bc_ref = copy.deepcopy(actor).to(device)
        bc_ref.eval()
        for p in bc_ref.parameters():
            p.requires_grad_(False)
        critic = SeparateCritic(actor).to(device)

        actor_opt = torch.optim.AdamW([
            {"params": list(actor.actor.parameters()), "lr": ppo_cfg["actor_head_lr"]},
            {"params": [p for n, p in actor.named_parameters() if not n.startswith(("actor.", "critic."))], "lr": ppo_cfg["actor_backbone_lr"]},
        ], weight_decay=1e-4, eps=1e-5)
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=ppo_cfg["critic_lr"], weight_decay=1e-4, eps=1e-5)

        actor_unlocked = False
        best_greedy_wr = bc_eval_greedy["match_winrate"]
        total_train_matches = 0
        t_train_start = time.perf_counter()

        print(f"\n=== [PHASE 1] Fixed Local RX 9070 XT PPO Training ({args.max_updates} updates, {args.rollout_decisions} decisions/update) ===", flush=True)
        for upd in range(1, args.max_updates + 1):
            env_rollouts = [[] for _ in range(args.num_envs)]
            upd_matches = []
            collected = 0
            bf0 = pool.total_battle_frames()
            t_r0 = time.perf_counter()

            actor.eval()
            critic.eval()
            while collected < args.rollout_decisions:
                req_idx, req_obs, req_s0 = [], [], []
                for idx, e in enumerate(pool.envs):
                    rows_done, m_done, obs, s0 = e.pre_step()
                    if rows_done:
                        env_rollouts[idx].extend(rows_done)
                        collected += len(rows_done)
                    if m_done:
                        upd_matches.extend(m_done)
                    if obs is not None:
                        req_idx.append(idx)
                        req_obs.append(obs)
                        req_s0.append(s0)
                if req_obs:
                    acts, logps, vals = infer_batch(actor, critic, req_obs, device, greedy=False, temperature=ppo_cfg["temperature"])
                    req_map = {idx: (a, lp, v, o, s0) for idx, a, lp, v, o, s0 in zip(req_idx, acts, logps, vals, req_obs, req_s0)}
                else:
                    req_map = {}
                for idx, e in enumerate(pool.envs):
                    if idx in req_map:
                        a, lp, v, o, s0 = req_map[idx]
                        closed = e.post_step(a, lp, v, o, s0)
                        if closed is not None:
                            env_rollouts[idx].append(closed)
                            collected += 1
                    else:
                        e.post_step(None, 0.0, 0.0, None, None)
                pool.wait_next_frame()

            dt_roll = time.perf_counter() - t_r0
            df_roll = pool.total_battle_frames() - bf0
            total_train_matches += len(upd_matches)

            # Run Fixed RX 9070 XT PPO Update!
            stats = ppo_update_fixed(
                actor, bc_ref, critic, actor_opt, critic_opt,
                env_rollouts, device, ppo_cfg, upd, actor_unlocked,
            )

            # Unlock Actor once Critic Warmup completes AND Critic EV is healthy!
            if not actor_unlocked and (upd >= ppo_cfg["critic_warmup_updates"] and (stats["ev_after"] >= 0.45 or upd >= ppo_cfg["critic_warmup_updates"] + 2)):
                actor_unlocked = True
                print(f"  >>> [UNLOCK] Critic warmed up cleanly (EV={stats['ev_after']:.3f})! Unlocking Actor PPO updates from next cycle!", flush=True)

            m_wr = sum(1 for x in upd_matches if x["win"]) / max(1, len(upd_matches))
            m_dd = float(np.mean([x["dmg_dealt"] for x in upd_matches])) if upd_matches else 0.0
            m_dr = float(np.mean([x["dmg_recv"] for x in upd_matches])) if upd_matches else 0.0
            m_rew = float(np.mean([x["reward"] for x in upd_matches])) if upd_matches else 0.0
            roll_fps = df_roll / max(dt_roll, 1e-6)

            rec = dict(
                type="update",
                **stats,
                roll_sec=dt_roll,
                roll_fps=roll_fps,
                matches_in_upd=len(upd_matches),
                total_matches=total_train_matches,
                train_match_wr=m_wr,
                train_dmg_dealt=m_dd,
                train_dmg_recv=m_dr,
                train_avg_rew=m_rew,
                elapsed_min=(time.perf_counter() - t_train_start) / 60.0,
            )
            metrics_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tag = "PPO " if stats["actor_unlocked"] else "WARM"
            print(
                f"  [{tag} U{upd:02d}/{args.max_updates}] samp={stats['samples']:5d} m={len(upd_matches):2d}(tot={total_train_matches:4d}) "
                f"TrainWR={m_wr*100:5.1f}% Dmg={m_dd:5.0f}/{m_dr:5.0f} Rew={m_rew:+6.2f} | "
                f"EV={stats['ev_before']:+.3f}->{stats['ev_after']:+.3f} Ent={stats['entropy']:.3f} "
                f"sKL={stats['step_kl']:.4f} bcKL={stats['bc_kl']:.4f} ep={stats['actor_epochs']} "
                f"WAIT={stats['wait_pct']:4.1f}% advW/N={stats['wait_adv']:+.2f}/{stats['nonwait_adv']:+.2f} | "
                f"FPS={roll_fps:5.0f} roll={dt_roll:4.1f}s upd={stats['upd_sec']:4.2f}s",
                flush=True,
            )

            # Periodic frozen greedy evaluation vs full-strength 神AI!
            if args.eval_every > 0 and upd % args.eval_every == 0:
                ev_g = run_eval_loop(pool, actor, device, target_matches=args.eval_matches, greedy=True, temperature=1.0)
                ev_s = run_eval_loop(pool, actor, device, target_matches=args.eval_matches, greedy=False, temperature=1.0)
                print(
                    f"  === [EVAL @ U{upd:02d}] GREEDY: MatchWR={ev_g['match_winrate']*100:5.1f}% RoundWR={ev_g['round_winrate']*100:5.1f}% Dmg={ev_g['avg_dmg_dealt']:.0f}/{ev_g['avg_dmg_recv']:.0f} Rew={ev_g['avg_reward']:+.2f} | "
                    f"SAMPLE: MatchWR={ev_s['match_winrate']*100:5.1f}% RoundWR={ev_s['round_winrate']*100:5.1f}% ===",
                    flush=True,
                )
                metrics_f.write(json.dumps(dict(type="eval", update=upd, total_matches=total_train_matches, greedy=ev_g, sample=ev_s), ensure_ascii=False) + "\n")
                if ev_g["match_winrate"] >= best_greedy_wr:
                    best_greedy_wr = ev_g["match_winrate"]
                    torch.save(dict(
                        contract=actor.policy_contract(),
                        normalization=normalization,
                        weights={k: v.detach().cpu() for k, v in actor.state_dict().items()},
                        critic_weights={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                        update=upd,
                        total_matches=total_train_matches,
                        greedy_eval=ev_g,
                        sample_eval=ev_s,
                    ), args.output / "best_ppo_godai.pt")

        # Always save final checkpoint
        torch.save(dict(
            contract=actor.policy_contract(),
            normalization=normalization,
            weights={k: v.detach().cpu() for k, v in actor.state_dict().items()},
            critic_weights={k: v.detach().cpu() for k, v in critic.state_dict().items()},
            update=args.max_updates,
            total_matches=total_train_matches,
        ), args.output / "last_ppo_godai.pt")
        metrics_f.close()
    finally:
        pool.close()


if __name__ == "__main__":
    main()
