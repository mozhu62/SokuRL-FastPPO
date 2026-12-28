"""
Layer 3 (`suika_vnext.rl.headless_env`): Isolated Lockstep Headless `th123.exe` Suika Mirror
PvP Environment (`MATCH_MODE=selfplay`) & Optional Read-Only `yidhar_v13` Benchmark Rival Wrapper.

Safety & Engineering Guarantees:
  1. Operates exclusively inside `data/workers/worker<id>\\` provisioned
     by `ensure_private_workers`, protected by a non-blocking OS file lock `.rl-worker.lock` and
     launched inside `owned_headless_game` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so zero orphan
     `th123.exe` processes can survive crashes, exceptions, or Ctrl+C.
  2. Uses dedicated TCP ports `17320 + worker_id` (far from live GUI `17023` and legacy `17200`).
  3. Rotates tournament-grade 20-card Suika decks (`set_worker_match_decks`) before every BO3 and
     supports asymmetric per-side observation delay (`(4, 2)` native vs `(13, 10)` human-reaction lag)
     plus netplay `K in {0..4}` in-flight input delay so Suika's `9F` `4A/2A` wrong-block mixups,
     frame traps ("放帧"), and spatial presence ("灵压") train against realistic reaction horizons.
  4. Never writes to `external/python` or any legacy project directory.
"""
from __future__ import annotations

from collections import deque
import contextlib
from dataclasses import dataclass
import os
from pathlib import Path
import random
import socket
import subprocess
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..config import SUIKA_CHAR_ID
from ..data.capture import _wait_port_free, ensure_private_workers, owned_headless_game
from ..data.live_features import LiveFeatureBuilderVNext
from ..data.wire_ext import frame_ext_vnext
from ..data.types import ABOVE_NORMAL_PRIORITY, BELOW_NORMAL_PRIORITY, ensure_soku_ref_path
from .decks import draw_suika_deck, set_worker_match_decks
from .rewards import (
    CombatFrameEvent,
    SuikaCombatDetector,
    SuikaMirrorReward,
    is_active_battle_transition,
    is_defense_threat_vnext,
    is_true_round_start_vnext,
)

DEFAULT_WORKERS_ROOT = Path(os.environ.get("SOKU_WORKERS_ROOT", "data/workers"))
DEFAULT_RL_BASE_PORT: int = 17320


@dataclass
class SideObs:
    """Single-side 60fps observation & metadata emitted by `HeadlessSuikaMirrorEnv`."""

    side: int
    x_step: Dict[str, np.ndarray]   # 15-key `LIVE_INPUT_KEYS` dict (`[1, ...]` arrays)
    fair_view: Any                  # delayed `protocol.Frame` for `should_interrupt_vnext`
    raw_frame: Any                  # true current `protocol.Frame` (for Yidhar external benchmark only)
    raw_ext: Any                    # true current `protocol.Ext`
    face: int
    action_id: int
    sequence: int
    pose: int
    hp: int
    spirit: int
    lag: int
    lag_ready: bool
    k_delay: int
    is_new_match: bool
    is_new_round: bool
    active_battle: bool
    defense_threat: bool
    reflex_override: Optional[bool] = None  # precomputed by 0-Torch worker subprocess when `fair_view` is not pickled
    world_x: Optional[float] = None


@dataclass
class MirrorStepOutcome:
    """Result of advancing the lockstep Suika-vs-Suika battle by 1 physical 60fps frame."""

    obs: Tuple[SideObs, SideObs]
    rewards: Tuple[float, float]
    events: Tuple[CombatFrameEvent, CombatFrameEvent]
    round_done: bool
    match_done: bool
    p1_wins: int
    p2_wins: int
    frame_seq: int
    truncated: bool = False
    voided: bool = False

    @property
    def terminated(self) -> bool:
        return self.round_done and not (self.truncated or self.voided)

    @property
    def match_terminated(self) -> bool:
        return self.match_done and not (self.truncated or self.voided)


class _WorkerDirFileLock:
    """Non-blocking exclusive `.rl-worker.lock` guard preventing multi-process worker collisions."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = Path(lock_path)
        self._fh: Any = None

    def acquire(self) -> None:
        if self._fh is not None:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_path, "a+b")
        try:
            fh.seek(0)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            fh.close()
            raise RuntimeError(
                f"Headless worker directory is already locked by another process: {self.lock_path}"
            ) from exc
        self._fh = fh

    def release(self) -> None:
        fh = self._fh
        self._fh = None
        if fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                with contextlib.suppress(OSError):
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            with contextlib.suppress(OSError):
                fh.close()


class HeadlessSuikaMirrorEnv:
    """
    Isolated lockstep Suika-vs-Suika (`char_id = 9` vs `9`) PvP environment backed by
    `vnext_soku_bridge.dll` (`MATCH_MODE=selfplay`, `RL_LOCKSTEP=1`, `LEARNER_WAIT=1`).
    """

    def __init__(
        self,
        worker_id: int = 0,
        *,
        workers_root: Path | str = DEFAULT_WORKERS_ROOT,
        existing_worker_only: bool = False,
        persistent_batch: bool = False,
        base_port: int = DEFAULT_RL_BASE_PORT,
        reward_profile: str = "zero_sum_v1",
        skill_variant_mix_prob: float = 0.20,
        max_round_frames: int = 9600,
        qos: str = "max",
        seed: int = 2026,
    ) -> None:
        ensure_soku_ref_path()
        from soku_ai import protocol as w

        self.w = w
        self.worker_id = int(worker_id)
        self.persistent_batch = persistent_batch
        self.workers_root = Path(workers_root)
        self.port = int(base_port) + self.worker_id
        if self.port in (17023, 17200):
            raise ValueError(f"Refusing reserved port {self.port}; use >= 17320 for V-Next RL workers")

        if existing_worker_only:
            # 专项评估使用事先隔离的临时副本，禁止初始化或刷新编号小于它的训练目录。
            self.worker_dir = self.workers_root / f"worker{self.worker_id}"
            if not (self.worker_dir / ".vnext-worker-ready").is_file():
                raise FileNotFoundError(f"缺少独立评估目录：{self.worker_dir}")
        else:
            worker_paths = ensure_private_workers(self.worker_id + 1, workers_root=self.workers_root)
            self.worker_dir = worker_paths[self.worker_id]
        if not str(self.worker_dir.resolve()).lower().startswith(str(self.workers_root.resolve()).lower()):
            raise RuntimeError(f"Worker directory escaped workers_root: {self.worker_dir}")

        self._dir_lock = _WorkerDirFileLock(self.worker_dir / ".rl-worker.lock")
        self._dir_lock.acquire()

        self.reward_profile = str(reward_profile)
        self.skill_variant_mix_prob = float(skill_variant_mix_prob)
        self.max_round_frames = int(max_round_frames)
        self._default_round_limit = self.max_round_frames
        self.qos = str(qos)
        self.rng = random.Random(int(seed) + 7919 * (self.worker_id + 1))

        self.live_fb = (LiveFeatureBuilderVNext(max_lag=24), LiveFeatureBuilderVNext(max_lag=24))
        self.detectors = (SuikaCombatDetector(0), SuikaCombatDetector(1))
        self.rewards_fn = (SuikaMirrorReward(self.reward_profile), SuikaMirrorReward(self.reward_profile))

        self._stack: Optional[contextlib.ExitStack] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._sock: Optional[socket.socket] = None
        self._delays: Tuple[Any, Any] = (None, None)
        self._input_delays: Tuple[Any, Any] = (None, None)
        self._delay_ranges: Tuple[Tuple[int, int], Tuple[int, int]] = ((4, 2), (4, 2))
        self._k_delays: Tuple[int, int] = (0, 0)
        self._prev_frame: Any = None
        self._cur_ext: Any = None
        self._cur_seq: int = 0
        self._round_frames: int = 0
        self._match_done: bool = True
        self._terminal_closed: bool = True
        self.current_decks: Tuple[Tuple[int, ...], Tuple[int, ...]] = ((), ())

    def _close_active_game(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is not None:
            if not self._terminal_closed and self._cur_seq > 0:
                with contextlib.suppress(OSError):
                    sock.sendall(self.w.packet(4, self._cur_seq, self.w.CONTROL.pack(2)))
            with contextlib.suppress(OSError):
                sock.close()
        self._terminal_closed = True
        st = self._stack
        self._stack = None
        self._proc = None
        if st is not None:
            with contextlib.suppress(Exception):
                st.close()

    def close(self) -> None:
        """Terminate any active headless `th123.exe` and release `.rl-worker.lock`."""
        try:
            self._close_active_game()
        finally:
            self._dir_lock.release()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _make_side_delays(self) -> None:
        from soku_ai.env import Delay, InputDelay

        d0_hi, d0_lo = self._delay_ranges[0]
        d1_hi, d1_lo = self._delay_ranges[1]
        self._delays = (
            Delay(int(d0_hi), 0, min_delay=int(d0_lo), seed=self.rng.randrange(1 << 30)),
            Delay(int(d1_hi), 1, min_delay=int(d1_lo), seed=self.rng.randrange(1 << 30)),
        )
        self._input_delays = (
            InputDelay(int(self._k_delays[0])),
            InputDelay(int(self._k_delays[1])),
        )

    def _build_obs_pair(
        self,
        f: Any,
        ext: Any,
        *,
        is_new_match: bool,
        is_new_round: bool,
        active_battle: bool,
        pend_worlds: Tuple[Optional[Sequence[Sequence[int]]], Optional[Sequence[Sequence[int]]]] = (None, None),
    ) -> Tuple[SideObs, SideObs]:
        out = []
        for s in (0, 1):
            d_obj = self._delays[s]
            f_view = d_obj.push(f, ext)
            fb = self.live_fb[s]
            fb.push(f, ext)
            lag_val = int(d_obj.lag)
            lag_rdy = len(d_obj.history) > lag_val
            k_eff = int(self._k_delays[s])
            pw_s = pend_worlds[s]
            if pw_s is None and k_eff > 0 and self._input_delays[s] is not None:
                pw_s = list(self._input_delays[s].q)
            x_s = fb.features(
                s,
                lag=lag_val,
                ready_override=lag_rdy,
                K=k_eff,
                pend_world=pw_s if k_eff > 0 else None,
            )
            me = f.players[s]
            thr = bool(active_battle and is_defense_threat_vnext(f_view, s))
            out.append(
                SideObs(
                    side=s,
                    x_step=x_s,
                    fair_view=f_view,
                    raw_frame=f,
                    raw_ext=ext,
                    face=int(me.face),
                    action_id=int(me.action),
                    sequence=int(me.sequence),
                    pose=int(me.pose),
                    hp=int(me.hp),
                    world_x=float(me.x),
                    spirit=int(me.spirit),
                    lag=lag_val,
                    lag_ready=lag_rdy,
                    k_delay=k_eff,
                    is_new_match=bool(is_new_match),
                    is_new_round=bool(is_new_round),
                    active_battle=bool(active_battle),
                    defense_threat=thr,
                )
            )
        return (out[0], out[1])

    def reset(
        self,
        *,
        p1_delay_range: Tuple[int, int] = (4, 2),
        p2_delay_range: Tuple[int, int] = (4, 2),
        k_delays: Tuple[int, int] = (0, 0),
        p1_deck: Optional[Sequence[int]] = None,
        p2_deck: Optional[Sequence[int]] = None,
        startup_timeout_s: float = 25.0,
        max_round_frames: Optional[int] = None,
    ) -> Tuple[SideObs, SideObs]:
        """
        Boot a fresh headless Suika-vs-Suika BO3 match with rotated 20-card decks and return `(obs_p1, obs_p2)`.
        """
        self._close_active_game()
        self.max_round_frames = self._default_round_limit if max_round_frames is None else int(max_round_frames)
        if self.max_round_frames <= 0:
            raise ValueError("max_round_frames must be positive")

        d1 = tuple(p1_deck) if p1_deck is not None else draw_suika_deck(self.rng, skill_variant_mix_prob=self.skill_variant_mix_prob)
        d2 = tuple(p2_deck) if p2_deck is not None else draw_suika_deck(self.rng, skill_variant_mix_prob=self.skill_variant_mix_prob)
        set_worker_match_decks(
            self.worker_dir / "profile",
            d1,
            d2,
            p1_char=SUIKA_CHAR_ID,
            p2_char=SUIKA_CHAR_ID,
        )
        self.current_decks = (d1, d2)

        self._delay_ranges = (
            (max(int(p1_delay_range[0]), int(p1_delay_range[1])), min(int(p1_delay_range[0]), int(p1_delay_range[1]))),
            (max(int(p2_delay_range[0]), int(p2_delay_range[1])), min(int(p2_delay_range[0]), int(p2_delay_range[1]))),
        )
        self._k_delays = (max(0, min(4, int(k_delays[0]))), max(0, min(4, int(k_delays[1]))))
        self._make_side_delays()
        for s in (0, 1):
            self.live_fb[s].reset()
            self.detectors[s].reset_match()
            self.rewards_fn[s].reset_round()

        env = {k: v for k, v in os.environ.items() if not k.startswith("SOKU_BRIDGE_") and k != "SOKU_BATCH_REP"}
        env.update(
            SOKU_BRIDGE_MODE="agent_control",
            SOKU_BRIDGE_PORT=str(self.port),
            SOKU_BRIDGE_SIDE="0",
            SOKU_BRIDGE_HEADLESS="1",
            SOKU_BRIDGE_FAST_REPLAY="0",
            SOKU_BRIDGE_EXT="1",
            SOKU_BRIDGE_EXT_SEQ="1",
            SOKU_BRIDGE_MATCH_MODE="selfplay",
            SOKU_BRIDGE_RL_LOCKSTEP="1",
            SOKU_BRIDGE_LEARNER_WAIT="1",
            SOKU_BRIDGE_P1_CHAR=str(SUIKA_CHAR_ID),
            SOKU_BRIDGE_P2_CHAR=str(SUIKA_CHAR_ID),
            SOKU_BRIDGE_COM_DIFFICULTY="3",
        )

        # 独立盲测兼容回放环境的标志，实时对战仍固定 FAST_REPLAY=0 和锁步输入。
        if self.persistent_batch:
            env["SOKU_BRIDGE_PERSISTENT_BATCH"] = "1"

        launch_kw: Dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = subprocess.SW_HIDE
            prio = BELOW_NORMAL_PRIORITY if self.qos == "gaming" else ABOVE_NORMAL_PRIORITY
            launch_kw.update(startupinfo=si, creationflags=prio)

        (self.worker_dir / "currentModule.txt").unlink(missing_ok=True)
        exe = self.worker_dir / "th123_rl.exe"
        if not exe.is_file():
            exe = self.worker_dir / "th123.exe"

        _wait_port_free(self.port)
        stack = contextlib.ExitStack()
        try:
            proc = stack.enter_context(owned_headless_game([str(exe)], cwd=str(self.worker_dir), env=env, **launch_kw))
            t_start = time.monotonic()
            sock: Optional[socket.socket] = None
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Headless th123 exited before listening (rc={proc.returncode})")
                try:
                    sock = socket.create_connection(("127.0.0.1", self.port), timeout=0.5)
                    break
                except OSError:
                    if time.monotonic() - t_start > float(startup_timeout_s):
                        raise TimeoutError(f"th123 lockstep listener on port {self.port} timed out after {startup_timeout_s}s")
                    time.sleep(0.02)

            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(b"RL3!")
            sock.settimeout(float(startup_timeout_s))
            mode, bridge_side = self.w.handshake(sock, True)
            if (mode, bridge_side) != (4, 0):
                raise RuntimeError(f"Expected selfplay lockstep handshake (4, 0), got ({mode}, {bridge_side})")

            f, ext = frame_ext_vnext(sock)
            if int(f.seq) != 1:
                raise RuntimeError(f"Expected initial battle frame seq=1, got seq={f.seq}")
            chars = (int(f.players[0].character), int(f.players[1].character))
            if chars != (SUIKA_CHAR_ID, SUIKA_CHAR_ID):
                raise RuntimeError(f"Expected Suika mirror (9, 9), got characters={chars}")
        except Exception:
            with contextlib.suppress(Exception):
                stack.close()
            raise

        self._stack = stack
        self._proc = proc
        self._sock = sock
        self._prev_frame = f
        self._cur_ext = ext
        self._cur_seq = int(f.seq)
        self._round_frames = 1
        self._match_done = max(int(f.p1_wins), int(f.p2_wins)) >= 2
        self._terminal_closed = False
        if self._match_done:
            self._close_active_game()

        active_0 = int(getattr(f, "match_state", 0)) in (1, 2) or (
            int(getattr(f, "scene_id", 0)) == 0 and int(getattr(f, "match_state", 0)) == 0
        )
        return self._build_obs_pair(
            f,
            ext,
            is_new_match=True,
            is_new_round=False,
            active_battle=active_0,
        )

    def step(
        self,
        cmd_p1: Tuple[int, int, int],
        cmd_p2: Tuple[int, int, int],
        *,
        pend_worlds: Tuple[Optional[Sequence[Sequence[int]]], Optional[Sequence[Sequence[int]]]] = (None, None),
        frame_timeout_s: float = 15.0,
    ) -> MirrorStepOutcome:
        """
        Send `(cmd_p1, cmd_p2)` (`(kx, ky, buttons_mask)` in world coordinates) and receive the next frame.
        Automatically closes the disposable BO3 child cleanly the instant `max(p1_wins, p2_wins) >= 2`.
        """
        if self._match_done or self._sock is None:
            raise RuntimeError("HeadlessSuikaMirrorEnv.step() called after match_done; call reset() first.")

        eff_1 = self._input_delays[0].push((int(cmd_p1[0]), int(cmd_p1[1]), int(cmd_p1[2]) & 0x3F))
        eff_2 = self._input_delays[1].push((int(cmd_p2[0]), int(cmd_p2[1]), int(cmd_p2[2]) & 0x3F))

        self._sock.settimeout(float(frame_timeout_s))
        pkt = self.w.packet(5, self._cur_seq, self.w.DUAL_INPUT.pack(*eff_1, *eff_2))
        self._sock.sendall(pkt)
        f, ext = frame_ext_vnext(self._sock)

        prev_f = self._prev_frame
        self._prev_frame = f
        self._cur_ext = ext
        self._cur_seq = int(f.seq)

        new_round = is_true_round_start_vnext(prev_f, f)
        if new_round:
            self._round_frames = 1
            self._make_side_delays()
            for s in (0, 1):
                self.live_fb[s].new_segment()
                self.detectors[s].reset_round()
                self.rewards_fn[s].reset_round()
        else:
            self._round_frames += 1

        # 已经 KO 的慢动作和记分动画不计作超时，边界同帧以真实终局为准。
        clinched = max(int(f.p1_wins), int(f.p2_wins)) >= 2
        trunc_timeout = bool(
            self._round_frames >= self.max_round_frames and not new_round and not clinched
            and not any(det.scored for det in self.detectors)
            and all(int(pl.hp) > 0 for pl in f.players)
            and (f.p1_wins, f.p2_wins) == (prev_f.p1_wins, prev_f.p2_wins)
            and int(getattr(f, "match_state", 2)) in (1, 2)
        )
        ev0 = self.detectors[0].update(prev_f, f, trunc_timeout=trunc_timeout)
        ev1 = self.detectors[1].update(prev_f, f, trunc_timeout=trunc_timeout)
        r0 = self.rewards_fn[0](ev0) if (ev0.active_match or ev0.round_done) else 0.0
        r1 = self.rewards_fn[1](ev1) if (ev1.active_match or ev1.round_done) else 0.0

        # 截断仅触发重开，不能把血量领先当作获胜。
        match_done = bool(clinched or trunc_timeout)
        round_done = bool(ev0.round_done or ev1.round_done or match_done)
        # Once a round is decided (KO paid / HP==0), Soku plays ~60-120 slow-mo/win-pose frames before
        # match_state transitions >= 3 or p1_wins increments. Mark those dead frames inactive immediately so
        # neither Critic nor Actor trains on post-KO corpses.
        round_decided = bool(
            self.detectors[0].scored
            or self.detectors[1].scored
            or int(f.players[0].hp) <= 0
            or int(f.players[1].hp) <= 0
        )
        active_now = bool(
            is_active_battle_transition(prev_f, f)
            and not clinched
            and not round_decided
            and int(getattr(f, "match_state", 2)) < 3
        )

        obs_pair = self._build_obs_pair(
            f,
            ext,
            is_new_match=False,
            is_new_round=new_round,
            active_battle=active_now,
            pend_worlds=pend_worlds,
        )

        if clinched:
            # vnext_bridge.cpp L668-671 waits for client EOF after sending the terminal frame (no barrier!)
            self._terminal_closed = True
            self._match_done = True
            self._close_active_game()
        elif match_done:
            # Forced timeout termination while th123.exe is sitting inside barrier(): send CONTROL opcode=2
            self._match_done = True
            self._close_active_game()

        return MirrorStepOutcome(
            obs=obs_pair,
            rewards=(float(r0), float(r1)),
            events=(ev0, ev1),
            round_done=round_done,
            match_done=match_done,
            truncated=trunc_timeout,
            p1_wins=int(f.p1_wins),
            p2_wins=int(f.p2_wins),
            frame_seq=int(f.seq),
        )


class YidharV13SuikaRival:
    """
    Read-only external benchmark wrapper around Yidhar's `soku_ai.predict_v13.make_predictor_v13`
    (e.g. `yidhar_b88.pt` or `bc_v4b.pt`) for blind BO3 evaluation against `SuikaPolicyVNext`.
    Never modifies any file inside `yidhar_v13`.
    """

    def __init__(
        self,
        ckpt_path: Path | str,
        *,
        temperature: float = 1.0,
        greedy: bool = False,
        input_delay: int = 0,
    ) -> None:
        import torch

        ensure_soku_ref_path()
        from soku_ai.env import Macro
        from soku_ai.predict_v13 import make_predictor_v13

        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"Yidhar v13 checkpoint not found: {p}")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck.get("config") or {}
        self.ckpt_path = str(p)
        self.input_delay = int(input_delay)
        self.predict = make_predictor_v13(
            ck,
            temperature=float(temperature),
            greedy=bool(greedy),
            input_delay=self.input_delay,
        )
        self.air_frame_control = bool(getattr(self.predict, "air_frame_control", False))
        self.macro = Macro(
            hold_durations=tuple(getattr(self.predict, "hold_durations", cfg.get("hold_durations") or (1, 2, 3, 4))),
            interruptible=bool(cfg.get("interruptible", True)),
            v8_mode=True,
        )
        self._h: Any = None
        self._prev_view: Any = None
        self._pending: deque[Tuple[int, int, int]] = deque(
            [(0, 0, 0)] * max(0, self.input_delay),
            maxlen=max(0, self.input_delay) if self.input_delay > 0 else 1,
        )

    def reset_match(self) -> None:
        self._h = None
        self._prev_view = None
        self.macro.clear()
        self._pending.clear()
        if self.input_delay > 0:
            self._pending.extend([(0, 0, 0)] * self.input_delay)

    def reset_round(self) -> None:
        # Yidhar v13 resets its GRU state `h = None` on every round start
        self._h = None
        self._prev_view = None
        self.macro.clear()
        self._pending.clear()
        if self.input_delay > 0:
            self._pending.extend([(0, 0, 0)] * self.input_delay)

    def step_obs(self, obs: SideObs) -> Tuple[int, int, int]:
        if obs.is_new_match:
            self.reset_match()
        elif obs.is_new_round:
            self.reset_round()

        if self._prev_view is not None and obs.fair_view is not None:
            self.macro.maybe_interrupt(self._prev_view, obs.fair_view, obs.side)
        self._prev_view = obs.fair_view
        if self.air_frame_control:
            from soku_ai.env import air_combo_lock
            self.macro.set_frame_control(obs.fair_view is not None and air_combo_lock(obs.fair_view, obs.side))

        pend = tuple(self._pending) if obs.k_delay > 0 else ()
        act, self._h = self.predict(
            obs.raw_frame,
            obs.side,
            self._h,
            ext=obs.raw_ext,
            pending=pend,
            lag=obs.lag,
            ready=obs.lag_ready,
            k=obs.k_delay,
        )
        key = self.macro.tick(act, obs.face)
        cmd = (int(key[0]), int(key[1]), int(key[2]))
        if self.input_delay > 0:
            self._pending.append(cmd)
        return cmd
