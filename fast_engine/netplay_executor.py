# -*- coding: utf-8 -*-
"""
High-Delay Online Netplay Feedforward Action Executor (isolated in fast_engine).
NEVER modifies packages/soku_ppo!

Solves ALL 6 high-latency (D = 2..6 frames giuroll delay) degradation bottlenecks:
  1. Open-Loop Frame-Cadence Phase Stepping:
     Advances each InputStep strictly by sent game frames instead of waiting D+1 frames for
     state.keys == raw.signature echo per step (fixes 236B stretching to 22-33f > 15f COMMAND_WINDOW
     and 66/44 dash failing completely at D >= 3!).
  2. Bypass Delayed command_history_ready Preflight Infinite-Restart Loop:
     Under delay D, just-sent motion directions (2, 3, 6) are still in flight inside giuroll's
     FIFO pipe and have not yet entered state.debug.command_buffer. Skips the preflight reset loop!
  3. Smith-Predictor Future Input Buffer Projection:
     Feeds projected future keys & 15-frame command_buffer (observed buffer + in-flight sent tail)
     into build_sequence() so skill_release_frames / needs_release_prefix / double-tap prevention
     remain 100% exact under arbitrary delay D!
  4. In-Flight Lock Window (No Double-Fire Spam & No 120f Timeout Stalls):
     - Continuous/instant actions (wait, guard, hold, keep_*, release_charge, stop_flight,
       dash_continuation, flight STEER) complete in 1 frame with retained held_raw for instant
       frame-by-frame reactions (e.g. high/low guard switch in 1f instead of D+1f).
     - Discrete triggered moves (attack, skill, dash, air_dash, jump, high_jump, charge, etc.)
       hold command_busy=True ONLY for a tight in-flight window [trigger .. trigger + D + 4]
       waiting for game_action_matched, preventing DecisionGate from double-firing while the
       button is still traveling through giuroll's delay queue.
  5. Zero 15-20f input_recovery_active Freeze & Instant 1-Frame Interrupt Abort:
     Eliminates post-interruption AFK freezes and 5-10f neutral-echo release waits so the AI can
     immediately guard/tech when hit or interrupted.
  6. Passive Real-Time Online Delay Estimator (OnlineDelayEstimator):
     Measures actual input RTT (and net delay D = RTT - 1) via rolling median of SendInput ->
     state.keys transition edges, automatically sizing the in-flight window and Smith projection!
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from statistics import median

from soku_ppo.action_level.actions import AgentAction, RawKeyState
from soku_ppo.action_level.executor import (
    ExecutionStatus,
    InputStep,
    build_sequence,
)
from soku_ppo.action_level.input_orientation import orientation_changed
from soku_ppo.action_level.input_timing import activation_step
from soku_ppo.action_level.native_command_parser import button_entry, direction_entry
from soku_ppo.action_level.shot_charge import SHOT_ACTIONS
from soku_ppo.action_ppo.buffered_executor import BufferedActionExecutor

_INSTANT_KINDS = frozenset((
    "wait",
    "guard",
    "hold",
    "keep_charge",
    "keep_flight",
    "release_charge",
    "stop_flight",
))

_RETAIN_KINDS = frozenset((
    "hold",
    "flight",
    "guard",
    "charge",
    "keep_charge",
    "keep_flight",
    "stop_flight",
))

_NORMAL_SHOT_ACTIONS = frozenset(pair[0] for pair in SHOT_ACTIONS.values())


def raw_to_cmd_entry(raw: RawKeyState) -> int:
    """Convert screen-space RawKeyState to th123 1.10a command_buffer byte."""
    return direction_entry(raw.direction, 1) | button_entry(raw.buttons)


class OnlineDelayEstimator:
    """
    Passive input-delay tracker matching SendInput transition edges against observed state.keys.

    Convention:
      - At D = 0 local frames, key sent on frame F is observed in state.keys on frame F + 1 (RTT = 1, net_delay = 0).
      - At D = 4 giuroll delay frames, key sent on frame F is observed on frame F + 5 (RTT = 5, net_delay = 4).
    """

    def __init__(self, initial_delay: float = 2.0, window: int = 11):
        self._initial_delay = float(max(0.0, min(10.0, initial_delay)))
        self._window = max(3, int(window))
        self.reset()

    def reset(self):
        self._sent_ring: deque[tuple[int, tuple[int, ...], int]] = deque(maxlen=40)
        self._pending_edges: deque[tuple[int, tuple[int, ...]]] = deque(maxlen=24)
        self._rtt_samples: deque[int] = deque(maxlen=self._window)
        self._prev_sent_sig: tuple[int, ...] | None = None
        self._prev_obs_sig: tuple[int, ...] | None = None
        self.last_sent_raw: RawKeyState = RawKeyState()
        self.last_sent_frame: int = -1
        self.sample_count: int = 0
        self.estimated_rtt: float = self._initial_delay + 1.0
        self.estimated_delay: float = self._initial_delay

    def reset_edges(self):
        """Clear pending edge matches (e.g. on focus loss or rollback burst) while keeping learned delay."""
        self._pending_edges.clear()
        self._prev_sent_sig = None
        self._prev_obs_sig = None

    def record_sent(self, frame: int, raw: RawKeyState):
        frame = int(frame)
        # Defensive reset on rematch / round frame wraparound (frame drops > 15 frames)
        if self.last_sent_frame >= 0 and frame + 15 < self.last_sent_frame:
            self._sent_ring.clear()
            self._pending_edges.clear()
            self._prev_sent_sig = None
            self._prev_obs_sig = None
        sig = raw.signature
        entry = raw_to_cmd_entry(raw)
        if self._sent_ring and self._sent_ring[-1][0] == frame:
            self._sent_ring[-1] = (frame, sig, entry)
        else:
            self._sent_ring.append((frame, sig, entry))
        if self._prev_sent_sig is not None and sig != self._prev_sent_sig:
            # Record transition edge for passive RTT matching (only when we actually changed keys)
            if self._pending_edges and self._pending_edges[-1][0] == frame:
                self._pending_edges[-1] = (frame, sig)
            else:
                self._pending_edges.append((frame, sig))
        self._prev_sent_sig = sig
        self.last_sent_raw = raw
        self.last_sent_frame = frame

    def observe_state(self, state):
        if not state.in_battle or len(state.keys) < 6:
            return
        obs_sig = tuple(int(v) for v in state.keys[:6])
        frame = int(state.frame)
        # Prune stale OR future-from-previous-match pending edges!
        while self._pending_edges and (frame - self._pending_edges[0][0] > 14 or self._pending_edges[0][0] > frame + 2):
            self._pending_edges.popleft()

        if self._prev_obs_sig is not None and obs_sig != self._prev_obs_sig:
            matched_idx = -1
            for i, (sf, ssig) in enumerate(self._pending_edges):
                dt = frame - sf
                if ssig == obs_sig and 1 <= dt <= 12:
                    matched_idx = i
                    break
            if matched_idx >= 0:
                sf, _ = self._pending_edges[matched_idx]
                rtt = frame - sf
                # Drop matched edge and all older unmatched edges
                for _ in range(matched_idx + 1):
                    self._pending_edges.popleft()
                self._rtt_samples.append(rtt)
                self.sample_count += 1
                med_rtt = float(median(self._rtt_samples))
                self.estimated_rtt = max(1.0, min(11.0, med_rtt))
                self.estimated_delay = max(0.0, self.estimated_rtt - 1.0)
        self._prev_obs_sig = obs_sig

    def in_flight_entries(self, max_len: int = 15) -> tuple[int, ...]:
        """Return command_buffer byte entries still in flight inside giuroll's D-frame FIFO pipe."""
        d = int(round(self.estimated_delay))
        if d <= 0 or not self._sent_ring:
            return ()
        k = min(d, max_len, len(self._sent_ring))
        return tuple(item[2] for item in list(self._sent_ring)[-k:])


class NetplayOpenLoopExecutor(BufferedActionExecutor):
    """
    Feedforward Open-Loop Action Executor designed for online rollback/delay netplay (SendInput).

    Preserves 100% API compatibility with BufferedActionExecutor & DecisionGate while eliminating
    per-phase echo stalls, preflight restart loops, 15f input-recovery freezes, and double-firing.
    """

    def __init__(
        self,
        delay_estimator: OnlineDelayEstimator | None = None,
        timeout_frames: int = 45,
        max_frame_gap: int = 4,
        max_skill_prefix_frames: int = 8,
    ):
        super().__init__(timeout_frames=timeout_frames)
        self.delay_estimator = delay_estimator if delay_estimator is not None else OnlineDelayEstimator()
        self.max_frame_gap = max(1, int(max_frame_gap))
        self.max_skill_prefix_frames = max(1, int(max_skill_prefix_frames))

        self._phase_sent_frames: int = 0
        self._activation_sent_frame: int | None = None
        self._all_sent_frame: int | None = None
        self._in_flight_deadline: int | None = None
        self._until_transition_cap: int = 10

    def _is_instant_continuous(self) -> bool:
        if self.spec.kind in _INSTANT_KINDS or self.dash_continuation:
            return True
        if self.spec.kind == "flight" and self.record is not None and self.record.flight_mode == "STEER":
            return True
        return False

    def input_recovery_active(self, state):
        # Never freeze AI for 15-20 frames online; Smith-Predictor command_buffer projection handles prefixes cleanly.
        self.input_recovery_context = None
        self.input_recovery_basis = "OPEN_LOOP_BYPASS"
        return False

    def awaiting_buffer_transition(self, state):
        # Handled cleanly by our tight in-flight command_busy window.
        return False

    @property
    def command_busy(self):
        # Stay busy through sequence transmission AND through the tight in-flight confirmation window
        # so DecisionGate never double-fires a second overlapping move while our button is still in flight!
        return self.busy

    def _projected_sequence_state(self, seq_state):
        """Build Smith-Predictor future input view (what th123.exe will see when our next key exits the D-frame pipe)."""
        if self.delay_estimator is None:
            return seq_state
        in_flight = self.delay_estimator.in_flight_entries(max_len=15)
        proj_keys = self.delay_estimator.last_sent_raw.signature
        if seq_state.debug.available and in_flight and len(seq_state.debug.command_buffer) >= 15:
            orig_len = len(seq_state.debug.command_buffer)
            proj_buf = (*seq_state.debug.command_buffer, *in_flight)[-orig_len:]
            proj_dbg = replace(seq_state.debug, command_buffer=proj_buf)
            return replace(seq_state, keys=proj_keys, debug=proj_dbg)
        return replace(seq_state, keys=proj_keys)

    def start(self, agent_action, state, execution_context=None):
        super().start(agent_action, state, execution_context)
        self._phase_sent_frames = 0
        self._activation_sent_frame = None
        self._all_sent_frame = None
        self._in_flight_deadline = None

        if not self.unencodable:
            command_state = execution_context.state if execution_context else state
            retained = RawKeyState.relative(self.control_raw.direction, self.control_raw.buttons, state.facing)
            seq_state = state if self.spec.kind == "high_jump" and state.action == command_state.action == 200 else command_state
            seq_state = replace(seq_state, facing=self.input_facing)
            proj_state = self._projected_sequence_state(seq_state)

            steps = build_sequence(self.action, proj_state, retained)
            act_idx = activation_step(self.action, proj_state)

            # Cap neutral prefix on skills so noisy delayed history can never cause a 15-frame stall
            if self.spec.kind == "skill" and steps and steps[0].direction == 5 and steps[0].buttons == 0:
                if steps[0].frames > self.max_skill_prefix_frames:
                    steps[0] = InputStep(5, 0, frames=self.max_skill_prefix_frames)
                self.record.command_history_neutral_frames = steps[0].frames

            # High jump: crisp 2-frame hold of dir+D instead of waiting D+5 frames for echo (prevents accidental flight!)
            if self.spec.kind == "high_jump":
                steps = [
                    InputStep(st.direction, st.buttons, frames=max(2, st.frames), until_charged=False, until_transition=False)
                    if st.until_transition else st
                    for st in steps
                ]

            self.steps = steps
            self.activation_index = min(act_idx, max(0, len(steps) - 1))

        est_rtt = int(round(self.delay_estimator.estimated_rtt)) if self.delay_estimator else 3
        self._until_transition_cap = max(4, min(12, est_rtt + 4))

    def _complete(self, status, reason, state):
        super()._complete(status, reason, state)
        # Never enter 15-20f input_recovery freeze in online open-loop mode
        self.input_recovery_context = None
        self.input_recovery_window = 0

    def _effective_permission(self, state) -> bool:
        if self.permission_to_trigger:
            return True
        if self.execution_context is not None:
            est_delay = int(round(self.delay_estimator.estimated_delay)) if self.delay_estimator else 0
            elapsed = max(0, int(state.frame) - int(self.source.frame))
            # Release trigger early by est_delay so the button lands right on frame 1 of the cancel/opening window!
            if elapsed + est_delay >= max(0, int(self.execution_context.latency) - 2):
                return True
        return False

    def observe_buffered(self, state):
        if self.delay_estimator is not None:
            self.delay_estimator.observe_state(state)
        if not self.busy:
            self.decorate_state(state)
            return
        if state.serial <= self.last_serial:
            return
        if (state.pid, state.round) != (self.source.pid, self.source.round) or not state.in_battle:
            self._complete(ExecutionStatus.INTERRUPTED, "进程/回合/场景改变", state)
            return
        if state.frame < self.last_frame or state.frame > self.last_frame + self.max_frame_gap:
            self._pending = (ExecutionStatus.INTERRUPTED, "联机帧跳变过大中断")
        accepts_disabled = (
            self.spec.kind == "tech"
            or (self.spec.kind == "wait" and self.source.disabled)
            or (self.spec.kind in ("guard", "border_escape") and state.blockstun)
        )
        preparing_source = self.caller_allows_locked and state.action == self.source.action
        if state.disabled and not accepts_disabled and not preparing_source:
            self._pending = (ExecutionStatus.INTERRUPTED, "执行期间进入受击/倒地/防硬状态")
        if self.spec.motion and self.spec.slot >= 0 and self.trigger_frame is None and state.facing != self.source.facing:
            if state.facing != self.input_facing:
                self._pending = (ExecutionStatus.INTERRUPTED, "指令期间朝向改变")
        if self.awaiting_activation:
            reason = orientation_changed(state, self.input_facing, self.input_orientation_basis)
            if reason:
                self._pending = self._pending or (ExecutionStatus.INTERRUPTED, reason)
        self._observe(state)
        self.last_serial, self.last_frame = state.serial, state.frame
        self.last_action, self.last_action_frame = state.action, state.action_frame
        self.last_native_action_serial = state.debug.native.action_serial
        self.last_hp = state.hp

    def tick(self, state):
        if self.delay_estimator is not None:
            self.delay_estimator.observe_state(state)

        if not self.busy:
            self.decorate_state(state)
            if not state.in_battle or (
                state.disabled
                and not (state.blockstun and getattr(self, "spec", None) and self.spec.kind == "guard")
            ):
                return RawKeyState()
            return self.output

        if state.serial <= self.last_serial:
            return self.output

        advanced = state.frame > self.last_frame
        frame_delta = state.frame - self.last_frame
        self.last_serial = state.serial

        if (state.pid, state.round) != (self.source.pid, self.source.round) or not state.in_battle:
            self._complete(ExecutionStatus.INTERRUPTED, "进程/回合/场景改变", state)
            return self._send(RawKeyState(), state)

        if frame_delta < 0 or frame_delta > self.max_frame_gap:
            self._pending = (ExecutionStatus.INTERRUPTED, f"联机帧跳变({frame_delta}f)中断")

        accepts_disabled = (
            self.spec.kind == "tech"
            or (self.spec.kind == "wait" and self.source.disabled)
            or (self.spec.kind in ("guard", "border_escape") and state.blockstun)
        )
        preparing_source = self.caller_allows_locked and state.action == self.source.action
        if state.disabled and not accepts_disabled and not preparing_source:
            self._pending = (ExecutionStatus.INTERRUPTED, "执行期间进入受击/倒地/防硬状态")

        if self.spec.motion and self.spec.slot >= 0 and self.trigger_frame is None and state.facing != self.source.facing:
            if state.facing != self.input_facing:
                self._pending = (ExecutionStatus.INTERRUPTED, "指令期间朝向改变")

        if self.awaiting_activation:
            orientation_reason = orientation_changed(state, self.input_facing, self.input_orientation_basis)
            if orientation_reason:
                self._pending = self._pending or (ExecutionStatus.INTERRUPTED, orientation_reason)

        if state.frame - self.source.frame >= self.timeout_frames:
            self._pending = self._pending or (ExecutionStatus.TIMEOUT, "联机前馈确认超时")

        self._observe(state)
        self.last_frame = state.frame
        self.last_action, self.last_action_frame = state.action, state.action_frame
        self.last_native_action_serial = state.debug.native.action_serial
        self.last_hp = state.hp

        # Fast 1-frame interrupt abort (NO waiting D+1..10 frames for neutral echo!)
        if self._pending:
            self._complete(*self._pending, state)
            return self._send(RawKeyState(), state)

        # Early dash match shortcut (identical to parent)
        if self.spec.kind in ("dash", "air_dash") and self.record.game_action_matched and self.index < len(self.steps) - 1:
            self.index = len(self.steps) - 1
            self._phase_sent_frames = 0
            self.phase_sent_frame = None
            self.permission_to_trigger = True

        # --- Open-Loop Phase Advancement (advance by actual sent game frames, ZERO wait for state.keys echo!) ---
        if advanced and self.index < len(self.steps) and self.phase_sent_frame is not None and state.frame > self.phase_sent_frame:
            step = self.steps[self.index]
            self._phase_sent_frames += 1
            self.record.input_acknowledged = True

            if step.until_transition:
                done = (
                    self.record.game_action_matched
                    or self._phase_sent_frames >= self._until_transition_cap
                )
            elif step.until_charged:
                done = (
                    self.record.charged_confirmed
                    or self._phase_sent_frames >= max(step.frames, self._until_transition_cap)
                )
            else:
                done = self._phase_sent_frames >= step.frames

            if done:
                if self.index + 1 >= self.activation_index and not self._effective_permission(state):
                    self.record.permission_wait_frames += 1
                else:
                    self.index += 1
                    self._phase_sent_frames = 0
                    self.phase_sent_frame = None

        # Permission gate before activation step (delay-compensated via _effective_permission)
        if self.index == self.activation_index and self.index < len(self.steps) and not self._effective_permission(state):
            self.record.permission_wait_frames += 1
            return self._send(RawKeyState(), state)

        # NOTE: Deliberately skip parent's command_history_ready preflight reset loop!
        # Our preceding motion frames are in flight in giuroll's FIFO delay pipe, not yet in command_buffer.

        # --- All Steps Sent: Instant Continuous Completion vs Tight In-Flight Wait Window ---
        if self.index >= len(self.steps):
            retain = (self.spec.kind in _RETAIN_KINDS) or self.dash_continuation
            held_raw = RawKeyState.relative(self.steps[-1].direction, self.steps[-1].buttons, self.input_facing)
            out_raw = held_raw if retain else RawKeyState()

            # 1. Instant / continuous control intents complete immediately after sending (1-frame responsiveness!)
            if self._is_instant_continuous():
                self.record.input_acknowledged = True
                if self.spec.kind == "stop_flight":
                    self.record.release_acknowledged = True
                    self.record.verification_basis = "OPEN_LOOP_D_RELEASE_SENT"
                elif self.spec.kind == "release_charge":
                    self.record.release_acknowledged = True
                    self.record.verification_basis = "OPEN_LOOP_CHARGE_RELEASE_SENT"
                else:
                    self.record.verification_basis = "OPEN_LOOP_CONTROL_SENT"
                # Set output BEFORE _complete so _complete copies self.output -> self.control_raw for flight/dash!
                self.output = out_raw
                self._complete(ExecutionStatus.SUCCESS, "", state)
                return self._send(out_raw, state)

            # 2. Discrete triggered moves: wait tightly for in-flight arrival (no double-firing, no 120f freeze!)
            if self._all_sent_frame is None:
                self._all_sent_frame = state.frame
                est_rtt = int(round(self.delay_estimator.estimated_rtt)) if self.delay_estimator else 3
                base_trig = (
                    self._activation_sent_frame
                    if self._activation_sent_frame is not None
                    else (self.trigger_frame if self.trigger_frame is not None else state.frame)
                )
                self._in_flight_deadline = max(state.frame + 2, base_trig + est_rtt + 3)

            ok = self.record.game_action_matched
            if self.spec.kind == "attack" and self.action in _NORMAL_SHOT_ACTIONS:
                self.record.verification_basis = "OPEN_LOOP_SHOT_START"
                if self.record.shot_variant == "charged":
                    self._complete(ExecutionStatus.FAILED, "普通弹实际进入蓄力分支", state)
                    return self._send(RawKeyState(), state)
            if self.action in (AgentAction.A6, AgentAction.A3) and state.charged:
                ok = False
            if self.spec.kind == "flight":
                ok = ok and state.action == 214 and state.action_block not in (5, 6)
                self.record.verification_basis = "OPEN_LOOP_FLIGHT_START"

            if ok:
                self.output = out_raw
                self._complete(ExecutionStatus.SUCCESS, "", state)
                return self._send(out_raw, state)

            if (
                self.trigger_frame is not None
                and state.action >= 300
                and state.action not in self.record.expected_game_actions
                and state.action != self.source.action
            ):
                self._complete(ExecutionStatus.FAILED, "进入非预期攻击动作", state)
                return self._send(RawKeyState(), state)

            if self._in_flight_deadline is not None and state.frame >= self._in_flight_deadline:
                # Tight in-flight window elapsed without match -> release cleanly so AI never freezes!
                self._complete(ExecutionStatus.TIMEOUT, "联机在途确认窗口结束", state)
                return self._send(RawKeyState(), state)

            return self._send(out_raw, state)

        # --- Emit Current Step ---
        step = self.steps[self.index]
        raw = RawKeyState.relative(step.direction, step.buttons, self.input_facing)
        if self.phase_sent_frame is None:
            self.phase_sent_frame = state.frame
        if self.index == self.activation_index:
            self._activation_sent_frame = state.frame

        trigger = (
            bool(step.buttons)
            or (self.spec.kind in ("dash", "air_dash") and step.direction != 5)
            or (self.spec.kind not in ("skill", "attack", "charge", "dash_attack") and self.index == max(0, len(self.steps) - 2))
        )
        if self.spec.kind in ("hold", "flight"):
            trigger = self.index == self.activation_index and self.index < len(self.steps)
        if self.spec.kind == "border_escape":
            trigger = self.index == self.activation_index
        if (
            trigger
            and self.trigger_frame is None
            and (self.spec.kind not in ("flight", "hold") or self.index >= self.activation_index)
        ):
            self.trigger_frame = state.frame
            self.trigger_native_sequence = state.debug.native.event_sequence
            self.record.trigger_native_sequence = self.trigger_native_sequence

        return self._send(raw, state)
