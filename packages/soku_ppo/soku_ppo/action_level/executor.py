from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from .actions import AgentAction, RawKeyState
from .catalog import SPECS, expected_actions
from .shot_charge import SHOT_ACTIONS, CHARGE_SKILL_ACTIONS, branch_variant, shot_emitted, charge_input_active
from .shot_outcome import ShotOutcomeTracker
from .input_timing import activation_step, needs_release_prefix
from .flight_control import flight_mode
from .flight_release import FlightReleaseTracker
from .input_orientation import command_orientation, orientation_changed
from .command_history import skill_release_frames, command_history_ready, command_history_probe
from .high_jump_input import high_jump_prefix_frames
from .input_buffer_state import BufferPhase, observe_input_buffer
from .input_history_state import direction_history
from .native_dispatch import NativeDispatchTracker
from .native_timer import NativeTimerTracker
from .movement_history import flight_prefix_frames, walk_prefix_frames
from .native_mechanics import air_tech_source, forward_dash_continuation
from .native_evidence import ACTION_APPLIED, PARSED, BUFFERED, INPUT_DISPATCHED, events_after


class ExecutionStatus(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    TIMEOUT = "TIMEOUT"


MOVEMENT_GAME_NAMES = {180: "向前空中受身", 181: "向后空中受身", 197: "向前起身",
                       198: "向后起身", 199: "原地起身", 200: "地面前冲", 201: "地面后撤",
                       202: "空中前冲", 203: "空中后撤"}


@dataclass(frozen=True)
class InputStep:
    direction: int = 5
    buttons: int = 0
    frames: int = 1
    until_charged: bool = False
    until_transition: bool = False


@dataclass
class ExecutionRecord:
    source_game_action: int
    source_action_frame: int
    requested_agent_action: str
    expected_game_actions: tuple[int, ...]
    source_token: tuple
    equipment: tuple[int, ...]
    source_state: dict = field(default_factory=dict)
    raw_keys_sent: list[dict] = field(default_factory=list)
    parser_samples: list[dict] = field(default_factory=list)
    game_samples: list[dict] = field(default_factory=list)
    actual_game_action: int | None = None
    frames_to_transition: int | None = None
    game_action_matched: bool = False
    game_action_transitioned: bool = False
    command_recognized: bool | None = None
    parser_observed: bool = False
    charged_confirmed: bool = False
    frames_to_charge_confirmed: int | None = None
    charge_committed: bool = False
    charged_shot_emitted: bool = False
    shot_variant: str = "unknown"
    result: str = "RUNNING"
    failure_reason: str = ""
    requested_agent_action_id: int = -1
    verification_basis: str = "GAME_ACTION_TRANSITION"
    input_acknowledged: bool = False
    input_phase_basis: str = "CURRENT_GAME_STATE"
    permission_wait_frames: int = 0
    flight_mode: str = ""
    release_acknowledged: bool = False
    input_facing: int = 1
    input_orientation_basis: str = "OBSERVED_SOURCE_FACING"
    command_history_neutral_frames: int = 0
    command_combination_at_transition: int = 0
    input_recovery_until_frame: int = 0
    input_recovery_basis: str = "NOT_REQUIRED"
    input_recovery_history_window: int = 0
    command_refreshes: int = 0
    command_preflight: dict = field(default_factory=dict)
    initial_expected_game_actions: tuple[int, ...] = ()
    expected_binding_history: list[dict] = field(default_factory=list)
    native_buffer_planned: bool = False
    native_buffer_acknowledged: bool = False
    native_buffer_lifetime: int = 0
    native_buffer_phase: str = "NOT_SENT"
    native_buffer_basis: str = "NO_TRIGGER_SENT"
    native_observer_available: bool = False
    native_evidence_complete: bool = True
    native_events: list[dict] = field(default_factory=list)
    native_dispatch: dict = field(default_factory=dict)
    native_timer: dict = field(default_factory=dict)
    accepted_action_serial: int | None = None
    actual_flight_transition: str = ""
    command_recognition_basis: str = "FRAME_END_BITS_ONLY"
    trigger_native_sequence: int | None = None
    control_continuation: bool = False
    unencodable: bool = False

    def to_dict(self):
        return asdict(self)


def build_sequence(action, state=None, retained=None):
    spec = SPECS[action]
    release = InputStep()
    if forward_dash_continuation(action, state):
        return [InputStep(6)]
    if spec.kind in ("keep_charge", "keep_flight"):
        if retained is None:
            raise ValueError("保持操作需要已确认的持续输入上下文")
        return [InputStep(retained.direction, retained.buttons)]
    if spec.kind == "stop_flight":
        # 松 D 和方向独立编码；STOP_FLY 为回中，其方向版本保留精确的停止/转向选择。
        return [InputStep(spec.direction)]
    if spec.kind == "release_charge":
        return [release]
    if spec.kind == "border_escape":
        return [InputStep(spec.direction), InputStep(spec.direction, 2),
                InputStep(spec.direction), InputStep(spec.direction, 2), release]
    if spec.kind == "high_jump":
        # 489EA6/489F3F/489FF0 支持上方向+D，避免 27/28/29 末方向尚未入历史就普通起跳。
        # 前冲派生需保持前方向，准备时回中会先进入 204 收招而失去 211/212 分支。
        prefix = InputStep(6, frames=high_jump_prefix_frames(action, state)) if state is not None and state.action == 200 and expected_actions(action, state) in ((211,), (212,)) else release
        return [prefix, InputStep(spec.direction, 2, until_transition=True), release]
    if spec.kind == "tech":
        return [InputStep(spec.direction, spec.button, until_transition=True), release]
    if spec.kind == "guard":
        return [InputStep(spec.direction)]
    if spec.kind == "dash_attack":
        prefix = [InputStep(spec.direction)] if needs_release_prefix(action, state) else []
        return [*prefix, InputStep(spec.direction, spec.button), release]
    if spec.kind == "charge":
        motion = [InputStep(d, frames=2) for d in spec.motion]
        prefix = [InputStep(frames=skill_release_frames(action, state))] if needs_release_prefix(action, state) else []
        return [*prefix, *motion, InputStep(spec.direction, spec.button)]
    if spec.kind == "skill":
        # 原生支持末方向与按钮同帧；此处保留两帧方向输入以兼容已有的准备时序合同。
        return [InputStep(frames=skill_release_frames(action, state)), *(InputStep(d, frames=2) for d in spec.motion),
                InputStep(spec.motion[-1], spec.button), release]
    if spec.motion:
        return [release, *(InputStep(d) for d in spec.motion), release]
    if spec.kind == "flight":
        # 487020 的双击优先于 48A560 飞行。先回中，再在中立按 D，
        # 让 46CECA 的按钮沿重置未完成的双击；随后才送目标方向，首个飞行方向不变。
        count = flight_prefix_frames(action, state)
        prefix = [release, InputStep(5, 2)] if count == 2 else [InputStep(5, 2)] if count == 1 else []
        return [*prefix, InputStep(spec.direction, spec.button)]
    if spec.kind == "hold":
        # 中立 D 只隔离旧双击，不携带方向；实际行走阶段已松 D，不用冲刺替代走路。
        prefix = [release, InputStep(5, 2)] if walk_prefix_frames(action, state) else []
        return [*prefix, InputStep(spec.direction, spec.button)]
    if spec.kind == "wait":
        # 等待不能暗中继承 C/B 长按；持续蓄力只由 KEEP_CHARGE 明确表达。
        return [release]
    prefix = [release] if needs_release_prefix(action, state) else []
    return [*prefix, InputStep(spec.direction, spec.button), release]


class AgentActionExecutor:
    """只翻译输入和核验结果；合法性由调用方的 Resolver 保证。"""

    def __init__(self, timeout_frames=120):
        self.timeout_frames = timeout_frames
        self.status = ExecutionStatus.IDLE
        self.record = None
        self.output = RawKeyState()
        self._pending = None
        self._release_frame = None
        self.control_action = ""
        self.control_raw = RawKeyState()
        self.control_expected = ()
        self.control_started_frame = 0
        self.flight_releases = FlightReleaseTracker()
        self.shot_outcomes = ShotOutcomeTracker()
        self.input_recovery_until = 0
        self.input_recovery_context = None
        self.input_recovery_window = 0
        self.input_recovery_basis = "NOT_REQUIRED"
        self.unencodable = False

    def input_recovery_active(self, state):
        if self.input_recovery_context != (state.pid, state.round):
            return False
        observation = direction_history(state, self.input_recovery_window)
        self.input_recovery_basis = observation.basis
        if observation.cleared:
            self.input_recovery_context = None
            # 旧字段保留兼容日志；现在记录实际确认清空的帧，不再参与Gate裁决。
            self.input_recovery_until = state.frame
            if self.record is not None:
                self.record.input_recovery_until_frame = state.frame
                self.record.input_recovery_basis = observation.basis
            return False
        return True

    def decorate_state(self, state):
        """只公开执行器已持有的输入意图；游戏动作仍来自 DLL，绝不用意图代替回读。"""
        self.flight_releases.observe(state)
        self.shot_outcomes.observe(state)
        if self.control_action and (not state.in_battle or state.disabled or
                state.action not in self.control_expected or
                (self.control_action.startswith("CHARGE_") and state.action in (*SHOT_ACTIONS, *CHARGE_SKILL_ACTIONS)
                 and not charge_input_active(state.action, state.action_block, state.pose)) or
                (self.control_action.startswith("FLY_") and state.action == 214 and state.action_block in (5, 6)) or
                (state.pid, state.round) != (self.source.pid, self.source.round)):
            self.control_action = ""
            self.control_raw = RawKeyState()
            self.output = RawKeyState()
        return replace(state, control_action=self.control_action, control_direction=self.control_raw.direction,
                       control_button=self.control_raw.buttons, control_started_frame=self.control_started_frame)

    @property
    def busy(self):
        return self.status == ExecutionStatus.RUNNING

    @property
    def command_busy(self):
        """只锁定输入与松键事务；等待动作验证不能挡住后续真实决策窗口。"""
        return self.busy and (self._pending is not None or self.index < len(self.steps) or
            (self.spec.kind == "charge" and not self.record.game_action_matched))

    @property
    def awaiting_activation(self):
        if not self.busy:
            return False
        if self.spec.kind in ("dash", "air_dash"):
            # 首个方向已可能产生回读，但最后一个方向沿发出前仍需 Resolver 复核。
            return not self.record.game_action_matched and (self.index < self.activation_index or
                (self.index == self.activation_index and self.phase_sent_frame is None))
        return self.trigger_frame is None

    def finish_verification(self, state):
        if self.command_busy:
            raise RuntimeError("不能在 command 中间结束验证")
        if self.busy:
            buffered = self.buffer_observation(state).phase == BufferPhase.OWNED
            self._complete(ExecutionStatus.INTERRUPTED if buffered else ExecutionStatus.FAILED,
                           "下一决策覆盖尚存缓存" if buffered else "输入已完成但下一合法窗口前未进入预期动作", state)

    def bind_expected_before_trigger(self, expected, state, basis):
        if (self.trigger_frame is not None or self.record.game_action_matched or not expected
                or tuple(expected) == self.record.expected_game_actions):
            return
        self.record.expected_binding_history.append(dict(frame=state.frame, basis=basis,
            previous=self.record.expected_game_actions, expected=tuple(expected), action=state.action,
            block=state.action_block, y=state.y, speed_y=state.speed_y))
        self.record.expected_game_actions = tuple(expected)

    def awaiting_buffer_transition(self, state):
        if not self.busy or self.record is None or self.record.game_action_matched or self.trigger_frame is None:
            return False
        return self.buffer_observation(state).wait

    def buffer_observation(self, state):
        self._observe_native(state)
        observation = observe_input_buffer(self.action, state, self.record, self.trigger_frame, self.buffer_owned)
        self.record.native_buffer_phase = observation.phase.value
        self.record.native_buffer_basis = observation.basis
        return observation

    def start(self, agent_action, state, execution_context=None):
        if self.busy or self.input_recovery_active(state):
            raise RuntimeError("上一个输入事务尚未完成")
        self.action = AgentAction(agent_action)
        self.spec = SPECS[self.action]
        self.execution_context = execution_context
        self.permission_to_trigger = execution_context is None
        self.caller_allows_locked = execution_context is not None
        command_state = execution_context.state if execution_context else state
        expected = expected_actions(self.action, command_state)
        # 自由选择模式下策略可以请求任何动作；此装备/地面空中组合无法编码时不中断整局，
        # 立即以失败结束并松键，让输入队列尽快回到空闲。
        self.unencodable = self.spec.kind != "wait" and not expected
        if self.unencodable:
            expected = ()
        self.source = state
        self.dash_continuation = forward_dash_continuation(self.action, state)
        self.record = ExecutionRecord(state.action, state.action_frame, self.action.value,
                                      expected, state.token, state.skills)
        self.record.unencodable = self.unencodable
        self.record.control_continuation = self.dash_continuation
        self.record.initial_expected_game_actions = expected
        self.record.native_buffer_planned = bool(execution_context and execution_context.buffer_frames)
        self.record.native_buffer_lifetime = execution_context.buffer_frames if execution_context else 0
        self.record.requested_agent_action_id = self.action.stable_id
        self.record.source_state = asdict(replace(state, debug=replace(state.debug,
            native=replace(state.debug.native, events=()))))
        self.native_identity = state.debug.native.identity
        self.native_sequence = state.debug.native.event_sequence
        self.native_token = None
        self.trigger_native_sequence = None
        self.buffer_owned = False
        self.record.native_observer_available = state.debug.native.observer_available
        self.native_dispatch_tracker = NativeDispatchTracker()
        self.native_timer_tracker = NativeTimerTracker()
        self.native_dispatch_cursor = 0
        self.record.input_phase_basis = execution_context.basis if execution_context else "CURRENT_GAME_STATE"
        self.input_facing, self.input_orientation_basis = command_orientation(self.action, state, execution_context)
        self.record.input_facing = self.input_facing
        self.record.input_orientation_basis = self.input_orientation_basis
        if self.spec.kind == "flight":
            self.record.flight_mode = flight_mode(state if state.action == 214 else command_state)
        self.record.source_state["verified_buffer_targets"] = sorted(state.verified_buffer_targets)
        # 方向序列在 tick 中只转换一次；保持操作把屏幕方向还原为源帧相对方向。
        retained = RawKeyState.relative(self.control_raw.direction, self.control_raw.buttons, state.facing)
        # 预测段只决定目标；准备输入的剩余帧数必须来自请求时的真实前冲段。
        sequence_state = state if self.spec.kind == "high_jump" and state.action == command_state.action == 200 else command_state
        sequence_state = replace(sequence_state, facing=self.input_facing)
        self.steps = [InputStep()] if self.unencodable else build_sequence(self.action, sequence_state, retained)
        if self.spec.slot >= 0 and self.spec.motion:
            self.record.command_history_neutral_frames = self.steps[0].frames
        self.activation_index = 0 if self.unencodable else activation_step(self.action, sequence_state)
        if self.spec.kind not in ("keep_charge", "keep_flight"):
            # 新命令已经替换原输入，旧的蓄力/飞翔意图不能继续影响后续 Mask。
            self.control_action = ""
            self.control_raw = RawKeyState()
            self.control_expected = ()
        self.index = 0
        self.phase_ack = 0
        self.phase_sent_frame = None
        self.last_frame = state.frame
        self.last_serial = state.serial - 1
        self.last_action_frame = state.action_frame
        self.last_action = state.action
        self.last_native_action_serial = state.debug.native.action_serial
        self.last_hp = state.hp
        self.trigger_frame = None
        self.parser_clear_seen = not bool(state.debug.command_combination & self.spec.parser_bit)
        self._pending = self._release_frame = None
        if self.unencodable:
            # 一个按键都不发；下一帧回读确认为空后立刻以 FAILED 结束，命令不占用输入队列。
            self._pending = (ExecutionStatus.FAILED, "该状态无法编码此动作的预期 GameAction；未发送按键")
        self.status = ExecutionStatus.RUNNING
        self.output = RawKeyState()

    def interrupt(self, reason="调用方中断"):
        if self.busy:
            self._pending = (ExecutionStatus.INTERRUPTED, reason)
            self._release_frame = None
            self.output = RawKeyState()

    def _send(self, raw, state):
        self.output = raw
        self.record.raw_keys_sent.append({"frame": state.frame, "serial": state.serial,
            "direction": raw.direction, "buttons": raw.buttons, "joint144": raw.joint144,
            "phase": self.index, "observed_keys": state.keys})
        return raw

    def _complete(self, status, reason, state):
        self.status = status
        self.record.result = status.value
        self.record.failure_reason = reason
        if self.record.actual_game_action is None:
            self.record.actual_game_action = state.action
        if status == ExecutionStatus.SUCCESS:
            if self.spec.kind == "stop_flight":
                self.flight_releases.acknowledged(self.source, state)
            if self.spec.kind in ("charge", "flight") or self.dash_continuation:
                self.control_action = self.action.value
                self.control_raw = self.output
                self.control_expected = self.record.expected_game_actions
                self.control_started_frame = self.source.frame
            elif self.spec.kind not in ("keep_charge", "keep_flight"):
                self.control_action = ""
                self.control_raw = RawKeyState()
        else:
            self.control_action = ""
            self.control_raw = RawKeyState()
            self.output = RawKeyState()
            if self.spec.motion and not self.dash_continuation:
                sent = [row["frame"] for row in self.record.raw_keys_sent if row["direction"] != 5]
                if sent:
                    # 失败命令的方向仍可留在原生解析历史；松一帧不能防止下一动作被旧双击劫持。
                    window = 20 if self.spec.kind == "high_jump" else 15
                    self.input_recovery_window = window
                    self.input_recovery_until = 0
                    self.input_recovery_context = (state.pid, state.round)
                    self.record.input_recovery_history_window = window
                    self.record.input_recovery_basis = "AWAIT_NATIVE_HISTORY_CLEAR"
                    self.output = RawKeyState()

    def _observe_native(self, state):
        if self.native_token == state.token:
            return
        self.native_token = state.token
        native = state.debug.native
        r = self.record
        if not native.observer_available:
            if r.native_observer_available:
                r.native_evidence_complete = False
                self._pending = self._pending or (ExecutionStatus.INTERRUPTED, "本次请求的原生观测通道丢失")
            return
        # 请求开始后才出现的旁路不能补造请求之前的因果关系。
        if not r.native_observer_available:
            return
        events, complete = events_after(native, self.native_sequence, self.native_identity)
        self.native_sequence = native.event_sequence
        r.native_evidence_complete &= complete
        if not complete:
            self._pending = self._pending or (ExecutionStatus.INTERRUPTED, "原生事件环覆盖或角色身份改变，执行证据不完整")
            return
        raw = RawKeyState.relative(self.spec.direction, self.spec.button, self.input_facing)
        for event in events:
            r.native_events.append(dict(frame=state.frame, **asdict(event)))
            if (self.trigger_native_sequence is None or event.sequence <= self.trigger_native_sequence
                    or self.trigger_frame is None or state.frame <= self.trigger_frame):
                continue
            if event.kind == BUFFERED:
                if event.presses:
                    direction = tuple((v > 0)-(v < 0) for v in (event.horizontal, event.vertical))
                    self.buffer_owned = bool(event.presses & self.spec.button and
                        event.buffered_buttons & self.spec.button and event.buffer_timer > 0
                        and direction == raw.signature[:2])
                if not event.buffered_buttons & self.spec.button or event.buffer_timer <= 0:
                    self.buffer_owned = False
                r.native_buffer_acknowledged |= self.buffer_owned
            if event.kind in (PARSED, INPUT_DISPATCHED) and self.spec.parser_bit:
                r.parser_observed = True
                r.command_recognition_basis = "NATIVE_PARSER_AND_INPUT_CALLPOINT"
                if r.command_recognized is None:
                    r.command_recognized = False
                if event.command & self.spec.parser_bit and (event.presses & self.spec.button or self.buffer_owned):
                    r.command_recognized = True
            if (event.kind == ACTION_APPLIED and event.target_action == event.object_action
                    and event.target_action in r.expected_game_actions):
                first = not r.game_action_matched
                r.accepted_action_serial = event.action_serial
                r.actual_game_action = event.target_action
                r.game_action_matched = r.game_action_transitioned = True
                r.verification_basis = "NATIVE_ACTION_APPLIED"
                r.frames_to_transition = state.frame-self.source.frame
                r.command_combination_at_transition = event.command
                if self.spec.kind == "flight":
                    r.actual_flight_transition = "RESTART" if event.source_action == 214 else "START"
                if first and self.spec.button in (4, 8) and event.target_action in (*SHOT_ACTIONS, *CHARGE_SKILL_ACTIONS):
                    self.shot_outcomes.begin(r, self.spec.button, replace(state,
                        action=event.target_action, action_block=event.block, pose=event.pose))

    def _observe(self, s):
        self.flight_releases.observe(s)
        self.shot_outcomes.observe(s)
        r = self.record
        self._observe_native(s)
        if self.trigger_native_sequence is not None:
            added_events = r.native_events[self.native_dispatch_cursor:]
            r.native_dispatch = self.native_dispatch_tracker.observe(
                added_events, r.expected_game_actions, self.trigger_native_sequence)
            if (r.native_evidence_complete and s.debug.native.protocol_version >= 3
                    and s.debug.native.capabilities & 16):
                r.native_timer = self.native_timer_tracker.observe(added_events, self.trigger_native_sequence)
            self.native_dispatch_cursor = len(r.native_events)
        r.game_samples.append({"frame": s.frame, "action": s.action, "action_frame": s.action_frame,
            "action_block": s.action_block, "pose": s.pose, "attack_flags": s.attack_flags,
            "flags": s.flags, "move_lock": s.move_lock, "action_lock": s.action_lock,
            "contact": s.contact, "collision": s.collision, "charged": s.charged,
            "hitstop": s.hitstop, "hp": s.hp, "spirit": s.spirit, "facing": s.facing,
            "d_held": bool(s.keys[5]),
            "air_dash_count": s.air_dash_count,
            # 逐帧保留双方横坐标，才能区分朝向编码错误与输入生效前发生穿身。
            "x": s.x, "opponent_x": s.opponent_x, "speed_x": s.speed_x,
            "y": s.y, "speed_y": s.speed_y, "ground_height": s.ground_height,
            "flight_counter": s.debug.gp_short[3] if s.action == 214 and s.debug.runtime_available else None})
        if s.debug.available:
            r.parser_observed = True
            r.parser_samples.append({"frame": s.frame, **asdict(replace(s.debug,
                native=replace(s.debug.native, events=())))})
            bits = s.debug.command_combination
            if not bits & self.spec.parser_bit:
                self.parser_clear_seen = True
            if self.spec.parser_bit and self.trigger_frame is not None and not s.debug.native.observer_available:
                if r.command_recognized is None:
                    r.command_recognized = False
                if self.parser_clear_seen and bits & self.spec.parser_bit:
                    r.command_recognized = True
        if self.trigger_frame is None or s.frame <= self.trigger_frame:
            return
        if (self.spec.kind == "border_escape" and not r.game_action_matched
                and not s.blockstun and s.action not in r.expected_game_actions):
            # 结界只属于防御中的输入事务；离开防御后不能继续等到超时或补发 D。
            r.actual_game_action = s.action
            self._pending = self._pending or (ExecutionStatus.INTERRUPTED,
                "结界尚未发动便已离开防御状态，结束失效输入")
            return
        airborne = bool(s.debug.airborne_mechanics) if s.debug.runtime_available and s.debug.airborne_mechanics in (0, 1) else s.airborne
        if self.spec.kind == "air_dash" and not r.game_action_matched and not airborne:
            r.actual_game_action = s.action
            self._pending = self._pending or (ExecutionStatus.INTERRUPTED,
                "空冲尚未发动便已落地，立即结束失效的空中方向序列")
            return
        if (self.spec.kind == "flight" and not r.game_action_matched
                and s.action in (202, 203) and s.action != self.source.action):
            r.actual_game_action = s.action
            self._pending = self._pending or (ExecutionStatus.FAILED,
                "请求飞行却进入空冲，原生方向双击优先于飞行；立即松键")
            return
        if (self.spec.kind == "hold" and s.action in (200, 201, 202, 203)
                and s.action != self.source.action and not r.game_action_matched):
            r.actual_game_action = s.action
            self._pending = self._pending or (ExecutionStatus.FAILED,
                "持续方向输入意外触发" + MOVEMENT_GAME_NAMES[s.action] + "；立即松键结束错误输入")
            return
        movement_family = ((180, 181) if self.spec.kind == "tech" and self.spec.domain == "air" else
                           (197, 198, 199) if self.spec.kind == "tech" else
                           (200, 201) if self.spec.kind == "dash" else
                           (202, 203) if self.spec.kind == "air_dash" else
                           (6, 7, 8, 208, 209, 210, 211, 212) if self.spec.kind == "high_jump" else ())
        movement_changed = s.action != self.last_action or (
            s.debug.native.observer_available and s.debug.native.action_serial != self.last_native_action_serial)
        if (movement_family and movement_changed and not r.game_action_matched and s.action in movement_family
                and s.action not in r.expected_game_actions):
            # 同编号移动以原生动作应用事件确认，内部动画段归零不算重新发动。
            r.actual_game_action = s.action
            expected_name = " / ".join(MOVEMENT_GAME_NAMES.get(a, str(a)) for a in r.expected_game_actions)
            self._pending = self._pending or (ExecutionStatus.FAILED,
                f"请求{expected_name}，实际进入{MOVEMENT_GAME_NAMES.get(s.action, str(s.action))}；立即松键结束错误输入")
            return
        if self.spec.kind == "tech" and not r.game_action_matched:
            source_valid = air_tech_source(s) if self.spec.domain == "air" else s.action in (96, 97, 98)
            if not source_valid and s.action not in movement_family:
                # 原受身阶段已结束，继续等 D 不可能补回这次请求，反而会成为普通飞翔输入。
                r.actual_game_action = s.action
                self._pending = self._pending or (ExecutionStatus.FAILED,
                    "未观察到预期受身动作，角色已离开原恢复阶段；立即松键结束请求")
                return
        # currentFrame 会因内部换段重置，不能作为同编号动作重新发动的证据。
        fresh = (r.accepted_action_serial is not None if s.debug.native.observer_available else
                 s.action != self.source.action)
        if movement_family:
            fresh = movement_changed
        if self.spec.kind == "followup":
            fresh = s.action_block != self.source.action_block
        continuous = self.spec.kind in ("hold", "wait", "guard", "keep_charge", "release_charge", "keep_flight") or (
            self.spec.kind == "flight" and r.flight_mode == "STEER") or self.dash_continuation
        if self.spec.kind == "flight" and r.flight_mode == "RESTART":
            fresh = (r.accepted_action_serial is not None if s.debug.native.observer_available else
                     s.action == 214 and s.action_block == 0 and s.air_dash_count > self.source.air_dash_count)
        if fresh and s.action >= 300 and not r.command_combination_at_transition:
            r.command_combination_at_transition = s.debug.command_combination
        if s.action in r.expected_game_actions and (fresh or continuous):
            if not r.game_action_matched:
                r.actual_game_action = s.action
                r.frames_to_transition = s.frame - self.source.frame
                if self.spec.button in (4, 8) and s.action in (*SHOT_ACTIONS, *CHARGE_SKILL_ACTIONS):
                    self.shot_outcomes.begin(r, self.spec.button, s)
            r.game_action_matched = True
            r.game_action_transitioned |= fresh
            if s.action in SHOT_ACTIONS:
                variant = branch_variant(s.action, s.action_block, s.pose)
                if variant != "unknown":
                    r.shot_variant = variant
                r.charge_committed |= variant == "charged"
                outcome = self.shot_outcomes.pending
                r.charged_shot_emitted |= bool(outcome and outcome["emission_confirmed"]
                    and outcome["variant"] == "charged")
            # 射击用原生动画分支证明蓄力成立；破防位只适用于原有 6A/3A 确认。
            if self.spec.kind in ("charge", "keep_charge", "release_charge") and (
                    r.charge_committed or (s.action not in SHOT_ACTIONS and s.charged and s.attack_flags & (1 << 19))):
                r.charged_confirmed = True
                if r.frames_to_charge_confirmed is None:
                    r.frames_to_charge_confirmed = s.frame - self.source.frame

    def tick(self, state):
        if not self.busy:
            self.decorate_state(state)
            if self.input_recovery_active(state):
                self.output = RawKeyState()
                return self.output
            if not state.in_battle or (state.disabled and not (state.blockstun and getattr(self, "spec", None) and self.spec.kind == "guard")):
                return RawKeyState()
            return self.output
        if state.serial <= self.last_serial:
            return self.output
        advanced = state.frame > self.last_frame
        self.last_serial = state.serial
        if (state.pid, state.round) != (self.source.pid, self.source.round) or not state.in_battle:
            self._complete(ExecutionStatus.INTERRUPTED, "进程/回合/场景改变", state)
            return self._send(RawKeyState(), state)
        if state.frame < self.last_frame or state.frame > self.last_frame + 1:
            self._pending = (ExecutionStatus.INTERRUPTED, "游戏帧不连续，无法验证完整输入时序")
        accepts_disabled = (self.spec.kind == "tech" or
            (self.spec.kind == "wait" and self.source.disabled) or
            (self.spec.kind in ("guard", "border_escape") and state.blockstun))
        preparing_source = self.caller_allows_locked and state.action == self.source.action
        # 掉血也可能来自天气、持续伤害或霸体，不能单凭血量变化撤销仍可执行的输入。
        # 真实受击/防御/倒地仍由同帧游戏状态判定，并保留原有的受身、结界例外。
        if state.disabled and not accepts_disabled and not preparing_source:
            self._pending = (ExecutionStatus.INTERRUPTED, "执行期间进入受击/防御/倒地状态")
        if self.spec.motion and self.spec.slot >= 0 and self.trigger_frame is None and state.facing != self.source.facing:
            if state.facing != self.input_facing:
                self._pending = (ExecutionStatus.INTERRUPTED, "指令输入期间朝向改变")
        if self.awaiting_activation:
            orientation_reason = orientation_changed(state, self.input_facing, self.input_orientation_basis)
            if orientation_reason:
                self._pending = self._pending or (ExecutionStatus.INTERRUPTED, orientation_reason)
        if state.frame - self.source.frame >= self.timeout_frames:
            reason = "指令已识别但没有预期动作转换" if self.record.command_recognized else (
                "没有观察到指令识别" if self.spec.parser_bit and self.record.parser_observed else "动作/输入确认超时")
            if self.spec.slot >= 0 and self.spec.motion and self.trigger_frame is None:
                if self.record.command_preflight and not self.record.command_preflight["known"]:
                    reason = "输入历史或字符映射不完整，未发送技能触发键"
                elif self.record.permission_wait_frames:
                    reason = "等待发动权限超时，未发送技能触发键"
                else:
                    reason = "触发前命令预测未匹配目标或仍有歧义，未发送技能触发键"
            self._pending = self._pending or (ExecutionStatus.TIMEOUT, reason)
        self._observe(state)
        buffer_observation = self.buffer_observation(state)
        if (self.record.native_buffer_planned and self.trigger_frame is not None
                and not self.record.game_action_matched
                and buffer_observation.phase == BufferPhase.ENDED):
            self._pending = self._pending or (ExecutionStatus.FAILED, "本次原生输入缓存已清除或被替换，未进入预期动作")
        self.last_frame = state.frame
        self.last_action, self.last_action_frame = state.action, state.action_frame
        self.last_native_action_serial = state.debug.native.action_serial
        self.last_hp = state.hp
        if self._pending:
            if self._release_frame is None:
                self._release_frame = state.frame
            elif advanced and state.frame > self._release_frame and not any(state.keys):
                self._complete(*self._pending, state)
            elif state.frame - self._release_frame >= 10:
                self._complete(ExecutionStatus.TIMEOUT, "松键回读超时：" + self._pending[1], state)
            return self._send(RawKeyState(), state)
        if self.spec.kind in ("dash", "air_dash") and self.record.game_action_matched and self.index < len(self.steps)-1:
            # 原生方向历史可能在第一个方向沿就识别双击；成功后只松键，不能继续补敲方向。
            self.index = len(self.steps)-1
            self.phase_ack = 0
            self.phase_sent_frame = None
            self.permission_to_trigger = True
        step = self.steps[self.index] if self.index < len(self.steps) else InputStep()
        raw = RawKeyState.relative(step.direction, step.buttons, self.input_facing)
        # 只在游戏真实推进且回读与上一帧输出一致时推进序列，重复快照不能压缩指令。
        if advanced and self.phase_sent_frame is not None and state.frame > self.phase_sent_frame and state.keys == raw.signature:
            self.phase_ack += 1
            self.record.input_acknowledged = True
            done = self.phase_ack >= step.frames and (not step.until_charged or self.record.charged_confirmed) and (not step.until_transition or self.record.game_action_matched)
            if done and self.index < len(self.steps):
                if self.index+1 >= self.activation_index and not self.permission_to_trigger:
                    self.record.permission_wait_frames += 1
                else:
                    self.index += 1
                    self.phase_ack = 0
                    self.phase_sent_frame = None
        if self.index == self.activation_index and not self.permission_to_trigger:
            self.record.permission_wait_frames += 1
            return self._send(RawKeyState(), state)
        if (self.index == self.activation_index and self.trigger_frame is None and self.spec.slot >= 0
                and self.spec.motion):
            probe = command_history_probe(self.action, state, self.input_facing)
            self.record.command_preflight = dict(frame=state.frame, known=probe.known,
                basic_command_bits=probe.command, wanted_bit=self.spec.parser_bit, basis=probe.basis,
                history_entries=len(state.debug.command_buffer), scope="BASIC_SKILL_PATTERNS_ONLY")
            if not command_history_ready(self.action, state, self.input_facing, probe):
                # 只修正输入是否完整、无歧义，不在此判断战术取消路线是否合法。
                self.steps = build_sequence(self.action, replace(state, facing=self.input_facing))
                self.activation_index = activation_step(self.action, state)
                self.index = self.phase_ack = 0
                self.phase_sent_frame = None
                self.record.command_refreshes += 1
        if self.index >= len(self.steps):
            ok = self.record.game_action_matched
            if self.spec.kind in ("guard", "keep_charge", "release_charge", "keep_flight"):
                ok = self.record.input_acknowledged
                self.record.verification_basis = "INPUT_ACK_CONTROL_INTENT"
            if self.spec.kind == "charge":
                self.record.verification_basis = "INPUT_ACK_CHARGE_START"
            elif self.spec.kind == "attack" and self.action in {pair[0] for pair in SHOT_ACTIONS.values()}:
                self.record.verification_basis = "SHOT_START_AND_RELEASE_ACK"
                self.record.release_acknowledged = self.record.input_acknowledged and not state.keys[3 if self.spec.button == 4 else 4]
                if self.record.shot_variant == "charged":
                    self._complete(ExecutionStatus.FAILED, "普通射击请求实际进入蓄力分支", state)
                    return self._send(RawKeyState(), state)
            elif self.spec.kind in ("wait", "hold", "flight"):
                self.record.verification_basis = "INPUT_ACK_WAIT" if self.spec.kind == "wait" else "GAME_STATE_AND_INPUT_ACK"
            if self.action in (AgentAction.A6, AgentAction.A3) and state.charged:
                ok = False
            if self.spec.kind == "keep_flight":
                ok = ok and state.action == 214 and state.action_block not in (5, 6) and self.record.game_action_matched
                self.record.verification_basis = "FLIGHT_STATE_AND_INPUT_ACK"
            if self.spec.kind == "flight":
                ok = ok and self.record.input_acknowledged and state.action == 214 and state.action_block not in (5, 6)
                self.record.verification_basis = ("FLIGHT_RESTART_AND_INPUT_ACK" if self.record.flight_mode == "RESTART"
                    else "FLIGHT_STEERING_INPUT_ACK" if self.record.flight_mode == "STEER" else "FLIGHT_START_AND_INPUT_ACK")
                if self.record.accepted_action_serial is not None:
                    self.record.verification_basis = "NATIVE_FLIGHT_"+self.record.actual_flight_transition+"_AND_INPUT_ACK"
            if self.spec.kind == "stop_flight":
                ok = self.record.input_acknowledged and not state.keys[5]
                self.record.release_acknowledged = ok
                self.record.verification_basis = "D_RELEASE_ACK_ONLY"
            if self.dash_continuation:
                ok = ok and self.record.input_acknowledged and state.action == 200
                self.record.verification_basis = "FORWARD_DASH_CONTINUATION_INPUT_ACK"
            if self.spec.kind == "release_charge":
                self.record.release_acknowledged = self.record.input_acknowledged and not any(state.keys[2:5])
                self.record.verification_basis = "CHARGE_BUTTON_RELEASE_ACK"
            if ok or self.spec.kind == "wait":
                self._complete(ExecutionStatus.SUCCESS, "", state)
            elif self.trigger_frame is not None and state.action >= 300 and state.action not in self.record.expected_game_actions and state.action != self.source.action:
                self._complete(ExecutionStatus.FAILED, "进入非预期攻击动作", state)
            if self.status in (ExecutionStatus.FAILED, ExecutionStatus.INTERRUPTED, ExecutionStatus.TIMEOUT):
                return self._send(RawKeyState(), state)
            retain = self.spec.kind in ("hold", "flight", "guard", "charge", "keep_charge", "keep_flight", "stop_flight") or self.dash_continuation
            held_raw = RawKeyState.relative(self.steps[-1].direction, self.steps[-1].buttons, self.input_facing)
            return self._send(held_raw if retain else RawKeyState(), state)
        step = self.steps[self.index]
        raw = RawKeyState.relative(step.direction, step.buttons, self.input_facing)
        if self.phase_sent_frame is None:
            self.phase_sent_frame = state.frame
        trigger = bool(step.buttons) or (self.spec.kind in ("dash", "air_dash") and step.direction != 5) or (self.spec.kind not in ("skill", "attack", "charge", "dash_attack") and
                                         self.index == max(0, len(self.steps) - 2))
        if self.spec.kind in ("hold", "flight"):
            trigger = self.index == self.activation_index and self.index < len(self.steps)
        if self.spec.kind == "border_escape":
            # 第一次 D 是双击准备；过早标记触发会停止 Resolver 复核，第二次 D 因权限未开而卡死。
            trigger = self.index == self.activation_index
        if (trigger and self.trigger_frame is None
                and (self.spec.kind not in ("flight", "hold") or self.index >= self.activation_index)):
            self.trigger_frame = state.frame
            self.trigger_native_sequence = state.debug.native.event_sequence
            self.record.trigger_native_sequence = self.trigger_native_sequence
        return self._send(raw, state)
