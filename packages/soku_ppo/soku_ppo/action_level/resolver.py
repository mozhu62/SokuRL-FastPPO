from dataclasses import dataclass, replace
from .actions import ACTION_ORDER, AgentAction as A
from .catalog import SPECS, expected_actions
from .graph import ActionAvailability, AvailabilityStatus as Status, default_graph
from .runtime_rules import system_reason
from .execution_context import preparation_context_reason
from .flight_control import flight_input_reason, flight_mode
from .input_phase import input_phase, preparation_phase, ExecutionContext
from .input_timing import activation_latency
from .native_buffer import candidate_windows
from .mask_constraints import source_window_reason, target_lock_reason
from .native_mechanics import air_tech_source, ground_dash_reason, skill_input_reason, forward_dash_continuation, aerial_movement_contact_reason, attack_entry_reason
from .native_normal_selection import normal_selection_reason, normal_selection_unknowns
from .native_skill_selection import skill_selection


CHAIN_SOURCE = {A.A5A: 300, A.A5AA: 320, A.A5AAA: 321}
FREE_GROUND = frozenset(range(6))
FREE_AIR = frozenset((6, 7, 8, 9, 208, 209, 210, 211, 212))


@dataclass(frozen=True)
class ActionMask:
    token: tuple
    values: tuple[bool, ...]
    reasons: dict[A, str]
    availability: tuple[ActionAvailability, ...] = ()

    def allows(self, action):
        return self.values[ACTION_ORDER.index(A(action))]

    @property
    def legal_actions(self):
        return tuple(action for action, allowed in zip(ACTION_ORDER, self.values) if allowed)


class LegalActionResolver:
    def __init__(self, graph=None):
        self.graph = graph or default_graph()
        self._phase_state = None
        self._phase_cache = {}
        self._normal_lock_source = None
        self._normal_locks = {}

    def _phase_view(self, state, horizon=1):
        # 同一不可变快照只推演一次；输入回执也会更新，因此不能只按帧号复用。
        if self._phase_state is not state:
            self._phase_state, self._phase_cache = state, {}
        if horizon not in self._phase_cache:
            self._phase_cache[horizon] = input_phase(state, horizon)
        return self._phase_cache[horizon]

    def _candidate_phases(self, action, state):
        immediate = self._phase_view(state)
        prepared = (preparation_phase(action, state) if state.action in (200, 214, 223) else
                    self._phase_view(state, max(activation_latency(action), activation_latency(action, state))))
        return (immediate,) if prepared is immediate else (immediate, prepared)

    def resolve_legal_actions(self, state):
        rows = {a: self.resolve_action(a, state) for a in ACTION_ORDER if a != A.WAIT}
        wait = self.resolve_action(A.WAIT, state)
        # WAIT 只在已有决策机会时追加，不能让所有硬直帧成为模型决策帧。
        if state.action != 214 and not wait.selectable and any(row.selectable for row in rows.values()):
            wait = ActionAvailability(A.WAIT, Status.EXECUTABLE, "有效窗口中允许等待下一帧", verification="VERIFIED")
        rows[A.WAIT] = wait
        ordered = tuple(rows[a] for a in ACTION_ORDER)
        return ActionMask(state.token, tuple(row.selectable for row in ordered),
                          {a: "" if rows[a].selectable else rows[a].reason for a in ACTION_ORDER}, ordered)

    def block_reason(self, action, state):
        return self.resolve_legal_actions(state).reasons[A(action)]

    def execution_context_reason(self, action, source, current):
        """执行途中由 Resolver 复核请求上下文，Executor 只接受中断指令。"""
        return preparation_context_reason(A(action), source, current)

    def execution_context(self, action, state):
        action = A(action)
        if self._resolve_current(action, state).selectable:
            landing = self._skill_landing_context(action, state)
            if landing is not None:
                return landing
            return None
        for phase in self._candidate_phases(action, state):
            if phase and self._resolve_current(action, phase.state).selectable:
                return ExecutionContext(phase.state, phase.basis, activation_latency(action, phase.state))
        return self._native_buffer_context(action, state)

    def _native_buffer_context(self, action, state, at_trigger=False):
        for window in candidate_windows(action, state, self._phase_view, 1 if at_trigger else None):
            if self._resolve_current(action, window.state).selectable:
                return ExecutionContext(window.state, "NATIVE_BUTTON_BUFFER", window.opening_horizon,
                    window.lifetime, window.press_horizon)
        return None

    def trigger_context(self, action, state):
        """最终按键发出前确定唯一目标分支，绝不根据已经出现的结果回填。"""
        phase = self._phase_view(state)
        views = ((phase.state, phase.basis), (state, "CURRENT_GAME_STATE")) if phase else ((state, "CURRENT_GAME_STATE"),)
        for view, basis in views:
            if self._resolve_current(action, view).selectable:
                return ExecutionContext(view, basis, 1)
        return self._native_buffer_context(action, state, at_trigger=True)

    def _skill_landing_context(self, action, state):
        spec = SPECS[action]
        if spec.slot < 0 or not spec.motion or not state.airborne or state.speed_y >= 0:
            return None
        current = expected_actions(action, state)
        for phase in reversed(self._candidate_phases(action, state)):
            if (phase is not None and not phase.state.airborne
                    and expected_actions(action, phase.state) != current
                    and self._resolve_current(action, phase.state).selectable):
                # 技能输入尚需数帧；预计搓完时已落地，就按地面版本建立验证目标。
                # 不把空中/地面 ID 并集当作成功，实际触发前仍逐帧核对预计分支。
                return ExecutionContext(phase.state, phase.basis, activation_latency(action, state))
        return None

    def update_executor_permission(self, executor, state):
        context = getattr(executor, "execution_context", None)
        if (executor.spec.kind == "high_jump" and executor.record.expected_game_actions in ((211,), (212,))
                and state.action not in (200, *executor.record.expected_game_actions)):
            return "前冲高跳准备期间已离开前冲，撤销失效的派生请求"
        if context is None:
            reason = self.execution_context_reason(executor.action, executor.source, state)
            # 松键不需要新的取消窗口；start 清除旧蓄力意图后也不能反过来锁住松键。
            if reason or executor.spec.kind in ("wait", "release_charge"):
                return reason
        if (state.facing != executor.source.facing and state.facing != getattr(executor, "input_facing", executor.source.facing) and
                (executor.spec.motion or executor.spec.direction not in (2, 5, 8))):
            return "准备期间转身，原相对方向失效"
        if state.skills != executor.source.skills:
            return "准备期间技能装备改变"
        # 触发输入只检查当前或下一次 update 的实际输入窗口，不拿早先的预测当通行证。
        phase = self._phase_view(state)
        # 旧攻击段的接触不能证明下一动画段仍有接触；需要接触的边等实际回读。
        views = (state, replace(phase.state, collision=0, contact=False)) if phase else (state,)
        binding = self.trigger_context(executor.action, state) if executor.awaiting_activation else None
        if binding is not None and executor.spec.slot >= 0 and executor.spec.motion:
            executor.bind_expected_before_trigger(expected_actions(executor.action, binding.state), state, binding.basis)
        allowed = any(self._resolve_current(executor.action, view).selectable and
            expected_actions(executor.action, view) == executor.record.expected_game_actions for view in views)
        if binding is not None and expected_actions(executor.action, binding.state) == executor.record.expected_game_actions:
            allowed = True
        if not executor.awaiting_activation:
            return ""
        if (context is not None and not allowed and
                state.frame - executor.source.frame > context.latency + 2):
            return "先行窗口预测未兑现，撤销准备输入并等待真实可操作窗口"
        executor.permission_to_trigger = allowed
        if allowed and binding is not None and binding.buffer_frames:
            executor.record.native_buffer_planned = True
            executor.record.native_buffer_lifetime = binding.buffer_frames
        executor.caller_allows_locked = state.action == executor.source.action or allowed
        if state.disabled and not executor.caller_allows_locked:
            return "指令准备被新的受击/防御状态打断"
        return ""

    def resolve_action(self, action, s):
        direct = self._resolve_current(action, s)
        spec=SPECS[A(action)]
        if spec.slot>=0 and spec.motion and skill_selection(spec,s).status=="UNKNOWN":
            direct=replace(direct,unknown_conditions=(*direct.unknown_conditions,"native_skill_selection"))
        if SPECS[A(action)].kind in ("attack", "charge", "skill", "dash_attack"):
            if not s.debug.native.available or s.debug.native.protocol_version < 3:
                direct = replace(direct, unknown_conditions=("native_stopwatch",))
        if direct.selectable:
            normal_unknowns = normal_selection_unknowns(A(action), s, self._normal_locks)
            if normal_unknowns:
                direct = replace(direct, unknown_conditions=(*direct.unknown_conditions, *normal_unknowns))
            landing = self._skill_landing_context(A(action), s)
            if landing is not None:
                return replace(direct, status=Status.BUFFERABLE,
                    reason="技能准备期间预计落地，触发前复核地面分支："+landing.basis,
                    evidence=landing.basis, unknown_conditions=(*direct.unknown_conditions, "future_state_side_effects"))
            return direct
        for phase in self._candidate_phases(A(action), s):
            if not phase:
                continue
            candidate = self._resolve_current(action, phase.state)
            if candidate.selectable:
                unknown = ("future_state_side_effects", *normal_selection_unknowns(A(action), phase.state, self._normal_locks))
                if (SPECS[A(action)].kind in ("attack", "charge", "skill", "dash_attack")
                        and phase.state.projected_stopwatch is None):
                    unknown += ("projected_stopwatch",)
                if spec.slot>=0 and spec.motion and skill_selection(spec,phase.state).status=="UNKNOWN":
                    unknown += ("native_skill_selection",)
                return replace(candidate, status=Status.BUFFERABLE,
                    reason="先准备指令，触发前复核实际窗口："+phase.basis,
                    evidence=phase.basis, unknown_conditions=unknown)
        buffered = self._native_buffer_context(A(action), s)
        if buffered is not None:
            return replace(direct, status=Status.BUFFERABLE,
                reason="允许先发送攻击键进入原生缓存，等待预测的发动窗口", evidence=buffered.basis,
                unknown_conditions=(*direct.unknown_conditions, "future_state_side_effects"))
        return direct

    def _resolve_current(self, action, s):
        action = A(action)
        reason = self._global_reason(action, s)
        if reason:
            return ActionAvailability(action, Status.ILLEGAL, reason)
        spec=SPECS[action]
        if (spec.kind=="skill" and not s.hitstop and s.debug.native.available
                and s.debug.native.opponent_time_stop==0):
            selected=skill_selection(spec,s)
            if selected.status=="ACCEPT":
                return ActionAvailability(action,Status.EXECUTABLE,
                    "原生技能分支通过；按完整等级、目标锁和槽位使用状态选择目标",
                    verification="SOURCED_UNVERIFIED",evidence="REIMU_NATIVE_SKILL_SELECTION")
        if forward_dash_continuation(action, s):
            return ActionAvailability(action, Status.EXECUTABLE,
                "当前前冲内保持前方向；不重新输入66、不请求重置200", verification="VERIFIED",
                evidence="NATIVE_FORWARD_DASH_DIRECTION_HOLD")
        candidates = self.graph.candidates(s, action)
        if not candidates:
            return self._resolve_without_edge(action, s)
        failures = []
        for edge in candidates:
            status = edge["verification"]["status"]
            if not edge["allowed"]:
                failures.append(ActionAvailability(action, Status.ILLEGAL, "来源规则禁止此目标", edge["id"], status))
                continue
            reason = self._runtime_reason(action, s, edge)
            if not reason:
                return ActionAvailability(action, Status.EXECUTABLE, "未发现已知机制限制；执行结果独立回读", edge["id"], status)
            failures.append(ActionAvailability(action, Status.ILLEGAL, reason, edge["id"], status))
        return failures[0]

    def _resolve_without_edge(self, action, state):
        spec = SPECS[action]
        kind = {"guard": "guard_control", "tech": "air_tech" if spec.domain == "air" else "ground_tech",
                "border_escape": "border_escape", "keep_flight": "flight_control",
                "stop_flight": "flight_control", "keep_charge": "charge_control",
                "release_charge": "charge_control", "followup": "followup"}.get(spec.kind)
        reason = system_reason(action, state, kind) if kind else source_window_reason(action, state)
        if reason is None:
            reason = source_window_reason(action, state)
        return ActionAvailability(action, Status.ILLEGAL if reason else Status.EXECUTABLE,
            reason or "图未覆盖；实时条件未发现禁止项，保留执行诊断", verification="UNKNOWN",
            evidence="RUNTIME_CONSTRAINTS_WITHOUT_GRAPH_EDGE")

    def _global_reason(self, action, s):
        spec = SPECS[action]
        if not s.in_battle or s.character != 0:
            return "非进行中的灵梦对战"
        if not s.flags_valid or not s.combat_valid:
            return "缺少可靠帧/锁定信息"
        dash_reason = ground_dash_reason(action, s)
        if dash_reason:
            return dash_reason
        skill_reason = skill_input_reason(action, s)
        if skill_reason:
            return skill_reason
        movement_reason = aerial_movement_contact_reason(action, s)
        if movement_reason:
            return movement_reason
        entry_reason = attack_entry_reason(action, s)
        if entry_reason:
            return entry_reason
        # 4B0CA2..4B0CCA 等普通攻击分支在取消标志之外，还排除 collision=0/3。
        # 不能把射击的挥空移动取消等同于普通攻击派生。
        if (spec.kind in ("attack", "charge") and not spec.motion and s.action >= 300
                and s.collision in (0, 3)):
            return "原生普通攻击派生要求当前段有效碰撞；取消标志不能单独放行"
        if s.action == 214:
            if action == A.WAIT:
                return "飞翔中须明确选择 KEEP_FLY、转向或 STOP_FLY，WAIT 不代替保持 D"
            if spec.kind == "flight":
                reason = flight_input_reason(s, spec.kind)
                if reason:
                    return reason
        if s.disabled and spec.kind not in ("guard", "tech", "border_escape"):
            return "受击/防御/倒地；普通输入尚未开放"
        if spec.domain == "air" and not (air_tech_source(s) if spec.kind == "tech" else s.airborne):
            return "仅限空中"
        if spec.domain == "ground" and s.airborne:
            return "仅限地面"
        if action in CHAIN_SOURCE and s.action != CHAIN_SOURCE[action]:
            return "不在对应 A 链源动作"
        if spec.kind == "dash_attack" and s.action != 200:
            return "冲刺攻击需要前冲源动作"
        if spec.kind in ("attack", "charge", "dash_attack") and not spec.motion:
            if self._normal_lock_source is not s.pattern_locks:
                self._normal_lock_source = s.pattern_locks
                self._normal_locks = {game: move for game, move, _ in s.pattern_locks}
            selection_reason = normal_selection_reason(action, s, self._normal_locks)
            if selection_reason:
                return selection_reason
        if spec.kind == "high_jump" and s.action == 200:
            # 492617..4926F4：前冲自己的 update 仅在第 1 段读取上方向，派生 211/212。
            if spec.direction == 7:
                return "前冲仅开放垂直/前高跳，后高跳须先结束前冲"
            if s.action_block != 1:
                return "前冲尚未进入原生高跳派生段"
        if spec.kind in ("skill", "charge") and spec.slot >= 0 and (not expected_actions(action, s)
                or len(s.native_skill_levels)<12 and s.skill_levels[spec.slot]<0):
            return "装备未知或该装备不支持当前位置"
        uses_spirit = spec.kind == "skill" or (spec.kind in ("attack", "charge") and spec.button in (4, 8))
        # 1.10a 原生 canSpendSpirit(0x4878C0) 与普通 B/C 分支要求至少 200。
        # 48A560 不以灵力阻止飞翔起始；493967 在 update 中处理耗尽后的退出。
        # DB/DC 在 4B0351/4B0B04 先于普通射击的 200 检查，不能额外加 1 点门槛。
        minimum_spirit = 200 if spec.kind == "skill" or (spec.kind in ("attack", "charge") and spec.button in (4, 8)) else 1
        if uses_spirit and s.spirit < minimum_spirit:
            return f"灵力不足：当前 {s.spirit}，此输入至少需要 {minimum_spirit}"
        if spec.kind in ("air_dash", "flight") and not (
                spec.kind == "flight" and flight_mode(s) == "STEER"):
            if s.air_dash_count >= (3 if s.effective_weather == 10 else 2):
                return "空中移动次数耗尽"
            # 1.10a 原生 0x48A3F4/0x48A597：正向 Y 速度时要求高度严格大于常量 100。
            if s.speed_y > 0 and s.y <= 100:
                return "上升阶段高度不足，尚不能开始空冲/飞行"
        if spec.kind == "air_dash" and s.action in expected_actions(action, s) and s.action_block < 2:
            # 48A394/48A484：连续同向空冲必须进入第 2 段，cancellable 不能替代此门槛。
            return "同向空冲尚未进入原生第 2 段重启窗口"
        return ""

    def _runtime_reason(self, action, s, edge):
        c = edge["conditions"]
        kind = c["cancel_type"]
        special = system_reason(action, s, kind)
        if special is not None:
            return special
        if kind == "recovery_buffer":
            # 收招后的先行输入由原生缓存路径补充，不能冒充当前攻击的挥空取消。
            return "恢复输入等待收招窗口；可由原生按键缓存提前准备"
        for key, actual in (("grounded", not s.airborne), ("airborne", s.airborne),
                            ("source_action_block", s.action_block), ("source_pose", s.pose)):
            if c[key] not in ("ANY", "UNKNOWN") and c[key] != actual:
                return key + " 条件不满足"
        frame_rule = c["source_action_frame"]
        if isinstance(frame_rule, list) and s.action_frame not in frame_rule:
            return "源帧不在已声明范围"
        weather = s.effective_weather if kind == "weather_skill" else s.weather
        if isinstance(c["weather"], list) and weather not in c["weather"]:
            return "天气不满足此边"
        if isinstance(c.get("skill_equipment"), list) and list(s.skills) != c["skill_equipment"]:
            return "技能装备不满足此边"
        if s.hitstop > 0:
            return "当前处于 hitstop；等待输入窗口或原生先行输入"
        if kind == "free_ground":
            return "" if not s.airborne and s.move_lock == 0 and s.action_lock == 0 else "中立动作仍有锁定"
        if kind == "free_air":
            return "" if s.airborne and s.cancellable and s.move_lock <= 9 and s.action_lock <= 1 else "空中移动尚未可操作"
        if kind == "air_control":
            if not s.airborne or not s.cancellable or s.move_lock > 9 or s.action_lock >= 10:
                return "空冲/结界恢复段尚未开放普通空中输入"
        if kind == "ground_control":
            if s.airborne or not s.cancellable or s.move_lock > 9 or s.action_lock >= 10:
                return "当前位置尚未开放地面普通输入"
        if kind == "dash_command" and (s.airborne or not s.cancellable):
            return "地面前冲尚未开放指令输入"
        if kind == "dash":
            return "" if s.cancellable or s.high_jump_cancellable else "前冲尚未开放派生"
        if kind == "continuous":
            return ""
        # 多段攻击曾经命中，不代表当前攻击段仍可取消；采用游戏当前 collision。
        if c["contact"] == "HIT_OR_BLOCK" and s.collision not in (1, 2):
            return "当前攻击段没有命中/防御接触"
        if c["contact"] == "NATIVE_ATTACK_CONTACT" and s.action >= 300 and s.collision in (0, 3):
            return "原生普通攻击派生排除未碰撞/无敌碰撞"
        if c["cancellable"] is True and not s.cancellable:
            return "实时取消窗口尚未开放"
        if c["highJumpCancellable"] is True and (not s.high_jump_cancellable or s.action_lock < 10):
            return "尚未进入移动取消窗口"
        if kind == "weather_skill":
            slot = SPECS[action].slot
            if s.effective_weather != 3 or not 500 <= s.action <= 599 or slot < 0 or s.skill_cancels_used[slot]:
                return "苍天技能取消需要有效技能源且目标槽尚未使用"
        if c["target_lock"] is True:
            return target_lock_reason(action, s)
        return ""


def resolve_legal_actions(state):
    return LegalActionResolver().resolve_legal_actions(state)
