"""把队列中的真实回读交给执行器，历史帧不产生新的按键发送。"""
from soku_ppo.action_level.actions import RawKeyState
from soku_ppo.action_level.executor import AgentActionExecutor, ExecutionStatus, InputStep
from soku_ppo.action_level.execution_context import unexpected_action_reason
from soku_ppo.action_level.input_orientation import orientation_changed


class BufferedActionExecutor(AgentActionExecutor):
    def _complete(self, status, reason, state):
        if status == ExecutionStatus.FAILED and reason == "进入非预期攻击动作":
            reason = unexpected_action_reason(self, state)
        super()._complete(status, reason, state)

    def observe_buffered(self, state):
        if not self.busy:
            self.decorate_state(state)
            return
        if state.serial <= self.last_serial:
            return
        if (state.pid, state.round) != (self.source.pid, self.source.round) or not state.in_battle:
            self._complete(ExecutionStatus.INTERRUPTED, "进程/回合/场景改变", state)
            return
        advanced = state.frame > self.last_frame
        if state.frame < self.last_frame or state.frame > self.last_frame + 1:
            self._pending = (ExecutionStatus.INTERRUPTED, "真实回读帧缺失，无法验证输入时序")
        accepts_disabled = (self.spec.kind == "tech" or
            (self.spec.kind == "wait" and self.source.disabled) or
            (self.spec.kind in ("guard", "border_escape") and state.blockstun))
        preparing_source = self.caller_allows_locked and state.action == self.source.action
        # 掉血可能来自天气、持续伤害或霸体；与实时 tick 使用同一动作状态判据。
        if state.disabled and not accepts_disabled and not preparing_source:
            self._pending = (ExecutionStatus.INTERRUPTED, "执行期间进入受击/防御/倒地状态")
        if self.spec.motion and self.spec.slot >= 0 and self.trigger_frame is None and state.facing != self.source.facing:
            if state.facing != self.input_facing:
                self._pending = (ExecutionStatus.INTERRUPTED, "指令输入期间朝向改变")
        if self.awaiting_activation:
            reason = orientation_changed(state, self.input_facing, self.input_orientation_basis)
            if reason:
                self._pending = self._pending or (ExecutionStatus.INTERRUPTED, reason)
        self._observe(state)
        step = self.steps[self.index] if self.index < len(self.steps) else InputStep()
        raw = RawKeyState.relative(step.direction, step.buttons, self.input_facing)
        if (not self._pending and advanced and self.phase_sent_frame is not None
                and state.frame > self.phase_sent_frame and state.keys == raw.signature):
            self.phase_ack += 1
            self.record.input_acknowledged = True
        # 这里只累计已经发送的当前阶段的真实回执。阶段推进、trigger_frame、
        # 松键和下一段按键统一留给最新帧 tick，不能在过去补发输入。
        self.last_serial, self.last_frame = state.serial, state.frame
        self.last_action, self.last_action_frame = state.action, state.action_frame
        self.last_native_action_serial = state.debug.native.action_serial
        self.last_hp = state.hp
