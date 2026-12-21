from .actions import ACTION_ORDER
from .graph import ActionAvailability, AvailabilityStatus
from .resolver import LegalActionResolver


FREE_SELECTION_CODE = "FREE_SELECTION"
FREE_SELECTION_BASIS = "UNCONSTRAINED_POLICY_CHOICE"
FREE_SELECTION_REASON = "输入队列空闲；动作不再经图或运行期规则裁剪，执行器尽力执行"
FREE_SELECTION_VERIFICATION = "FREE_SELECTION"


class FreeActionMask:
    """不裁剪动作空间：任何动作都可以被请求，是否真的做出来由游戏回读取证。"""

    token = ()
    values = (True,) * len(ACTION_ORDER)
    reasons = {}
    availability = ()

    def allows(self, action):
        return True

    @property
    def legal_actions(self):
        return tuple(ACTION_ORDER)


def free_availability(action):
    return ActionAvailability(action, AvailabilityStatus.EXECUTABLE, FREE_SELECTION_REASON,
                              verification=FREE_SELECTION_VERIFICATION)


class DecisionGate:
    def __init__(self, resolver=None, free_selection=False):
        self.resolver = resolver or LegalActionResolver()
        self.free_selection = free_selection
        self.reason = "未检查"
        self.mask = None
        self.code = "UNCHECKED"
        self.basis = "UNKNOWN"

    def _decision(self, allowed, code, basis, reason):
        self.code, self.basis, self.reason = code, basis, reason
        return allowed

    def snapshot(self, state):
        native = state.debug.native
        timer_known = native.available and native.protocol_version >= 3 and not state.projected_input
        return dict(code=self.code, basis=self.basis, reason=self.reason,
                    token=state.token, action=state.action, action_frame=state.action_frame,
                    buffer_timer=state.debug.buffer_timer, native_protocol=native.protocol_version,
                    stopwatch_known=timer_known, stopwatch=native.stopwatch if timer_known else None,
                    input_types=[native.input_type, native.opponent_input_type],
                    state_basis="PROJECTED" if state.projected_input else "REALTIME_SNAPSHOT")

    def should_request_action(self, state, executor=None):
        if executor is not None and executor.input_recovery_active(state):
            self.mask = None
            return self._decision(False, "INPUT_HISTORY_GUARD", executor.input_recovery_basis,
                                  "真实方向历史尚未确认清空；隔离是控制器策略，不是游戏全局操作锁")
        if executor is not None and getattr(executor, "command_busy", executor.busy):
            self.mask = None
            return self._decision(False, "INPUT_TRANSACTION", "CONTROLLER_TRANSACTION",
                                  "Executor 尚未完成输入或松键确认")
        # 等待自己的真实缓存是控制器的保序策略，不是游戏禁止后续输入的证明。
        if executor is not None and executor.awaiting_buffer_transition(state):
            self.mask = None
            phase = executor.record.native_buffer_phase
            return self._decision(False, "OWNED_BUFFER" if phase == "OWNED" else "INPUT_EVIDENCE_UNKNOWN",
                                  "NATIVE_BUFFER_ACK" if phase == "OWNED" else "MISSING_EVIDENCE",
                                  "等待本次已确认的原生缓存" if phase == "OWNED" else "输入回读不完整，不能判定缓存已消失")
        if self.free_selection:
            # 队列空闲即决策点：不查图、不查运行期规则，交给执行器尽力翻译与执行。
            self.mask = FreeActionMask()
            return self._decision(True, FREE_SELECTION_CODE, FREE_SELECTION_BASIS, FREE_SELECTION_REASON)
        mask = self.resolver.resolve_legal_actions(state)
        self.mask = mask
        allowed = any(mask.values)
        return self._decision(allowed, "LEGAL_OPTIONS" if allowed else "NO_SUPPORTED_OPTIONS",
                              "RESOLVER_RULES_AND_RUNTIME_STATE",
                              "存在合法语义动作" if allowed else "Resolver 未给出受支持的选择；不等于游戏没有任何操作")


def should_request_action(state):
    return DecisionGate().should_request_action(state)
