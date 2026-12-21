from .actions import AgentAction, RawKeyState
from .executor import AgentActionExecutor
from .gate import DecisionGate
from .resolver import LegalActionResolver


class ActionController:
    """高层请求的唯一入口；同一快照上执行 Gate → Mask → Executor。"""

    def __init__(self):
        self.resolver = LegalActionResolver()
        self.gate = DecisionGate(self.resolver)
        self.executor = AgentActionExecutor()
        self.rejected = []

    def request(self, action, state):
        action = AgentAction(action)
        state = self.executor.decorate_state(state)
        open_gate = self.gate.should_request_action(state, self.executor)
        mask = self.gate.mask
        if not open_gate or not mask.allows(action):
            self.rejected.append({"token": state.token, "action": action.value,
                                  "reason": (mask.reasons[action] if mask else "") or self.gate.reason})
            return False
        if self.executor.busy:
            self.executor.finish_verification(state)
        self.executor.start(action, state, self.resolver.execution_context(action, state))
        return True

    def tick(self, state):
        # 手动入口与在线采样一样，复核时必须带上已确认的持续控制意图。
        state = self.executor.decorate_state(state)
        if self.executor.busy and self.executor.awaiting_activation and self.executor._pending is None:
            reason = self.resolver.update_executor_permission(self.executor, state)
            if reason:
                self.executor.interrupt(reason)
        return self.executor.tick(state)
