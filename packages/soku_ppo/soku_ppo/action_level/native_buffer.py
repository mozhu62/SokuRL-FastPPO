"""1.10a 原生按键缓存：输入可先于发动窗口，但不能越过缓存寿命。"""
from dataclasses import dataclass
from .catalog import SPECS
from .input_timing import activation_latency


# 46D715 写 10，46D770 同帧减 1；463D4F 对 action<300 在 timer<=6 时清除。
ATTACK_BUFFER_TICKS = 9
RECOVERY_BUFFER_TICKS = 3
SUPPORTED_KINDS = frozenset(('attack', 'charge', 'skill', 'dash_attack', 'followup'))


@dataclass(frozen=True)
class NativeBufferWindow:
    state: object
    opening_horizon: int
    press_horizon: int
    lifetime: int


def buffer_lifetime(state):
    return ATTACK_BUFFER_TICKS if 300 <= state.action < 600 else RECOVERY_BUFFER_TICKS


def candidate_windows(action, state, phase_view, press_latency=None):
    spec = SPECS[action]
    if (spec.kind not in SUPPORTED_KINDS or spec.button not in (1, 4, 8)
            or not state.debug.available or not state.flags_valid or not state.combat_valid
            or state.hp <= 0 or not (50 <= state.action < 168 or 300 <= state.action < 600)):
        return
    press = activation_latency(action, state) if press_latency is None else press_latency
    lifetime = buffer_lifetime(state)
    # 最后一格不使用：读回时 timer 已衰减，不能依赖到期帧的调用先后顺序。
    for opening in range(press+1, press+lifetime):
        phase = phase_view(state, opening)
        if phase is not None:
            effective = min(lifetime, buffer_lifetime(phase.state))
            if opening-press < effective:
                yield NativeBufferWindow(phase.state, opening, press, effective)


def buffered_button_present(action, state):
    spec = SPECS[action]
    column = {1: 2, 4: 3, 8: 4}.get(spec.button)
    return bool(column is not None and state.debug.available and state.debug.buffer_timer > 0
                and state.debug.buffered_keys[column] > 0)
