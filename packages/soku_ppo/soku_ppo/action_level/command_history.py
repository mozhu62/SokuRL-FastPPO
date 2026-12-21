"""隔离技能输入与旧方向历史，避免同时满足优先级更高的另一条指令。"""
from .catalog import SPECS
from .native_command_parser import BASIC_SKILLS, parse_history, direction_entry, button_entry, skill_is_unambiguous


# 1.10a 4870D7..487194：四种基础技能均匹配最近 15 帧；
# 灵梦输入分支按 421、623、214、236 的顺序尝试，不能只核验目标位是否出现。
COMMAND_WINDOW = 15
PRIORITY = ((4, 2, 1), (6, 2, 3), (2, 1, 4), (2, 3, 6))


def _parse(history, facing, state):
    return parse_history(history, facing, mappings=state.debug.native.parser_codes, patterns=BASIC_SKILLS)


def skill_release_frames(action, state=None):
    spec = SPECS[action]
    motion = spec.motion
    if motion not in PRIORITY or state is None or not state.debug.available:
        return 1
    # 按实际序列推演最后一帧攻击键前的历史；只补足消除歧义所需的回中帧。
    prepared = [direction_entry(d, state.facing) for d in motion for _ in range(2)]
    for neutral in range(1, COMMAND_WINDOW + 1):
        history = (*state.debug.command_buffer, *([0] * neutral), *prepared,
                   direction_entry(motion[-1], state.facing) | button_entry(spec.button))[-COMMAND_WINDOW:]
        parsed = _parse(history, state.facing, state)
        # 原生匹配返回第一个按钮索引；同招C优先于B，A/D匹配不能冒充B/C技能。
        if parsed.known and skill_is_unambiguous(parsed.command, spec.parser_bit):
            return neutral
    return COMMAND_WINDOW


def command_history_probe(action, state, facing):
    spec = SPECS[action]
    # 实际窗口可能晚于准备窗口；按攻击键前，方向必须仍在原生 15 帧历史内。
    history = (*state.debug.command_buffer,
               direction_entry(spec.motion[-1], facing) | button_entry(spec.button))[-COMMAND_WINDOW:]
    return _parse(history if state.debug.available else (), facing, state)


def command_history_ready(action, state, facing, probe=None):
    spec = SPECS[action]
    if spec.motion not in PRIORITY:
        return True
    parsed = command_history_probe(action, state, facing) if probe is None else probe
    return parsed.known and skill_is_unambiguous(parsed.command, spec.parser_bit)
