"""还原1.10a的46CC90/487020匹配；输入历史不足时返回未知，不补造中立帧。"""
from dataclasses import dataclass
from functools import lru_cache


CHARACTERS = "NLRD0123456789X"
TABLES = ((0, 1, 2, 128, 11, 10, 8, 9, 2, 0, 1, 6, 4, 5, 240),
          (0, 1, 2, 128, 11, 9, 8, 10, 1, 0, 2, 5, 4, 6, 240))


@dataclass(frozen=True)
class Pattern:
    text: str
    window: int
    base_mask: int
    movement: bool = False


PATTERNS = (Pattern("NRNR", 15, 1, True), Pattern("NLNL", 15, 2, True),
            Pattern("N09", 20, 0x10, True), Pattern("N07", 20, 8, True), Pattern("N08", 20, 4, True),
            Pattern("DD", 15, 0x20, True), Pattern("421X", 15, 0x1000), Pattern("214X", 15, 0x10),
            Pattern("412X", 15, 0x10000), Pattern("623X", 15, 0x100), Pattern("236X", 15, 1),
            Pattern("4136X", 20, 0x100000), Pattern("6314X", 20, 0x1000000), Pattern("2N2X", 15, 0x10000000))
BASIC_SKILLS = tuple(p for p in PATTERNS if p.text in ("421X", "623X", "214X", "236X"))
DOUBLE_TAPS = PATTERNS[:2]
SKILL_PRIORITY = (0x4000, 0x2000, 0x400, 0x200, 0x40, 0x20, 4, 2)


@dataclass(frozen=True)
class ParserResult:
    known: bool
    movement: int = 0
    command: int = 0
    basis: str = "UNKNOWN"


def _button_index(value):
    return next((i for i, bit in enumerate((0x10, 0x20, 0x40, 0x80), 1) if value & bit), 0)


def match_pattern(history, codes, window):
    if len(history) < window or not codes:
        raise ValueError("原生匹配要求足够的真实历史及非空模式")
    matched = 0
    for raw in history[-window:]:
        entry = int(raw) & 255
        expected = codes[matched]
        if expected == 11:
            if entry & 8:
                matched += 1
                if matched == len(codes):
                    return 1
        elif expected < 16:
            if entry & 15 == expected:
                matched += 1
                if matched == len(codes):
                    return 1
                last = codes[matched]
                if last >= 16 and matched+1 == len(codes):
                    if last == 240:
                        result = _button_index(entry)
                        if result:
                            return result
                    elif entry & 240 == last:
                        return 1
            elif entry & 240:
                matched = 0
        elif expected == 240:
            if entry & 240:
                matched += 1
                if matched == len(codes):
                    return _button_index(entry)
        elif entry & 240 == expected:
            matched += 1
            if matched == len(codes):
                return 1
    return 0


@lru_cache(maxsize=128)
def _codes(text, table):
    return tuple(table[CHARACTERS.index(c)] for c in text)


def parse_history(history, facing, *, mappings=(), patterns=PATTERNS):
    if facing not in (-1, 1):
        return ParserResult(False, basis="UNKNOWN_FACING")
    if len(history) < max((p.window for p in patterns), default=0):
        return ParserResult(False, basis="INCOMPLETE_NATIVE_HISTORY")
    live = len(mappings) == 2 and all(len(row) >= len(CHARACTERS) for row in mappings)
    if mappings and not live:
        return ParserResult(False, basis="INCOMPLETE_NATIVE_CHARACTER_TABLE")
    table = tuple(mappings[int(facing > 0)][:len(CHARACTERS)]) if live else TABLES[int(facing > 0)]
    movement = command = 0
    for pattern in patterns:
        result = match_pattern(history, _codes(pattern.text, table), pattern.window)
        if result:
            if pattern.movement:
                movement |= pattern.base_mask
            else:
                command |= pattern.base_mask << (result-1)
    return ParserResult(True, movement, command, "LIVE_NATIVE_CHARACTER_TABLE" if live else "STATIC_110A_CHARACTER_TABLE")


def direction_entry(direction, facing):
    # 真实按键位与parser字符映射分开；即使映射被修改，也不能改写物理方向位。
    if facing < 0:
        direction = {1: 3, 3: 1, 4: 6, 6: 4, 7: 9, 9: 7}.get(direction, direction)
    return {1: 9, 2: 8, 3: 10, 4: 1, 5: 0, 6: 2, 7: 5, 8: 4, 9: 6}[direction]


def button_entry(buttons):
    return ((16 if buttons & 1 else 0) | (128 if buttons & 2 else 0)
            | (32 if buttons & 4 else 0) | (64 if buttons & 8 else 0))


def skill_is_unambiguous(command, wanted):
    return bool(command & wanted) and next((bit for bit in SKILL_PRIORITY if command & bit), None) == wanted
