"""灵梦普通攻击阶段的目标优先级；只判断新输入的目标，不推演搓招历史和发弹。"""
from dataclasses import dataclass
import math
import struct

from .catalog import SPECS, expected_actions


@dataclass(frozen=True)
class NormalSelection:
    status: str
    target: int | None = None
    basis: str = "0x4B02A5..0x4B0D71"


def select_normal(action, state, locks):
    spec = SPECS[action]
    if spec.motion or spec.kind not in ("attack", "charge", "dash_attack") or spec.button not in (1, 4, 8):
        return NormalSelection("OUT_OF_SCOPE")
    forward = spec.direction in (3, 6, 9)
    backward = spec.direction in (1, 4, 7)
    down = spec.direction in (1, 2, 3)
    up = spec.direction in (7, 8, 9)
    neutral_vertical = not down and not up
    contact = state.action < 300 or state.collision not in (0, 3)

    def attempt(target, needs_contact=True, repeat=False):
        if needs_contact and not contact:
            return None
        if target not in locks:
            return NormalSelection("UNKNOWN_LOCK", target)
        if state.action_lock <= locks[target] or repeat and state.action == target:
            return NormalSelection("SELECTED", target)
        return None

    candidates = []
    if spec.button == 1:
        if not state.airborne:
            if state.action == 200 and neutral_vertical and forward:
                candidates.append((305, False, False))
            if down and forward:
                candidates.append((304, True, False))
            if down:
                candidates.append((303, True, False))
            if neutral_vertical and forward:
                candidates.append((302, True, False))
            if not up and backward:
                candidates.append((330, True, True))
            for target, needs_contact, repeat in candidates:
                result = attempt(target, needs_contact, repeat)
                if result is not None:
                    return result
            # 4B05B1..4B05F5：方向技未选中后先处理A链，不按近远A重新选择。
            if contact and state.action in (300, 320, 321):
                return NormalSelection("SELECTED", {300: 320, 320: 321, 321: 322}[state.action])
            threshold = state.debug.native.close_a_distance
            if threshold is None or not all(math.isfinite(v) for v in (threshold, state.x, state.opponent_x)):
                return NormalSelection("UNKNOWN_CLOSE_A")
            # 4B0605..4B0623先把位置差存为float32，再与原生double阈值比较。
            # Python直接按double相减会在边界产生不同的近远A选择。
            delta = state.x-state.opponent_x
            try:
                distance = abs(struct.unpack("<f", struct.pack("<f", delta))[0])
            except OverflowError:
                distance = math.inf
            if distance > threshold:
                result = attempt(301)
                if result is not None:
                    return result
            return attempt(300) or NormalSelection("NONE")
        if up and not (forward or backward):
            candidates.append((309, True, False))
        if down:
            candidates.append((308, True, False))
        if neutral_vertical and forward:
            candidates.append((307, True, False))
        candidates.append((306, True, False))
    else:
        heavy = spec.button == 8
        if not state.airborne and state.action == 200 and neutral_vertical and forward:
            result = attempt(418 if heavy else 408, False)
            if result is not None:
                return result
        if state.spirit < 200:
            return NormalSelection("NONE")
        if state.airborne:
            if down:
                candidates.append((416 if heavy else 406, True, False))
            candidates.append((414 if heavy else 404, True, False))
        else:
            if down:
                candidates.append((412 if heavy else 402, True, False))
            if not heavy and neutral_vertical and forward:
                candidates.append((401, True, False))
            candidates.append((410 if heavy else 400, True, False))
    for target, needs_contact, repeat in candidates:
        result = attempt(target, needs_contact, repeat)
        if result is not None:
            return result
    return NormalSelection("NONE")


def normal_selection_reason(action, state, locks):
    selected = select_normal(action, state, locks)
    if selected.status == "NONE":
        return "原生普通攻击分支没有满足锁、资源和接触条件的目标"
    if selected.status != "SELECTED" or selected.target in expected_actions(action, state):
        return ""
    names = {305: "DA", 408: "DB", 418: "DC", 320: "5AA", 321: "5AAA", 322: "5AAAA",
             302: "6A", 303: "2A", 304: "3A", 330: "4A", 306: "JA", 307: "J6A", 308: "J2A", 309: "J8A",
             400: "5B", 401: "6B", 402: "2B", 410: "5C", 412: "2C", 404: "JB", 406: "J2B", 414: "JC", 416: "J2C"}
    actual = names.get(selected.target, str(selected.target))
    return f"当前普通输入优先选择{actual}（{selected.target}），不能直接发动{action.value}"


def normal_selection_unknowns(action, state, locks):
    selected = select_normal(action, state, locks)
    if selected.status == "UNKNOWN_CLOSE_A":
        return ("native_close_a_distance",)
    if selected.status == "UNKNOWN_LOCK":
        return (f"native_normal_target_lock:{selected.target}",)
    return ()
