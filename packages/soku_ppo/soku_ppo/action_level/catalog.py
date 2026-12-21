from dataclasses import dataclass, replace
from .actions import AgentAction as A


@dataclass(frozen=True)
class ActionSpec:
    kind: str
    domain: str
    direction: int = 5
    button: int = 0
    game_actions: tuple[int, ...] = ()
    motion: tuple[int, ...] = ()
    slot: int = -1
    parser_bit: int = 0
    base_action: str = ""


SPECS = {A.WAIT: ActionSpec("wait", "both")}
for name, direction, ids in (("WALK_FORWARD", 6, (4,)), ("WALK_BACKWARD", 4, (5,)),
                             ("CROUCH", 2, (1, 2))):
    SPECS[A(name)] = ActionSpec("hold", "ground", direction, game_actions=ids)
for direction, normal, high in ((7, 8, 210), (8, 6, 208), (9, 7, 209)):
    SPECS[A(f"JUMP_{direction}")] = ActionSpec("jump", "ground", direction, game_actions=(normal,))
    SPECS[A(f"HIGH_JUMP_{direction}")] = ActionSpec(
        "high_jump", "ground", direction, game_actions=(high,), motion=(2, direction))
for name, direction, action, domain in (("DASH_FORWARD", 6, 200, "ground"),
                                       ("DASH_BACK", 4, 201, "ground"),
                                       ("AIR_DASH_FORWARD", 6, 202, "air"),
                                       ("AIR_DASH_BACK", 4, 203, "air")):
    SPECS[A(name)] = ActionSpec("air_dash" if domain == "air" else "dash", domain,
                              direction, game_actions=(action,), motion=(direction, 5, direction))
for direction in (1, 2, 3, 4, 6, 7, 8, 9):
    SPECS[A(f"FLY_{direction}")] = ActionSpec("flight", "air", direction, 2, (214,))
for name, direction, ids in (
    ("5A", 5, (300, 301)), ("5AA", 5, (320,)), ("5AAA", 5, (321,)),
    ("5AAAA", 5, (322,)), ("4A", 4, (330,)), ("2A", 2, (303,)),
    ("6A", 6, (302,)), ("CHARGE_6A", 6, (302,)), ("3A", 3, (304,)),
    ("CHARGE_3A", 3, (304,)), ("DA", 6, (305,)), ("DB", 6, (408,)),
    ("DC", 6, (418,)), ("JA", 5, (306,)), ("J6A", 6, (307,)),
    ("J2A", 2, (308,)), ("J8A", 8, (309,)), ("5B", 5, (400,)),
    ("6B", 6, (401,)), ("2B", 2, (402,)), ("5C", 5, (410,)),
    ("2C", 2, (412,)), ("JB", 5, (404,)), ("J2B", 2, (406,)),
    ("JC", 5, (414,)), ("J2C", 2, (416,)),
):
    kind = "charge" if name.startswith("CHARGE") else "dash_attack" if name in ("DA", "DB", "DC") else "attack"
    SPECS[A(name)] = ActionSpec(kind, "air" if name.startswith("J") else "ground", direction,
                              {"A": 1, "B": 4, "C": 8}[name[-1]], ids)
for motion, slot, bit in (("236", 0, 0x2), ("214", 1, 0x20), ("421", 2, 0x2000), ("623", 3, 0x200)):
    for button in ("B", "C"):
        SPECS[A(motion + button)] = ActionSpec("skill", "both", int(motion[-1]),
            4 if button == "B" else 8, motion=tuple(map(int, motion)), slot=slot,
            parser_bit=bit if button == "B" else bit * 2)


for action, base in ((A.CHARGE_5B, A.B5), (A.CHARGE_6B, A.B6), (A.CHARGE_5C, A.C5),
                     (A.CHARGE_JB, A.JB), (A.CHARGE_J2B, A.J2B), (A.CHARGE_JC, A.JC),
                     (A.CHARGE_J2C, A.J2C), (A.CHARGE_236B, A.S236B), (A.CHARGE_236C, A.S236C)):
    SPECS[action] = replace(SPECS[base], kind="charge", base_action=base.value)
for action, base in ((A.CHARGE_6A, A.A6), (A.CHARGE_3A, A.A3)):
    SPECS[action] = replace(SPECS[action], base_action=base.value)
for action, domain, direction in ((A.STAND_GUARD, "ground", 4), (A.CROUCH_GUARD, "ground", 1),
                                   (A.AIR_GUARD, "air", 4)):
    SPECS[action] = ActionSpec("guard", domain, direction)
for action, direction, game in ((A.GROUND_TECH_FORWARD, 6, 197), (A.GROUND_TECH_BACK, 4, 198),
                                 (A.GROUND_TECH_NEUTRAL, 5, 199), (A.AIR_TECH_FORWARD, 6, 180),
                                 (A.AIR_TECH_BACK, 4, 181)):
    SPECS[action] = ActionSpec("tech", "air" if game < 190 else "ground", direction,
                              0 if direction == 5 else 2, (game,))
for action, direction, game in ((A.BORDER_ESCAPE_1, 1, 222), (A.BORDER_ESCAPE_2, 2, 220),
        (A.BORDER_ESCAPE_4, 4, 224), (A.BORDER_ESCAPE_6, 6, 223),
        (A.AIR_BORDER_ESCAPE_BACK, 4, 225), (A.AIR_BORDER_ESCAPE_FORWARD, 6, 226)):
    SPECS[action] = ActionSpec("border_escape", "air" if game >= 225 else "ground", direction, 2, (game,))
SPECS[A.KEEP_FLY] = ActionSpec("keep_flight", "air", button=2, game_actions=(214,))
SPECS[A.STOP_FLY] = ActionSpec("stop_flight", "air", game_actions=(9,))
for direction in (1, 2, 3, 4, 6, 7, 8, 9):
    SPECS[A(f"STOP_FLY_{direction}")] = ActionSpec("stop_flight", "air", direction, game_actions=(9,))
SPECS[A.KEEP_CHARGE] = ActionSpec("keep_charge", "both")
SPECS[A.RELEASE_CHARGE] = ActionSpec("release_charge", "both")
SPECS[A.SKILL_FOLLOWUP_B] = ActionSpec("followup", "ground", button=4, game_actions=(565,), slot=3)
SPECS[A.SKILL_FOLLOWUP_C] = ActionSpec("followup", "ground", button=8, game_actions=(566,), slot=3)


def expected_actions(action, state):
    spec = SPECS[action]
    if spec.kind in ("keep_charge", "release_charge"):
        return (state.action,)
    if spec.kind == "guard":
        return ((9, 158) if state.airborne else
                (1, 2, *range(154, 158)) if spec.direction == 1 else (0, 5, *range(150, 154)))
    if spec.slot < 0 or spec.kind == "followup":
        if spec.kind == "high_jump" and state.action == 200:
            return {8: (211,), 9: (212,)}.get(spec.direction, spec.game_actions)
        return spec.game_actions
    from .native_skill_selection import skill_expected_actions
    selected=skill_expected_actions(spec,state)
    if selected is not None:
        return selected
    variant = state.skills[spec.slot]
    if variant not in (0, 1, 2):
        return ()
    # 灵梦 421 的空中版本复用地面编号；不能套用通用的 +2 公式。
    if state.airborne and ((spec.slot == 1 and variant == 2) or
                          (spec.slot == 2 and variant == 2) or (spec.slot == 3 and variant < 2)):
        return ()
    air_offset = 2 if state.airborne and spec.slot != 2 else 0
    return (500 + spec.slot * 20 + variant * 5 + air_offset + int(spec.button == 8),)


def target_lock_actions(action, state):
    """查询锁使用的动作编号不一定是最终进入的GameAction。"""
    spec = SPECS[action]
    from .native_skill_selection import skill_lock_actions
    selected=skill_lock_actions(spec,state)
    if selected is not None:
        return selected
    targets = expected_actions(action, state)
    if spec.slot == 0 and spec.motion and state.skills[0] == 0:
        # 4AF5CE/4B00EC查询500/502，随后4AF61C/4B013A应用501/503。
        # 默认236的C版比较B版锁；装备替换技不能套用此规则。
        return tuple(target - int(spec.button == 8) for target in targets)
    return targets
