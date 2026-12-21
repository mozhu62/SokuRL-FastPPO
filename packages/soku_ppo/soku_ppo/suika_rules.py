from __future__ import annotations

from dataclasses import dataclass


RULE_VERSION = "suika_th123_110_rules_v1"
SOURCES = {
    "normals": "https://wikiwiki.jp/suika/【非想天則】通常技",
    "skills": "https://wikiwiki.jp/suika/【非想天則】必殺技",
    "weather": "https://wikiwiki.jp/suika/【非想天則】天候対策",
    "ids": "tools/SokuLib-dev/src/Action.hpp",
}

# 这是命令目标图，不是连招保证；实际窗口仍取引擎帧标志和碰撞接触状态。
GROUND_B = frozenset(("5B", "6B", "2B", "[5B]", "[2B]"))
GROUND_C = frozenset(("5C", "6C", "2C"))
AIR_B = frozenset(("jB", "j6B", "j2B", "[jB]"))
AIR_C = frozenset(("jC", "j6C"))
LEVER_A = frozenset(("6A", "3A", "[6A]", "[3A]"))


@dataclass(frozen=True)
class CancelRule:
    name: str
    commands: frozenset[str] = frozenset()
    skills: bool = False
    movement: bool = False
    contact_required: bool = True


CANCEL_RULES = {
    300: CancelRule("近5A", LEVER_A | GROUND_B | GROUND_C | {"5A"}, True),
    301: CancelRule("远5A", LEVER_A | GROUND_B | GROUND_C, True),
    330: CancelRule("4A（不能派生AA）", LEVER_A | GROUND_B | GROUND_C, True),
    303: CancelRule("2A", LEVER_A | GROUND_B | GROUND_C, True),
    302: CancelRule("6A", GROUND_B | GROUND_C, True),
    304: CancelRule("3A", GROUND_B | GROUND_C, True),
    320: CancelRule("AA（不能取消6A/3A）", GROUND_B | GROUND_C | {"5A"}, True),
    321: CancelRule("AAA（仅A派生及符卡）", frozenset(("5A",))),
    322: CancelRule("AAAA（仅符卡）"),
    305: CancelRule("66A（不能取消普通射击）", skills=True),
    408: CancelRule("66B（仅符卡）"),
    418: CancelRule("66C", skills=True),
    306: CancelRule("jA", AIR_B | AIR_C | {"j6A", "j2A", "j8A"}, True),
    307: CancelRule("j6A", AIR_B | AIR_C, True),
    308: CancelRule("j2A", AIR_B | AIR_C, True),
    309: CancelRule("j8A", AIR_B | AIR_C, True),
    # 2B 虽然是打击，取消层级仍是 B→C/技能，不能套入其他体术的规则。
    402: CancelRule("2B", GROUND_C, True),
    **{key: CancelRule(name, GROUND_C, True, True, False)
       for key, name in ((400, "5B"), (401, "6B"))},
    **{key: CancelRule(name, AIR_C, True, True, False)
       for key, name in ((404, "jB"), (405, "j6B"), (406, "j2B"))},
    **{key: CancelRule(name, skills=True, movement=True, contact_required=False)
       for key, name in ((410, "5C"), (411, "6C"), (412, "2C"), (414, "jC"), (415, "j6C"))},
}


@dataclass(frozen=True)
class SkillRule:
    name: str
    slot: int
    variant: int
    air_level: int | None
    kind: str
    movement_cancel: bool = False


# skillMap / effectiveSkillLevel 的萃香布局：四输入槽×三套技能，默认/替换1/替换2。
SKILLS = tuple(SkillRule(*row) for row in (
    ("妖鬼-密-", 0, 0, None, "mixed", False),
    ("地霊-密-", 1, 0, 0, "mixed", False),
    ("妖鬼-疎-", 2, 0, 1, "projectile", True),
    ("萃鬼", 3, 0, None, "setup", True),
    ("元鬼玉", 0, 1, 0, "projectile", True),
    ("地霊-疎-", 1, 1, None, "projectile", True),
    ("厭霧", 2, 1, 0, "movement", False),
    ("疎鬼", 3, 1, None, "setup", True),
    ("踏鞴", 0, 2, 0, "melee", False),
    ("火鬼", 1, 2, None, "projectile", True),
    ("鬼神燐火術", 2, 2, None, "projectile", True),
    ("攫鬼", 3, 2, None, "grab", False),
))


def active_skill(slot: int, combat) -> tuple[SkillRule | None, int]:
    if combat is None:
        return None, -1
    candidates = [rule for rule in SKILLS if rule.slot == slot and
                  int(combat.learnedLevels[rule.variant * 4 + slot]) >= 0]
    # 不猜测同时有效或未识别的技能槽；扩展协议必须提供一致的激活表。
    if len(candidates) != 1:
        return None, -1
    rule = candidates[0]
    return rule, int(combat.effectiveLevels[rule.variant * 4 + slot])


def skill_action_ids(rule: SkillRule, button: str, airborne: bool) -> tuple[int, ...]:
    return (500 + rule.slot * 20 + rule.variant * 5 + (2 if airborne else 0) + (button == "C"),)


def observed_skill(action: int) -> SkillRule | None:
    return next((rule for rule in SKILLS
                 if action - (500 + rule.slot * 20 + rule.variant * 5) in (0, 1, 2, 3)), None)


def command_block_reason(command, player, combat=None, weather: int = -1) -> str:
    if command.id == 0 or command.id == 1002:
        return ""
    if int(player.characterId) != 9:
        return "萃香专用规则不适用于当前机体"
    if not player.frameDataAvailable:
        return "帧属性缺失，仅保留松键/站防"
    flags, current = int(player.frameFlags), int(player.action)
    airborne = bool(flags & (1 << 2))
    if command.domain == "air" and not airborne:
        return "仅限空中"
    if command.domain == "ground" and airborne:
        return "仅限地面"
    if command.id == 1003:
        return ""
    if 50 <= current < 167 or flags & (1 << 11):
        return "受击/防御硬直，不启动新招式"
    if combat is None:
        return "缺少PPO v3资源与接触数据，请更新DLL"
    if command.kind in ("flight", "air_dash"):
        limit = 3 if weather == 10 else 2
        continuing_flight = command.kind == "flight" and current == 214
        if not continuing_flight and int(combat.airDashCount) >= limit:
            return f"空中行动次数已用完（{limit}次）"
        if command.kind == "flight" and int(player.currentSpirit) <= 0:
            return "灵力耗尽，不能飞行"
    skill = None
    if command.kind == "skill":
        slot = (command.id - 1140) // 2
        skill, level = active_skill(slot, combat)
        if skill is None:
            return "技能槽未激活或映射有歧义"
        if airborne and (skill.air_level is None or level < skill.air_level):
            return f"{skill.name}当前等级{level}不支持空中发动"
    consumes_spirit = command.kind == "skill" or (
        command.kind == "normal" and command.button in ("B", "C"))
    # 消耗一珠不代表必须剩余完整一珠；这里只屏蔽已确定不能启动的零灵状态。
    if consumes_spirit and int(player.currentSpirit) <= 0:
        return "灵力耗尽，不能启动射击/耗灵招式"
    if not 300 <= current < 700:
        return ""
    rule = CANCEL_RULES.get(current)
    current_skill = observed_skill(current)
    if current in (301, 302, 304) and combat.chargedAttack:
        return "当前蓄力打击仅允许符卡取消，等待收招"
    if current_skill:
        if command.kind in ("high_jump", "flight", "air_dash"):
            return "" if current_skill.movement_cancel and flags & (1 << 21) else "当前技能没有可用移动取消窗口"
        if skill and weather == 3 and flags & (1 << 5):
            if current_skill.slot == skill.slot or combat.skillCancelsUsed[skill.slot]:
                return "苍天取消不能重复使用同一输入槽"
            return ""
        return "当前技能不能取消至该命令（苍天及实际窗口除外）"
    if rule is None:
        return f"实际招式{current}未绑定取消规则，不猜测取消链"
    if command.kind in ("high_jump", "flight", "air_dash"):
        return "" if rule.movement and flags & (1 << 21) else f"{rule.name}当前不能移动取消"
    if not (flags & (1 << 5)):
        return "尚未进入攻击取消窗口"
    if rule.contact_required and not combat.contactInMove:
        return f"{rule.name}未观察到打中/被防，不能确认接触取消"
    if (skill is not None and rule.skills) or command.name in rule.commands:
        return ""
    return f"{rule.name}不能取消至{command.name}"
