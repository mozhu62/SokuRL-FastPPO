"""灵梦非卡牌搓招分支；保留技能优先级、装备级别和原生特殊锁。

这里只描述进入 useSkill 前的分支；useSkill 内的资源/效果副作用需要独立核验。
"""
from .state import NativeDecision, NativeInputState
from .ground_dash import _contact_allowed

SCOPE = "0x4AE670 的非卡牌技能选择；不包括 useSkill 内部副作用和更高优先级移动"


def _result(status, target, reason):
    return NativeDecision(status, target, reason, "0x4AED0E..0x4B02A4", SCOPE)


def _variants(s, slot, heavy):
    levels = s.effective_skill_levels
    alt1, alt2 = levels[4+slot], levels[8+slot]
    button = int(heavy)
    if slot == 2:
        if s.grounded and alt2 > 0:
            yield 550 + button, 550 + button, False
        if alt1 > 0:
            # 0x8BA 是灵梦专属状态，当前旧 PPO 观察/失败快照并未完整提供。
            yield 545 + button, 545 + button, True
        if alt1 == alt2 == 0:
            yield 540 + button, 540 + button, False
    elif slot == 3:
        if alt2 > 0:
            target = (570 if s.grounded else 572) + button
            yield target, target, False
        if s.grounded:
            if alt1 > 0:
                yield 565 + button, 565 + button, False
            yield 560 + button, 560 + button, False
    elif slot == 1:
        if s.grounded and alt2 > 0:
            yield 530 + button, 530 + button, False
        if alt1 > 0:
            target = (525 if s.grounded else 527) + button
            yield target, target, False
        if s.grounded or alt1 == alt2 == 0:
            target = (520 if s.grounded else 522) + button
            yield target, target, False
    else:
        if alt2 > 0:
            target = (510 if s.grounded else 512) + button
            yield target, target, False
        if alt1 > 0:
            target = (505 if s.grounded else 507) + button
            yield target, target, False
        if s.grounded or alt1 == alt2 == 0:
            # 原生默认236C也比较B版的目标锁，不能盲目用最终action编号查询。
            target, lock = ((500+button, 500) if s.grounded else (502+button, 502))
            yield target, lock, False


def handle_skills(s: NativeInputState):
    if not s.frame_flags & 0x20:
        return _result("REJECT", None, "原生技能分支要求 cancellable")
    if s.confusion_524 is None or s.grounded is None:
        return _result("UNKNOWN", None, "缺少原生0x524状态或isGrounded结果")
    if s.confusion_524 != 0:
        return _result("REJECT", None, "原生0x524门禁不允许进入技能选择")
    if s.current_spirit is None:
        return _result("UNKNOWN", None, "缺少原生当前灵力")
    if s.current_spirit < 200 or not _contact_allowed(s):
        return _result("REJECT", None, "canSpendSpirit原生灵力/攻击接触检查不通过")
    if (s.effective_skill_levels is None or len(s.effective_skill_levels) < 12
            or s.skill_cancels_used is None or len(s.skill_cancels_used) < 4):
        return _result("UNKNOWN", None, "缺少原生技能级别数组或槽位取消次数")
    # 原生先421，再623、214、236；每类先C后B。多条指令同时识别时不能只看目标指令位。
    commands = ((0x4000, 2, True), (0x2000, 2, False), (0x400, 3, True), (0x200, 3, False),
                (0x40, 1, True), (0x20, 1, False), (4, 0, True), (2, 0, False))
    for mask, slot, heavy in commands:
        if not s.command & mask:
            continue
        for target, lock_target, requires_8ba_clear in _variants(s, slot, heavy):
            if requires_8ba_clear:
                if s.reimu_8ba is None:
                    return _result("UNKNOWN", None, "缺少灵梦0x8BA，不能假定421替换技可发动")
                if s.reimu_8ba != 0:
                    continue
            if lock_target not in s.target_move_locks:
                return _result("UNKNOWN", None, f"缺少技能目标锁{lock_target}")
            if (s.action_lock <= s.target_move_locks[lock_target]
                    or (500 <= s.action < 600 and not s.skill_cancels_used[slot])):
                return _result("ACCEPT", target, "原生装备/优先级/目标锁条件通过，进入useSkill")
    return _result("REJECT", None, "原生命令、装备级别或技能锁条件均不满足")
