"""按完整原生等级和锁选择技能分支；装备摘要不能代替原生候选与回退顺序。"""
from collections import OrderedDict
from dataclasses import replace

from .native_rules.state import NativeInputState, NativeDecision
from .native_rules.skills import handle_skills, _variants


_CACHE = OrderedDict()
SCOPE = "原生非卡牌技能选择；调用方仍检查外层分发和输入准备"


def _context(state):
    key=id(state)
    saved=_CACHE.pop(key,None)
    if saved is None or saved[0] is not state:
        native=state.debug.native
        source=NativeInputState(action=((state.action+32768)%65536)-32768,
            action_lock=state.action_lock,frame_flags=state.flags,collision=state.collision,facing=state.facing,
            target_move_locks={game:move for game,move,_ in state.pattern_locks},
            current_spirit=state.spirit,grounded=not state.airborne,effective_weather=state.effective_weather,
            effective_skill_levels=state.native_skill_levels,skill_cancels_used=state.skill_cancels_used,
            reimu_8ba=native.reimu_8ba if native.available else None,
            confusion_524=native.confusion if native.available else None)
        saved=(state,source,{})
    _CACHE[key]=saved
    while len(_CACHE)>16:
        _CACHE.popitem(last=False)
    return saved[1],saved[2]


def skill_selection(spec,state):
    if spec.slot<0 or not spec.motion:
        return NativeDecision("OUT_OF_SCOPE",None,"不是技能输入","0x4AED0E",SCOPE)
    if len(state.native_skill_levels)<12:
        return NativeDecision("UNKNOWN",None,"缺少完整原生技能等级数组","0x4AED0E",SCOPE)
    source,decisions=_context(state)
    if spec.parser_bit not in decisions:
        decisions[spec.parser_bit]=handle_skills(replace(source,command=spec.parser_bit))
    return decisions[spec.parser_bit]


def skill_target_candidates(spec,state):
    if spec.slot<0 or not spec.motion or len(state.native_skill_levels)<12:
        return None
    source,_=_context(state)
    return tuple(_variants(source,spec.slot,spec.button==8))


def skill_expected_actions(spec,state):
    candidates=skill_target_candidates(spec,state)
    if candidates is None:
        return None
    selected=skill_selection(spec,state)
    if selected.status=="ACCEPT":
        return (selected.action,)
    # 尚未开放输入时仍可描述装备目标；这不构成合法性通过，也不并集放宽验收。
    return (candidates[0][0],) if candidates else ()


def skill_lock_actions(spec,state):
    candidates=skill_target_candidates(spec,state)
    if candidates is None:
        return None
    expected=skill_expected_actions(spec,state)
    return tuple(lock for target,lock,_ in candidates if target in expected)
