"""非卡牌系统操作的实时条件；Executor 不得复用本模块裁决合法性。"""
from .catalog import SPECS
from .flight_control import flight_input_reason, flight_mode
from .mask_constraints import target_lock_reason
from .native_mechanics import air_tech_source


SYSTEM_KINDS = {"guard", "tech", "border_escape", "keep_flight", "stop_flight",
                "keep_charge", "release_charge", "followup"}


def system_reason(action, s, kind):
    spec = SPECS[action]
    if kind == "followup":
        if s.action not in (565, 566):
            return "当前不是追加输入对应的技能段"
        return "" if s.cancellable and not s.hitstop else "追加攻击输入窗口尚未开放"
    if kind == "charge_control":
        return "" if s.control_action and s.control_button in (1, 4, 8) else "没有正在按住的蓄力意图"
    if kind == "flight_control":
        return flight_input_reason(s, spec.kind)
    if kind == "flight_steering":
        if flight_mode(s) != "STEER":
            return "当前请求需要重新发动，不能按旧飞翔转向放行"
        return flight_input_reason(s, "flight")
    if kind == "guard_control":
        if s.hitstun or s.action in (180, 181, 197, 198, 199):
            return "受击或恢复动作锁定"
        if s.effective_weather == 13:
            return "台风不能防御"
        return "" if s.blockstun or s.flags & (1 << 4) else "当前帧不允许防御"
    if kind == "border_escape":
        if not s.debug.runtime_available:
            return "UNKNOWN：缺少同帧结界锁定回读（InputDebug v2）"
        # 487FF8 每帧按对手当前 600..689 重写锁；快照中的旧锁可能来自对手上一更新阶段。
        locked = (600 <= s.opponent_action <= 689) if s.opponent_flags_valid else s.debug.be_locked
        if not (150 <= s.action <= 158) or locked:
            return "非正防御状态或结界被锁定"
        if not (s.cancellable or s.high_jump_cancellable):
            return "角色输入分支尚未开放结界"
        if s.max_spirit < 200 and s.effective_weather != 0:
            return "没有可破碎灵球且非快晴"
        return "" if s.hitstop == 0 else "hitstop 中结界先行窗口尚未登记"
    if kind == "air_tech":
        if not s.debug.runtime_available:
            return "UNKNOWN：缺少同帧 untech/realLimit 回读（InputDebug v2）"
        if not air_tech_source(s):
            return "非空中受击恢复状态"
        if s.hp <= 0 or s.debug.real_limit >= 100 or s.flags & (1 << 20):
            return "死亡、达到 Limit 或原生 flipVelocity 禁受身"
        # 不用额外两帧高度余量覆盖实时受身条件；低空有效输入不能先被经验估算屏蔽。
        return "" if s.debug.untech == 0 and s.hitstop == 0 else "受身不能时间尚未结束"
    if kind == "ground_tech":
        if not s.debug.runtime_available:
            return "UNKNOWN：缺少同帧倒地阶段回读（InputDebug v2）"
        if s.action != 98 or s.hp <= 0:
            return "只在倒地静止阶段选择起身"
        if spec.direction != 5 and s.effective_weather == 15:
            return "钻石尘禁止移动起身"
        if spec.direction == 5 and s.debug.gp_short[0] != 0:
            return "方向起身已选择，松键不会撤销游戏内的选择"
        return "" if s.hitstop == 0 else "倒地 hitstop"
    if kind == "flight_attack":
        if not s.cancellable or s.hitstop:
            return "飞翔攻击取消未开放"
        return target_lock_reason(action, s)
    return None
