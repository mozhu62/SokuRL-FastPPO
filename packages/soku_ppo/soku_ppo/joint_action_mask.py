"""根据游戏实时证据，为逐帧 Joint144 输入生成保守候选集合。"""

from soku_iql.bc_core.action_space import NEUTRAL_ACTION_ID, decode
from .reimu_cancel_rules import normal_cancel_allowed


ATTACK_BUTTONS = 1 | 4 | 8  # A、B、C；D 是独立的移动键。
SHOOT_BUTTONS = 4 | 8
AIRBORNE = 1 << 2
CANCELLABLE = 1 << 5
GUARDING = 1 << 11
MOVEMENT_CANCELLABLE = 1 << 21


class JointActionMask:
    def __init__(self, action_ids):
        self.actions = [(action_id, *decode(action_id)) for action_id in action_ids]

    def build(self, player, combat=None, weather=-1):
        if player is None:
            return ([action_id == NEUTRAL_ACTION_ID for action_id, _, _ in self.actions], {})

        action = int(player.action)
        spirit = int(player.currentSpirit)
        available = bool(player.frameDataAvailable)
        flags = int(player.frameFlags) if available else 0
        airborne = bool(flags & AIRBORNE)
        stunned = available and (50 <= action <= 166 or bool(flags & GUARDING))
        attacking = available and 300 <= action < 700
        held = (int(bool(player.inputA)) | (int(bool(player.inputD)) << 1) |
                (int(bool(player.inputB)) << 2) | (int(bool(player.inputC)) << 3))
        air_limit = 3 if weather == 10 else 2
        air_exhausted = (available and airborne and combat is not None and
                         int(combat.airDashCount) >= air_limit)
        back = 4 if int(player.direction) > 0 else 6
        down_back = 1 if back == 4 else 3
        mask, reasons = [], {}

        for action_id, direction, buttons in self.actions:
            reason = ""
            attacks = buttons & ATTACK_BUTTONS
            if attacks.bit_count() > 1:
                reason = "同帧按下多个攻击键，不能形成独立的招式候选"
            elif stunned:
                # 硬直期间保留松键和面向对手的防御方向，避免随机攻击污染轨迹。
                if buttons or direction not in (5, back, down_back):
                    reason = "受击或防御硬直，仅保留松键与防御方向"
            elif buttons & SHOOT_BUTTONS & ~held and spirit <= 0:
                reason = "灵力耗尽，不能新启动 B/C 射击"
            elif air_exhausted and buttons & 2 and not held & 2:
                reason = "空中移动次数已用完"
            elif attacking:
                new_attacks = attacks & ~held
                if new_attacks and not flags & CANCELLABLE:
                    reason = "当前攻击尚无攻击取消窗口"
                elif new_attacks and not normal_cancel_allowed(
                        action, new_attacks, direction, int(player.direction),
                        bool(combat is not None and combat.chargedAttack)):
                    reason = "灵梦当前招式不能取消到该普通技或射击"
                elif buttons & 2 and not held & 2 and not flags & MOVEMENT_CANCELLABLE:
                    reason = "当前攻击尚无移动取消窗口"
            mask.append(not reason)
            if reason:
                reasons[action_id] = reason

        return mask, reasons
