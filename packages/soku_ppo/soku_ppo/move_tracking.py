from __future__ import annotations

from dataclasses import dataclass

from .combat_geometry import has_active_hitbox
from .move_catalog import MELEE_ACTIONS, is_attack_action, move_label


@dataclass
class ActiveAttack:
    move: str
    start_frame: int
    action_id: int
    had_hitbox: bool = False
    hit: bool = False
    blocked: bool = False
    uncertain: bool = False


class SuikaMoveTracker:
    """仅追踪奖励和日志需要的招式生命周期，不再向策略提供输入序列特征。"""

    def __init__(self, data_config: dict) -> None:
        self.active_attack: ActiveAttack | None = None
        self.last_updates: list[dict] = []

    def reset(self) -> None:
        self.active_attack = None
        self.last_updates = []

    def _finish_attack(self, allow_whiff: bool = False) -> int:
        active = self.active_attack
        self.active_attack = None
        if (active is None or not allow_whiff or active.action_id not in MELEE_ACTIONS or
                active.uncertain or not active.had_hitbox or active.hit or active.blocked):
            return 0
        self.last_updates.append({"move": active.move, "event": "whiff", "value": 1.0})
        return 1

    def between(self, previous, current, dealt: int, blocked: bool, terminal: bool) -> int:
        self.last_updates = []
        player = current.left
        frame = int(current.battleFrame)
        previous_buttons = (
            bool(previous.left.inputA) if previous is not None else False,
            bool(previous.left.inputB) if previous is not None else False,
            bool(previous.left.inputC) if previous is not None else False,
        )
        current_buttons = (bool(player.inputA), bool(player.inputB), bool(player.inputC))
        starts = [now and not before for before, now in zip(previous_buttons, current_buttons)]
        whiffs = 0
        before = previous.left if previous is not None else None
        action = int(player.action)
        contiguous = previous is not None and frame - int(previous.battleFrame) == 1
        changed = before is not None and action != int(before.action)
        restarted = bool(
            before is not None and not changed and any(starts) and
            int(player.actionBlockId) == int(before.actionBlockId) == 0 and
            int(player.actionFrameCount) < int(before.actionFrameCount)
        )
        has_projectiles = int(player.objectCount) > 0 or (before is not None and int(before.objectCount) > 0)
        active = self.active_attack
        source_move = None
        if active is not None:
            # 断帧、弹幕并存或受击打断时，不能可靠地把结果归给这一招体术。
            active.uncertain |= not contiguous or has_projectiles
            if before is not None and int(player.hp) < int(before.hp):
                active.uncertain = True
            if not changed and not restarted:
                active.had_hitbox |= has_active_hitbox(player)
            if dealt > 0:
                active.hit = True
            if blocked:
                active.blocked = True
            if not active.uncertain and active.had_hitbox and active.action_id in MELEE_ACTIONS:
                source_move = active.move
            if changed or restarted:
                # 只有自然回到待机/落地等状态才确认空挥；取消、受击和终局都不猜测。
                whiffs += self._finish_attack(allow_whiff=contiguous and not terminal and 0 <= action <= 10)

        if is_attack_action(action) and (changed or restarted):
            move = move_label(action)
            self.active_attack = ActiveAttack(move, frame, action, has_active_hitbox(player),
                                               uncertain=not contiguous or has_projectiles or dealt > 0 or blocked)
            self.last_updates.append({"move": move, "event": "start", "value": 1.0})

        if dealt > 0:
            # 扣血统一记账，不再根据当前招式或弹幕对象推测伤害来源。
            self.last_updates.append({
                "move": "对手扣血汇总（不区分招式）",
                "event": "damage", "value": 1.0, "damage": float(dealt),
            })
        if blocked and source_move:
            self.last_updates.append({"move": source_move, "event": "block", "value": 1.0})
        if terminal:
            self._finish_attack()
        return whiffs
