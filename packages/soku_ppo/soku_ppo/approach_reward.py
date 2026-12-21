from __future__ import annotations

import math


def active_distance_change(previous, current, *, terminal: bool = False) -> float:
    """我方主动位移贡献的有符号二维距离变化：靠近为正，远离为负。"""
    if previous is None or terminal:
        return 0.0
    if (previous.gameProcessId != current.gameProcessId or
            previous.currentRound != current.currentRound or
            int(current.battleFrame) - int(previous.battleFrame) != 1 or
            not previous.inBattle or not current.inBattle or
            int(previous.matchState) != int(current.matchState)):
        return 0.0
    players = (previous.left, previous.right, current.left, current.right)
    if any(int(player.hp) <= 0 for player in players):
        return 0.0
    if int(current.left.hp) < int(previous.left.hp):
        return 0.0
    # 两个方向使用相同排除条件，不能因被打退而误记主动远离惩罚。
    if any(int(player.hitstop) > 0 or 50 <= int(player.action) < 150
           for player in (previous.left, current.left)):
        return 0.0
    points = [(float(player.positionX), float(player.positionY)) for player in players]
    if not all(math.isfinite(value) for point in points for value in point):
        return 0.0
    old_self, old_opponent, new_self, new_opponent = points
    old_distance = math.dist(old_self, old_opponent)
    new_distance = math.dist(new_self, new_opponent)
    # 固定对手上一帧位置隔离我方贡献；方向还须与实际间距变化一致，并以较小变化量封顶。
    self_contribution = old_distance - math.dist(new_self, old_opponent)
    actual_change = old_distance - new_distance
    if actual_change > 0 and self_contribution > 0:
        return min(actual_change, self_contribution)
    if actual_change < 0 and self_contribution < 0:
        return -min(-actual_change, -self_contribution)
    return 0.0


def active_approach_distance(previous, current, *, terminal: bool = False) -> float:
    """保留原接近量接口，供只需要正向接近量的调用使用。"""
    return max(0.0, active_distance_change(previous, current, terminal=terminal))
