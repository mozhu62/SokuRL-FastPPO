"""防御削灵与连击事件，只处理同局连续帧。"""
import math


def pressure_spirit_loss(previous, current):
    """与 IQL tactical_state 相同：前后任一帧处于防御，且灵力下降。"""
    guarding = any(bool(player.frameDataAvailable) and bool(int(player.frameFlags) & (1 << 11))
                   for player in (previous, current))
    before, after = float(previous.currentSpirit), float(current.currentSpirit)
    if not guarding or not all(math.isfinite(value) and value >= 0 for value in (before, after)):
        return 0.0
    return max(0.0, before - after)


def continued_hits(previous, current, damage):
    if damage <= 0:
        return 0
    # 0→3 是三段命中，其中只有后两击属于连击；计数保持或归零不重复给奖。
    return max(0, int(current.comboHits) - max(1, int(previous.comboHits)))
