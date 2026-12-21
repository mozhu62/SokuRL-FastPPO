"""决策链证据：把一局里的取消、断链、伤害按决策窗口归集，供 PPO 使用。

链路不是事后的频次统计，而是同一个决策窗口内 native 回读确认过的转换。
BattleTrace 维护每个 side 的累计计数，DecisionEnvironment 在建样本时拍快照、
闭合样本时相减，得到「这个决策造成了什么」。规则与 chain_evidence.py 一致：
只有连续控制帧、由当前请求命中预期目标、并且确实发生了 GameAction 转换的攻击
转换才计为取消；自然收招、落地、受击和漏帧一律记为断链。
"""

CHAIN_KEYS = ("attack_cancels", "movement_cancels", "cancel_edges",
              "chain_breaks", "damage_dealt", "damage_received")


def window(start, end):
    """两次累计快照之间的增量；未知键按 0 处理。

    只有 None 表示"没有快照"；空字典是合法的全零快照——开局第一个决策正是这种
    情况，若把空字典当成缺失，这一段窗口的链路就会整段丢掉。
    """
    if start is None:
        return {key: 0 for key in CHAIN_KEYS}
    return {key: int(end.get(key, 0)-start.get(key, 0)) for key in CHAIN_KEYS}


def summarize(rows):
    """汇总一个 rollout 的链路证据；只读，不改变任何训练权重。"""
    totals = {key: 0 for key in CHAIN_KEYS}
    decisions = 0
    cancelled = 0
    for row in rows:
        chain = row.get("chain")
        if not chain:
            continue
        decisions += 1
        for key in CHAIN_KEYS:
            totals[key] += int(chain.get(key, 0))
        if chain.get("attack_cancels", 0) or chain.get("movement_cancels", 0):
            cancelled += 1
    cancels = totals["attack_cancels"]+totals["movement_cancels"]
    return dict(totals, decisions=decisions, decisions_with_cancel=cancelled,
                cancel_rate=cancelled/max(1, decisions),
                cancels_per_decision=cancels/max(1, decisions),
                cancel_linked_damage=totals["damage_dealt"] if cancels else 0)
