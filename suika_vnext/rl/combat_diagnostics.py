"""只观察实际战斗帧。所有计数独立于模型、奖励、入池条件和检查点。"""
from __future__ import annotations

from collections import Counter

# 仅为分析窗口：连续飞行半秒以上，离开飞行状态后跟踪一秒，窗口重叠不重复算伤害。
LONG_FLIGHT = 30
AFTER_FLIGHT = 60


def fighter_info(obs):
    """普通子进程路径只附带高度、角色和手牌，避免传输原始 Frame/Ext。"""
    raw = getattr(obs, "raw_frame", None)
    if raw is None:
        return getattr(obs, "combat_info", (None, None, ()))
    p = raw.players[obs.side]
    return p.character, p.y, p.cards


def merge_counts(target, counts):
    for key, value in counts.items():
        if key == "longest_flight":
            target[key] = max(target.get(key, 0), value)
        elif key != "flight_rate":
            target[key] = target.get(key, 0) + value


def summary(counts):
    return {**counts, "flight_rate": round(counts.get("flight_frames", 0) /
                                           max(1, counts.get("frames", 0)), 6)}


def merge_rollouts(rows):
    totals = [{}, {}]
    for row in rows:
        for dst, src in zip(totals, row):
            merge_counts(dst, src)
    return dict(learner=summary(totals[0]), opponent=summary(totals[1]))


class CombatDiagnostics:
    """默认按席位统计；rollout 按学习者、对手归并，自博弈两边均为学习者。"""

    def __init__(self):
        self.counts = [Counter(), Counter()]
        self.reset_round()

    def reset_round(self):
        self.flight = [0, 0]
        self.after = [0, 0]

    def step(self, obs, out, *, rollout=False, learner_side=None):
        if not obs[0].active_battle or getattr(out, "voided", False):
            if any(self.flight) or any(self.after):
                self.reset_round()
            return
        if getattr(obs[0], "is_new_round", False) or getattr(obs[0], "is_new_match", False):
            self.reset_round()
        net = int(out.events[0].dealt) - int(out.events[1].dealt)
        for i in (0, 1):
            current, following = obs[i], out.obs[i]
            bucket = int(learner_side is not None and i != learner_side) if rollout else i
            counts = self.counts[bucket]
            counts["frames"] += 1
            char, height, cards = fighter_info(current)
            action = getattr(current, "action_id", None)
            next_act = getattr(following, "action_id", None)
            hp_diff = net if i == 0 else -net
            if height is not None and height > 500:
                counts["above_500_frames"] += 1
            if self.after[i]:
                counts["after_flight_frames"] += 1
                counts["after_flight_net_hp"] += hp_diff
                self.after[i] -= 1
            if action == 214:
                self.flight[i] += 1
                counts["flight_frames"] += 1
                counts["longest_flight"] = max(counts["longest_flight"], self.flight[i])
                if current.spirit > 0 and following.spirit <= 0:
                    counts["flight_exhaustions"] += 1
                if next_act != 214:
                    if self.flight[i] >= LONG_FLIGHT:
                        counts["long_flights"] += 1
                        self.after[i] = AFTER_FLIGHT
                    self.flight[i] = 0
            else:
                self.flight[i] = 0
            # 持有按不同卡号计帧；可宣言为首卡满足当前天气下的费用，不推断取消窗口。
            for slot, card in enumerate(cards):
                if 200 <= card < 300 and card not in cards[:slot]:
                    counts[f"held_{card}_frames"] += 1
            if len(cards) and 200 <= cards[0] < 300:
                first = int(cards[0])
                card_features = current.x_step.get("card")
                if card_features is not None and card_features[0, 2] > 0:
                    counts[f"ready_{first}_frames"] += 1
                # 以出招前手牌和动作入口双重确认；换卡、空按、同动作切段均不算宣言。
                if char == 9 and next_act != action and next_act in (first + 400, first + 450):
                    counts[f"cast_{first}"] += 1
            if char == 9 and action == 605:
                counts["giant_frames"] += 1
                counts["giant_net_hp"] += hp_diff
                rival = self.counts[1 - bucket] if not rollout or learner_side is not None else self.counts[0]
                rival["vs_giant_frames"] += 1
                rival["vs_giant_net_hp"] -= hp_diff
        if getattr(out, "round_done", False) or getattr(out, "match_done", False):
            self.reset_round()

    def export(self):
        return [summary(c) for c in self.counts]

    def drain(self):
        # 更新批次不等于回合边界，连飞和观察窗口必须跨批次保留。
        rows = [dict(c) for c in self.counts]
        self.counts = [Counter(), Counter()]
        return rows
