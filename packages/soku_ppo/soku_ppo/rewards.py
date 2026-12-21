from __future__ import annotations

import math

from .move_tracking import SuikaMoveTracker
from .graze_estimation import GrazeEstimator
from .movement_state import FRAME_FLAG_GRAZE, movement_state
from .approach_reward import active_distance_change
from .wrong_block_reward import wrong_block_started
from .combat_rewards import pressure_spirit_loss, continued_hits


class RewardEngine:
    graze_reward_available = False

    def __init__(self, config: dict, data_config: dict) -> None:
        self.config = dict(config)
        self.moves = SuikaMoveTracker(data_config)
        self.graze = GrazeEstimator(config)
        self.frames_since_damage = 0
        self.last_events: dict[str, float] = {}
        self.last_move_updates: list[dict] = []

    def reset(self) -> None:
        self.moves.reset()
        self.graze.reset()
        self.frames_since_damage = 0
        self.last_events = {}
        self.last_move_updates = []

    def interrupt(self) -> None:
        self.moves.reset()
        self.graze.interrupt()

    def between(self, previous, current, outcome: str | None = None) -> dict[str, float]:
        cfg = self.config
        self.last_move_updates = []
        graze = self.graze.between(previous, current, terminal=outcome is not None)
        events = {
            "attack_attempt": 0.0,
            "melee_whiff": 0.0,
            "attack_blocked": 0.0,
            "guard_success": 0.0,
            "wrong_block": 0.0,
            "pressure": 0.0,
            "pressure_spirit_loss": 0.0,
            "hit_confirm": 0.0,
            "damage_dealt": 0.0,
            "damage_ticks": 0.0,
            "damage_taken": 0.0,
            "combo_continue": 0.0,
            "graze_success": 0.0,
            "graze_state_entries": 0.0,
            "graze_estimated": float(graze["awarded"]),
            "graze_estimated_contacts": float(graze["contacts"]),
            "graze_estimated_suppressed": float(graze["suppressed"]),
            "flying_frames": 0.0,
            "no_damage_frames": 0.0,
            "win": 0.0,
            "loss": 0.0,
            "approach": 0.0,
            "retreat": 0.0,
        }
        parts = {
            "pressure": 0.0,
            "attack_attempt": 0.0,
            "melee_whiff": 0.0,
            "attack_blocked": 0.0,
            "guard_success": 0.0,
            "wrong_block": 0.0,
            "hit_confirm": 0.0,
            "damage_dealt": 0.0,
            "damage_taken": 0.0,
            "combo_continue": 0.0,
            "graze_success": 0.0,
            "graze_estimated": graze["awarded"] * self.graze.config["graze_estimated"],
            "no_damage": 0.0,
            "win": 0.0,
            "loss": 0.0,
            "approach": 0.0,
            "retreat": 0.0,
            "corner_hold": 0.0,
        }
        if previous is not None:
            same_round = (previous.gameProcessId == current.gameProcessId and
                          previous.currentRound == current.currentRound and
                          current.battleFrame > previous.battleFrame and
                          bool(previous.inBattle) and bool(current.inBattle))
            if same_round:
                if wrong_block_started(previous.left, current.left):
                    events["wrong_block"] = 1.0
                    parts["wrong_block"] = -cfg.get("wrong_block", 0.0)
                # 只看同局前后 HP 的净扣减：体术、弹幕、削血及其他来源一律计奖。
                # 不检查攻击框、hitstop、按键或对象完整性；回血不扣分，击杀不计算负 HP 的溢出。
                dealt = max(0, int(previous.right.hp) - max(0, int(current.right.hp)))
                taken = max(0, int(previous.left.hp) - max(0, int(current.left.hp)))
                frame_delta = max(0, int(current.battleFrame) - int(previous.battleFrame))
                if frame_delta == 1:
                    spirit_loss = pressure_spirit_loss(previous.right, current.right)
                    events["pressure_spirit_loss"] = spirit_loss
                    events["pressure"] = float(spirit_loss > 0)
                    parts["pressure"] = events["pressure"] * cfg.get("pressure", 0.0)
                if frame_delta == 1 and movement_state(current.left)["flying"]:
                    events["flying_frames"] = 1.0

                previous_attack = (previous.left.inputA > 0, previous.left.inputB > 0, previous.left.inputC > 0)
                current_attack = (current.left.inputA > 0, current.left.inputB > 0, current.left.inputC > 0)
                attack_starts = sum(now and not before for before, now in zip(previous_attack, current_attack))
                events["attack_attempt"] = float(attack_starts)
                parts["attack_attempt"] = -attack_starts * cfg.get("attack_attempt", 0.0)

                blocked = bool(current.right.guardSucceed) and (
                    not bool(previous.right.guardSucceed) or
                    int(current.right.hitstop) > int(previous.right.hitstop)
                )
                if blocked:
                    parts["attack_blocked"] = cfg.get("attack_blocked", 0.0)
                    events["attack_blocked"] = 1.0

                # 实际动作自然结束后再结算，新的攻击输入不等于新的游戏招式。
                whiffs = self.moves.between(previous, current, dealt, blocked, outcome is not None)
                self.last_move_updates = list(self.moves.last_updates)
                events["melee_whiff"] = float(whiffs)
                parts["melee_whiff"] = -whiffs * cfg.get("melee_whiff", 0.0)

                guarded = bool(current.left.guardSucceed) and (
                    not bool(previous.left.guardSucceed) or
                    int(current.left.hitstop) > int(previous.left.hitstop)
                )
                if guarded:
                    parts["guard_success"] = cfg.get("guard_success", 0.0)
                    events["guard_success"] = 1.0

                graze_started = (
                    bool(int(current.left.frameFlags) & FRAME_FLAG_GRAZE) and
                    not bool(int(previous.left.frameFlags) & FRAME_FLAG_GRAZE)
                )
                if graze_started:
                    events["graze_state_entries"] = 1.0
                # 当前共享协议没有 collisionType/grazeCounter，不能把擦弹能力当作成功事件。
                # graze_success 保持零，状态入口仅做可视化统计，不发奖励。

                combo_increase = max(0, int(current.left.comboHits) - int(previous.left.comboHits))
                if dealt > 0 and combo_increase > 0:
                    parts["hit_confirm"] = combo_increase * cfg.get("hit_confirm", 0.0)
                    events["hit_confirm"] = float(combo_increase)
                if dealt > 0 or blocked:
                    self.frames_since_damage = 0
                else:
                    old_idle_frames = self.frames_since_damage
                    self.frames_since_damage += frame_delta
                    threshold = int(cfg.get("no_damage_after_frames", 0))
                    newly_penalized = max(0, self.frames_since_damage - max(old_idle_frames, threshold))
                    parts["no_damage"] = -newly_penalized * cfg.get("no_damage_per_frame", 0.0)
                    events["no_damage_frames"] = float(newly_penalized)

                parts["damage_dealt"] = dealt * cfg["damage_dealt"]
                parts["damage_taken"] = -taken * cfg["damage_taken"]
                events["damage_dealt"] = float(dealt)
                events["damage_ticks"] = float(dealt > 0)
                events["damage_taken"] = float(taken)
                if frame_delta == 1:
                    combo_hits = continued_hits(previous.left, current.left, dealt)
                    parts["combo_continue"] = combo_hits * cfg.get("combo_continue", 0.0)
                    events["combo_continue"] = float(combo_hits)
                distance_change = active_distance_change(previous, current, terminal=outcome is not None)
                approach_distance = max(0.0, distance_change)
                retreat_distance = max(0.0, -distance_change)
                events["approach"] = approach_distance
                events["retreat"] = retreat_distance
                parts["approach"] = approach_distance / cfg["movement_scale"] * cfg["approach"]
                parts["retreat"] = -retreat_distance / cfg["movement_scale"] * cfg["retreat"]
                if math.isfinite(current.left.positionX):
                    edge = min(current.left.positionX - cfg["stage_left"], cfg["stage_right"] - current.left.positionX)
                    parts["corner_hold"] = -cfg["corner_hold"] if edge < cfg["corner_width"] else 0.0
        if outcome == "win":
            parts["win"] = cfg["win"]
            events["win"] = 1.0
        elif outcome == "loss":
            parts["loss"] = -cfg["loss"]
            events["loss"] = 1.0
        if not all(math.isfinite(value) for value in parts.values()):
            raise ValueError("在线奖励出现 NaN 或 Inf，已拒绝该片段")
        self.last_events = events
        return parts

def outcome_between(previous, current) -> str | None:
    if not current.inBattle:
        return None
    if current.left.hp <= 0 and current.right.hp <= 0:
        return "draw"
    if current.right.hp <= 0:
        return "win"
    if current.left.hp <= 0:
        return "loss"
    if previous is not None and previous.inBattle and current.gameProcessId == previous.gameProcessId:
        left = current.left.score > previous.left.score
        right = current.right.score > previous.right.score
        if left and right:
            return "draw"
        if left:
            return "win"
        if right:
            return "loss"
    return None
