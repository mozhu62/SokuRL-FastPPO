from __future__ import annotations

import math
from collections import deque


# 只枚举计奖系数，不能把检测阈值、场地坐标等非零参数误报成已启用奖励。
REWARD_COEFFICIENTS = {
    name: name for name in (
        "attack_attempt", "melee_whiff", "attack_blocked", "guard_success", "wrong_block",
        "hit_confirm", "damage_dealt", "damage_taken", "combo_continue", "pressure",
        "graze_success", "graze_estimated", "win", "loss", "approach", "retreat", "corner_hold",
    )
}
REWARD_COEFFICIENTS["no_damage"] = "no_damage_per_frame"


def reward_coefficients(config: dict) -> dict[str, float]:
    return {name: float(config.get(key, 0.0)) for name, key in REWARD_COEFFICIENTS.items()}


def approach_only(config: dict) -> bool:
    enabled = {name for name, value in reward_coefficients(config).items() if value != 0.0}
    return enabled == {"approach"} and float(config["approach"]) > 0


def bidirectional_distance_only(config: dict) -> bool:
    enabled = {name for name, value in reward_coefficients(config).items() if value != 0.0}
    return enabled == {"approach", "retreat"} and config["approach"] > 0 and config["retreat"] > 0


def damage_only(config: dict) -> bool:
    """只使用双方扣血计分；允许单独关闭己方受伤惩罚。"""
    enabled = {name for name, value in reward_coefficients(config).items() if value != 0.0}
    return bool(enabled) and enabled <= {"damage_dealt", "damage_taken"} and config.get("damage_dealt", 0) > 0


class ApproachMetrics:
    """仅供展示的受控帧统计；不生成奖励、不修改轨迹，也不进入模型输入。"""

    NEAR_DISTANCE = 150.0
    GAME_FPS = 60.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.frames = 0
        self.distance_sum = 0.0
        self.near_frames = 0
        self.approach_frames = 0
        self.closing_distance = 0.0
        self.retreat_distance = 0.0
        self.retreat_reward = 0.0
        self.reward = 0.0
        self.minimum_distance = None
        self.trace = deque(maxlen=300)
        self._segment_open = False

    def break_segment(self) -> None:
        if self._segment_open:
            self.trace.append(None)
        self._segment_open = False

    def observe(self, previous, current, *, controlled: bool, closing: float, reward: float,
                retreat: float = 0.0, retreat_reward: float = 0.0) -> None:
        if (not controlled or previous is None or
                previous.gameProcessId != current.gameProcessId or
                previous.currentRound != current.currentRound or
                int(current.battleFrame) - int(previous.battleFrame) != 1 or
                not previous.inBattle or not current.inBattle or
                previous.matchState != current.matchState or
                any(int(player.hp) <= 0 for player in
                    (previous.left, previous.right, current.left, current.right))):
            self.break_segment()
            return
        coordinates = (float(current.left.positionX), float(current.left.positionY),
                       float(current.right.positionX), float(current.right.positionY))
        if not all(math.isfinite(value) for value in (*coordinates, closing, reward, retreat, retreat_reward)):
            self.break_segment()
            return
        distance = math.hypot(coordinates[0] - coordinates[2], coordinates[1] - coordinates[3])
        self.frames += 1
        self.distance_sum += distance
        self.near_frames += int(distance <= self.NEAR_DISTANCE)
        self.approach_frames += int(closing > 0)
        self.closing_distance += closing
        self.retreat_distance += retreat
        self.retreat_reward += retreat_reward
        self.reward += reward
        self.minimum_distance = distance if self.minimum_distance is None else min(self.minimum_distance, distance)
        # 约每 0.2 游戏秒留一个点，保留中断标记；不把逐帧数组复制到 GUI 或模型包。
        if not self._segment_open or self.frames % 12 == 0:
            self.trace.append(distance)
        self._segment_open = True

    def summary(self) -> dict:
        seconds = self.frames / self.GAME_FPS
        return {
            "schema_version": 2,
            "controlled_frames": self.frames,
            "game_seconds": seconds,
            "mean_distance": self.distance_sum / self.frames if self.frames else None,
            "minimum_distance": self.minimum_distance,
            "near_distance": self.NEAR_DISTANCE,
            "near_ratio": self.near_frames / self.frames if self.frames else None,
            "approach_ratio": self.approach_frames / self.frames if self.frames else None,
            "closing_distance": self.closing_distance,
            "retreat_distance": self.retreat_distance,
            "net_closing_per_second": (self.closing_distance - self.retreat_distance) / seconds if seconds else None,
            "approach_per_second": self.closing_distance / seconds if seconds else None,
            "approach_reward": self.reward,
            "retreat_reward": self.retreat_reward,
            "distance_reward": self.reward + self.retreat_reward,
            "reward_per_second": self.reward / seconds if seconds else None,
        }

    def snapshot(self) -> dict:
        return {**self.summary(), "distance_trace": list(self.trace)}


def policy_update_description(status: dict) -> tuple[str, str]:
    if status.get("evaluation"):
        return "固定策略评估：不会更新模型", "当前奖励仅用于观测，不进行 PPO 优化。"
    config = status.get("ppo_config") or {}
    updates = int(status.get("updates", 0))
    warmup_until = max(int(config.get("critic_only_updates", 0)),
                       int(status.get("critic_warmup_until", 0)))
    if updates < warmup_until:
        next_phase = "只训练价值头（Critic），不改变选招策略"
    elif updates < int(config.get("freeze_encoder_updates", 0)):
        next_phase = "训练策略、记忆和价值头，前端编码层仍冻结"
    else:
        next_phase = "训练策略、记忆、价值头及前端编码层"
    latest = (status.get("dashboard") or {}).get("latest_update") or {}
    if not latest or int(latest.get("policy_version", -1)) != int(status.get("policy_version", 0)):
        recent = "当前版本没有对应更新记录，不能确认策略参数是否变化"
    elif latest.get("critic_only") or latest.get("value_only_batch"):
        recent = "最近更新：仅价值头，选招策略没有更新"
    elif "policy_parameter_delta_l2" not in latest:
        recent = "最近更新缺少参数变化记录，不能确认策略是否变化"
    elif float(latest["policy_parameter_delta_l2"]) > 0:
        recent = f"最近更新：策略参数已改变，变化 L2 = {latest['policy_parameter_delta_l2']:.6f}"
    else:
        recent = "最近更新：未检测到策略参数变化"
    prefix = "本次计划" if status.get("update_in_progress") else "下次计划"
    return recent, f"{prefix}第 {updates + 1} 次更新：{next_phase}；参数变化不代表表现已经变好。"
