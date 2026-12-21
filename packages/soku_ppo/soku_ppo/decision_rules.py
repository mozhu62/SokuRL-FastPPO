from __future__ import annotations

import math
from .macro_actions import COMMAND_BY_ID, macro_mask
from .joint_action_mask import JointActionMask
from .suika_rules import RULE_VERSION
from soku_iql.bc_core.action_space import NEUTRAL_ACTION_ID


DECISION_RULE_VERSION = 7
DECISION_DEFAULTS = {
    "filter_redundant_hitstop": False,
    "hitstop_buffer_guard_frames": 8,
}


def input_signature(player) -> tuple[int, ...]:
    def sign(value):
        return (value > 0) - (value < 0)
    return (sign(player.inputHorizontal), sign(player.inputVertical),
            *(int(getattr(player, name) > 0) for name in
              ("inputA", "inputB", "inputC", "inputD", "inputChangeCard", "inputSpellCard")))


def free_neutral(player) -> bool:
    # 只识别实际站立待机，不把出招、下蹲、防御、飞行或松键后的收招算成站桩。
    flags = int(player.frameFlags)
    return bool(int(player.frameDataAvailable) and int(player.action) == 0 and
                not player.hitstop and not player.guardSucceed and not (flags & ((1 << 2) | (1 << 11))) and
                not any(input_signature(player)) and
                all(math.isfinite(float(v)) and abs(float(v)) <= 0.1 for v in (player.speedX, player.speedY)))


def deep_hitstop(player, guard_frames: int) -> bool:
    # 协议没有完整输入缓存窗口。仅对停顿中段做保守过滤，末段、可取消与防御均保留。
    flags = int(player.frameFlags)
    return bool(int(player.frameDataAvailable) and int(player.hitstop) > guard_frames and
                not player.guardSucceed and not 150 <= int(player.action) <= 166 and
                not (flags & ((1 << 5) | (1 << 11) | (1 << 21))))


def same_frozen_pose(previous, current) -> bool:
    fields = ("action", "actionBlockId", "animationCounter", "animationSubFrame", "direction")
    return all(getattr(previous, name) == getattr(current, name) for name in fields) and all(
        math.isfinite(float(getattr(previous, name))) and math.isfinite(float(getattr(current, name))) and
        abs(float(getattr(previous, name)) - float(getattr(current, name))) <= 0.1
        for name in ("positionX", "positionY")
    )


class DecisionRules:
    def __init__(self, config: dict, action_ids: list[int]) -> None:
        self.config = {name: config.get(name, default) for name, default in DECISION_DEFAULTS.items()}
        self.action_ids = list(action_ids)
        self.macros = any(action_id >= 1000 for action_id in self.action_ids)
        self.joint_mask = None if self.macros else JointActionMask(self.action_ids)
        self.reset()

    def reset(self) -> None:
        self.idle_frames = 0
        self.last_frame = None
        self.scene = None
        self.reason = "等待连续有效战斗帧"
        self.player = None
        self.mask_reasons = {}
        self.combat = None
        self.weather = -1

    def observe(self, previous, current) -> None:
        if not current.inBattle:
            self.reset()
            return
        frame = int(current.battleFrame)
        scene = (int(current.gameProcessId), int(current.currentRound))
        adjacent = bool(previous is not None and self.scene == scene and self.last_frame == frame - 1 and
                        int(previous.battleFrame) == frame - 1 and previous.inBattle and current.inBattle)
        if free_neutral(current.left):
            stationary = adjacent and free_neutral(previous.left) and all(
                abs(float(getattr(current.left, name)) - float(getattr(previous.left, name))) <= 0.5
                for name in ("positionX", "positionY")
            )
            self.idle_frames = self.idle_frames + 1 if stationary else 1
            self.reason = "可自由行动，连续中立待机"
        else:
            self.idle_frames = 0
            self.reason = "非中立待机，保留动作0"
        self.last_frame, self.scene = frame, scene
        self.player = current.left
        evidence = getattr(current, "combat", None)
        self.combat = evidence.players[0] if evidence is not None and evidence.available else None
        self.weather = int(current.activeWeather)

    @property
    def idle_limited(self) -> bool:
        # 保留旧监控字段兼容性；中立输入始终允许，不再按站立时长屏蔽。
        return False

    def action_mask(self) -> list[bool]:
        if self.macros:
            if self.player is None:
                return [action_id == NEUTRAL_ACTION_ID for action_id in self.action_ids]
            mask, self.mask_reasons = macro_mask(self.action_ids, self.player, self.combat, self.weather)
        else:
            mask, self.mask_reasons = self.joint_mask.build(self.player, self.combat, self.weather)
        if not any(mask):
            mask[self.action_ids.index(NEUTRAL_ACTION_ID)] = True
        return mask

    def snapshot(self) -> dict:
        return {"idle_frames": self.idle_frames, "idle_limited": self.idle_limited,
                "cancel_rule_version": RULE_VERSION,
                "resource_evidence_available": self.combat is not None,
                "reason": self.reason,
                "masked_commands": {str(key): reason for key, reason in self.mask_reasons.items()},
                **self.config}
