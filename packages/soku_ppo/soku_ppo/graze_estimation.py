from __future__ import annotations

import math
from dataclasses import dataclass

from .movement_state import ATTACK_FLAG_GRAZABLE, FRAME_FLAG_GRAZE


Rect = tuple[float, float, float, float]
GRAZE_DEFAULTS = {
    "graze_estimated": 0.01,
    "graze_estimate_margin": 3.0,
    "graze_estimate_max_motion": 120.0,
    "graze_estimate_cooldown_frames": 12,
    "graze_estimate_max_per_frame": 1,
    "graze_estimate_forget_frames": 6,
}


def _boxes(entity, kind: str) -> dict[int, Rect]:
    result = {}
    for index, (box, rotation) in enumerate(zip(getattr(entity, kind + "Boxes"), getattr(entity, kind + "RotationBoxes"))):
        if not int(box.valid) or int(rotation.valid):
            continue
        left, right = sorted((float(box.left), float(box.right)))
        bottom, top = sorted((float(box.bottom), float(box.top)))
        if all(math.isfinite(value) for value in (left, right, bottom, top)) and left < right and bottom < top:
            result[index] = (left, bottom, right, top)
    return result


def _gap(first: Rect, second: Rect) -> float:
    return math.hypot(max(0.0, first[0] - second[2], second[0] - first[2]),
                      max(0.0, first[1] - second[3], second[1] - first[3]))


def _overlap(first: Rect, second: Rect, margin: float) -> bool:
    return (first[0] <= second[2] + margin and first[2] >= second[0] - margin and
            first[1] <= second[3] + margin and first[3] >= second[1] - margin)


def _swept_contact(old_attack: Rect, attack: Rect, old_body: Rect, body: Rect, margin: float) -> bool:
    # 同时求两组移动矩形的接触时间区间，避免把 X/Y 在不同时刻经过误判成相交。
    enter, leave = 0.0, 1.0
    old_separation = (old_attack[0] - old_body[2] - margin, old_body[0] - old_attack[2] - margin,
                      old_attack[1] - old_body[3] - margin, old_body[1] - old_attack[3] - margin)
    separation = (attack[0] - body[2] - margin, body[0] - attack[2] - margin,
                  attack[1] - body[3] - margin, body[1] - attack[3] - margin)
    for before, after in zip(old_separation, separation):
        change = after - before
        if abs(change) < 1e-9:
            if before > 0:
                return False
            continue
        crossing = -before / change
        if change > 0:
            leave = min(leave, crossing)
        else:
            enter = max(enter, crossing)
        if enter > leave:
            return False
    return enter <= leave


@dataclass
class Projectile:
    owner: tuple[int, int]
    action: int
    block: int
    age: int
    boxes: dict[int, Rect]
    grazable: bool


@dataclass
class Lifetime:
    consumed: bool = False
    absent_frames: int = 0


class GrazeEstimator:
    """敌方可擦弹攻击框的连续帧接触代理，不声称获取了游戏原生碰撞事件。"""

    def __init__(self, config: dict) -> None:
        self.config = {**GRAZE_DEFAULTS, **config}
        self.reset()

    def reset(self) -> None:
        self.scene = None
        self.last_frame = None
        self.lifetime_frame = None
        self.projectiles: dict[int, Projectile] = {}
        self.lifetimes: dict[int, Lifetime] = {}
        self.last_award_frame = -1_000_000
        self.last_contact = None
        self.contacts: list[dict] = []
        self.status = {"reason": "等待连续战斗帧", "nearest_gap": None, "candidates": 0,
                       "contacts": 0, "awarded": 0, "suppressed": 0, "duplicates": 0}

    def interrupt(self) -> None:
        # 暂停/丢帧仅清除运动连接，不清除对象去重记录，避免恢复时重复领同一颗弹的奖励。
        self.last_frame = None
        self.projectiles = {}
        self.contacts = []
        self.status = dict(self.status, reason="轨迹中断，等待连续帧", contacts=0, awarded=0, suppressed=0)

    @staticmethod
    def _read_projectiles(player) -> tuple[dict[int, Projectile], bool]:
        count = min(max(0, int(player.objectCount)), len(player.objects))
        complete = int(player.totalObjectCount) <= count
        result = {}
        for obj in player.objects[:count]:
            address = int(obj.objectAddress)
            if not address:
                continue
            owner = (int(obj.ownerAddress), int(obj.owner2Address))
            boxes = _boxes(obj, "hit") if int(obj.frameDataAvailable) else {}
            # 归属不一致可能涉及反射/转移，不把它当作确定的敌方威胁。
            trusted_owner = bool(owner[0]) and owner[1] in (0, owner[0])
            result[address] = Projectile(owner, int(obj.action), int(obj.actionBlockId), int(obj.actionFrameCount),
                                         boxes, trusted_owner and bool(int(obj.attackFlags) & ATTACK_FLAG_GRAZABLE))
        return result, complete

    def between(self, previous, current, *, terminal: bool = False) -> dict:
        self.contacts = []
        frame = int(current.battleFrame)
        scene = (int(current.gameProcessId), int(current.currentRound))
        if scene != self.scene or (self.lifetime_frame is not None and frame < self.lifetime_frame):
            self.reset()
            self.scene = scene
        old_projectiles = self.projectiles
        projectiles, complete = self._read_projectiles(current.right)
        adjacent = bool(previous is not None and frame == int(previous.battleFrame) + 1 and
                        scene == (int(previous.gameProcessId), int(previous.currentRound)) and
                        previous.inBattle and current.inBattle)
        consecutive = adjacent and self.last_frame == int(previous.battleFrame)
        lifetime_consecutive = adjacent and self.lifetime_frame == int(previous.battleFrame)
        self.last_frame, self.projectiles = frame, projectiles
        self.lifetime_frame = frame
        # 只有连续且未截断的对象列表，才能把连续缺席解释为旧对象已结束。
        for address, lifetime in list(self.lifetimes.items()):
            if address in projectiles:
                lifetime.absent_frames = 0
            elif lifetime_consecutive and complete:
                lifetime.absent_frames += 1
                if lifetime.absent_frames >= int(self.config["graze_estimate_forget_frames"]):
                    del self.lifetimes[address]
            else:
                lifetime.absent_frames = 0
        for address in projectiles:
            self.lifetimes.setdefault(address, Lifetime())

        body = _boxes(current.left, "hurt") if int(current.left.frameDataAvailable) else {}
        candidates = {address: obj for address, obj in projectiles.items() if obj.grazable and obj.boxes}
        gaps = [_gap(box, target) for obj in candidates.values() for box in obj.boxes.values() for target in body.values()]
        status = {"reason": "未发现接触", "nearest_gap": min(gaps) if gaps else None,
                  "candidates": len(candidates), "contacts": 0, "awarded": 0, "suppressed": 0,
                  "duplicates": 0, "object_list_complete": complete, "reward_coefficient": float(self.config["graze_estimated"]),
                  "last_contact": self.last_contact, "native_event": False}
        self.status = status
        if terminal or not consecutive:
            status["reason"] = "终局不估计" if terminal else "等待连续帧（出生/消失不作为碰撞证据）"
            return status
        if not complete or int(previous.right.totalObjectCount) > int(previous.right.objectCount):
            status["reason"] = "弹幕列表被截断，本帧不估计"
            return status
        if not (int(previous.left.frameDataAvailable) and int(current.left.frameDataAvailable)):
            status["reason"] = "角色帧属性不可用"
            return status
        if not (int(previous.left.frameFlags) & int(current.left.frameFlags) & FRAME_FLAG_GRAZE):
            status["reason"] = "尚未连续两帧处于擦弹状态"
            return status
        # 受击、格挡或其他弹幕无敌状态下，不能把没有受伤的结果归因给擦弹。
        other_invulnerability = (1 << 7) | (1 << 8) | (1 << 9) | (1 << 14) | (1 << 18) | (1 << 19)
        if (int(current.left.hp) < int(previous.left.hp) or previous.left.guardSucceed or current.left.guardSucceed or
                previous.left.hitstop or current.left.hitstop or
                (int(previous.left.frameFlags) | int(current.left.frameFlags)) & other_invulnerability or
                50 <= int(previous.left.action) <= 166 or 50 <= int(current.left.action) <= 166):
            status["reason"] = "受击/防御/停顿或其他无敌，跳过归因"
            return status
        old_body = _boxes(previous.left, "hurt")
        if not body or not old_body:
            status["reason"] = "缺少非旋转受击框，不用碰撞框补造"
            return status
        if not candidates:
            status["reason"] = "没有归属可信且带非旋转攻击框的可擦弹对象"
            return status
        margin = float(self.config["graze_estimate_margin"])
        max_motion = float(self.config["graze_estimate_max_motion"])
        for address, obj in candidates.items():
            old = old_projectiles.get(address)
            if old is None or not old.grazable or old.owner != obj.owner or old.action != obj.action or old.block != obj.block or obj.age < old.age:
                continue
            lifetime = self.lifetimes[address]
            if any(_overlap(attack, target, margin) for attack in old.boxes.values() for target in old_body.values()):
                status["duplicates"] += 1
                continue
            contact = None
            for attack_id in obj.boxes.keys() & old.boxes.keys():
                for body_id in body.keys() & old_body.keys():
                    before, after = old.boxes[attack_id], obj.boxes[attack_id]
                    old_target, target = old_body[body_id], body[body_id]
                    # 只在相邻帧框尺寸不变且无大跳变时插值，排除动画换框造成的虚假扫掠。
                    pairs = ((before, after), (old_target, target))
                    if any(abs((a[2] - a[0]) - (b[2] - b[0])) > 1.0 or
                           abs((a[3] - a[1]) - (b[3] - b[1])) > 1.0 or
                           max(abs(a[i] - b[i]) for i in range(4)) > max_motion for a, b in pairs):
                        continue
                    if _swept_contact(before, after, old_target, target, margin):
                        contact = {"object_address": address, "object_action": obj.action,
                                   "battle_frame": frame, "method": "estimated_swept_boxes", "margin": margin,
                                   "self_action": int(current.left.action),
                                   "old_hit_box": before, "hit_box": after,
                                   "old_hurt_box": old_target, "hurt_box": target}
                        break
                if contact is not None:
                    break
            if contact is None:
                continue
            if lifetime.consumed:
                status["duplicates"] += 1
                continue
            lifetime.consumed = True
            self.contacts.append(contact)
        status["contacts"] = len(self.contacts)
        # 超过频率/数量预算的接触也标记已消费，不能在后续帧排队刷奖励。
        if self.contacts and frame - self.last_award_frame >= int(self.config["graze_estimate_cooldown_frames"]):
            status["awarded"] = min(len(self.contacts), int(self.config["graze_estimate_max_per_frame"]))
            self.last_award_frame = frame
        status["suppressed"] = status["contacts"] - status["awarded"]
        for index, contact in enumerate(self.contacts):
            contact["awarded"] = index < status["awarded"]
        if self.contacts:
            self.last_contact = dict(self.contacts[0])
            status["last_contact"] = self.last_contact
        if status["awarded"]:
            status["reason"] = "检测到估计擦弹接触（非原生碰撞事件）"
        elif status["contacts"]:
            status["reason"] = "估计接触已限频，本次不计奖"
        elif status["duplicates"]:
            status["reason"] = "同一对象持续接触或已计数，不重复计奖"
        else:
            status["reason"] = "未检测到可信的连续帧接触"
        return status
