from __future__ import annotations

import math


GEOMETRY_SUMMARY_FEATURES = (
    "opponent_projectile_attack_active",
)


COMBAT_GEOMETRY_FEATURES = GEOMETRY_SUMMARY_FEATURES


def _rect(box) -> tuple[float, float, float, float] | None:
    if not int(box.valid):
        return None
    left, right = sorted((float(box.left), float(box.right)))
    bottom, top = sorted((float(box.bottom), float(box.top)))
    if not all(math.isfinite(value) for value in (left, bottom, right, top)):
        return None
    return left, bottom, right, top


def _unrotated_rectangles(boxes, rotations) -> list[tuple[float, float, float, float]]:
    # RotationBox 是普通框的旋转辅助数据，不是第二组独立攻击矩形。
    return [rect for box, rotation in zip(boxes, rotations)
            if not int(rotation.valid) and (rect := _rect(box)) is not None]


def _attack_rectangles(entity) -> list[tuple[float, float, float, float]]:
    return _unrotated_rectangles(entity.hitBoxes, entity.hitRotationBoxes)


def combat_geometry_features(opponent) -> tuple[float, ...]:
    # 仅保留敌方弹幕存在性；不再计算角色攻击框、框间隔或框重叠输入。
    count = min(int(opponent.objectCount), len(opponent.objects))
    active = any(
        bool(opponent.objects[index].frameDataAvailable) and bool(_attack_rectangles(opponent.objects[index]))
        for index in range(count)
    )
    return (float(active),)


def has_active_hitbox(player) -> bool:
    return any(int(box.valid) for box in player.hitBoxes)
