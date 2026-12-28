"""萃香无攻击框对象的统一判定与几何补全，采集、裁剪和推理共用。"""
from __future__ import annotations

import numpy as np

# 正数代表定时帧，负数代表事件。零保留给原始特征。
OWNER, SOURCE, OPPONENT = -1, -2, -3
RULES = {
    (801, 0): 30, (812, 0): 9, (813, 0): 40, (818, 0): 40, (818, 3): 40,
    (815, 7): OWNER, (815, 8): OWNER, (815, 9): OWNER,
    (810, 0): SOURCE, (810, 4): SOURCE, (813, 1): SOURCE,
    (818, 1): SOURCE, (855, 5): SOURCE, (823, 0): OPPONENT,
}
_TABLE = np.zeros((56, 10), dtype=np.int16)
for (_action, _seq), _value in RULES.items():
    _TABLE[_action - 800, _seq] = _value

# 旧 PAT 中同一签名的全部候选必须等价。810/855 的爆炎残帧、
# 813.0 与 813.3、818.1 与 818.4 会冲突，不能只按图像放行。
_LEGACY = {
    (812, img, 16777216, 4262926): (812, 0) for img in (334, 391, 392)
}
_LEGACY.update({
    (813, 191, 0, 0): (813, 1),
    (815, 265, 0, 0): (815, 7),
    (818, 188, 0, 0): (818, 0),
    (823, 191, 16777216, 21102606): (823, 0),
})


def object_rules(char, action, sequence, image, frame, ff, af, active, n_attack, n_hurt):
    """返回与输入对象顺序一致的规则码。已知序列即使不在白名单也绝不走旧包分支。"""
    action = np.asarray(action, dtype=np.int64)
    seq = np.full(action.shape, -1, dtype=np.int16) if sequence is None else np.asarray(sequence)
    eligible = ((np.asarray(char) == 9) & (np.asarray(active) != 0)
                & (action >= 800) & (action < 856)
                & (np.asarray(n_attack) == 0) & (np.asarray(n_hurt) == 0))
    result = np.zeros(action.shape, dtype=np.int16)
    known = eligible & (seq >= 0) & (seq < _TABLE.shape[1])
    result[known] = _TABLE[action[known] - 800, seq[known]]
    unknown = eligible & (seq < 0)
    if unknown.any():
        img = np.asarray(image, dtype=np.int64) & 0xffff
        ff, af = np.asarray(ff), np.asarray(af)
        for key, rule in _LEGACY.items():
            a, i, f, g = key
            result[unknown & (action == a) & (img == i) & (ff == f) & (af == g)] = RULES[rule]
        fr = np.asarray(frame)
        result[unknown & (action == 801) & (img == 187) & (ff == 0) & (af == 0)
               & (fr > 12) & (fr <= 30)] = RULES[801, 0]
    return result


def apply_suika_rules(char, of, sequence, raw_geo, act3, trig):
    codes = object_rules(char, of["action"], sequence, of["image"], of["frame"],
                         of["frame_flags"], of["attack_flags"], of["active"],
                         raw_geo[:, 7], of["n_hurt"])
    idx = np.flatnonzero(codes)
    if not idx.size:
        return
    rules = codes[idx]
    fr = np.asarray(of["frame"], dtype=np.int64)[idx]
    timer = rules > 0
    owner = rules == OWNER
    eta = np.where(timer, np.clip((rules - fr) / 60., 0., 2.), 0.)
    # 控制场的 1 表示确定有战术作用，不代表命中或存在攻击框。
    act3[idx, 0] = 1.
    act3[idx, 1] = timer | owner
    act3[idx, 2] = eta
    trig[idx] = 0.
    trig[idx, 0] = (~owner) & (~timer | (fr >= rules))
    trig[idx, 1] = eta
    # 既有六维独热顺序为 none / nothing / timer / owner / opponent / collision。
    kind = np.select([timer, owner, rules == OPPONENT], [2, 3, 4], default=1)
    trig[idx, 2 + kind] = 1.


def fill_unboxed_object_geometry(geo, raw_geo, oxyv, me4, face):
    """仅改无框行。物体横速先乘其朝向再转到观察者视角，自身横速已是自身坐标。"""
    idx = np.flatnonzero((geo[:, 0] == 0) & (raw_geo[:, 7] == 0))
    if not idx.size:
        return geo
    ox, oy, vx, vy = np.asarray(oxyv, dtype=np.float64)[idx].T
    mx, my, mvx, mvy = np.broadcast_to(me4, (len(geo), 4))[idx].T
    ego = np.broadcast_to(np.asarray(face).reshape(-1), (len(geo),))[idx]
    # 与有框对象共用脚底纵坐标；只有距离、接近速度和 ETA 以身体中心为参考。
    dx, dy_feet = (ox - mx) * ego, oy - my
    ddy = oy - (my + 60.)
    dist = np.hypot(dx, ddy)
    sgn = np.sign(raw_geo[idx, 5])
    vx_ego = vx * sgn * ego
    dot = dx * (vx_ego - mvx) + ddy * (vy - mvy)
    closing = np.where(sgn != 0, -dot / np.maximum(dist, 1.), 0.)
    eta = np.where(dist <= 0., 0., np.where(closing > 1., dist / np.where(closing > 1., closing, 1.), 999.))
    geo[idx, 1:3] = np.column_stack((dx, dy_feet))
    geo[idx, 3:5] = 0.
    geo[idx, 5:] = np.column_stack((dist, vx_ego, vy, closing, eta))
    return geo
