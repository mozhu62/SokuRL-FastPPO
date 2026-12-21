"""离线输入阶段证据；重建值只用于标签审计，不添加到策略观测。"""
from functools import lru_cache
import json
from pathlib import Path
from soku_ppo.action_level.state import GameState, InputDebug
from soku_ppo.action_level.input_phase import _flags
from soku_ppo.action_level.landing_phase import pose_at


@lru_cache(maxsize=1)
def patterns():
    path = Path(__file__).resolve().parents[2] / "research/reimu_loaded_recovery_patterns.json"
    return json.loads(path.read_text(encoding="utf-8"))["patterns"]


def previous_keys(raw, q):
    if q <= 0 or raw["episode_id"][q] != raw["episode_id"][q-1] or not raw["transition_valid"][q-1]:
        return ()
    a, d, b, c = map(int, raw["action_buttons"][q-1, :4])
    return (int(raw["action_horizontal"][q-1]), int(raw["action_vertical"][q-1]), a, b, c, d)


def state_at(raw, q, transition=None):
    cats, values = raw["state_categorical"], raw["state_continuous"]
    action, block = map(int, cats[q, :2])
    sequences = patterns().get(str(action), ())
    loaded = tuple((r["sequence"], r["move_lock"], r["action_lock"], r["loop"],
                    tuple((p["duration"], p["flags"]) for p in r["poses"])) for r in sequences)
    current = next((r for r in loaded if r[0] == block), None)
    flags = _flags(current[4], int(values[q, 6]), current[3]) if current else None
    ground = None
    if not raw["tactical_state"][q, 6]:
        ground = float(values[q, 1])
    elif transition is not None and not raw["tactical_state"][transition, 6]:
        # 已记录的实际落地高度仅是标签证据，绝不写回 q 帧的模型输入。
        ground = float(values[transition, 1])
    elif (transition is not None and int(cats[transition, 0]) in (6, 7, 8, 208, 209, 210, 211, 212)
          and int(values[transition, 6]) == 0):
        # 起跳动作刚建立的快照尚未推进位置，其原生地面入口提供本次起跳的地面高度。
        ground = float(values[transition, 1])
    gp, counter_known = [0]*5, False
    if action in (502, 503, 507, 508) and block == 3:
        end = q+1
        while end < len(cats) and tuple(cats[end, :2]) == (action, block):
            end += 1
        if end < len(cats) and tuple(cats[end, :2]) == (action, 4):
            final = int(values[end-1, 6])
            offset = 2 if action in (507, 508) else 1
            if final > 0 and final % 10 == 0 and final//10 >= offset:
                gp[3], counter_known = final//10-offset, True
    optional, mask = raw.get("state_optional_continuous"), raw.get("state_optional_mask")
    hitstop = int(optional[q, 1]) if optional is not None and mask[q, 1] else 0
    gravity = None
    if (q >= 2 and tuple(cats[q, :2]) == tuple(cats[q-1, :2]) == tuple(cats[q-2, :2])
            and raw["episode_id"][q] == raw["episode_id"][q-2]
            and raw["transition_valid"][q-2:q].all()):
        delta, previous_delta = float(values[q-1, 3]-values[q, 3]), float(values[q-2, 3]-values[q-1, 3])
        if 0 <= delta <= 5 and abs(delta-previous_delta) < .0001:
            gravity = delta
    return GameState(frame=q, round=int(raw["episode_id"][q]), in_battle=True, character=0,
        action=action, action_block=block, action_frame=int(values[q, 6]),
        pose=pose_at(current[4], int(values[q, 6])) if current else 0, offline_evidence=True,
        flags=flags if flags is not None else (4 if raw["tactical_state"][q, 6] else 0),
        flags_valid=flags is not None, combat_valid=current is not None,
        move_lock=current[1] if current else -1, action_lock=current[2] if current else -1,
        x=float(values[q, 0]), y=float(values[q, 1]), speed_y=float(values[q, 3]),
        facing=int(values[q, 4]), spirit=int(values[q, 5]), hp=int(values[q, 16]), hitstop=hitstop,
        weather=int(cats[q, 4]),
        skills=tuple(map(int, raw["self_skill_variants"][q])), loaded_sequences=loaded, ground_height=ground,
        keys=previous_keys(raw, q),
        gravity_y=gravity,
        pattern_locks=tuple((int(a), r[0]["move_lock"], r[0]["action_lock"]) for a, r in patterns().items() if r),
        debug=InputDebug(runtime_available=counter_known, gp_short=tuple(gp)))
