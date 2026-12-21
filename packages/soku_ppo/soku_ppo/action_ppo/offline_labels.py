"""从已发生的动作与输入提取监督标签；未来回读只用于标签，不进入观测。"""
from collections import Counter
from functools import lru_cache
import numpy as np
from soku_ppo.action_level.actions import ACTION_ORDER, AgentAction as A
from soku_ppo.action_level.catalog import SPECS, expected_actions
from soku_ppo.action_level.state import GameState
from soku_ppo.action_level.shot_charge import SHOT_ACTIONS


LEGACY_SCHEMA = "reimu_observed_command_labels_v1"
SCHEMA_V2 = "reimu_graph_candidate_command_labels_v2"
SCHEMA = "reimu_flight_control_command_labels_v3"
LABEL_SCHEMAS = {"observed_v1": LEGACY_SCHEMA, "graph_candidate_v2": SCHEMA_V2,
                 "flight_control_v3": SCHEMA,
                 "shot_control_v4": "reimu_native_shot_branch_control_labels_v4"}
INDEX = {a: i for i, a in enumerate(ACTION_ORDER)}
AMBIGUOUS = {302, 304, 400, 401, 410, 404, 406, 414, 416}


@lru_cache(maxsize=None)
def static_source_review(source, target, block):
    # 原生蓄力 6A/3A 分支 actionLock=100；松 A 后 chargedAttack 清零也不会解除该锁。
    # 当前非卡牌控制器没有开放这些恢复起点，不能借布尔 flag 清零把它们变成普通取消。
    if (source == 302 and block == 1) or (source == 304 and block >= 3):
        return "charged_branch_not_current_decision_point"
    from soku_ppo.action_level.graph import default_graph
    graph = default_graph()
    rows = (*graph.by_pair.get((source, target), ()), *graph.by_pair.get((-1, target), ()))
    if not rows:
        return "no_static_source_route"
    if not any(e["allowed"] for e in rows):
        return "forbidden_cancel_source"
    if not any(e["allowed"] and e["verification"]["status"] not in ("UNKNOWN", "CONFLICT") for e in rows):
        return "unverified_static_source_route"
    return ""


def extract_labels(shard, meta, *, compatibility="graph_candidate_v2"):
    if compatibility not in LABEL_SCHEMAS:
        raise ValueError("未知离线标签合同")
    reviewed = compatibility != "observed_v1"
    cats, values = shard["state_categorical"], shard["state_continuous"]
    ids, buttons = cats[:, 0], shard["action_buttons"]
    episodes, valid = shard["episode_id"], shard["transition_valid"]
    shift = int(meta["action_shift"])
    if shift != 1:
        raise ValueError("本版只支持 state[t] → input[t+1] 的 action_shift=1")
    # NPZ 原始方向是屏幕方向；语义命令按输入发生帧的朝向转换。
    facing = np.r_[values[1:, 4], values[-1:, 4]]
    directions = 5 + shard["action_horizontal"] * facing - 3 * shard["action_vertical"]
    directions = directions.astype(int)
    found, skipped = {}, Counter()
    repaired_shots = compatibility == "shot_control_v4"
    shot_rows = {}
    if repaired_shots:
        from .offline_shots import shot_instances
        shot_rows = shot_instances(shard, skipped)

    def continuous(start, end):
        return (start >= 0 and end < len(ids) and episodes[start] == episodes[end]
                and valid[start:end].all() and not shard["terminated"][start:end].any())

    def put(position, action):
        if position in found and found[position] != action:
            found[position] = None
            skipped["conflicting_label"] += 1
        elif position not in found:
            found[position] = action

    for t in range(1, len(ids)):
        if (ids[t] == ids[t-1] and t not in shot_rows) or not continuous(t-1, t):
            continue
        game, q = int(ids[t]), t-1
        if np.any(buttons[max(0, q-12):q+1, 4:]):
            skipped["card_input_near_command"] += 1
            continue
        if values[q, 16] <= 0 or values[q, 17] <= 0:
            continue
        skills = tuple(int(v) for v in shard["self_skill_variants"][q])
        airborne = bool(shard["tactical_state"][q, 6])
        source = GameState(action=int(ids[q]), flags=(1 << 2) if airborne else 0, skills=skills)
        candidates = []
        shot = repaired_shots and game in SHOT_ACTIONS
        if shot and t not in shot_rows:
            continue
        shot_target = SHOT_ACTIONS[game][int(shot_rows[t][0] == "charged")] if shot else None
        for action, spec in SPECS.items():
            if spec.kind in ("wait", "guard", "keep_charge", "release_charge", "keep_flight", "stop_flight", "followup"):
                continue
            if spec.kind == "charge" and action != shot_target:
                continue
            if shot and action != shot_target:
                continue
            if game not in expected_actions(action, source):
                continue
            if spec.button:
                column = {1: 0, 2: 1, 4: 2, 8: 3}[spec.button]
                # 从动作开始往前找真正的按下沿，避免把缓冲后转换帧当成决策起点。
                edges = [i for i in range(max(1, q-8), q+1)
                         if buttons[i, column] and not buttons[i-1, column] and continuous(i, t)]
                if not edges:
                    continue
                onset = edges[-1]
                if not shot and (game in AMBIGUOUS or action in (A.S236B, A.S236C)):
                    if onset+1 >= len(ids) or buttons[onset+1, column]:
                        skipped["charge_or_normal_ambiguous"] += 1
                        continue
                if spec.kind == "flight":
                    if directions[onset] != spec.direction:
                        continue
                if spec.kind == "skill":
                    history = []
                    for i in range(max(0, onset-18), onset+1):
                        if not history or directions[i] != history[-1][0]:
                            history.append((directions[i], i))
                    motion = tuple(d for d, _ in history[-len(spec.motion):])
                    if motion != spec.motion:
                        continue
                    start = history[-len(spec.motion)][1]
                    if not continuous(start, t) or np.any(buttons[start:onset, :4]):
                        continue
                else:
                    start = onset
            else:
                start = q
                if spec.kind == "hold" and directions[q] != spec.direction:
                    continue
                if spec.kind in ("jump", "high_jump") and directions[q] != spec.direction:
                    continue
                if spec.kind == "high_jump":
                    if 2 not in directions[max(0, q-8):q]:
                        continue
                if spec.kind in ("dash", "air_dash"):
                    hist = directions[max(0, q-10):q+1]
                    if not np.any(hist == spec.direction):
                        continue
                if spec.kind == "tech" and spec.direction != 5:
                    continue
            if spec.domain == "ground" and airborne and spec.kind not in ("jump", "high_jump"):
                continue
            if spec.domain == "air" and not airborne:
                continue
            if reviewed:
                start_airborne = bool(shard["tactical_state"][start, 6])
                start_source = GameState(action=int(ids[start]), flags=4 if start_airborne else 0,
                                        skills=tuple(map(int, shard["self_skill_variants"][start])))
                # 指令最早准备帧必须对应执行器的空地/装备合同，不能借未来落地改写当前请求。
                if ((spec.domain == "ground" and start_airborne)
                        or (spec.domain == "air" and not start_airborne)
                        or game not in expected_actions(action, start_source)):
                    skipped["command_context_changed_before_execution"] += 1
                    continue
            # A 链逐段监督，禁止将一次普攻映射成 AAAA 宏。
            required = {"5AA": 300, "5AAA": 320, "5AAAA": 321}.get(action.value)
            if required is not None and ids[start] != required:
                continue
            if 50 <= ids[start] <= 199 and spec.kind not in ("tech", "border_escape"):
                continue
            candidates.append((start, action))
        if len(candidates) == 1:
            put(*candidates[0])
        elif candidates:
            skipped["multiple_semantic_candidates"] += 1
        else:
            skipped["unmapped_game_transition"] += 1
        # 防御仅以实际防御硬直和向后输入联合标注，不能把所有后退都说成防御。
        if 150 <= game <= 158 and not np.any(buttons[q]):
            direction = int(directions[q])
            guard = A.AIR_GUARD if game == 158 and direction in (1, 4, 7) else (
                A.CROUCH_GUARD if direction == 1 and not airborne else
                A.STAND_GUARD if direction == 4 and not airborne else None)
            if guard is not None:
                put(q, guard)

    # 只标注中立松键的选择点；不监督受击等待，也不让每个保持帧成为样本。
    neutral = (directions == 5) & ~buttons.any(-1) & np.isin(ids, (0, 1, 2, 5))
    for q in np.flatnonzero(neutral & valid):
        if q > 0 and not neutral[q-1] and continuous(q, q+1) and ids[q+1] == 0:
            put(int(q), A.WAIT)
    if compatibility in ("flight_control_v3", "shot_control_v4"):
        from .offline_flight import flight_contexts, flight_labels
        for q, action in flight_labels(shard, flight_contexts(shard), skipped):
            put(q, action)
    if repaired_shots:
        from .offline_shots import charge_contexts, charge_labels
        for q, action in charge_labels(shard, shot_rows, charge_contexts(shard), skipped):
            put(q, action)
    labels = []
    for q, action in sorted(found.items()):
        if action is None:
            continue
        reason = static_source_review(int(ids[q]), action.value, int(cats[q, 1])) if reviewed else ""
        if reason:
            # 真实回放的恢复输入仍然是真实输入；只是现有 Gate 没有开放这个起点，不能混入取消监督。
            skipped[reason] += 1
            continue
        labels.append((q, INDEX[action]))
    return labels, skipped
