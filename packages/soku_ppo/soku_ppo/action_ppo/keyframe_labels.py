"""以真实 GameAction 转移生成 AgentAction 监督；按键只辅助时间对齐和分支辨别。"""
from collections import Counter
import numpy as np
from soku_ppo.action_level.actions import ACTION_ORDER, AgentAction as A
from soku_ppo.action_level.catalog import SPECS, expected_actions
from soku_ppo.action_level.state import GameState
from soku_ppo.action_level.shot_charge import SHOT_ACTIONS
from .offline_flight import continuous, flight_contexts, flight_control_events
from .offline_shots import shot_instances, charge_contexts, charge_labels
from soku_ppo.action_level.input_timing import activation_latency
from .keyframe_phase import previous_keys, state_at
from soku_ppo.action_level.input_phase import input_phase
from .keyframe_alignment import align_source_prerequisite
from .keyframe_events import replay_restart

SCHEMA = "reimu_game_action_keyframes_v9_explicit_charge_hold_release"
INDEX = {a: i for i, a in enumerate(ACTION_ORDER)}
IGNORE = -100


def candidate_actions(shard, t, shots):
    game = int(shard["state_categorical"][t, 0])
    if game in SHOT_ACTIONS:
        return [SHOT_ACTIONS[game][shots[t][0] == "charged"]] if t in shots else []
    if game in (302, 304):
        end = t+1
        while end < len(shard["episode_id"]) and continuous(shard, end-1, end) and shard["state_categorical"][end, 0] == game and not replay_restart(shard, end):
            end += 1
        blocks = shard["state_categorical"][t:end, 1]
        if game == 302:
            if np.any(blocks == 1):
                return [A.CHARGE_6A]
            # DLL 实际载入的普通 6A 段有 43 帧；仅完整走到该段尾才确认普通分支。
            if np.any((blocks == 0) & (shard["state_continuous"][t:end, 6] >= 42)):
                return [A.A6]
        elif np.any(blocks >= 3):
            return [A.CHARGE_3A]
        elif np.any(np.isin(blocks, (1, 2))):
            return [A.A3]
        return []
    if 150 <= game <= 158:
        return [A.AIR_GUARD if game == 158 else A.CROUCH_GUARD if game >= 154 else A.STAND_GUARD]
    state = GameState(action=int(shard["state_categorical"][t-1, 0]),
        flags=4 if shard["tactical_state"][t-1, 6] else 0,
        skills=tuple(map(int, shard["self_skill_variants"][t-1])))
    if 500 <= game < 600:
        original = state_at(shard, t-1, t)
        phase = input_phase(original)
        if phase and phase.basis == "NATIVE_GROUND_INPUT_WITH_AIR_ANIMATION":
            state = phase.state
    result = []
    for action, spec in SPECS.items():
        if spec.kind in ("wait", "guard", "keep_flight", "stop_flight", "keep_charge", "release_charge"):
            continue
        if spec.kind == "followup" and state.action not in (565, 566):
            continue
        if game not in expected_actions(action, state):
            continue
        if spec.kind == "flight":
            # 飞行的方向共享一个原生 ID，必须用已经发生的输入消除语义歧义。
            q = t-1
            direction = int(5 + shard["action_horizontal"][q] * shard["state_continuous"][t, 4]
                            - 3 * shard["action_vertical"][q])
            if direction != spec.direction:
                continue
        result.append(action)
    return result


def request_start(shard, t, action):
    """未来帧只定位监督位置，不进入网络；找不到输入证据时保留待审计事件。"""
    q, spec = t-1, SPECS[action]
    values = shard["state_continuous"]
    direction = (5 + shard["action_horizontal"] * np.r_[values[1:, 4], values[-1:, 4]]
                 - 3 * shard["action_vertical"]).astype(int)
    column = {1: 0, 2: 1, 4: 2, 8: 3}.get(spec.button)
    if column is not None:
        buttons = shard["action_buttons"][:, column]
        edges = [i for i in range(max(1, q-8), q+1)
                 if continuous(shard, i, t) and buttons[i] and not buttons[i-1]]
        if edges:
            q = edges[-1]
    if spec.motion:
        history = []
        for i in range(max(0, q-18), q+1):
            if not history or direction[i] != history[-1][0]:
                history.append((int(direction[i]), i))
        if tuple(d for d, _ in history[-len(spec.motion):]) == spec.motion:
            start = history[-len(spec.motion)][1]
            if continuous(shard, start, t):
                return start, "OBSERVED_MOTION_START"
        # D+方向和冲刺中的跳跃是原生记录中的另一种入口，不强求人类输入必须长得像宏。
        d_held = bool(shard["action_buttons"][q, 1])
        if spec.kind in ("dash", "air_dash", "high_jump") and direction[q] == spec.direction:
            if d_held or (spec.kind == "high_jump" and shard["state_categorical"][q, 0] == 200):
                return q, "OBSERVED_ALTERNATE_MOVEMENT_INPUT"
        return None, "COMMAND_START_UNRESOLVED"
    return q, "OBSERVED_PRESS_EDGE" if q < t-1 else "PRE_TRANSITION_STATE"


def extract_keyframes(shard, meta):
    if int(meta.get("action_shift", -1)) != 1:
        raise ValueError("keyframe v7 只接受 state[t] → input[t+1] 的分片")
    n = len(shard["episode_id"])
    cats, values = shard["state_categorical"], shard["state_continuous"]
    targets = np.full(n, IGNORE, np.int64)
    keyframes = np.zeros(n, bool)
    blocked = np.zeros(n, bool)
    command_occupied = np.zeros(n, bool)
    conflicts = np.zeros(n, bool)
    stats, events = Counter(), []
    shots = shot_instances(shard, stats)

    def put(q, action, keyframe=False):
        if targets[q] not in (IGNORE, INDEX[action]):
            conflicts[q] = True
        targets[q] = INDEX[action]
        keyframes[q] |= keyframe

    for t in range(1, n):
        if not continuous(shard, t-1, t):
            continue
        reset = replay_restart(shard, t)
        if cats[t, 0] == cats[t-1, 0] and not reset:
            continue
        game = int(cats[t, 0])
        row = dict(transition_row=t, source=int(cats[t-1, 0]), target=game,
                   source_block=int(cats[t-1, 1]), source_frame=int(values[t-1, 6]))
        row["event_kind"] = "GAME_ACTION_RESTART" if reset else "GAME_ACTION_CHANGE"
        events.append(row)
        candidates = candidate_actions(shard, t, shots)
        row["candidates"] = [a.value for a in candidates]
        if game >= 600:
            row["status"] = "OUT_OF_SCOPE_CARD_OR_SYSTEM"
        elif 50 <= game < 150 or 159 <= game < 180 or game in (196,):
            row["status"] = "PASSIVE_GAME_STATE"
        elif not candidates:
            row["status"] = "UNRESOLVED_VARIANT" if game in (*SHOT_ACTIONS, 302, 304) else "NATURAL_OR_UNMAPPED_TRANSITION"
        elif len(candidates) != 1:
            row["status"] = "AMBIGUOUS_AGENT_ACTION"
        else:
            action = candidates[0]
            human_start, human_basis = request_start(shard, t, action)
            latency = activation_latency(action)
            q = t-latency
            for candidate in range(t-1, max(-1, t-latency-1), -1):
                control = GameState(keys=previous_keys(shard, candidate))
                if continuous(shard, candidate, t) and candidate+activation_latency(action, control) == t:
                    q, latency = candidate, activation_latency(action, control)
                    break
            basis = "EXECUTOR_ACTIVATION_ALIGNED"
            if q >= 0 and SPECS[action].kind in ("border_escape", "dash_attack", "tech"):
                nominal = q
                def prerequisite(index):
                    source = int(cats[index, 0])
                    if SPECS[action].kind == "border_escape":
                        return 150 <= source <= 158
                    if SPECS[action].kind == "dash_attack":
                        return source == 200
                    return 70 <= source <= 89 if SPECS[action].domain == "air" else source == 98
                while q < t-1 and not prerequisite(q):
                    q += 1
                if q != nominal:
                    row.update(nominal_request_row=nominal, executor_transition_delay=q-nominal)
                    basis = "EXECUTOR_PREREQUISITE_OPENS_LATER"
            if not continuous(shard, q, t):
                q, basis = None, "INSUFFICIENT_COMMAND_PREPARATION_HISTORY"
            if q is not None:
                aligned = align_source_prerequisite(shard, t, action, q)
                if aligned != q:
                    row.update(nominal_request_row=row.get("nominal_request_row", q),
                               executor_transition_delay=aligned-row.get("nominal_request_row", q))
                    q, basis = aligned, "EXECUTOR_OBSERVED_SOURCE_PREREQUISITE"
            if q is not None and targets[q] != IGNORE and targets[q] != INDEX[action]:
                # 人类可在一帧内复用方向输入，串行 Executor 必须先完成上一条事务。
                # 保留两个语义选择并明确记录宏引入的延迟，不覆盖前一个标签。
                nominal = q
                while q < t and targets[q] != IGNORE:
                    q += 1
                if q >= t or not continuous(shard, q, t):
                    q, basis = None, "EXECUTOR_SERIALIZATION_UNREPRESENTABLE"
                else:
                    row.update(nominal_request_row=nominal, executor_transition_delay=q-nominal)
                    basis = "EXECUTOR_SERIALIZED_AFTER_PREVIOUS_REQUEST"
            row.update(request_row=q, alignment=basis, agent_action=action.value,
                       human_input_start=human_start, human_alignment=human_basis, activation_latency=latency,
                       activation_source_row=t-1)
            if q is not None:
                minimum = activation_latency(action, GameState(keys=previous_keys(shard, q)))
                row.update(minimum_input_latency=minimum, observed_activation_wait=max(0, t-q-minimum))
            if q is None:
                row["status"] = "UNRESOLVED_REQUEST_TIME"
            elif int(cats[q, 0]) >= 600 or int(cats[t-1, 0]) >= 600:
                row["status"] = "OUT_OF_SCOPE_SOURCE_CARD_OR_SYSTEM"
            elif min(values[q, 16:18]) <= 0:
                row["status"] = "TERMINAL_BOUNDARY"
            elif np.any(shard["action_buttons"][max(0, q-12):t, 4:]):
                row["status"] = "OUT_OF_SCOPE_CARD_INPUT"
            else:
                row["status"] = "LABELED_NATIVE_TRANSITION"
                put(q, action, True)
                blocked[q+1:t] = True
                command_occupied[q+1:t] = True
        stats[row["status"]] += 1
        if reset:
            stats["native_same_id_restarts"] += 1
        if row["status"] == "LABELED_NATIVE_TRANSITION" and row.get("executor_transition_delay", 0):
            stats["requests_with_explicit_executor_delay"] += 1
            stats["explicit_executor_delay_frames"] += row["executor_transition_delay"]
        if row["status"] != "LABELED_NATIVE_TRANSITION":
            blocked[max(0, t-20):t] = True

    # 连续帧仍保留，非切换帧可监督等待、走位和防御；硬直只提供历史，不强塞 WAIT 标签。
    held = {4: A.WALK_FORWARD, 5: A.WALK_BACKWARD, 1: A.CROUCH, 2: A.CROUCH}
    for q in range(n-1):
        if blocked[q] or targets[q] != IGNORE or not continuous(shard, q, q+1):
            continue
        if min(values[q, 16:18]) <= 0 or np.any(shard["action_buttons"][q, 4:]):
            continue
        game = int(cats[q, 0])
        if game != cats[q+1, 0] or replay_restart(shard, q+1):
            continue
        action = held.get(game)
        if 150 <= game <= 158:
            action = A.AIR_GUARD if game == 158 else A.CROUCH_GUARD if game >= 154 else A.STAND_GUARD
        elif game in (0, 6, 7, 8, 9, 200, 208, 209, 210, 211, 212) or 300 <= game < 600:
            action = A.WAIT
        if action is not None:
            optional, available = shard.get('state_optional_continuous'), shard.get('state_optional_mask')
            stopped = optional is not None and available is not None and available[q, 1] and optional[q, 1] > 0
            typhoon_guard = 150 <= game <= 158 and int(cats[q, 4]) == 13
            if action != A.WAIT and (stopped or typhoon_guard):
                # 动画停顿或天气切换后残留的防御姿态，不证明人类又请求了一次新动作。
                # 保留完整事件与理由；不把它们作为新的策略选择，也不修改原轨迹。
                reason = 'HELD_INPUT_DURING_HITSTOP' if stopped else 'GUARD_ANIMATION_DURING_TYPHOON'
                events.append(dict(status='OBSERVATION_ONLY_HELD_CONTROL', request_row=q,
                    transition_row=q+1, source=game, target=game, agent_action=action.value, reason=reason))
                stats['observation_only:'+reason] += 1
                continue
            put(q, action)
    for event in flight_control_events(shard, flight_contexts(shard), stats):
        q, action = event["request_row"], A(event["agent_action"])
        if event['status'].startswith('OBSERVATION_ONLY_'):
            events.append(event)
            stats['observation_only:FLIGHT_SPIRIT_EXHAUSTED'] += 1
            continue
        if targets[q] != IGNORE or command_occupied[q]:
            stats["flight_control_covered_by_existing_command"] += 1
            continue
        put(q, action, event["control_keyframe"])
        events.append(event)
        stats["LABELED_CONTINUOUS_CONTROL"] += 1
        stats["flight_control:"+event["control_kind"]] += 1
    for q, action in charge_labels(shard, shots, charge_contexts(shard), stats):
        # 持续控制覆盖同动作期间的 WAIT，不能覆盖另一条真实出招请求。
        if targets[q] in (IGNORE, INDEX[A.WAIT]):
            targets[q] = INDEX[action]
    targets[conflicts] = IGNORE
    keyframes[conflicts] = False
    stats["CONFLICTING_REQUEST_LABELS"] = int(conflicts.sum())
    return dict(targets=targets, keyframes=keyframes, events=events, stats=dict(stats),
                runtime_execution_certified=False)
