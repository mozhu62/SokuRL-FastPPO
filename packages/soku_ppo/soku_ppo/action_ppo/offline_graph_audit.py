"""分别核对回放输入、静态取消边与恢复边界，不伪造缺失的实时字段。"""
from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_level.catalog import SPECS
from soku_ppo.action_level.catalog import expected_actions
from soku_ppo.action_level.state import GameState


def inspect_label(shard, position, action_id, graph, patterns):
    action = ACTION_ORDER[action_id]
    spec = SPECS[action]
    cats, values = shard["state_categorical"], shard["state_continuous"]
    source, block = map(int, cats[position, :2])
    frame = int(values[position, 6])
    sequences = patterns.get(str(source), ())
    sequence = sequences[block] if 0 <= block < len(sequences) else None
    end = bool(sequence and sequence.get("timing_available") and not sequence["loop"]
               and frame == sequence["frames"] - 1)
    # 这里只确认反汇编已经逐分支核对的 3A 地面恢复段，其他段末帧保留候选状态。
    recovery = end and source == 304 and block in (2, 6)
    rows = (*graph.by_pair.get((source, action.value), ()),
            *graph.by_pair.get((-1, action.value), ()))
    # chargedAttack 会被原生 update 在松 A 后清零，不能用“经过蓄力动画”冒充实时 flag。
    charged = None
    if source == 304 and position > 0 and not shard["action_buttons"][position - 1, 0]:
        charged = False
    elif source == 304 and block in (1, 2):
        charged = False
    if charged is not None:
        rows = tuple(e for e in rows if e["conditions"]["source_charged"] in ("ANY", charged))
    accepted = [e for e in rows if e["allowed"] and e["verification"]["status"] not in ("UNKNOWN", "CONFLICT")]
    relation = ("HAS_STATIC_CANDIDATE" if accepted else "NO_STATIC_EDGE" if not rows else
                "FORBIDDEN_CANCEL_CANDIDATE_NEEDS_BUFFER_AUDIT" if not any(e["allowed"] for e in rows) else "UNVERIFIED_STATIC_EDGE")
    target_state = GameState(action=source, skills=tuple(map(int, shard["self_skill_variants"][position])),
                             flags=4 if shard["tactical_state"][position, 6] else 0)
    expected = expected_actions(action, target_state)
    transition = None
    for t in range(position + 1, min(len(cats), position + 33)):
        if (shard["episode_id"][t] != shard["episode_id"][position]
                or not shard["transition_valid"][t - 1] or shard["terminated"][t - 1]):
            break
        if int(cats[t, 0]) in expected and cats[t, 0] != cats[t - 1, 0]:
            transition = t
            break
    before = transition - 1 if transition is not None else position
    terminal_action, terminal_block = map(int, cats[before, :2])
    terminal_sequences = patterns.get(str(terminal_action), ())
    terminal = terminal_sequences[terminal_block] if 0 <= terminal_block < len(terminal_sequences) else None
    terminal_end = bool(terminal and terminal.get("timing_available") and not terminal["loop"]
                        and int(values[before, 6]) == terminal["frames"] - 1)
    terminal_recovery = terminal_end and terminal_action == 304 and terminal_block in (2, 6)
    if recovery:
        relation = "NATIVE_RECOVERY_BOUNDARY_NOT_CANCEL"
    elif end and not accepted:
        relation = "ANIMATION_END_CANDIDATE_NOT_PROVEN_CANCEL_CONFLICT"
    if not accepted and terminal_recovery:
        relation = "NATIVE_RECOVERY_BOUNDARY_NOT_CANCEL"
    elif not accepted and terminal_end:
        relation = "ANIMATION_END_CANDIDATE_NOT_PROVEN_CANCEL_CONFLICT"
    following_facing = int(values[min(position + 1, len(values) - 1), 4])
    direction = int(5 + shard["action_horizontal"][position] * following_facing
                    - 3 * shard["action_vertical"][position])
    input_match = "COMMAND_SHAPE_NOT_RECHECKED"
    if spec.kind in ("attack", "dash_attack", "flight", "hold", "jump", "high_jump"):
        input_match = "MATCHES_EXECUTOR_DIRECTION" if direction == spec.direction else "DIFFERENT_EXECUTOR_DIRECTION"
    # 真正的 buffer、接触段、锁层级和 Gate 结论不能由相邻 action ID 代替。
    return dict(position=int(position), source_game_action=source, source_block=block,
                source_block_frame=frame, agent_action=action.value, relation=relation,
                source_charged=charged, input_direction=direction, input_match=input_match,
                actual_transition_row=transition, pre_transition_game_action=terminal_action,
                pre_transition_block=terminal_block, pre_transition_block_frame=int(values[before, 6]),
                static_edges=[e["id"] for e in accepted],
                runtime_execution_certified=False)
