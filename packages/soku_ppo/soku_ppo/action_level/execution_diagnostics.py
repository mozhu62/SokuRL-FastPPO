"""从已记录的真实输入和动作提取故障证据；未证实的原因明确保留待查。"""
from .actions import AgentAction
from .catalog import SPECS
from .command_history import PRIORITY
from .native_rejection import diagnose_native_rejection


def diagnose_execution(record):
    if record.get("result") not in ("FAILED", "TIMEOUT"):
        return None
    action = AgentAction(record["requested_agent_action"])
    spec = SPECS[action]
    native = diagnose_native_rejection(record, spec)
    if native:
        return native
    source = record.get("source_state", {})
    parser = record.get("parser_samples", ())
    bits = record.get("command_combination_at_transition", 0)
    for sample in parser:
        bits |= sample.get("command_combination", 0)
    candidates = ["".join(map(str, motion)) + ("C" if spec.button == 8 else "B")
                  for motion in PRIORITY if spec.slot >= 0 and
                  bits & SPECS[AgentAction("".join(map(str, motion)) +
                                           ("C" if spec.button == 8 else "B"))].parser_bit]
    evidence = dict(source_frame=record.get("source_token", [None])[-1],
                    source_collision=source.get("collision"), parser_commands=candidates,
                    actual_game_action=record.get("actual_game_action"))
    sent = record.get("raw_keys_sent", ())
    directions = [r["frame"] for r in sent if r["direction"] != 5 and not r["buttons"]]
    triggers = [r["frame"] for r in sent if r["buttons"]]
    if (spec.slot >= 0 and spec.motion and record.get("command_recognized") is False and
            record.get("permission_wait_frames", 0) and directions and triggers and
            min(triggers) - min(directions) >= 15):
        evidence.update(direction_started=min(directions), attack_sent=min(triggers),
                        permission_wait_frames=record["permission_wait_frames"])
        return dict(code="COMMAND_EXPIRED_DURING_PERMISSION_WAIT", confidence="trace_confirmed",
                    reason="等待实际转移窗口时准备好的方向超出原生指令历史期限", evidence=evidence)
    if spec.motion in PRIORITY and record.get("command_recognized") and candidates:
        higher = PRIORITY[:PRIORITY.index(spec.motion)]
        if any(tuple(map(int, name[:3])) in higher for name in candidates):
            return dict(code="COMMAND_PRIORITY_COLLISION", confidence="observed_parser_conflict",
                        reason="目标指令与优先级更高的技能指令同时被识别", evidence=evidence)
    games = record.get("game_samples", ())
    if (record.get("native_buffer_planned") and source.get("flags", 0) & 4
            and ("LANDING" in record.get("input_phase_basis", "") or spec.domain == "ground")
            and any(g.get("hitstop", 0) > source.get("hitstop", 0) for g in games)):
        live_buffers = [dict(frame=p["frame"], timer=p.get("buffer_timer"),
                            keys=p.get("buffered_keys")) for p in parser if p.get("buffer_timer", 0) > 0]
        evidence["observed_native_buffers"] = live_buffers
        return dict(code="PREDICTED_LANDING_DELAYED_BY_CONTACT_HITSTOP", confidence="trace_confirmed",
            reason="新增接触停顿推迟了预期落地；原生缓存回执与预测期限必须分别核对", evidence=evidence)
    if spec.kind == "tech" and spec.domain == "air":
        grounded = [p["frame"] for p in parser if p.get("runtime_available") and p.get("airborne_mechanics") == 0]
        button = {1: 2, 4: 3, 8: 4, 2: 5}[spec.button]
        acknowledged = [p["frame"] for p in parser if len(p.get("keys", ())) > button and p["keys"][button] > 0]
        if grounded and acknowledged and min(grounded) < min(acknowledged):
            evidence.update(ground_domain_frame=min(grounded), button_ack_frame=min(acknowledged),
                            source_y=source.get("y"), source_speed_y=source.get("speed_y"))
            return dict(code="AIR_TECH_INPUT_ARRIVED_AFTER_LANDING", confidence="trace_confirmed",
                reason="受身请求时仍在空中，方向+D 回执到达前已进入地面输入域", evidence=evidence)
    if (spec.kind == "air_dash" and source.get("action") == 214
            and record.get("actual_game_action") in (202, 203)
            and record.get("actual_game_action") not in record.get("expected_game_actions", ())):
        transition = next((g for g in games if g.get("action") == record["actual_game_action"]), None)
        if transition and transition.get("facing") != source.get("facing"):
            evidence.update(source_facing=source.get("facing"), transition_facing=transition.get("facing"),
                            encoded_facing=record.get("input_facing"))
            return dict(code="FLIGHT_END_TURN_DIRECTION_MISMATCH", confidence="native_turn_and_trace_confirmed",
                reason="飞行结束阶段原生转身，空冲序列使用了转身前的方向基准", evidence=evidence)
    if (spec.kind == "flight" and record.get("actual_game_action") in (202, 203)
            and record.get("actual_game_action") != source.get("action")
            and any(p.get("movement_combination", 0) & 3 for p in parser)):
        evidence["movement_combinations"] = [p.get("movement_combination") for p in parser]
        return dict(code="FLIGHT_PREEMPTED_BY_AIR_DASH", confidence="native_priority_and_trace_confirmed",
                    reason="原生双击空冲分支先于飞行发动，不能当作普通决策覆盖", evidence=evidence)
    if spec.kind == "dash_attack" and source.get("action") == 200:
        column = {1: 2, 4: 3, 8: 4}[spec.button]
        pressed = [row["frame"] for row in parser
                   if len(row.get("keys", ())) > column and row["keys"][column] > 0]
        departed = [row["frame"] for row in games if row.get("action") == 204]
        if pressed and departed and min(departed) < min(pressed):
            evidence.update(dash_ended_frame=min(departed), attack_ack_frame=min(pressed),
                            source_keys=source.get("keys"))
            return dict(code="DASH_ENDED_BEFORE_ATTACK_ACK", confidence="trace_confirmed",
                reason="攻击键回执前已从前冲进入 204 收招；随后按键触发普通攻击", evidence=evidence)
    if (spec.kind in ("attack", "charge") and not spec.motion and
            source.get("action", 0) >= 300 and source.get("collision") in (0, 3)):
        button_index = {1: 2, 4: 3, 8: 4}.get(spec.button)
        pressed = [row["frame"] for row in parser if button_index is not None and
                   len(row.get("keys", ())) > button_index and row["keys"][button_index] > 0]
        evidence["attack_key_observed_frames"] = pressed
        evidence["contact_frames_after_request"] = [row["frame"] for row in games
            if row.get("collision") not in (None, 0, 3)]
        return dict(code="NATIVE_ATTACK_CONTACT_BOUNDARY", confidence="source_observed_callpoint_missing",
                    reason="来源帧尚无有效碰撞；预输入应核对实际触发窗口，单凭来源帧不能证明Mask错误", evidence=evidence)
    if spec.kind == "hold" and record.get("actual_game_action") in (200, 201, 202, 203):
        sent = record.get("raw_keys_sent", ())
        holes = []
        for sample in parser:
            previous = [row for row in sent if row["frame"] < sample["frame"]]
            latest = previous[-1] if previous else None
            if (latest and latest["direction"] in (4, 6) and
                    sample.get("keys") and sample["keys"][0] == 0):
                holes.append(sample["frame"])
        evidence["unexpected_neutral_frames"] = holes
        if not holes and any(p.get("movement_combination", 0) & 3 for p in parser):
            evidence["source_direction_history"] = source.get("debug", {}).get("command_buffer", ())
            return dict(code="DIRECTION_HISTORY_TRIGGERED_DASH", confidence="native_priority_and_trace_confirmed",
                reason="行走方向与旧输入拼成原生双击，未观察到方向保持中断", evidence=evidence)
        return dict(code="DIRECTION_HOLD_BECAME_DASH", confidence="dropout_observed_cause_unconfirmed",
                    reason="持续方向变成冲刺；已记录中断帧，桥接竞争等上游原因仍需对应证据", evidence=evidence)
    return dict(code="NEEDS_INVESTIGATION", confidence="unconfirmed",
                reason=record.get("failure_reason", "执行失败，待逐帧排查"), evidence=evidence)
