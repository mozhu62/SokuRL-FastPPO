"""补足原生输入阶段的来源关系；收招/落地通过 phase view，绝不改成攻击取消边。"""
from copy import deepcopy
from .input_phase import EXE_SHA256, RULE_VERSION, RECOVERY
from .catalog import SPECS
from .actions import AgentAction
from .landing_phase import SHOT_LANDING_BLOCKS
from .agent_actions import MANIFEST_HASH, ACTION_ORDER
from .shot_charge import CONTROL_SEMANTICS


def upgrade_phase_graph(data):
    if (data.get("input_phase_rules") == RULE_VERSION
            and data.get("training_contract", {}).get("control_semantics") == CONTROL_SEMANTICS):
        return data
    reference = "native_input_phase_20261017"
    data["sources"]["native_buffer_receipt_lifetime_20261018"] = dict(
        kind="native_code_and_live_buffer_evidence", executable_sha256=EXE_SHA256,
        path="research/native_buffer_dispatch_20261018.asm", addresses=["0x46D715", "0x46D770", "0x463D4F"],
        evidence="outputs/action_level/bc_godai_live_v18_20261018/landing_new_hitstop_buffer_live.json",
        claim="实机确认 timer>0 时 Gate 保持关闭，实际清除后才判过期；新增停顿使预计落地未兑现的请求仍失败记录")
    data["sources"]["native_flight_end_turn_orientation_20261018"] = dict(
        kind="native_code_and_live_executor_evidence", executable_sha256=EXE_SHA256,
        path="research/native_reimu_flight.asm", addresses=["0x4939AF", "0x493A3A"],
        evidence="outputs/action_level/bc_godai_live_v17_20261018/flight_turn_airdash_fixed_final.json",
        claim="飞行结束段向对手转身后再读取相对方向；技能解析保留独立旧朝向基准，穿身后空冲已实测")
    data["sources"]["native_hold_direction_history_20261018"] = dict(
        kind="native_code_and_live_executor_evidence", executable_sha256=EXE_SHA256,
        path="research/native_movement_history_20261018.asm", addresses=["0x487020", "0x46CECA"],
        evidence="outputs/action_level/bc_godai_live_v16_20261018/walk_history_fixed_v2.json",
        claim="行走前仅在原生双击歧义存在时隔离输入历史；地面与落地边界分别实测，不改变策略选择")
    data["sources"]["native_direction_ack_and_flight_history_20261018"] = dict(
        kind="native_code_and_live_executor_evidence", executable_sha256=EXE_SHA256,
        path="research/native_movement_history_20261018.asm",
        addresses=["0x487020", "0x46CECA", "0x4AE78E", "0x4AE7B4", "0x4926FE"],
        evidence="outputs/action_level/bc_godai_live_v15_20261018/diagnosis.json",
        claim="冲刺攻击前确认前方向；水平飞行存在双击歧义时隔离原生输入历史，不改变动作选择")
    data["sources"]["native_released_flight_touchdown_20261018"] = dict(
        kind="native_code_and_live_executor_evidence", executable_sha256=EXE_SHA256,
        path="research/native_reimu_flight.asm", addresses=["0x493991", "0x493B03", "0x493B4F"],
        evidence="outputs/action_level/live_control_review_20261018/touchdown_production_fixed.json",
        claim="松 D 后结束段接地再高跳；仅覆盖已对准的垂直下降一帧位移，实机一次通过，不构成全图证书")
    data["sources"][reference] = dict(kind="local_native_disassembly", executable_sha256=EXE_SHA256,
        path="research/native_input_boundaries_20261017.asm",
        addresses=["0x46DF77", "0x46DFAE", "0x4AE670", "0x487900", "0x48A380", "0x48A560"],
        claim="update 先于输入；动作锁、当前取消标志及接触仍在运行时检查；未作实机证书")
    additions = []
    data["sources"]["native_mask_relaxation_300"] = dict(kind="native_code_and_recorded_replay_evidence",
        executable_sha256=EXE_SHA256, path="research/native_mask_relaxation_300.asm",
        addresses=["0x496634", "0x497A0F", "0x49ED38", "0x49CB4B", "0x497A66", "0x487EA0"],
        claim="300 份已录制 REP 核验：计数推进、输入前速度与当前位置落地检查；不使用额外低空余量")
    replay_reference = "native_replay_mask_cases_20261018"
    data["sources"][replay_reference] = dict(kind="native_code_and_synchronous_replay_evidence",
        executable_sha256=EXE_SHA256, path="research/native_replay_mask_cases_20261018.asm",
        addresses=["0x498D53", "0x4992EA", "0x4B0CA2", "0x48A5DB"],
        replay="1041358", claim="原生循环恢复及碰撞 7 派生证据；不宣称全量 Mask 已通过")
    data["sources"]["native_flight_release_restart_v5"] = dict(kind="local_native_disassembly",
        executable_sha256=EXE_SHA256, path="research/native_flight_release_restart_v5.asm",
        addresses=["0x48A380", "0x48A470", "0x48A560", "0x493953"],
        claim="44/66 与方向+D 分别进入 203/202 与 214；结束段按原生条件重启；松键与退出分开观察")
    for edge in list(data["edges"]):
        kind = edge["conditions"]["cancel_type"]
        source = edge["source_game_actions"]
        if edge["target"] == "STOP_FLY" and kind == "flight_control":
            for action in ACTION_ORDER:
                if action.value.startswith("STOP_FLY_"):
                    copy = deepcopy(edge)
                    copy.update(id="FLIGHT_CONTROL->"+action.value, target=action.value)
                    copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
                    copy["source_reference"] = [reference]
                    additions.append(copy)
        if 0 in source and kind == "free_ground" and edge["allowed"]:
            copy = deepcopy(edge)
            copy.update(id="NATIVE_GROUND_MOVEMENT->"+edge["target"]+":ground_control", source="NATIVE_GROUND_MOVEMENT",
                        source_game_actions=[6, 7, 8, 9, 202, 203, 208, 209, 210, 211, 212, 214])
            copy["conditions"].update(cancel_type="ground_control", grounded=True, airborne=False,
                cancellable=True, target_lock=False, contact="ANY")
            copy["source_reference"] = [reference]
            copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
            additions.append(copy)
            copy = deepcopy(edge)
            copy.update(id="LANDING_CONTROL->"+edge["target"]+":free_ground", source="LANDING_CONTROL", source_game_actions=[10])
            copy["source_reference"] = [reference]
            copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
            additions.append(copy)
        if 9 in source and kind == "free_air" and edge["allowed"]:
            spec = SPECS[AgentAction(edge["target"])]
            if spec.kind in ("guard", "tech", "border_escape", "wait"):
                continue
            copy = deepcopy(edge)
            copy.update(id="AIR_MOVEMENT_CONTROL->"+edge["target"]+":air_control", source="AIR_MOVEMENT_CONTROL",
                        source_game_actions=[202, 203, 214, *range(220, 227)])
            copy["conditions"].update(cancel_type="air_control", cancellable=True,
                target_lock=spec.kind in ("attack", "charge", "skill"), contact="ANY")
            copy["source_reference"] = [reference]
            copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
            additions.append(copy)
            if spec.kind == "flight":
                for mode, cancel in (("RESTART", "flight_restart"), ("STEERING", "flight_steering")):
                    copy = deepcopy(edge)
                    copy.update(id=f"FLIGHT_{mode}->"+edge["target"], source="FLIGHT_"+mode, source_game_actions=[214])
                    copy["conditions"].update(cancel_type=cancel, cancellable=mode == "RESTART",
                        highJumpCancellable=False, target_lock=mode == "RESTART", contact="ANY")
                    copy["source_reference"] = [reference]
                    copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
                    copy["notes"] = "48A560 重新发动检查原生锁与移动次数；持续转向只提交方向意图，两者在运行时区分。"
                    additions.append(copy)
            if spec.kind in ("attack", "charge"):
                copy = deepcopy(edge)
                copy.update(id="NATIVE_AIR_NORMAL->"+edge["target"]+":normal_cancel", source="NATIVE_AIR_NORMAL",
                            source_game_actions=[306, 307, 308, 309])
                copy["conditions"].update(cancel_type="normal_cancel", cancellable=True,
                    target_lock=True, contact="HIT_OR_BLOCK")
                copy["source_reference"] = [reference]
                copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
                additions.append(copy)
        if 0 in source and kind == "free_ground" and edge["allowed"]:
            spec = SPECS[AgentAction(edge["target"])]
            if spec.kind in ("attack", "charge", "skill") and edge["target"] not in ("5AA", "5AAA", "5AAAA"):
                copy = deepcopy(edge)
                copy.update(id="DASH_RECOVERY->"+edge["target"]+":dash_command", source="DASH_RECOVERY", source_game_actions=[204, 215])
                copy["conditions"].update(cancel_type="dash_command", cancellable=True, target_lock=True, contact="ANY")
                copy["source_reference"] = [reference]
                copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
                additions.append(copy)
                for game, block in SHOT_LANDING_BLOCKS.items():
                    copy = deepcopy(edge)
                    copy.update(id=f"AIR_SHOT_LANDING_{game}->"+edge["target"]+":landing_command",
                                source="AIR_SHOT_LANDING", source_game_actions=[game])
                    copy["conditions"].update(grounded=True, airborne=False, source_action_block=block,
                        cancel_type="landing_command", cancellable=True, target_lock=True,
                        contact="ANY" if spec.slot >= 0 else "HIT_OR_BLOCK")
                    copy["source_reference"] = [reference]
                    copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
                    additions.append(copy)
            if spec.kind == "skill" or spec.kind == "charge" and spec.slot >= 0:
                copy = deepcopy(edge)
                copy.update(id="FORWARD_DASH_SKILL->"+edge["target"]+":dash_command", source="FORWARD_DASH_SKILL", source_game_actions=[200, 223])
                copy["conditions"].update(cancel_type="dash_command", cancellable=True, target_lock=True, contact="ANY")
                copy["source_reference"] = [reference]
                copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
                additions.append(copy)
            if edge["target"] == "DASH_BACK":
                copy = deepcopy(edge)
                sources = sorted({a for row in data["edges"] for a in row["source_game_actions"] if 300 <= a < 600})
                copy.update(id="NATIVE_MOVEMENT->DASH_BACK:movement_cancel", source="NATIVE_MOVEMENT", source_game_actions=sources)
                copy["conditions"].update(grounded=True, airborne=False, cancel_type="movement_cancel",
                    contact="HIT_OR_BLOCK", cancellable=False, highJumpCancellable=True, target_lock=False)
                copy["source_reference"] = [reference]
                copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
                additions.append(copy)
            if spec.kind == "high_jump":
                copy = deepcopy(edge)
                sources = sorted({a for row in data["edges"] for a in row["source_game_actions"] if 300 <= a < 600})
                copy.update(id="NATIVE_GROUND_INPUT->"+edge["target"]+":movement_cancel", source="NATIVE_GROUND_INPUT", source_game_actions=sources)
                copy["conditions"].update(grounded=True, airborne=False, cancel_type="movement_cancel",
                    contact="ANY", cancellable=False, highJumpCancellable=True, target_lock=False)
                copy["source_reference"] = [reference]
                copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
                additions.append(copy)
            if edge["target"] == "4A":
                copy = deepcopy(edge)
                copy.update(id="NATIVE_REPEAT_4A->4A:repeat_4a", source="NATIVE_REPEAT_4A", source_game_actions=[330])
                copy["conditions"].update(grounded=True, airborne=False, cancel_type="repeat_4a",
                    contact="HIT_OR_BLOCK", cancellable=True, target_lock=False)
                copy["source_reference"] = [reference]
                copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
                copy["notes"] = "4B057B..4B0588：相同 4A 可越过目标 moveLock 比较，仍须当前接触与取消标志。"
                additions.append(copy)
        if 0 in source and edge["target"] == "214C" and kind == "free_ground":
            copy = deepcopy(edge)
            copy.update(id="DASH_CONTROL->214C:dash_command", source="DASH_CONTROL", source_game_actions=[200])
            copy["conditions"].update(cancel_type="dash_command", cancellable=True, target_lock=True, contact="ANY")
            copy["source_reference"] = [reference]
            copy["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
            additions.append(copy)
        if kind == "movement_cancel" and ((source == [502] and edge["target"] == "AIR_DASH_FORWARD")
                or (source == [507] and edge["target"] == "FLY_6")):
            edge["conditions"].update(contact="HIT_OR_BLOCK")
            edge["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
            edge["source_reference"] = list(dict.fromkeys([*edge["source_reference"], reference]))
            note = "原生空中移动检查 actionLock、highJumpCancellable 及当前 contact；不是全局技能移动放行。"
            if note not in edge["notes"]:
                edge["notes"] = (edge["notes"]+" "+note).strip()
        if kind == "movement_cancel" and source in ([530], [531]) and edge["target"].startswith("HIGH_JUMP_"):
            # 地面高跳入口 0x487900 不检查接触；调用方检查实时高跳取消位及锁层级。
            edge["conditions"].update(contact="ANY", target_lock=False, highJumpCancellable=True)
            edge["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
            edge["source_reference"] = list(dict.fromkeys([*edge["source_reference"], reference]))
        if kind == "movement_cancel" and edge["allowed"] and all(300 <= a < 600 for a in source):
            target = SPECS[AgentAction(edge["target"])]
            if target.kind in ("high_jump", "air_dash", "flight"):
                # 共用原生移动入口；精确可用性仍由当前段 flag、锁、接触和移动次数限制。
                edge["conditions"].update(contact="ANY" if target.kind == "high_jump" else "HIT_OR_BLOCK",
                                          target_lock=False, highJumpCancellable=True)
                if edge["verification"]["status"] == "UNKNOWN":
                    edge["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
                edge["source_reference"] = list(dict.fromkeys([*edge["source_reference"], reference]))
        if kind == "weather_skill" and edge["allowed"]:
            # 4AED38..4AED57：苍天未使用槽可绕过 actionLock；这一分支不检查接触。
            edge["conditions"].update(contact="ANY", target_lock=False)
            if edge["verification"]["status"] == "UNKNOWN":
                edge["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[])
            edge["source_reference"] = list(dict.fromkeys([*edge["source_reference"], reference]))
        target_spec = SPECS[AgentAction(edge["target"])]
        if (edge["allowed"] and all(300 <= a < 600 for a in source)
                and (kind in ("normal", "normal_cancel", "repeat_4a") or
                     kind == "movement_cancel" and target_spec.kind in ("air_dash", "flight"))):
            # 4B0CA2 / 48A5DB 的原生检查排除 0/3，碰撞 7 也可派生；不能缩成仅 1/2。
            edge["conditions"]["contact"] = "NATIVE_ATTACK_CONTACT"
            edge["source_reference"] = list(dict.fromkeys([*edge["source_reference"], replay_reference]))
        if edge["target"] in ("CHARGE_6A", "CHARGE_3A") and edge["verification"]["status"] == "CONFLICT":
            evidence = edge["verification"].get("evidence", [])
            targets = SPECS[AgentAction(edge["target"])].game_actions
            if len(evidence) >= 3 and all(e.get("measurement", {}).get("game_action_matched") and
                    e["measurement"].get("actual_game_action") in targets for e in evidence):
                # 旧自动蓄满验证失败不能否定已成功进入招式；新合同把保持/释放另行决策。
                edge["legacy_charge_completion_verification"] = deepcopy(edge["verification"])
                edge["verification"] = dict(status="SOURCED_UNVERIFIED", evidence=[],
                    entry_transition_samples=len(evidence), charge_completion_certified=False)
                edge["notes"] = "旧自动蓄满冲突完整存档；三个样本均已进入目标动作。当前只验证蓄力开始，保持/释放另外决策。"
                edge["source_reference"] = list(dict.fromkeys([*edge["source_reference"], reference]))
    ids = {e["id"] for e in data["edges"]}
    data["edges"].extend(e for e in additions if e["id"] not in ids)
    # 版本升级时修订已生成的同名边，而非让旧来源集合继续覆盖新规则。
    replacements = {e["id"]: e for e in additions}
    data["edges"] = [replacements.get(e["id"], e) for e in data["edges"]]
    data["sources"]["native_button_buffer_v13"] = dict(kind="local_native_disassembly",
        executable_sha256=EXE_SHA256, path="research/native_buffer_dispatch_20261018.asm",
        addresses=["0x46D715", "0x46D770", "0x463D4F", "0x4878C0", "0x4B02A9"],
        claim="按下沿写入原生缓存；攻击与恢复状态缓存寿命不同；具体目标仍检查原生输入分支")
    # 在新增边合并之后统一修订，避免旧的新增边模板把已核对的碰撞条件覆盖回 1/2。
    for edge in data["edges"]:
        condition = edge["conditions"]
        if (edge["allowed"] and condition.get("contact") == "HIT_OR_BLOCK"
                and condition.get("cancel_type") in ("chain", "skill", "normal", "normal_cancel", "repeat_4a", "landing_command")
                and all(300 <= a < 600 for a in edge["source_game_actions"])):
            condition["contact"] = "NATIVE_ATTACK_CONTACT"
            edge["source_reference"] = list(dict.fromkeys([*edge["source_reference"], "native_button_buffer_v13"]))
    data["input_phase_rules"] = RULE_VERSION
    data["manifest_hash"] = MANIFEST_HASH
    data["training_contract"].update(action_count=len(ACTION_ORDER), control_semantics=CONTROL_SEMANTICS)
    for rule in data.get("runtime_rules", ()):
        if rule["id"] == "flight_release_control":
            rule["condition"].update(success="D_RELEASE_ACK_ONLY", exit_observation="asynchronous",
                                     ending_sequence_restart="native_flags_locks_resources_air_movement_limit")
    # 收招边界不伪装成当前动作的取消边；实战只在真实姿势内计数到段尾时使用。
    data["boundary_rules"] = [dict(id=f"NATIVE_COMPLETION_{action}_{block}", source_game_action=action,
        source_action_block=block, resulting_game_action=target,
        predicate="advanceFrame_finishes_registered_sequence", live_evidence=["loaded_sequence", "pose", "pose_frame", "frame_flags", "locks"],
        source_reference=[reference], runtime_execution_certified=False)
        for (action, block), target in sorted(RECOVERY.items())]
    return data
