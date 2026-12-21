"""只归因自然调用点已观察到的拒绝条件，不用帧末快照倒推原生判定。"""
from .native_evidence import MOVE_LOCK_QUERIED, INPUT_DISPATCHED, AIR_TECH_ATTEMPTED


def diagnose_native_rejection(record, spec):
    if not record.get("native_evidence_complete", False):
        return None
    trigger = record.get("trigger_native_sequence")
    if trigger is None:
        return None
    events = [e for e in record.get("native_events", ())
              if e.get("sequence", 0) > trigger and e.get("conditions_valid")]
    expected = set(record.get("expected_game_actions", ()))

    def result(code, reason, event, **extra):
        return dict(code=code, confidence="native_callpoint_observed",
                    reason=reason, evidence=dict(event=event, **extra))

    # getMoveLock 的自然查询说明游戏已进入对应候选分支；前冲的比较没有高跳豁免。
    if spec.kind == "dash":
        for event in events:
            if event["kind"] != MOVE_LOCK_QUERIED or event["object_action"] not in expected:
                continue
            exempt = event["object_action"] == 201 and event["flags"] & 0x200000
            if event["action_lock"] > event["target_move_lock"] and not exempt:
                return result("NATIVE_DASH_TARGET_LOCK_REJECTED",
                    "游戏实际查询了目标锁，但输入处理当时的 actionLock 不满足原生前后冲比较", event)

    attempts = [e for e in events if e["kind"] == INPUT_DISPATCHED and
                (e["buttons"] | e["buffered_buttons"] | e.get("released_buttons", 0)) & spec.button]
    protocol = record.get("source_state", {}).get("debug", {}).get("native", {}).get("protocol_version", 0)
    if (protocol >= 3 and spec.kind in ("attack", "charge", "skill", "dash_attack")
            and attempts and all(e["stopwatch"] != 0 for e in attempts)):
        return result("NATIVE_STOPWATCH_ATTACK_GATE",
            "真实输入调用点的秒表计数均非零，原生攻击入口条件未满足", attempts[-1])
    if spec.domain == "air" and spec.kind in ("attack", "charge", "air_dash", "flight", "tech"):
        # 4C4 仍可令已接地的动画走空中输入域，因此不能只看 grounded。
        landed = [e for e in attempts if not e["airborne_mechanics"]]
        if landed and not any(e["airborne_mechanics"] for e in attempts):
            return result("NATIVE_INPUT_ARRIVED_IN_GROUND_DOMAIN",
                "本次按钮到达原生输入分发时已进入地面域，空中目标未获得发动窗口", landed[0])

    if spec.slot >= 0 and spec.motion:
        attempts = [e for e in attempts if e["command"] & spec.parser_bit]
        if attempts and all(e["confusion"] != 0 for e in attempts):
            return result("NATIVE_SKILL_524_GATE", "游戏识别了技能指令，但原生0x524状态禁止技能输入", attempts[-1])
        if attempts and all(e["source_action"] >= 300 and e["collision"] in (0, 3) for e in attempts):
            return result("NATIVE_SKILL_CONTACT_GATE",
                "技能指令已在输入调用点识别，但这些尝试均不满足原生攻击碰撞门禁", attempts[-1])
        if attempts and all(not e["flags"] & 0x20 for e in attempts):
            return result("NATIVE_SKILL_CANCEL_FLAG_GATE",
                "技能指令已识别，但观察到的实际技能尝试均没有 cancellable 标志", attempts[-1])
        if attempts and all(e["spirit"] < 200 for e in attempts):
            return result("NATIVE_SKILL_SPIRIT_GATE", "实际输入调用点的灵力不足200", attempts[-1])

    if spec.kind == "tech" and spec.domain == "air":
        attempts = [e for e in events if e["kind"] == AIR_TECH_ATTEMPTED and
                    e["horizontal"] and e["buttons"] & 15]
        if attempts and all(e["untech"] != 0 for e in attempts):
            return result("NATIVE_UNTECH_COUNTDOWN_GATE",
                "方向与按钮到达受身函数时不可受身计数仍非零；递减到零的当次也不处理受身", attempts[-1])
    return None
