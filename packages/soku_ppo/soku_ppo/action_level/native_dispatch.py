"""只归纳成对的原生输入调用，未应用新动作不等于游戏拒绝持续控制。"""
from .native_evidence import INPUT_DISPATCHED, INPUT_RETURNED, ACTION_APPLIED


def dispatch_summary(events, expected, after_sequence):
    entries = {e["sequence"]: e for e in events if e["kind"] == INPUT_DISPATCHED}
    completed = []
    for end in events:
        if (end["kind"] != INPUT_RETURNED or end.get("extra_count", 0) < 2
                or end["sequence"] <= after_sequence):
            continue
        start = entries.get(end["extra"][0])
        if start is None or start["sequence"] <= after_sequence or not start["sequence"] < end["sequence"]:
            continue
        applied = [e for e in events if start["sequence"] < e["sequence"] < end["sequence"]
                   and e["kind"] == ACTION_APPLIED]
        target = next((e for e in applied if e["target_action"] in expected
                       and e["target_action"] == e["object_action"]), None)
        outcome = ("EXPECTED_ACTION_APPLIED" if target else "OTHER_ACTION_APPLIED" if applied
                   else "NO_ACTION_APPLICATION")
        timer = start.get("stopwatch", -1)
        if timer == -1:
            raw = start["extra"][0] if start.get("extra_count", 0) >= 3 else None
            timer = ((raw + 32768) % 65536 - 32768) if raw is not None else None
        completed.append(dict(entry_sequence=start["sequence"], return_sequence=end["sequence"],
                              frame=end["frame"], outcome=outcome,
                              applied_actions=[e["target_action"] for e in applied],
                              conditions_valid=bool(start.get("conditions_valid") and end.get("conditions_valid")),
                              stopwatch=timer))
    return dict(completed_calls=len(completed), calls=completed,
                basis="PAIRED_NATIVE_INPUT_CALLS" if completed else "NO_COMPLETE_NATIVE_INPUT_CALL")


class NativeDispatchTracker:
    def __init__(self):
        self.pending = []
        self.summary = dict(completed_calls=0, calls=[], basis="NO_COMPLETE_NATIVE_INPUT_CALL")

    def observe(self, events, expected, after_sequence):
        # 每个事件只处理一次；不能为实时Gate诊断反复遍历整段执行历史。
        for event in events:
            if event["kind"] == INPUT_DISPATCHED:
                self.pending = [event]
            elif self.pending:
                self.pending.append(event)
                if event["kind"] == INPUT_RETURNED:
                    result = dispatch_summary(self.pending, expected, after_sequence)
                    self.summary["calls"].extend(result["calls"])
                    self.summary["completed_calls"] += result["completed_calls"]
                    if result["completed_calls"]:
                        self.summary["basis"] = result["basis"]
                    self.pending = []
        return self.summary
