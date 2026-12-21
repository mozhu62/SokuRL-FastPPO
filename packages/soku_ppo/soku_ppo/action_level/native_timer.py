"""核对已经发生的物理调用，不将单次函数规律冒充未来整帧预测。"""
from .native_evidence import PHYSICS_ENTERED, PHYSICS_RETURNED


class NativeTimerTracker:
    def __init__(self):
        self.entry = None
        self.summary = dict(completed_calls=0, checked_calls=0, unknown_calls=0,
                            mismatches=0, mismatch_examples=[], basis="NO_COMPLETE_PHYSICS_CALL")

    def observe(self, events, after_sequence):
        for event in events:
            if event["sequence"] <= after_sequence:
                continue
            if event["kind"] == PHYSICS_ENTERED:
                self.entry = event
            elif event["kind"] == PHYSICS_RETURNED:
                entry, self.entry = self.entry, None
                if (entry is None or event.get("extra_count", 0) < 1
                        or event["extra"][0] != entry["sequence"]):
                    continue
                self.summary["completed_calls"] += 1
                valid = entry.get("conditions_valid") and event.get("conditions_valid")
                kinds = tuple(entry["extra"][:2]) if entry.get("extra_count", 0) >= 2 else ()
                normal = len(kinds) == 2 and all(k in (0, 1, 2) for k in kinds) and kinds != (0, 2)
                if not valid or not normal:
                    self.summary["unknown_calls"] += 1
                    continue
                # 488BC2..488C13：普通返回路径恰经过一次该段，正数减一，非正数不写。
                before = entry["stopwatch"]
                expected = before-1 if before > 0 else before
                self.summary["checked_calls"] += 1
                self.summary["basis"] = "OBSERVED_PHYSICS_PAIR_STATIC_BODY_COMPARISON"
                if event["stopwatch"] != expected:
                    self.summary["mismatches"] += 1
                    if len(self.summary["mismatch_examples"]) < 16:
                        self.summary["mismatch_examples"].append(dict(
                            entry_sequence=entry["sequence"], return_sequence=event["sequence"],
                            input_types=kinds, before=before, expected=expected, actual=event["stopwatch"]))
        return self.summary
