from collections import Counter
from statistics import mean
from .actions import ACTION_ORDER, SCHEMA


def summarize(records, attempts=(), metadata=None):
    rows = {}
    for action in ACTION_ORDER:
        selected = [r for r in records if r["requested_agent_action"] == action.value]
        latencies = [r["frames_to_transition"] for r in selected if r["frames_to_transition"] is not None]
        parser = [r for r in selected if r["command_recognized"] is not None]
        charge_frames = [r["frames_to_charge_confirmed"] for r in selected if r.get("frames_to_charge_confirmed") is not None]
        rows[action.value] = {
            "requests": len(selected), "successes": sum(r["result"] == "SUCCESS" for r in selected),
            "success_rate": sum(r["result"] == "SUCCESS" for r in selected) / len(selected) if selected else None,
            "game_action_match_rate": sum(r["game_action_matched"] for r in selected) / len(selected) if selected else None,
            "mean_transition_frames": mean(latencies) if latencies else None,
            "mean_charge_confirmation_frames": mean(charge_frames) if charge_frames else None,
            "parser_observed_requests": len(parser),
            "command_parser_recognition_rate": sum(bool(r["command_recognized"]) for r in parser) / len(parser) if parser else None,
            "failure_reasons": dict(Counter(r["failure_reason"] for r in selected if r["failure_reason"])),
        }
    return {"schema": SCHEMA, "metadata": metadata or {}, "actions": rows,
            "scenario_attempts": list(attempts),
            "unverified_or_unreliable": [key for key, row in rows.items() if not row["requests"] or row["success_rate"] != 1],
            "records": records}
