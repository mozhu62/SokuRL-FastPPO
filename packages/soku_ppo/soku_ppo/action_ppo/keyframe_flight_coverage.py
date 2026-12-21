"""反向检查真实控制边界是否得到监督，防止只审计已有标签而漏掉整类操作。"""
import numpy as np
from .offline_flight import continuous
from .keyframe_events import replay_restart
from soku_ppo.action_level.actions import ACTION_ORDER


def coverage_issues(data):
    raw, labels = data["raw"], data["labels"]
    cats, values, buttons = raw["state_categorical"], raw["state_continuous"], raw["action_buttons"]
    by_transition = {e["transition_row"]: e for e in labels["events"] if e["status"] == "LABELED_NATIVE_TRANSITION"}
    occupied = np.zeros(len(cats), bool)
    for event in labels["events"]:
        if event["status"] == "LABELED_NATIVE_TRANSITION":
            occupied[event["request_row"]:event["transition_row"]] = True
    issues, counts = [], {"confirmed_flight_repress_edges": 0, "flight_release_edges": 0}
    for q in np.flatnonzero(cats[:, 0] == 214):
        q = int(q)
        if q < 1 or not continuous(raw, q-1, q+1):
            continue
        if min(values[q, 16:18]) <= 0 or np.any(buttons[max(0, q-12):q+1, 4:]):
            continue
        if buttons[q, 1] and not buttons[q-1, 1] and replay_restart(raw, q+1) and cats[q+1, 0] == 214:
            counts["confirmed_flight_repress_edges"] += 1
            event = by_transition.get(q+1)
            if event is None or not event.get("agent_action", "").startswith("FLY_"):
                issues.append(dict(status="UNLABELED_FLIGHT_RESTART", request_row=q, transition_row=q+1,
                    source=214, target=214, agent_action="FLIGHT_RESTART", graph=dict(relation="MISSING_FLIGHT_RESTART_LABEL")))
        if not buttons[q-1, 1] or buttons[q, 1] or values[q, 5] <= 0 or np.any(buttons[q, (0, 2, 3)]):
            continue
        counts["flight_release_edges"] += 1
        index = labels["targets"][q]
        name = ACTION_ORDER[index].value if index >= 0 else "IGNORE"
        if name.startswith("STOP_FLY") or occupied[q]:
            continue
        issues.append(dict(status="UNLABELED_D_RELEASE", request_row=q, transition_row=q+1,
            source=214, target=int(cats[q+1, 0]), agent_action="D_RELEASE", graph=dict(relation="MISSING_FLIGHT_RELEASE_LABEL")))
    return issues, counts
