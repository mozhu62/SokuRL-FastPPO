"""持续飞翔控制也进入训练前审计，不能只检查 GameAction 编号改变。"""
from soku_ppo.action_level.actions import AgentAction
from soku_ppo.action_level.catalog import SPECS
from .keyframe_phase import state_at


def inspect_flight_control(event, raw, graph):
    q = event["request_row"]
    action = AgentAction(event["agent_action"])
    state = state_at(raw, q, q+1)
    spec = SPECS[action]
    keys = raw["action_buttons"]
    previous, held = bool(keys[q-1, 1]), bool(keys[q, 1])
    direction = int(5 + raw["action_horizontal"][q]*raw["state_continuous"][q, 4]
                    - 3*raw["action_vertical"][q])
    valid = int(raw["state_categorical"][q, 0]) == 214
    if spec.kind == "stop_flight":
        valid &= previous and not held and direction == spec.direction and event["control_keyframe"]
    elif spec.kind == "keep_flight":
        valid &= previous and held and int(raw["state_categorical"][q, 1]) not in (5, 6)
    elif spec.kind == "flight":
        valid &= previous and held and direction == spec.direction and event["control_keyframe"]
    else:
        valid = False
    edges = [e for e in graph.candidates(state, action) if e["allowed"]
             and e["verification"]["status"] not in ("UNKNOWN", "CONFLICT")]
    return dict(relation="STATIC_CANDIDATE_RUNTIME_UNKNOWN" if valid and edges else "FLIGHT_CONTROL_CONTRACT_MISMATCH",
        request_source=214, edges=[e["id"] for e in edges],
        input_phase_evidence=dict(basis="FLIGHT_CONTROL_INTENT:"+event["control_kind"]),
        runtime_execution_certified=False,
        missing_evidence=["native_flags", "locks", "air_dash_count", "input_ack"],
        note="验证的是已记录的控制边界；松 D 不冒充已进入空中中立，后续 GameAction 独立回读")
