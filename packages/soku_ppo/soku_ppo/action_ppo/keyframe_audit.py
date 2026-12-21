"""完整审计一份 REP 分片的原生转移，不先用 Graph 删除不匹配的标签。"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from soku_ppo.action_level.graph import ActionGraph
from .keyframe_data import load_replay
from .keyframe_phase import state_at
from soku_ppo.action_level.input_phase import input_phase, preparation_phase, RULE_VERSION, _free
from .keyframe_labels import SCHEMA
from soku_ppo.action_level.actions import AgentAction
from soku_ppo.action_level.catalog import expected_actions, SPECS


def matches_recorded_context(edge, state, action, target):
    if target in (320, 321, 322) and state.action != {320: 300, 321: 320, 322: 321}[target]:
        return False
    if SPECS[action].kind == "dash_attack" and state.action != 200:
        return False
    if SPECS[action].kind == "followup" and state.action not in (565, 566):
        return False
    conditions = edge["conditions"]
    weather = conditions.get("weather", "ANY")
    if isinstance(weather, list) and state.weather not in weather:
        return False
    for key, actual in (("grounded", not state.airborne), ("airborne", state.airborne),
                        ("source_action_block", state.action_block)):
        value = conditions.get(key, "ANY")
        if value not in ("ANY", "UNKNOWN") and value != actual:
            return False
    # 静态候选也不能把地面技能 ID 当成空中技能；接触/缓存等缺失证据仍保留 UNKNOWN。
    return target in expected_actions(action, state)


def inspect_graph(event, raw, graph):
    if event["status"] == "LABELED_CONTINUOUS_CONTROL":
        from .keyframe_flight_audit import inspect_flight_control
        return inspect_flight_control(event, raw, graph)
    if event["status"] != "LABELED_NATIVE_TRANSITION":
        return dict(relation="NOT_A_RESOLVED_AGENT_REQUEST", edges=[])
    t = event["transition_row"]
    time_unknown = event.get("request_row") is None
    q = t-1 if time_unknown else event["request_row"]
    action = AgentAction(event["agent_action"])

    def query(index):
        source = int(raw["state_categorical"][index, 0])
        state = state_at(raw, index, t)
        rows = (*graph.by_pair.get((source, event["agent_action"]), ()),
                *graph.by_pair.get((-1, event["agent_action"]), ()))
        allowed = [e for e in rows if e["allowed"]]
        accepted = [e for e in allowed if e["verification"]["status"] not in ("UNKNOWN", "CONFLICT")
                    and matches_recorded_context(e, state, action, event["target"])]
        relation = ("STATIC_CANDIDATE_RUNTIME_UNKNOWN" if accepted else "UNVERIFIED_STATIC_EDGE" if allowed
                    else "FORBIDDEN_SOURCE_REQUIRES_BOUNDARY_AUDIT" if rows else "NO_STATIC_SOURCE_ROUTE")
        return dict(index=index, source=source, state=state, rows=rows, accepted=accepted, relation=relation)

    basis = "PRE_TRANSITION_ONLY_REQUEST_TIME_UNKNOWN" if time_unknown else "ALIGNED_REQUEST_STATE"
    hit = query(q)
    if hit["relation"] == "NO_STATIC_SOURCE_ROUTE" and q != t-1:
        # 请求行落在 Graph 完全未建模的动画里（例如 565/566 技能追击段）：
        # 这一帧本身无法回答"该动作能否从这里开始"，改问转移发生前的真实来源帧，
        # 并把这次改问写进 query_basis，不静默当成已验证。
        fallback = query(t-1)
        if fallback["accepted"]:
            hit, basis = fallback, "UNMODELED_REQUEST_SOURCE_PRE_TRANSITION_FALLBACK"
    source, state, rows, accepted, relation = (hit["source"], hit["state"], hit["rows"],
        hit["accepted"], hit["relation"])
    activation_source = int(raw["state_categorical"][t-1, 0])
    phase_evidence = None
    if not accepted:
        for phase in (input_phase(state), preparation_phase(action, state)):
            if phase is None:
                continue
            phase_rows = graph.candidates(phase.state, action)
            matches = [e for e in phase_rows if e["allowed"] and e["verification"]["status"] not in ("UNKNOWN", "CONFLICT")
                       and matches_recorded_context(e, phase.state, action, event["target"])]
            if matches:
                rows, accepted = phase_rows, matches
                relation = "STATIC_CANDIDATE_RUNTIME_UNKNOWN"
                phase_evidence = dict(basis=phase.basis, horizon=phase.horizon, input_phase_source=phase.state.action,
                    note="只在标签审计重建，模型输入仍是 q 及之前的原始观测；实战触发前重新检查")
                break
    if not accepted:
        before = state_at(raw, t-1, t)
        for boundary in graph.data.get("boundary_rules", ()):
            if (before.action, before.action_block) != (boundary["source_game_action"], boundary["source_action_block"]):
                continue
            # 原 NPZ 未采集真实 pose/poseFrame，无法证明精确结束帧；这里只核对有源码依据的收招路径。
            # 此分支不生成取消边、不认证实时合法性，训练报告必须保留缺失证据。
            phase = _free(before, boundary["resulting_game_action"], 1,
                          "OBSERVED_NATIVE_RECOVERY_BOUNDARY_POSE_UNAVAILABLE")
            phase_rows = graph.candidates(phase.state, action)
            matches = [e for e in phase_rows if e["allowed"] and e["verification"]["status"] not in ("UNKNOWN", "CONFLICT")
                       and matches_recorded_context(e, phase.state, action, event["target"])]
            if matches:
                rows, accepted = phase_rows, matches
                relation = "STATIC_CANDIDATE_RUNTIME_UNKNOWN"
                phase_evidence = dict(basis=phase.basis, boundary_rule=boundary["id"],
                    input_phase_source=phase.state.action, exact_request_window_certified=False)
                break
    patterns_path = Path(__file__).resolve().parents[2] / "research/reimu_loaded_recovery_patterns.json"
    terminal = None
    if patterns_path.exists():
        patterns = loaded_patterns(str(patterns_path))
        source_id, block = map(int, raw["state_categorical"][t-1, :2])
        sequences = patterns.get(str(source_id), ())
        if 0 <= block < len(sequences):
            sequence = sequences[block]
            frame = int(raw["state_continuous"][t-1, 6])
            if sequence.get("timing_available") and not sequence["loop"] and frame == sequence["frames"]-1:
                terminal = dict(action=source_id, block=block, frame=frame, frames=sequence["frames"])
                if not accepted:
                    relation = "LOADED_ANIMATION_END_RECOVERY_CANDIDATE"
    # 先行输入与收招边界不能被误判成“非法取消”；同时记录请求起点和转换前一帧。
    return dict(relation=relation, request_source=source, query_basis=basis,
        pre_transition_source=int(raw["state_categorical"][t-1, 0]),
        request_frame=int(raw["state_continuous"][q, 6]),
        animation_end_evidence=terminal,
        input_phase_evidence=phase_evidence, activation_source=activation_source,
        edges=[e["id"] for e in rows], runtime_execution_certified=False,
        missing_evidence=["cancellable", "highJumpCancellable", "collision", "moveLock", "actionLock", "input_buffer", "airborne_mechanics", "pose", "pose_frame"])


@lru_cache(maxsize=1)
def loaded_patterns(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["patterns"]


def audit_replay(path, graph=None):
    graph = graph or ActionGraph()
    path = Path(path).resolve()
    data = load_replay(path)
    rows = []
    for event in data["labels"]["events"]:
        rows.append(dict(event, graph=inspect_graph(event, data["raw"], graph)))
    stats = Counter(row["graph"]["relation"] for row in rows)
    review = [r for r in rows if r["status"] in ("LABELED_NATIVE_TRANSITION", "LABELED_CONTINUOUS_CONTROL")
              and r["graph"]["relation"] != "STATIC_CANDIDATE_RUNTIME_UNKNOWN"]
    return dict(schema="reimu_single_rep_keyframe_graph_audit_v6", source=str(path),
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), graph_sha256=graph.digest,
        replay_id=data["meta"].get("capture", {}).get("replay_id"),
        frames=len(data["raw"]["episode_id"]), metadata=data["meta"].get("source_match_metadata"),
        keyframe_stats=data["labels"]["stats"], graph_counts=dict(stats), review_count=len(review),
        label_schema=SCHEMA, input_phase_rules=RULE_VERSION,
        review_examples=review, events=rows, labels_filtered_by_graph=False,
        conclusion="只证明记录中实际发生了动作转移；静态候选不等于当前 Gate 或 Executor 可稳定执行。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--baseline", type=Path, help="旧审计报告或待处理请求列表，逐条保留处置结果")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("审计输出已存在，拒绝覆盖")
    report = audit_replay(args.replay, ActionGraph(args.graph))
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        old = baseline if isinstance(baseline, list) else baseline["events"]
        current = {e["transition_row"]: e for e in report["events"]}
        comparison = []
        for event in old:
            row = current.get(event["transition_row"])
            comparison.append(dict(transition_row=event["transition_row"],
                previous=event, current=row, disposition="MISSING_EVENT" if row is None else
                "ALIGNED_STATIC_ROUTE" if row["graph"]["relation"] == "STATIC_CANDIDATE_RUNTIME_UNKNOWN" else
                row["status"] if row["status"].startswith("OUT_OF_SCOPE") else "UNRESOLVED"))
        report["baseline_comparison"] = dict(source=str(args.baseline.resolve()), requests=len(old),
            counts=dict(Counter(e["disposition"] for e in comparison)), requests_deleted=False, entries=comparison)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("replay_id", "frames", "keyframe_stats", "graph_counts", "review_count")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
