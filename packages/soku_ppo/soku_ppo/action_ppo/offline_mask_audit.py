"""以全部人类请求为正例检查当前 Graph/Resolver；缺失实时证据不能算通过。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
import json
from pathlib import Path
import time

import numpy as np

from soku_ppo.action_level.actions import ACTION_ORDER, AgentAction
from soku_ppo.action_level.graph import ActionGraph
from soku_ppo.action_level.resolver import LegalActionResolver
from .json_io import write_json
from .keyframe_audit import inspect_graph
from .keyframe_data import load_replay
from .keyframe_flight_coverage import coverage_issues
from .keyframe_phase import state_at
from .keyframe_preflight import audit_identity
from .offline_flight import flight_contexts
from .offline_shots import charge_contexts

MISSING_RUNTIME = ("live_cancellable", "live_highJumpCancellable", "live_moveLock", "live_actionLock",
                   "collision", "input_buffer", "pose_frame", "airborne_mechanics",
                   "air_dash_count", "skill_cancels_used", "charged_flag")
_resolver = None


def initialize_worker():
    global _resolver
    _resolver = LegalActionResolver(ActionGraph())


def audit_file(path):
    data = load_replay(path)
    raw, labels = data["raw"], data["labels"]
    flight, charge = flight_contexts(raw), charge_contexts(raw)
    contexts = [a if a[0] else b for a, b in zip(flight, charge)]
    events, masks, reasons, outcomes = Counter(), Counter(), Counter(), Counter()
    detail, checked = [], set()
    issues, coverage = coverage_issues(data)
    for event in labels["events"]:
        events[event["status"]] += 1
        if event["status"] not in ("LABELED_NATIVE_TRANSITION", "LABELED_CONTINUOUS_CONTROL"):
            # 无法语义化的真实转移仍进入结果，不能只看已成功生成的标签。
            if event["status"] not in ("PASSIVE_GAME_STATE", "OUT_OF_SCOPE_CARD_OR_SYSTEM",
                    "OUT_OF_SCOPE_SOURCE_CARD_OR_SYSTEM", "OUT_OF_SCOPE_CARD_INPUT", "TERMINAL_BOUNDARY"):
                detail.append(dict(event, audit="UNRESOLVED_HUMAN_TRANSITION"))
            continue
        graph = inspect_graph(event, raw, _resolver.graph)
        if graph["relation"] != "STATIC_CANDIDATE_RUNTIME_UNKNOWN":
            issues.append(dict(event, graph=graph))
        q = event.get("request_row")
        if q is None:
            continue
        action = AgentAction(event["agent_action"])
        checked.add((q, action))
        inspect_request(raw, q, action, event, contexts[q], masks, reasons, outcomes, detail)
    # 走位、防御和持续控制不仅出现在动作切换帧，所有非 WAIT 监督帧也必须核验。
    waiting = 0
    for q in np.flatnonzero(labels["targets"] >= 0):
        q = int(q)
        action = ACTION_ORDER[int(labels["targets"][q])]
        if action == AgentAction.WAIT:
            waiting += 1
            continue
        if (q, action) not in checked:
            inspect_request(raw, q, action, None, contexts[q], masks, reasons, outcomes, detail)
    return dict(replay=Path(path).name, frames=len(raw["episode_id"]), events=dict(events),
        masks=dict(masks), reasons=dict(reasons), outcomes=dict(outcomes), details=detail,
        structural_issues=issues, coverage=coverage, derived_wait_labels=waiting)


def inspect_request(raw, q, action, event, context, masks, reasons, outcomes, detail):
    t = event.get("transition_row") if event else None
    state = state_at(raw, q, t)
    if len(state.keys) != 6:
        # 分片起点/回合断点没有前一帧输入；不能补零后冒充真实松键。
        status = "MASK_UNCHECKABLE_MISSING_INPUT_HISTORY"
        masks[status] += 1
        outcomes[action.value+"|"+status] += 1
        detail.append(dict(audit=status, request_row=q, transition_row=t,
                           agent_action=action.value, source=state.action))
        return
    level = raw.get("self_skill_effective_levels")
    state = replace(state, skill_levels=tuple(map(int, level[q])) if level is not None else state.skill_levels,
        speed_x=float(raw["state_continuous"][q, 2]), opponent_x=float(raw["state_continuous"][q, 7]),
        opponent_y=float(raw["state_continuous"][q, 8]), opponent_speed_y=float(raw["state_continuous"][q, 10]),
        control_action=context[0], control_direction=context[1],
        control_button=context[2], control_started_frame=context[3])
    result = _resolver.resolve_action(action, state)
    status = ("MASK_ALLOWED_RECONSTRUCTED" if result.selectable else
              "MASK_BLOCKED_RECONSTRUCTED" if state.flags_valid and state.combat_valid else
              "MASK_UNCHECKABLE_MISSING_PATTERN")
    masks[status] += 1
    outcomes[action.value+"|"+status] += 1
    if not result.selectable:
        reasons[result.reason] += 1
        row = dict(audit=status, request_row=q, transition_row=t, agent_action=action.value,
            source=state.action, source_block=state.action_block, source_frame=state.action_frame,
            reason=result.reason, missing_runtime=list(MISSING_RUNTIME))
        if event:
            row.update(human_input_start=event.get("human_input_start"),
                executor_alignment=event.get("alignment"), target=event.get("target"))
        detail.append(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("审计必须使用独立新目录")
    args.output.mkdir(parents=True)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    names = sorted(set(split["train"]) | set(split["validation"]))
    if not names:
        raise ValueError("训练集和验证集均为空")
    status = dict(state="auditing", total=len(names), processed=0, frames=0,
        graph_sha256=ActionGraph().digest, labels_deleted=False, training_started=False,
        runtime_execution_certified=False, actual_mask_reconstructed_only=True,
        masks={}, events={}, structural_issues=0, missing_runtime=list(MISSING_RUNTIME), started=time.time())
    status.update(audit_identity(args.data, args.split, names))
    events, masks, reasons, outcomes, coverage = Counter(), Counter(), Counter(), Counter(), Counter()
    write_json(args.output/"status.json", status)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker) as pool:
        for result in pool.map(audit_file, (args.data/n for n in names), chunksize=1):
            for counter, key in ((events, "events"), (masks, "masks"), (reasons, "reasons"),
                                 (outcomes, "outcomes"), (coverage, "coverage")):
                counter.update(result[key])
            status["processed"] += 1
            status["frames"] += result["frames"]
            status["structural_issues"] += len(result["structural_issues"])
            status["derived_wait_labels"] = status.get("derived_wait_labels", 0)+result["derived_wait_labels"]
            # 每份回放保存所有冲突位置；汇总频率不能替代可追溯的原始证据。
            with gzip.open(args.output/(Path(result["replay"]).stem+".jsonl.gz"), "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(replay=result["replay"], frames=result["frames"],
                    masks=result["masks"], events=result["events"]), ensure_ascii=False)+"\n")
                for row in result["details"]:
                    stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                for row in result["structural_issues"]:
                    stream.write(json.dumps(dict(row, audit="STRUCTURAL_OR_COVERAGE_ISSUE"), ensure_ascii=False)+"\n")
            status.update(events=dict(events), masks=dict(masks), reasons=dict(reasons.most_common()),
                action_results=dict(outcomes), coverage=dict(coverage), elapsed=time.time()-status["started"])
            if status["processed"] % 10 == 0:
                write_json(args.output/"status.json", status)
    # 原分片没有实时 flag/接触/缓存，重建 Mask 无论放行还是拦截都不能认证实机合法性。
    status.update(state="complete_with_unverified_runtime", elapsed=time.time()-status["started"],
        graph_and_mask_certified=False,
        note="STATIC_CANDIDATE_RUNTIME_UNKNOWN 仅代表静态候选；WAIT 是派生监督，不是人类主动招式的正例")
    write_json(args.output/"status.json", status)
    print(json.dumps({k: status[k] for k in ("state", "processed", "frames", "structural_issues", "masks", "elapsed")}))


if __name__ == "__main__":
    main()
