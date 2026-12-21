"""训练前完整数据集审计；保存所有合同差异，不根据 Graph 丢弃人类标签。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
from pathlib import Path
import time
from soku_ppo.action_level.graph import ActionGraph
from .json_io import write_json
from .keyframe_data import load_replay
from .keyframe_audit import inspect_graph
from .keyframe_labels import SCHEMA
from .keyframe_preflight import audit_identity
from .keyframe_flight_coverage import coverage_issues
from .keyframe_label_cache import write_labels, FORMAT as CACHE_FORMAT

_graph = None


def init_worker():
    global _graph
    _graph = ActionGraph()


def audit_file(path):
    data = load_replay(path)
    issues, coverage = coverage_issues(data)
    bases = Counter()
    for event in data["labels"]["events"]:
        if event.get("alignment") == "EXECUTOR_SERIALIZATION_UNREPRESENTABLE":
            issues.append(dict(event, graph=dict(relation="EXECUTOR_TIMING_CONTRACT_UNREPRESENTABLE")))
        elif event["status"] in ("LABELED_NATIVE_TRANSITION", "LABELED_CONTINUOUS_CONTROL"):
            relation = inspect_graph(event, data["raw"], _graph)
            bases[(relation.get("input_phase_evidence") or {}).get("basis", "CURRENT_SOURCE_ROUTE")] += 1
            if relation["relation"] != "STATIC_CANDIDATE_RUNTIME_UNKNOWN":
                issues.append(dict(event, graph=relation))
    return dict(replay=Path(path).name, frames=len(data["raw"]["episode_id"]), issues=issues,
                stats=dict(data["labels"]["stats"], **coverage), route_bases=dict(bases),
                compiled_labels={k: data["labels"][k] for k in ("targets", "keyframes", "stats")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("审计目录已存在，拒绝覆盖")
    args.output.mkdir(parents=True)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    names = sorted(set(split["train"]) | set(split["validation"]))
    graph = ActionGraph()
    cache_directory = (args.output / "compiled_labels").resolve()
    cache_index = {}
    relations, pairs, stats, bases = Counter(), Counter(), Counter(), Counter()
    summary = dict(state="auditing", total=len(names), processed=0, failed_replays=0, issues=0,
                   frames=0, label_schema=SCHEMA, graph_sha256=graph.digest,
                   labels_deleted=False, runtime_execution_certified=False, started=time.time())
    summary.update(audit_identity(args.data, args.split, names))
    write_json(args.output / "status.json", summary)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        for result in pool.map(audit_file, (args.data / name for name in names), chunksize=1):
            cache_index[result["replay"]] = write_labels(cache_directory, result["replay"], result.pop("compiled_labels"), graph.digest)
            summary["processed"] += 1
            summary["frames"] += result["frames"]
            stats.update(result["stats"])
            bases.update(result["route_bases"])
            if result["issues"]:
                summary["failed_replays"] += 1
                summary["issues"] += len(result["issues"])
                write_json(args.output / (Path(result["replay"]).stem + ".json"), result)
            for event in result["issues"]:
                kind = event["graph"]["relation"]
                relations[kind] += 1
                source = event["graph"].get("request_source", event["source"])
                pairs[f"{kind}|{source}->{event['agent_action']}"] += 1
            if summary["processed"] % 10 == 0:
                summary.update(relations=dict(relations), source_targets=dict(pairs.most_common()),
                               label_stats=dict(stats), route_bases=dict(bases), elapsed=time.time()-summary["started"])
                write_json(args.output / "status.json", summary)
    index_path = (args.output / "label_cache_index.json").resolve()
    write_json(index_path, cache_index)
    summary["label_cache"] = dict(format=CACHE_FORMAT, directory=str(cache_directory), index=str(index_path),
        index_sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(), count=len(cache_index))
    summary.update(state="passed" if summary["issues"] == 0 else "alignment_required",
                   relations=dict(relations), source_targets=dict(pairs.most_common()), label_stats=dict(stats),
                   route_bases=dict(bases), elapsed=time.time()-summary["started"])
    write_json(args.output / "status.json", summary)
    print(json.dumps({k: summary[k] for k in ("state", "processed", "issues", "failed_replays", "elapsed")}))


if __name__ == "__main__":
    main()
