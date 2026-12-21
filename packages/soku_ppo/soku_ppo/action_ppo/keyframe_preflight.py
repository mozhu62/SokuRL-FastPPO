"""全量审计和训练必须使用相同数据索引、规则源码与 Graph。"""
import hashlib
import json
from pathlib import Path
from .keyframe_labels import SCHEMA


def audit_identity(data_root, split_path, names):
    root = Path(data_root).resolve()
    index = []
    for name in names:
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("数据索引超出目录")
        stat = path.stat()
        index.append((name, stat.st_size, stat.st_mtime_ns))
    sources = [Path(__file__).with_name(name) for name in (
        "keyframe_labels.py", "keyframe_phase.py", "keyframe_alignment.py", "keyframe_events.py",
        "keyframe_observation.py", "keyframe_audit.py", "keyframe_flight_audit.py", "keyframe_preflight.py",
        "offline_flight.py", "keyframe_flight_coverage.py", "keyframe_dataset_audit.py", "keyframe_label_cache.py", "keyframe_data.py")]
    sources += [Path(__file__).parents[1] / "action_level" / name for name in (
        "input_phase.py", "native_input_projection.py", "native_buffer.py", "input_timing.py", "execution_context.py", "high_jump_input.py", "input_orientation.py", "command_history.py", "landing_phase.py", "catalog.py", "state.py", "executor.py", "resolver.py", "gate.py", "patterns.py", "phase_graph.py",
        "flight_control.py", "flight_release.py", "movement_history.py", "mask_constraints.py", "runtime_rules.py", "agent_actions.py", "shot_charge.py", "shot_outcome.py")]
    sources += [Path(__file__).parents[2] / "research" / name for name in (
        "reimu_loaded_recovery_patterns.json", "native_input_boundaries_20261017.asm", "native_flight_release_restart_v5.asm",
        "native_input_orientation_20261018.asm", "native_buffer_dispatch_20261018.asm",
        "native_pending_cancel_branches_20261018.asm", "native_movement_history_20261018.asm")]
    return dict(data_root=str(root), split_sha256=hashlib.sha256(Path(split_path).read_bytes()).hexdigest(),
        data_index_sha256=hashlib.sha256(json.dumps(index, separators=(",", ":")).encode()).hexdigest(),
        rule_sources_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})


def require_audit(config, graph):
    if not config.get("graph_audit"):
        raise ValueError("必须先完成训练集和验证集的全量 Graph 审计")
    report = json.loads(Path(config["graph_audit"]).read_text(encoding="utf-8"))
    split = json.loads(Path(config["split_file"]).read_text(encoding="utf-8"))
    names = sorted(set(split["train"]) | set(split["validation"]))
    expected = audit_identity(config["data"], config["split_file"], names)
    if (report.get("state") != "passed" or report.get("issues") != 0
            or report.get("total") != len(names) or report.get("processed") != len(names)
            or report.get("graph_sha256") != graph.digest or report.get("label_schema") != SCHEMA
            or any(report.get(k) != v for k, v in expected.items())):
        raise ValueError("全量审计未通过，或数据/Graph/源码已改变，禁止启动训练")
    return report
