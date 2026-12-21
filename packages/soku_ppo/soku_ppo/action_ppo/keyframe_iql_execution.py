"""IQL 的执行优化；不改变网络参数、采样、奖励或更新次数。"""
import json
import hashlib
from pathlib import Path
import torch
from .keyframe_performance import resume_performance_changes

DEFAULTS = dict(reuse_value_history=True, fused_optimizer=True, foreach_targets=True, compile_features=False)


def native_state_features(model, observation):
    # 只编译索引、嵌入和状态拼接；保留原卷积及归一化的计算路径和精度。
    return model.backbone.state_features(observation)


def execution_options(config):
    raw = config.get("execution", {})
    if set(raw)-DEFAULTS.keys() or any(type(value) is not bool for value in raw.values()):
        raise ValueError("IQL execution 只接受已登记的布尔执行选项")
    return dict(DEFAULTS, **raw)


def restore_optimizer(optimizer, state, fused):
    # 旧 AdamW 的 param_groups 会覆盖构造器选项；同时迁移 step 的设备，保留动量及步数数值。
    state = dict(state, param_groups=[dict(group, fused=fused, foreach=False if fused else None)
                                     for group in state["param_groups"]])
    optimizer.load_state_dict(state)


def joint_value_observation(batch):
    current, successor = batch.observation, batch.successor
    longest = successor if successor["frame_valid"].shape[1] >= current["frame_valid"].shape[1] else current
    observation = {key: torch.cat((value, successor[key]), dim=1) if "_object_" in key else longest[key]
                   for key, value in current.items()}
    indices = torch.cat((batch.payload["source_indices"], batch.payload["next_indices"]), dim=1).long()
    return observation, indices


def resume_execution_changes(previous, current, *, total_steps=None):
    old, new = dict(previous), dict(current)
    before = execution_options(old) if "execution" in old else {key: False for key in DEFAULTS}
    after = execution_options(new)
    old.pop("execution", None)
    new.pop("execution", None)
    extension = None
    if old.get("steps") != new.get("steps"):
        # 延长总步数必须由命令行显式指定，不把目标变更混入普通性能配置白名单。
        if (type(total_steps) is not int or total_steps != new.get("steps")
                or total_steps <= old["steps"]):
            raise ValueError("延长续训需显式 --total-steps 指定更大的总步数；禁止缩短或静默修改")
        extension = dict(before=old["steps"], after=total_steps)
        new["steps"] = old["steps"]
    changes = resume_performance_changes(old, new)
    if extension:
        changes["steps"] = extension
    if before != after:
        changes["execution"] = dict(before=before, after=after)
    return changes


def authorize_execution_migration(saved, current_sources, checkpoint, manifest_path):
    if not manifest_path:
        raise ValueError("IQL 源码已改变；执行优化续训需要显式 --execution-migration，禁止忽略源码检查")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    before = saved.get("iql_sources_sha256", {})
    allowed = {"keyframe_iql_model.py", "keyframe_iql_train.py", "keyframe_iql_data.py",
               "keyframe_iql_prefetch.py", "keyframe_iql_execution.py"}
    if (manifest.get("format") != "keyframe_iql_execution_migration_v1"
            or manifest.get("from_sources") != before or manifest.get("to_sources") != current_sources
            or not (set(before) | set(current_sources)) <= allowed
            or any(before.get(key) != current_sources.get(key) for key in (
                "keyframe_iql_data.py", "keyframe_iql_prefetch.py"))):
        raise ValueError("执行迁移不匹配，或数据/标签/奖励源码发生变化")
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = Path(manifest["acceptance_report"])
    if (manifest.get("checkpoint_sha256") != digest
            or hashlib.sha256(report.read_bytes()).hexdigest() != manifest.get("acceptance_sha256")
            or json.loads(report.read_text(encoding="utf-8")).get("equivalence", {}).get("accepted") is not True):
        raise ValueError("执行迁移缺少与当前检查点匹配的数值验收记录")
    return dict(checkpoint_sha256=digest, from_sources=before, to_sources=current_sources,
                acceptance_report=str(report), optimizer_and_rng_preserved=True)
