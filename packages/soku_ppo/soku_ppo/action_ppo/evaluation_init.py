"""只读加载离线策略或 PPO 检查点，绝不恢复优化器。"""
import hashlib
from pathlib import Path

import torch

from .keyframe_model import FORMAT
from .offline_init import initialize_offline_actor
from .policy_factory import evaluation_actor, training_actor
from .checkpoint_contract import validate_policy_contract


def load_evaluation_policy(path, selection):
    path = Path(path).resolve()
    before = path.stat()
    package = torch.load(path, map_location="cpu", weights_only=True)
    if "kind" in package:
        policy = evaluation_actor(path, selection)
        provenance = initialize_offline_actor(policy, path)
    else:
        required = {"weights", "contract", "normalization", "updates", "sampling_envs"}
        if not required.issubset(package) or package["contract"].get("format") != FORMAT:
            raise ValueError("只读 PPO 推理需要完整的关键帧模型检查点")
        policy = training_actor({}, path, inference_only=True)
        contract_revisions = validate_policy_contract(package["contract"], policy.policy_contract(), inference_only=True)
        target, source = policy.state_dict(), package["weights"]
        if target.keys() != source.keys():
            raise ValueError("PPO 推理检查点参数不完整")
        for name, value in source.items():
            if (value.shape != target[name].shape or value.dtype != target[name].dtype
                    or not torch.isfinite(value).all()):
                raise ValueError("PPO 推理权重非法：" + name)
        # 保留 Actor、骨干和 Critic 的原值；这里只读参数，不加载任何学习器状态。
        policy.load_state_dict(source, strict=True)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        provenance = dict(kind="online_ppo", source=str(path), source_sha256=digest,
                          source_ppo_updates=package["updates"], optimizer="not_loaded",
                          contract_metadata_revisions=contract_revisions)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("推理检查点加载期间发生变化，请先停止训练或使用固定副本")
    policy.selection, policy.inference_only = selection, True
    return policy.cpu().eval().requires_grad_(False), provenance
