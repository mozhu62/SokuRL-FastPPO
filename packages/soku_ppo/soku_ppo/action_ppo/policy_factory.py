"""按检查点合同选择骨干，防止把旧动作级权重装入恢复后的 BC 网络。"""
import torch
import json
from pathlib import Path
from .keyframe_model import FORMAT, KeyframeActorCritic
from .checkpoint_contract import validate_policy_contract


def training_actor(config, checkpoint=None, *, inference_only=False):
    if checkpoint:
        package = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if package.get("contract", {}).get("format") == FORMAT:
            normalization = package.get("normalization")
            if not normalization:
                raise ValueError("keyframe 检查点缺少归一化，拒绝使用本机默认值替代")
            actor = KeyframeActorCritic(normalization)
            transfer = (not inference_only and package.get("kind") in ("action_keyframe_bc_v7", "action_keyframe_iql_v1")
                        and config.get("initialization", {}).get("allow_offline_control_migration") is True)
            validate_policy_contract(package["contract"], actor.policy_contract(), inference_only=inference_only,
                                     offline_transfer=transfer)
            actor.offline_transfer = transfer
            return actor
    if config.get("policy_architecture") == FORMAT:
        path = Path(config["policy_normalization"])
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return KeyframeActorCritic(json.loads(path.read_text(encoding="utf-8")))
    from .model import AgentActorCritic
    return AgentActorCritic()


def evaluation_actor(path, selection):
    package = torch.load(path, map_location="cpu", weights_only=True)
    if package.get("contract", {}).get("format") == FORMAT:
        if package.get("kind") not in ("action_keyframe_bc_v7", "action_keyframe_iql_v1") or not package.get("normalization"):
            raise ValueError("keyframe 检查点缺少类型或归一化合同")
        actor = KeyframeActorCritic(package["normalization"])
        validate_policy_contract(package["contract"], actor.policy_contract(), inference_only=True)
        actor.selection = selection
        actor.inference_only = True
        return actor
    from .evaluate import EvaluationPolicy
    return EvaluationPolicy(selection)
