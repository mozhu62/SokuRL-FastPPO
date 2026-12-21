"""离线策略仅初始化共享编码器与 Actor；PPO 优化器和价值头重新开始。"""
import hashlib
import torch
from .model import contract
from .checkpoint_contract import validate_policy_contract


def initialize_offline_actor(actor, path):
    path = path.resolve()
    before = path.stat()
    package = torch.load(path,map_location="cpu",weights_only=True)
    expected_contract = actor.policy_contract() if hasattr(actor, "policy_contract") else contract()
    if package.get("kind") not in ("action_bc_offline_v1", "action_iql_offline_v1", "action_keyframe_bc_v7", "action_keyframe_iql_v1"):
        raise ValueError("离线模型的动作、观测或网络合同不匹配；旧实验不能跨版本续训")
    contract_revisions = validate_policy_contract(package.get("contract"), expected_contract,
        inference_only=getattr(actor, "inference_only", False),
        offline_transfer=getattr(actor, "offline_transfer", False))
    if package.get("steps",0) < 1:
        raise ValueError("离线检查点尚未完成任何更新")
    if package["kind"] == "action_iql_offline_v1" and package["steps"] <= package["config"]["iql"]["actor_warmup_steps"]:
        raise ValueError("IQL 尚在 Q/V 预热，Actor 没有更新，不能用作预训练策略")
    if package["kind"] == "action_keyframe_iql_v1" and package.get("actor_updates", 0) < 1:
        raise ValueError("关键帧 IQL 尚在 Q/V 预热，请直接使用原 BC 或等待 Actor 更新")
    weights = actor.state_dict()
    source = package["weights"]
    if source.keys() != weights.keys():
        raise ValueError("离线模型参数合同不完整")
    for name, value in source.items():
        if name.startswith("critic."):
            continue
        if value.shape != weights[name].shape or not torch.isfinite(value).all():
            raise ValueError(f"离线权重形状错误或非有限：{name}")
        weights[name] = value
    actor.load_state_dict(weights,strict=True)
    # BC/IQL 的 PPO value 头没有训练，不能把随机价值带入首批 GAE。
    torch.nn.init.zeros_(actor.critic.weight)
    torch.nn.init.zeros_(actor.critic.bias)
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream,"sha256").hexdigest()
    after = path.stat()
    if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
        raise ValueError("离线检查点在加载期间更新，请重试或选择已停止的检查点")
    kind = "offline_iql" if package["kind"] in ("action_iql_offline_v1", "action_keyframe_iql_v1") else "offline_bc"
    return dict(kind=kind,source=str(path),source_sha256=sha,offline_steps=package["steps"],
                critic="fresh_head",ppo_optimizer="fresh",data_config=package["config"],
                explicit_offline_transfer=bool(getattr(actor, "offline_transfer", False)),
                contract_metadata_revisions=contract_revisions)
