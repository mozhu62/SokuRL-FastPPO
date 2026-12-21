from __future__ import annotations

import io

import torch

from .policy_memory_store import memory_count, merge_memories
from .frame_history import validate_frame_history
from .replay_precision import validate_rollout_precision


def pack(value: dict) -> bytes:
    """IPC 传输普通字节，避免 Windows 跨进程张量句柄依赖发送进程的生命周期。"""
    stream = io.BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def unpack(value: bytes) -> dict:
    return torch.load(io.BytesIO(value), map_location="cpu", weights_only=True)


def merge_rollouts(batches: list[dict], pids: list[int], version: int) -> dict:
    if len(batches) != len(pids) or len(set(pids)) != len(pids) or not batches:
        raise ValueError("并行轨迹必须来自互不相同的完整环境集合")
    first = batches[0]
    for batch in batches:
        validate_rollout_precision(batch)
    contract = ("policy_version", "reward_hash", "decision_rule_version", "input_schema",
                "network_version", "ppo_observation_schema", "action_schema", "action_ids",
                "execution_hash", "policy_distribution", "numerical_precision")
    result = {name: first[name] for name in contract}
    metadata = []
    for env_id, (batch, pid) in enumerate(zip(batches, pids)):
        if batch["policy_version"] != version or any(batch[name] != first[name] for name in contract):
            raise ValueError("各环境的策略版本、奖励或动作协议不一致，拒绝合并")
        count = len(batch["data"]["action"])
        if count < 2 or len(batch["metadata"]) != count:
            raise ValueError("环境提交了空轨迹或不完整元数据")
        for group in ("data", "observations", "next_observations"):
            if set(batch[group]) != set(first[group]):
                raise ValueError(f"环境轨迹字段不一致：{group}")
            if any(len(tensor) != count for tensor in batch[group].values()):
                raise ValueError(f"环境轨迹列长度不一致：{group}")
        if memory_count(batch["policy_memories"]) != count:
            raise ValueError("环境轨迹缺少 TCN 历史")
        memory = batch["policy_memories"]
        if isinstance(memory, dict) and "raw_frames" in memory:
            # 合并前检查本环境的界限，坏索引不能借用下一环境的帧来通过验证。
            validate_frame_history(memory["raw_frames"], count, memory["window"] + 1, batch["observations"])
        # 只截断 GAE/循环序列；保留 terminated 和真实 bootstrap，不能伪造死亡。
        batch["data"]["boundary"] = batch["data"]["boundary"].clone()
        batch["data"]["boundary"][-1] = True
        for row in batch["metadata"]:
            item = dict(row, env_id=env_id, game_pid=pid)
            if item.get("decision_id") is not None:
                item["decision_id"] = f"env{env_id}:{item['decision_id']}"
            metadata.append(item)
    for group in ("data", "observations", "next_observations"):
        result[group] = {key: torch.cat([batch[group][key] for batch in batches], dim=0)
                         for key in first[group]}
    result["policy_memories"] = merge_memories([batch["policy_memories"] for batch in batches])
    result["metadata"] = metadata
    result["round_summaries"] = [{**row, "env_id": env_id, "game_pid": pids[env_id]}
                                 for env_id, batch in enumerate(batches) for row in batch.get("round_summaries", [])]
    return result
