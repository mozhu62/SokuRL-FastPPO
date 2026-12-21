"""语义动作只适配旧批量推理接口；网络、FP32 精度和每侧真实历史保持不变。"""
import time

import torch

from soku_ppo.batched_actor_graph import BatchedActorGraph
from soku_ppo.batched_tcn import BatchedStreamingTCN
from soku_ppo.independent_buffers import IndependentObservationBuffers
from .frame_history import FRAME_HISTORY
from .keyframe_cuda import _legacy_model, _legacy_observation


class KeyframeBatchCudaInference:
    @torch.inference_mode()
    def __init__(self, model, device, env_count):
        self.device = torch.device(device)
        self.model = model
        adapter = _legacy_model(model)
        self.actor = BatchedActorGraph(adapter, self.device, True, env_count=env_count)
        self.buffers = IndependentObservationBuffers(adapter, self.device, env_count=env_count)
        self.temporal = BatchedStreamingTCN(adapter.actor.tcn, self.device, True, False, env_count)
        self.last = {}

    def reset(self, env_id=None):
        self.temporal.reset(env_id)
        if env_id is None:
            self.last.clear()
        else:
            self.last.pop(env_id, None)

    @torch.inference_mode()
    def forward(self, requests):
        started = time.perf_counter()
        owners, pending, current, ends = [], [], [], []
        chunks, outputs, counts = {}, {}, {}
        for env_id, frames in requests.items():
            counts[env_id] = len(frames)
            if not frames:
                if env_id not in self.last:
                    raise ValueError("空增量请求尚无对应策略输出")
                outputs[env_id] = self.last[env_id]
                continue
            owners.append(env_id)
            begin = len(pending)
            pending.extend(_legacy_observation(frame) for frame in frames)
            chunks[env_id] = (begin, len(pending))
            current.append(pending[-1])
            ends.append(len(pending)-1)
            if env_id not in self.temporal.seeded and len(frames) < FRAME_HISTORY:
                # reset 已清空逐层缓存；真实短前缀直接走旧分段 Graph，不补虚构帧。
                self.temporal.seeded.add(env_id)
        if not owners:
            return outputs, counts, {}
        packed = self.buffers.pack(pending, current)
        packed_at = time.perf_counter()
        observation = self.buffers.upload(packed)
        encoded = self.actor.encode(observation)
        temporal, _ = self.temporal.forward({env_id: encoded[begin:end]
            for env_id, (begin, end) in chunks.items()})
        state = torch.stack([encoded[end] for end in ends])
        logits, values = self.actor.head(observation, state, torch.stack([temporal[i] for i in owners]))
        packet = torch.cat((logits.reshape(-1), values.reshape(-1),
                            torch.isfinite(encoded).all().reshape(1).to(logits.dtype)))
        submitted = time.perf_counter()
        packet = packet.cpu()
        copied = time.perf_counter()
        if not torch.isfinite(packet).all() or not bool(packet[-1]):
            raise FloatingPointError("批量推理返回非有限状态或策略输出")
        width = logits.numel()
        cpu_logits, cpu_values = packet[:width].view_as(logits), packet[width:-1].view_as(values)
        for row, env_id in enumerate(owners):
            outputs[env_id] = (cpu_logits[row:row+1], cpu_values[row:row+1])
            self.last[env_id] = outputs[env_id]
        return outputs, counts, dict(policy_input_pack=packed_at-started,
            policy_submit=submitted-packed_at, policy_result_wait=copied-submitted,
            policy_batch_forward=copied-started)
