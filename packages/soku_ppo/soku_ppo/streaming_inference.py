from __future__ import annotations

from collections import deque

import torch

from soku_iql.live.streaming_tcn import StreamingTCN
from .batched_actor_graph import BatchedActorGraph
from .fused_actor_graph import FusedActorCriticGraph
from .independent_buffers import IndependentObservationBuffers
from .independent_graph import IndependentGraphTCN
from .replay_precision import reject_policy_amp, assert_policy_precision


class StreamingActorCritic:
    """实战逐帧 TCN 推理器；训练仍使用 ActorCritic.forward_sequence 的完整序列前向。"""

    def __init__(self, model, device: torch.device, *, cuda_graph: bool = True, amp: bool = False,
                 fused_single_frame: bool = True):
        reject_policy_amp(amp)
        assert_policy_precision()
        self.model = model
        self.device = torch.device(device)
        self.size = int(model.context_frames)
        self.rows = deque(maxlen=self.size)
        self.features: dict[tuple[int, int, int], torch.Tensor] = {}
        self.stream = None
        self.stream_key = None
        self.temporal = None
        self.amp = bool(amp and self.device.type == "cuda")
        self.graph = (
            IndependentGraphTCN(model.actor.tcn, self.device, self.amp)
            if cuda_graph and self.device.type == "cuda"
            else None
        )
        self.actor_graph = BatchedActorGraph(model, self.device, cuda_graph, env_count=1)
        self.buffers = IndependentObservationBuffers(model, self.device)
        self.single = (FusedActorCriticGraph(model, self.graph, self.actor_graph)
                       if fused_single_frame and self.graph is not None else None)
        self.last_backend = "not_run"
        self.processed_frames = 0

    def reset(self) -> None:
        if self.graph is not None:
            self.graph.reset()
        self.rows.clear()
        self.features.clear()
        self.stream = None
        self.stream_key = None
        self.temporal = None
        self.last_backend = "reset"
        self.processed_frames = 0

    def append(self, payload, observation: dict) -> None:
        key = (int(payload.gameProcessId), int(payload.currentRound), int(payload.battleFrame))
        if self.rows and key == self.rows[-1][0]:
            return
        if self.rows and (key[:2] != self.rows[-1][0][:2] or key[2] != self.rows[-1][0][2] + 1):
            self.reset()
        if len(self.rows) == self.size:
            self.features.pop(self.rows[0][0], None)
        self.rows.append((key, observation))

    @property
    def ready(self) -> bool:
        return len(self.rows) == self.size

    def policy_memory(self) -> torch.Tensor:
        """返回当前决策帧之前的真实连续历史，供 PPO 序列重算使用。"""
        if not self.ready or any(key not in self.features for key, _ in list(self.rows)[:-1]):
            raise ValueError("Streaming TCN 尚未建立完整策略历史")
        states = torch.stack([self.features[key] for key, _ in list(self.rows)[:-1]])[None]
        valid = torch.ones(states.shape[:2], dtype=torch.bool, device=states.device)
        return self.model._pack(states, valid)

    @torch.inference_mode()
    def forward(self):
        if not self.ready:
            raise ValueError(f"TCN 连续历史不足 {self.size} 帧（当前 {len(self.rows)}）")
        key, observation = self.rows[-1]
        if self.single is not None and self.single.can_replay(self.stream_key, key):
            logits, value, encoded, temporal, packet = self.single.forward(observation)
            self.features[key] = encoded[0].clone()
            self.temporal = temporal.clone()
            self.stream_key = key
            self.processed_frames = 1
            self.last_backend = self.graph.last_path
            return self._checked_outputs(logits, value, packet)
        pending = [(key, obs) for key, obs in self.rows if key not in self.features]
        obs = self.buffers.upload(self.buffers.pack([row for _, row in pending], observation))
        encoded = None
        if pending:
            encoded = self.actor_graph.encode(obs).clone()
            if encoded.shape != (len(pending), 228):
                raise ValueError("Streaming TCN 状态特征形状错误")
            self.features.update({key: value for (key, _), value in zip(pending, encoded.unbind(0))})

        first = self.rows[0][0]
        if self.stream_key is None or self.stream_key[:2] != first[:2] or self.stream_key[2] < first[2] - 1:
            self.stream = self.graph if self.graph is not None else StreamingTCN(self.model.actor.tcn)
            if self.graph is not None:
                self.graph.reset()
            self.stream_key = None
        fresh = [key for key, _ in self.rows if self.stream_key is None or key[2] > self.stream_key[2]]
        self.processed_frames = len(fresh)
        if fresh:
            values = torch.stack([self.features[key] for key in fresh])[None]
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                self.temporal = self.stream.forward(values)[:, -1].clone()
            self.stream_key = fresh[-1]
        self.last_backend = self.graph.last_path if self.graph is not None else "streaming_eager"

        state = self.features[key][None]
        logits, value = self.actor_graph.head(obs, state, self.temporal)
        pieces = [logits.reshape(-1), value.reshape(-1)]
        if encoded is not None:
            pieces.append(encoded.reshape(-1))
        return self._checked_outputs(logits, value, torch.cat(pieces))

    def _checked_outputs(self, logits, value, packet):
        # 在一次同步中校验全部新增编码和 Actor/Critic 输出，也保证锁页输入可安全复用。
        if not bool(torch.isfinite(packet).all()):
            raise ValueError("Streaming TCN 状态特征或输出包含 NaN/Inf")
        # 单环境入口保留原输出设备和 RNG；返回副本避免下一次 Graph 改写已交付结果。
        return logits.clone(), value.clone()
