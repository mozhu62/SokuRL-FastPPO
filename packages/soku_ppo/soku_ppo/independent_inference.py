"""各 Worker 独立的完整 Graph 推理及 CPU 采样接口，不使用中央推理服务。"""
from __future__ import annotations

import time
from collections import deque

import torch

from soku_iql.live.streaming_tcn import StreamingTCN
from .batched_actor_graph import BatchedActorGraph
from .independent_buffers import IndependentObservationBuffers
from .independent_graph import IndependentGraphTCN
from .fused_actor_graph import FusedActorCriticGraph
from .live_diagnostics import LiveDiagnostics
from .replay_precision import reject_policy_amp, assert_policy_precision


class IndependentInference:
    requires_startup_warmup = True
    require_post_send_frame = True
    output_device = torch.device("cpu")
    last_batch_size = 1

    def __init__(self, model, device, *, cuda_graph=True, amp=False, fused_single_frame=True):
        reject_policy_amp(amp)
        assert_policy_precision()
        self.model, self.device = model, torch.device(device)
        self.size = int(model.context_frames)
        self.amp = bool(amp and self.device.type == "cuda")
        self.actor_graph = BatchedActorGraph(model, self.device, cuda_graph, env_count=1)
        self.tcn = (IndependentGraphTCN(model.actor.tcn, self.device, self.amp)
                    if cuda_graph and self.device.type == "cuda" else StreamingTCN(model.actor.tcn))
        self.buffers = IndependentObservationBuffers(model, self.device)
        self.single = (FusedActorCriticGraph(model, self.tcn, self.actor_graph)
                       if fused_single_frame and isinstance(self.tcn, IndependentGraphTCN) else None)
        self.diagnostics = LiveDiagnostics()
        self.startup_ready = False
        self.reset()

    def reset(self):
        self.history_generation = getattr(self, "history_generation", 0) + 1
        self.rows = deque(maxlen=self.size)
        self.features, self.cpu_keys = {}, set()
        self.cpu_history = torch.empty(self.size, 228)
        self.history_valid = torch.ones(1, self.size - 1, dtype=torch.bool)
        self.stream_key = None
        self.temporal = None
        self.processed_frames = 0
        self.last_backend = "independent_reset"
        if isinstance(self.tcn, IndependentGraphTCN):
            self.tcn.reset()
        else:
            self.tcn = StreamingTCN(self.model.actor.tcn)
        self.diagnostics.count("history_resets")

    def append(self, payload, observation):
        key = (int(payload.gameProcessId), int(payload.currentRound), int(payload.battleFrame))
        if self.rows and key == self.rows[-1][0]:
            return
        if self.rows and (key[:2] != self.rows[-1][0][:2] or key[2] != self.rows[-1][0][2] + 1):
            self.reset()
        if len(self.rows) == self.size:
            expired = self.rows[0][0]
            self.features.pop(expired, None)
            self.cpu_keys.discard(expired)
        self.rows.append((key, observation))

    @property
    def ready(self):
        return len(self.rows) == self.size

    def policy_memory(self):
        if not self.ready or len(self.cpu_keys) != self.size:
            raise ValueError("独立推理缺少本次决策的真实前导历史")
        # 用连续环形缓冲代替逐动作 stack 255 个小 Tensor，仍排除当前决策帧。
        begin = self.rows[0][0][2] % self.size
        ordered = (self.cpu_history if begin == 0 else
                   torch.cat((self.cpu_history[begin:], self.cpu_history[:begin])))
        return self.model._pack(ordered[:-1][None], self.history_valid)

    def raw_policy_window(self):
        if not self.ready:
            raise ValueError("原始策略窗口尚未就绪")
        # 仅快照引用；每个观测由采集器新建，Rollout 只复制新增帧，避免逐决策复制 256 帧。
        return tuple(((self.history_generation, *key), obs) for key, obs in self.rows)

    @torch.inference_mode()
    def load_weights(self, weights):
        # 不替换 Parameter 存储，已捕获 Graph 继续引用原地址，避免每轮重新捕获。
        self.model.load_state_dict(weights, strict=True)
        self.reset()
        self.startup_ready = False

    @torch.inference_mode()
    def forward(self):
        if not self.ready:
            raise ValueError(f"独立推理需要 {self.size} 帧真实连续历史")
        started = time.perf_counter()
        self.last_timings = {}
        key, observation = self.rows[-1]
        if self.single is not None and self.single.can_replay(self.stream_key, key):
            logits, value, encoded, temporal, packet = self.single.forward(observation)
            # 融合输出下次 replay 会被覆盖，跨路径使用的历史必须持有独立存储。
            self.features[key] = encoded[0].clone()
            self.temporal = temporal.clone()
            self.stream_key = key
            self.processed_frames = 1
            return self._finish_forward(logits, value, encoded, [(key, observation)], packet,
                                        started, False, self.tcn.last_path)
        pending = [(key, obs) for key, obs in self.rows if key not in self.features]
        first = self.rows[0][0]
        seed = self.stream_key is None or self.stream_key[:2] != first[:2] or self.stream_key[2] < first[2] - 1
        sizes = self.buffers.pack([obs for _, obs in pending], observation)
        self.last_timings["policy_input_pack"] = time.perf_counter() - started
        obs = self.buffers.upload(sizes)
        encoded = None
        if pending:
            # Graph 输出地址下次会被覆盖，历史必须持有独立编码副本。
            encoded = self.actor_graph.encode(obs).clone()
            if tuple(encoded.shape) != (len(pending), 228):
                raise ValueError("独立推理状态特征形状错误")
            self.features.update({key: value for (key, _), value in zip(pending, encoded.unbind(0))})
        if seed:
            if isinstance(self.tcn, IndependentGraphTCN):
                self.tcn.reset()
            else:
                self.tcn = StreamingTCN(self.model.actor.tcn)
            self.stream_key = None
        fresh = [key for key, _ in self.rows if self.stream_key is None or key[2] > self.stream_key[2]]
        self.processed_frames = len(fresh)
        if fresh:
            features = torch.stack([self.features[key] for key in fresh])[None]
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                self.temporal = self.tcn.forward(features)[:, -1].clone()
            self.stream_key = fresh[-1]
        path = getattr(self.tcn, "last_path", "streaming_eager")
        state = self.features[self.rows[-1][0]][None]
        logits, value = self.actor_graph.head(obs, state, self.temporal)
        pieces = [logits.reshape(-1), value.reshape(-1)]
        if encoded is not None:
            pieces.append(encoded.reshape(-1))
        return self._finish_forward(logits, value, encoded, pending, torch.cat(pieces), started, seed, path)

    def _finish_forward(self, logits, value, encoded, pending, packet, started, seed, path):
        self.last_backend = "independent_full_" + path
        # 只做一次结果回传；NaN 检查、分布、采样和统计随后全部在 CPU 上完成。
        before_copy = time.perf_counter()
        self.last_timings["policy_submit"] = before_copy - started - self.last_timings.get("policy_input_pack", 0.)
        packet = packet.cpu()
        self.last_timings["policy_result_wait"] = time.perf_counter() - before_copy
        if not bool(torch.isfinite(packet).all()):
            raise ValueError("独立推理状态特征或输出包含 NaN/Inf")
        count = logits.numel()
        cpu_logits = packet[:count].reshape(logits.shape)
        cpu_value = packet[count:count + value.numel()].reshape(value.shape)
        if encoded is not None:
            copied = packet[count + value.numel():].reshape(len(pending), 228)
            if len(pending) == 1:
                self.cpu_history[pending[0][0][2] % self.size].copy_(copied[0])
            else:
                indices = torch.tensor([key[2] % self.size for key, _ in pending], dtype=torch.long)
                self.cpu_history.index_copy_(0, indices, copied)
            self.cpu_keys.update(key for key, _ in pending)
        elapsed = (time.perf_counter() - started) * 1000
        self.diagnostics.observe(**{("seed_forward_ms" if seed else "steady_forward_ms"): elapsed})
        self.diagnostics.count("path:" + path)
        self.diagnostics.count("responses")
        self.diagnostics.state(history_frames=len(self.rows), backend=self.last_backend,
                               processed_frames=self.processed_frames, graph_segments=getattr(self.tcn, "last_segments", 0),
                               encoder_graph=bool(self.actor_graph.encoders), head_graph=bool(self.actor_graph.heads),
                               fused_single_frame=self.single is not None)
        self.startup_ready = True
        return cpu_logits, cpu_value
