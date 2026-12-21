"""单环境增量 TCN：按真实长度分段回放，不补零、不推进虚构帧。"""
import torch

from soku_iql.live.batch_graph_candidate import BatchGraphCandidate
from soku_iql.live.graph_tcn import BatchCacheTCN

from .batched_actor_graph import capture_inference_graph
from .replay_precision import reject_policy_amp, assert_policy_precision


class IndependentGraphTCN(BatchGraphCandidate):
    @torch.inference_mode()
    def __init__(self, model, device, amp=False):
        reject_policy_amp(amp)
        assert_policy_precision()
        super().__init__(model, device, amp, lengths=(2, 3, 4, 6, 7, 8, 18))
        self.segment_lengths = sorted((*self.graphs, 1), reverse=True)
        self.seed_core = BatchCacheTCN(model)
        self.seed_core.cache = self.core.cache
        self.seed_input = torch.zeros(1, model.context_frames, model.input_dim, device=device)

        def seed():
            # 与 IQL 一致：整窗初始化先清空每层历史，预热和旧回合不能混入新窗口。
            for cache in self.seed_core.cache.values():
                cache.zero_()
            return self.seed_core.forward(self.seed_input)

        self.seed_graph, self.seed_output = capture_inference_graph(seed, device)
        self.clear_graph, _ = capture_inference_graph(
            lambda: tuple(cache.zero_() for cache in self.core.cache.values()), device)
        self.last_segments = 0
        self.reset()

    @torch.inference_mode()
    def forward(self, features):
        self.last_segments = 0
        if not self.seeded:
            if features.shape[1] == self.model.context_frames:
                return super().forward(features)
            # 短历史从全零逐层缓存处理真实帧，复用已捕获分段，避免开战首次走 eager。
            self.clear_graph.replay()
            self.seeded = True
        remaining = int(features.shape[1])
        if remaining < 1:
            raise ValueError("增量 TCN 必须收到至少一帧")
        offset = 0
        while remaining:
            length = next(size for size in self.segment_lengths if size <= remaining)
            output = super().forward(features[:, offset:offset + length])
            offset += length
            remaining -= length
            self.last_segments += 1
        # 所有片段共享同一组原地时序缓存；只读取最后真实帧的输出。
        if self.last_segments > 1:
            self.last_path = "segment_graph"
        return output
