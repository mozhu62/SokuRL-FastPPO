"""迁移 IQL 增量 TCN；增加缺帧 mask 和决策末帧的缓存提交边界。"""
import torch
from torch.nn import functional as F
from soku_iql.live.streaming_tcn import StreamingTCN


class DecisionStreamingTCN(StreamingTCN):
    def __init__(self, model):
        # 沿用旧推理器对 kernel、dilation、LayerNorm 等结构的兼容检查。
        super().__init__(model)
        self.work = {}
        self.pairs = {}
        self.updated = {}

    def _conv(self, key, conv, values):
        delay, length = conv.dilation[0], values.shape[1]
        previous = self.cache.get(key)
        if previous is None:
            previous = values.new_zeros((values.shape[0], delay, values.shape[-1]))
        shape = (values.shape[0], values.shape[-1], delay + length)
        work = self.work.get(key)
        # 迁移旧 BatchCacheTCN 的 NCT 连续工作区，避免逐层 cat 后再隐式转置复制。
        if work is None or tuple(work.shape) != shape:
            work = values.new_empty(shape)
            self.work[key] = work
        work[:, :, :delay].copy_(previous.transpose(1, 2))
        work[:, :, delay:].copy_(values.transpose(1, 2))
        # 迁移旧 FixedCacheTCN.compact 的两点卷积展开，扩展到一批新增帧。
        # 每个输出只读取 t-delay 和 t 两点，展开权重顺序保持 [输入通道,时间点]。
        pair_shape = (values.shape[0], length, values.shape[-1], 2)
        pair = self.pairs.get(key)
        if pair is None or tuple(pair.shape) != pair_shape:
            pair = values.new_empty(pair_shape)
            self.pairs[key] = pair
        pair[..., 0].copy_(work[:, :, :length].transpose(1, 2))
        pair[..., 1].copy_(values)
        result = F.linear(pair.flatten(-2), conv.weight.flatten(1), conv.bias)
        # 当前帧的 Executor 意图是本次决策快照；只提交它之前的稳定历史。
        self.updated[key] = work[:, :, -(delay + 1):-1].transpose(1, 2).clone()
        return result

    @torch.inference_mode()
    def forward(self, features, valid, cache=None):
        if self.model.training or features.ndim != 3 or features.shape[1] < 1:
            raise ValueError("增量 TCN 只接受 eval 模型和非空帧序列")
        if valid.shape != features.shape[:2]:
            raise ValueError("增量 TCN 帧 mask 维度不匹配")
        self.cache, self.updated = cache or {}, {}
        mask = valid[..., None].to(features.dtype)
        values = self.model.projection(features) * mask
        values = F.silu(values + self.model.stem_norm(self._conv("stem", self.model.stem, values))) * mask
        for index, block in enumerate(self.model.blocks):
            temporal = F.silu(block.norm1(self._conv((index, 1), block.conv1, values))) * mask
            temporal = block.norm2(self._conv((index, 2), block.conv2, temporal))
            values = F.silu(values + temporal) * mask
        return values, self.updated
