"""独立与中央推理共用的观测传输缓冲；上一次结果同步完成后才重新填写。"""
from math import prod

import numpy as np
import torch

from .input_schema import observation_dtype, observation_shapes


class IndependentObservationBuffers:
    def __init__(self, model, device, env_count=1):
        self.device = device
        self.fields = []
        capacities = {}
        for name, shape in observation_shapes(model.spec).items():
            count = env_count if "_object_" in name else model.context_frames * env_count
            dtype = observation_dtype(name)
            self.fields.append((name, shape, dtype, prod(shape)))
            capacities[dtype] = capacities.get(dtype, 0) + count * prod(shape)
        # 保留整数/布尔的原始类型，按类型合并为三块传输，避免逐字段提交小拷贝。
        self.host = {dtype: torch.empty(size, dtype=dtype, pin_memory=device.type == "cuda")
                     for dtype, size in capacities.items()}
        self.gpu = {dtype: torch.empty(size, dtype=dtype, device=device) for dtype, size in capacities.items()}

    def pack(self, pending, current):
        offsets = {dtype: 0 for dtype in self.host}
        layout = {}
        current_rows = [current] if isinstance(current, dict) else current
        for name, shape, dtype, width in self.fields:
            observations = current_rows if "_object_" in name else pending
            if not observations:
                continue
            rows = [obs[name] for obs in observations]
            begin = offsets[dtype]
            end = begin + len(rows) * width
            if end > self.host[dtype].numel():
                raise ValueError(f"推理观测超出预分配缓冲容量：{name}")
            target = self.host[dtype][begin:end].view(len(rows), *shape)
            if all(isinstance(row, (np.ndarray, np.generic)) for row in rows):
                # 原始帧已经是 NumPy；直接填锁页缓冲，避免每个字段逐帧创建临时 Tensor。
                np.stack(rows, out=target.numpy(), casting="no")
            else:
                rows = [torch.as_tensor(row) for row in rows]
                if any(row.dtype != dtype or tuple(row.shape) != shape for row in rows):
                    raise ValueError(f"推理观测类型或形状错误：{name}")
                torch.stack(rows, out=target)
            layout[name] = (dtype, begin, end, (len(rows), *shape))
            offsets[dtype] = end
        return layout, offsets

    def upload(self, packed):
        layout, sizes = packed
        for dtype, count in sizes.items():
            if count:
                self.gpu[dtype][:count].copy_(self.host[dtype][:count], non_blocking=self.device.type == "cuda")
        return {name: self.gpu[dtype][begin:end].view(shape)
                for name, (dtype, begin, end, shape) in layout.items()}


class SingleObservationBuffers:
    """单帧字段视图只建立一次，直接填写锁页内存供融合 Graph 使用。"""

    def __init__(self, model, device):
        shapes = observation_shapes(model.spec)
        capacities = {}
        for name, shape in shapes.items():
            dtype = observation_dtype(name)
            capacities[dtype] = capacities.get(dtype, 0) + prod(shape)
        self.host = {dtype: torch.zeros(size, dtype=dtype, pin_memory=True)
                     for dtype, size in capacities.items()}
        self.gpu = {dtype: torch.zeros(size, dtype=dtype, device=device)
                    for dtype, size in capacities.items()}
        self.views, self.observation = {}, {}
        offsets = {dtype: 0 for dtype in capacities}
        for name, shape in shapes.items():
            dtype = observation_dtype(name)
            begin, end = offsets[dtype], offsets[dtype] + prod(shape)
            self.views[name] = self.host[dtype][begin:end].numpy().reshape(shape)
            self.observation[name] = self.gpu[dtype][begin:end].view(1, *shape)
            offsets[dtype] = end

    def upload(self, observation):
        for name, target in self.views.items():
            value = observation[name]
            if isinstance(value, torch.Tensor):
                if value.device.type != "cpu":
                    raise ValueError(f"单帧观测必须在 CPU 上：{name}")
                value = value.detach().numpy()
            if not isinstance(value, np.ndarray) or value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"单帧观测类型或形状错误：{name}")
            np.copyto(target, value, casting="no")
        # 调用方完成结果回传后才会再次填写；每种原始 dtype 只提交一次传输。
        for dtype, host in self.host.items():
            self.gpu[dtype].copy_(host, non_blocking=True)
