"""从 PPO 独立推理移植的缓冲与策略 Graph，不依赖 PPO 或价值网络。"""
from math import prod

import torch


SHAPES = {
    "state_continuous": (18,), "state_categorical": (5,),
    "state_optional_continuous": (4,), "state_optional_mask": (4,),
    "previous_joint_action_id": (), "previous_action_duration": (1,), "tactical_state": (9,),
    **{f"{side}_{name}": shape for side in ("self", "opponent") for name, shape in (
        ("skill_categorical", (4,)), ("skill_mask", (4,)),
        ("object_numerical", (3, 8)), ("object_categorical", (3, 2)), ("object_mask", (3,)))},
}


def dtype_for(name):
    if name.endswith("_mask"):
        return torch.bool
    return torch.long if "categorical" in name or name == "previous_joint_action_id" else torch.float32


class ObservationBuffers:
    def __init__(self, size, device):
        self.device = device
        capacities = {}
        for name, shape in SHAPES.items():
            dtype = dtype_for(name)
            capacities[dtype] = capacities.get(dtype, 0) + prod(shape) * (1 if "_object_" in name else size)
        self.host = {dt: torch.empty(n, dtype=dt, pin_memory=True) for dt, n in capacities.items()}
        self.gpu = {dt: torch.empty(n, dtype=dt, device=device) for dt, n in capacities.items()}

    def upload(self, pending, current):
        # 上次 forward 的结果回传结束后才复用锁页缓冲；三种 dtype 分别合并上传。
        offsets = {dt: 0 for dt in self.host}
        layout = {}
        for name, shape in SHAPES.items():
            rows = [current] if "_object_" in name else pending
            if not rows:
                continue
            dtype = dtype_for(name)
            values = [torch.from_numpy(row[name]) for row in rows]
            if any(tuple(v.shape) != shape or v.dtype != dtype for v in values):
                raise ValueError(f"策略输入格式不匹配：{name}")
            begin, end = offsets[dtype], offsets[dtype] + len(rows) * prod(shape)
            torch.stack(values, out=self.host[dtype][begin:end].view(len(rows), *shape))
            layout[name] = dtype, begin, end, (len(rows), *shape)
            offsets[dtype] = end
        for dtype, count in offsets.items():
            if count:
                self.gpu[dtype][:count].copy_(self.host[dtype][:count], non_blocking=True)
        return {name: self.gpu[dt][begin:end].view(shape) for name, (dt, begin, end, shape) in layout.items()}


class ActorGraph:
    @torch.inference_mode()
    def __init__(self, model, device, amp):
        self.model, self.device, self.amp = model, device, amp
        self.encoders = {}
        with torch.cuda.device(device):
            size = 1
            while size <= model.tcn.context_frames:
                obs = {name: torch.zeros((size, *shape), dtype=dtype_for(name), device=device)
                       for name, shape in SHAPES.items() if "_object_" not in name}
                graph, output = self.capture(lambda: model.state_features(obs))
                self.encoders[size] = obs, graph, output
                size *= 2
            self.objects = {name: torch.zeros((1, *shape), dtype=dtype_for(name), device=device)
                            for name, shape in SHAPES.items() if "_object_" in name}
            self.state = torch.zeros(1, model.memory_dim, device=device)
            self.temporal = torch.zeros(1, model.tcn.output_dim, device=device)
            self.head_graph, self.output = self.capture(self.head_call)

    def capture(self, call):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.float16, enabled=self.amp, cache_enabled=False):
            for _ in range(3):
                call()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp, cache_enabled=False):
            with torch.cuda.graph(graph, stream=stream):
                output = call()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        return graph, output

    def head_call(self):
        return self.model._fuse(self.model.current_encoder.forward_features(self.state),
                                self.temporal, self.model.encode_objects(self.objects))

    def encode(self, obs):
        length = len(obs["state_continuous"])
        size = next(n for n in self.encoders if n >= length)
        buffers, graph, output = self.encoders[size]
        for name, buffer in buffers.items():
            buffer[:length].copy_(obs[name])
        graph.replay()
        # Graph 的输出会被下次覆盖，历史特征必须保留独立存储。
        return output[:length].clone()

    def head(self, obs, state, temporal):
        for name, buffer in self.objects.items():
            buffer.copy_(obs[name])
        self.state.copy_(state)
        self.temporal.copy_(temporal)
        self.head_graph.replay()
        return self.output


class FullPolicyGraph:
    @torch.inference_mode()
    def __init__(self, model, device, amp, tcn=None, fused=False):
        self.model = model
        self.buffers = ObservationBuffers(model.tcn.context_frames, device)
        self.actor = ActorGraph(model, device, amp)
        self.single = None
        if fused:
            from .fused_policy_graph import FusedSingleFrame
            self.single = FusedSingleFrame(model, tcn, self.actor)
            from .graph_tcn import BatchCacheTCN
            seed_core = BatchCacheTCN(model.tcn)
            seed_core.cache = tcn.core.cache
            tcn.seed_input = torch.zeros(1, model.tcn.context_frames, model.memory_dim, device=device)

            def seed():
                # 每次重建显式清空全部层历史，不把捕获预热或上个回合带入新窗口。
                for cache in seed_core.cache.values():
                    cache.zero_()
                return seed_core.forward(tcn.seed_input)

            tcn.seed_graph, tcn.seed_output = self.actor.capture(seed)
            tcn.seed_core = seed_core

    def logits(self, window, timing=None):
        if (self.single is not None and window.graph.seeded and window.stream_key is not None
                and window.stream_key[:2] == window.key[:2] and window.key[2] == window.stream_key[2] + 1):
            return self.single.forward(window, timing)
        pending = [(key, obs) for key, obs in window.rows if key not in window.features]
        obs = self.buffers.upload([row for _, row in pending], window.rows[-1][1])
        if timing: timing.mark("pack_upload_submit")
        encoded = self.actor.encode(obs) if pending else None
        if encoded is not None:
            window.features.update(zip((key for key, _ in pending), encoded.unbind(0)))
        if timing: timing.mark("encoder_submit")
        first = window.rows[0][0]
        window.rebuilt = window.stream_key is None or window.stream_key[:2] != first[:2] or window.stream_key[2] < first[2] - 1
        if window.rebuilt:
            window.graph.reset()
            window.stream_key = None
        fresh = [key for key, _ in window.rows if window.stream_key is None or key[2] > window.stream_key[2]]
        window.processed_frames = len(fresh)
        if fresh:
            chunk = torch.stack([window.features[key] for key in fresh])[None]
            window.temporal = window.graph.forward(chunk)[:, -1].clone()
            window.stream_key = fresh[-1]
        if timing: timing.mark("tcn_submit")
        logits = self.actor.head(obs, window.features[window.key][None], window.temporal)
        # 合并设备侧检查标志与 logits，一次回传并同步；不逐字段 .item() 阻塞。
        valid = torch.isfinite(logits).all()
        if encoded is not None:
            valid = valid & torch.isfinite(encoded).all()
        packet = torch.cat((logits.flatten().float(), valid.reshape(1).float())).cpu()
        if timing: timing.mark("head_and_result_wait")
        if not bool(packet[-1]):
            raise ValueError("策略特征或输出含 NaN/Inf")
        return packet[:-1].reshape(1, -1)
