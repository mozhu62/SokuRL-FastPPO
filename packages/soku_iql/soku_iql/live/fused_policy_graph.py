"""稳态单帧策略一次 replay，共用 TCN 的缓存和选定的等价计算路径。"""
import numpy as np
import torch

from .actor_graph import SHAPES, dtype_for


class FusedSingleFrame:
    @torch.inference_mode()
    def __init__(self, model, tcn, actor):
        self.tcn = tcn
        self.host, self.gpu, self.observation, self.views = {}, {}, {}, {}
        capacities = {}
        for name, shape in SHAPES.items():
            dtype = dtype_for(name)
            capacities[dtype] = capacities.get(dtype, 0) + int(np.prod(shape))
        offsets = {dtype: 0 for dtype in capacities}
        for dtype, count in capacities.items():
            self.host[dtype] = torch.zeros(count, dtype=dtype, pin_memory=True)
            self.gpu[dtype] = torch.zeros(count, dtype=dtype, device=actor.device)
        for name, shape in SHAPES.items():
            dtype = dtype_for(name)
            begin, end = offsets[dtype], offsets[dtype] + int(np.prod(shape))
            self.views[name] = self.host[dtype][begin:end].numpy().reshape(shape)
            self.observation[name] = self.gpu[dtype][begin:end].view(1, *shape)
            offsets[dtype] = end

        def forward():
            encoded = model.state_features(self.observation)
            temporal = tcn.core.forward(encoded[:, None])[:, -1]
            logits = model._fuse(model.current_encoder.forward_features(encoded), temporal,
                                 model.encode_objects(self.observation))
            valid = torch.isfinite(encoded).all() & torch.isfinite(logits).all()
            packet = torch.cat((logits.flatten().float(), valid.reshape(1).float()))
            return packet, encoded, temporal

        # 捕获预热会改动缓存，但 seeded=False；首个真实窗口仍完整覆盖所有缓存。
        self.graph, self.outputs = actor.capture(forward)

    def forward(self, window, timing):
        observation = window.rows[-1][1]
        for name, target in self.views.items():
            value = observation[name]
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"单帧输入格式不匹配：{name}")
            np.copyto(target, value)
        for dtype, host in self.host.items():
            self.gpu[dtype].copy_(host, non_blocking=True)
        if timing: timing.mark("pack_upload_submit")
        self.graph.replay()
        packet, encoded, temporal = self.outputs
        # 与多帧路径交替时仍需独立历史特征，不能保存下次 replay 会覆盖的视图。
        window.features[window.key] = encoded[0].clone()
        window.temporal = temporal.clone()
        result = packet.cpu()
        if timing: timing.mark("fused_policy_result_wait")
        if not bool(result[-1]):
            raise ValueError("单帧策略特征或输出含 NaN/Inf")
        window.stream_key = window.key
        window.processed_frames, window.rebuilt = 1, False
        self.tcn.last_path = "fused_single_frame_graph"
        return result[:-1].reshape(1, -1)
