"""捕获既有 BC/IQL FP32 模块的 CPU 执行图；不改变参数、输入或动作采样。"""
import time
import warnings

import numpy as np
import torch
from torch import nn

from soku_ppo.input_schema import observation_dtype, observation_shapes
from soku_ppo.replay_precision import assert_policy_precision
from .frame_history import FRAME_HISTORY
from .streaming_tcn import DecisionStreamingTCN


class _DecisionForward(nn.Module):
    def __init__(self, model, names, cache_keys):
        super().__init__()
        self.model, self.names, self.cache_keys = model, names, cache_keys

    def forward(self, values, cache):
        observation = dict(zip(self.names, values))
        backbone = self.model.backbone
        features = backbone.state_features(observation)
        # 直接捕获原增量 TCN；每次真实输入长度动态，缓存仍提交到决策末帧之前。
        temporal, updated = DecisionStreamingTCN(backbone.tcn).forward(features,
            torch.ones(features.shape[:2], dtype=torch.bool), dict(zip(self.cache_keys, cache)))
        current = backbone.current_encoder.forward_features(features[:, -1])
        objects = backbone.encode_objects(observation)
        encoded = backbone.fusion(torch.cat((current, temporal[:, -1], *objects), -1))
        return self.model.actor(encoded), self.model.critic(encoded).squeeze(-1), tuple(
            updated[key] for key in self.cache_keys)


class KeyframeCpuInference:
    @torch.inference_mode()
    def __init__(self, model):
        assert_policy_precision()
        if model.training or next(model.parameters()).device.type != "cpu":
            raise ValueError("CPU 执行图需要 CPU 上的 eval 模型")
        self.model = model
        self.parameters = tuple(model.parameters())
        self.shapes = observation_shapes(None)
        self.shapes["previous_game_action"] = self.shapes.pop("previous_joint_action_id")
        self.shapes["game_action_age"] = self.shapes.pop("previous_action_duration")
        self.names = tuple(self.shapes)
        self.dtypes = {name: observation_dtype("previous_joint_action_id" if name == "previous_game_action"
            else "previous_action_duration" if name == "game_action_age" else name) for name in self.names}
        tcn = model.backbone.tcn
        layers = [("stem", tcn.stem)] + [(key, conv) for i, block in enumerate(tcn.blocks)
            for key, conv in (((i, 1), block.conv1), ((i, 2), block.conv2))]
        self.cache_keys = tuple(key for key, _ in layers)
        self.empty_cache = tuple(torch.zeros(1, conv.dilation[0], conv.in_channels) for _, conv in layers)
        self.refresh_weights()

    @torch.inference_mode()
    def refresh_weights(self):
        dummy = tuple(torch.zeros((1, *(() if "_object_" in name else (8,)), *shape),
            dtype=self.dtypes[name]) for name, shape in self.shapes.items())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            module = _DecisionForward(self.model, self.names, self.cache_keys).eval()
            self.graph = torch.jit.freeze(torch.jit.trace(module, (dummy, self.empty_cache), check_trace=False))
        # 预热发生在开战前或赛后更新阶段；虚构输入从不进入真实历史或控制输出。
        for length in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            values = tuple(torch.zeros((1, *(() if "_object_" in name else (length,)), *shape),
                dtype=self.dtypes[name]) for name, shape in self.shapes.items())
            self.graph(values, self.empty_cache)
        self.version = tuple(parameter._version for parameter in self.parameters)
        self.reset()

    def reset(self):
        self.frames, self.stream = (), None
        self.cache = self.empty_cache

    @torch.inference_mode()
    def forward(self, observation):
        started = time.perf_counter()
        if tuple(parameter._version for parameter in self.parameters) != self.version:
            self.refresh_weights()
        frames = tuple(observation["frame_history"][-FRAME_HISTORY:])
        if not frames:
            raise ValueError("CPU 推理需要真实历史帧")
        stream = tuple(map(int, observation["history_stream"]))
        lookup = {id(frame): i for i, frame in enumerate(self.frames)} if stream == self.stream else {}
        begin = lookup.get(id(frames[0]))
        overlap = min(len(self.frames)-begin, len(frames)) if begin is not None else 0
        if overlap and any(a is not b for a, b in zip(self.frames[begin:begin+overlap], frames[:overlap])):
            overlap = 0
        if not overlap:
            self.cache = self.empty_cache
        added = frames[overlap:]
        values = []
        for name in self.names:
            array = (np.array(frames[-1][name], copy=True) if "_object_" in name else
                     np.stack([frame[name] for frame in added]))
            value = torch.from_numpy(array)[None]
            expected = (1, *(() if "_object_" in name else (len(added),)), *self.shapes[name])
            if tuple(value.shape) != expected or value.dtype != self.dtypes[name]:
                raise ValueError(f"CPU 推理字段形状或类型错误：{name}")
            values.append(value)
        packed = time.perf_counter()
        logits, value, self.cache = self.graph(tuple(values), self.cache)
        completed = time.perf_counter()
        if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
            raise FloatingPointError("CPU 执行图返回非有限策略或价值")
        self.frames, self.stream = frames[:-1], stream
        self.model.last_inference_cache = dict(reused_frames=overlap, encoded_frames=len(added),
            tcn_frames=len(added), uploaded_frames=0)
        self.model.last_inference_timings = dict(policy_input_pack=packed-started,
            policy_cpu_compute=completed-packed)
        return logits, value
