"""Action PPO 只适配字段和输出头，直接复用旧 PPO 的完整增量推理模块。"""
from types import SimpleNamespace
import time

import numpy as np
import torch

from soku_ppo.independent_inference import IndependentInference
from soku_ppo.replay_precision import assert_policy_precision

from .frame_history import FRAME_HISTORY


class _AvailableHistoryInference(IndependentInference):
    @property
    def ready(self):
        # 当前 BC/PPO 合同允许不足历史窗口的真实前缀；旧 TCN 的播种路径支持任意真实长度。
        return bool(self.rows)


def _legacy_observation(frame):
    result = dict(frame)
    result["previous_joint_action_id"] = np.asarray(result.pop("previous_game_action"))
    result["previous_action_duration"] = result.pop("game_action_age")
    return result


def _legacy_model(model):
    backbone = model.backbone

    def state_features(observation):
        native = dict(observation, previous_game_action=observation["previous_joint_action_id"],
                      game_action_age=observation["previous_action_duration"])
        return backbone.state_features(native)

    # 只提供旧推理器所需的属性视图，仍引用当前模型的原参数，不注册或复制另一套网络。
    actor = SimpleNamespace(state_features=state_features, tcn=backbone.tcn,
        current_encoder=backbone.current_encoder, encode_objects=backbone.encode_objects,
        fusion=backbone.fusion, policy_head=model.actor)
    return SimpleNamespace(actor=actor, value_head=model.critic, spec=None, context_frames=FRAME_HISTORY)


class KeyframeCudaInference:
    @torch.inference_mode()
    def __init__(self, model, device):
        assert_policy_precision()
        self.model, self.device = model, torch.device(device)
        if self.device.type != "cuda" or model.training:
            raise ValueError("旧 PPO 增量 Graph 需要 CUDA 上的 eval 模型")
        self.parameters = tuple(model.parameters())
        self.engine = _AvailableHistoryInference(_legacy_model(model), self.device,
            cuda_graph=True, amp=False, fused_single_frame=True)
        self.reset()

    def reset(self):
        self.frames, self.key, self.sequence = (), None, 0
        self.version = tuple(p._version for p in self.parameters)
        self.engine.reset()

    @torch.inference_mode()
    def forward(self, observation):
        started = time.perf_counter()
        frames = tuple(observation["frame_history"][-FRAME_HISTORY:])
        if not frames:
            raise ValueError("推理需要至少一帧真实历史")
        key = tuple(map(int, observation["history_stream"]))
        version = tuple(p._version for p in self.parameters)
        if version != self.version or key != self.key:
            self.reset()
        lookup = {id(frame): i for i, frame in enumerate(self.frames)}
        begin = lookup.get(id(frames[0]))
        overlap = min(len(self.frames)-begin, len(frames)) if begin is not None else 0
        if overlap and any(a is not b for a, b in zip(self.frames[begin:begin+overlap], frames[:overlap])):
            overlap = 0
        if not overlap:
            self.engine.reset()
            self.sequence = 0
        added = frames[overlap:]
        for frame in added:
            self.sequence += 1
            # 此序号只用于缓存顺序，原始游戏帧、回合和缺帧判断仍由采样器负责。
            cache_position = SimpleNamespace(gameProcessId=key[0], currentRound=key[1],
                                             battleFrame=self.sequence)
            self.engine.append(cache_position, _legacy_observation(frame))
        logits, value = self.engine.forward()
        self.frames, self.key = frames, key
        self.model.last_inference_cache = dict(reused_frames=overlap, encoded_frames=len(added),
            tcn_frames=self.engine.processed_frames, uploaded_frames=len(added))
        self.model.last_inference_timings = dict(self.engine.last_timings,
            policy_legacy_forward=time.perf_counter()-started)
        return logits, value
