"""IQL 单帧融合推理的 PPO 适配：保留价值头和训练所需的状态编码。"""

import torch

from .batched_actor_graph import capture_inference_graph
from .independent_buffers import SingleObservationBuffers
from .replay_precision import assert_policy_precision


class FusedActorCriticGraph:
    @torch.inference_mode()
    def __init__(self, model, tcn, actor_graph):
        assert_policy_precision()
        self.tcn = tcn
        self.buffers = SingleObservationBuffers(model, actor_graph.device)

        def forward():
            observation = self.buffers.observation
            encoded = model.actor.state_features(observation)
            temporal = tcn.core.forward(encoded[:, None])[:, -1]
            logits, value = actor_graph._head(observation, encoded, temporal)
            # PPO 还需保存 Critic 值及 228D 编码；打包也捕获进 Graph，回传只同步一次。
            packet = torch.cat((logits.reshape(-1), value.reshape(-1), encoded.reshape(-1)))
            return logits, value, encoded, temporal, packet

        self.graph, self.outputs = capture_inference_graph(forward, actor_graph.device)
        # 融合与分段 Graph 共用固定缓存；捕获消耗的虚构帧必须由真实整窗重新播种。
        self.tcn.reset()

    def can_replay(self, previous_key, current_key):
        return (self.tcn.seeded and previous_key is not None
                and previous_key[:2] == current_key[:2]
                and current_key[2] == previous_key[2] + 1)

    @torch.inference_mode()
    def forward(self, observation):
        if not self.tcn.seeded:
            raise ValueError("融合推理必须先建立真实完整 TCN 历史")
        self.buffers.upload(observation)
        self.graph.replay()
        self.tcn.last_path = "fused_single_frame_graph"
        self.tcn.last_segments = 1
        return self.outputs
