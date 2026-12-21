"""无时序状态的编码与输出头 Graph；填充行不进入 TCN 或环境历史。"""
import torch

from .input_schema import observation_shapes, observation_dtype


@torch.inference_mode()
def capture_inference_graph(call, device):
    """仅在初始化时捕获，编码、时序和融合路径共用同一流同步约定。"""
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                call()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = call()
        torch.cuda.current_stream(device).wait_stream(stream)
    return graph, output


class BatchedActorGraph:
    @torch.inference_mode()
    def __init__(self, model, device, enabled, env_count=4):
        self.model, self.device = model, device
        self.encoders, self.heads = {}, {}
        if not enabled or device.type != "cuda":
            return
        shapes = observation_shapes(model.spec)
        with torch.cuda.device(device):
            for size in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
                if size > 2 ** ((env_count * model.context_frames - 1).bit_length()):
                    continue
                obs = {name: torch.zeros((size, *shape), dtype=observation_dtype(name), device=device)
                       for name, shape in shapes.items() if "_object_" not in name}
                graph, output = self._capture(lambda: model.actor.state_features(obs))
                self.encoders[size] = (obs, graph, output)
            for size in range(1, env_count + 1):
                obs = {name: torch.zeros((size, *shape), dtype=observation_dtype(name), device=device)
                       for name, shape in shapes.items() if "_object_" in name}
                state = torch.zeros(size, 228, device=device)
                temporal = torch.zeros(size, model.actor.tcn.output_dim, device=device)
                graph, output = self._capture(lambda: self._head(obs, state, temporal))
                self.heads[size] = (obs, state, temporal, graph, output)

    def _capture(self, call):
        return capture_inference_graph(call, self.device)

    def _head(self, obs, state, temporal):
        current = self.model.actor.current_encoder.forward_features(state)
        objects = self.model.actor.encode_objects(obs)
        feature = self.model.actor.fusion(torch.cat((current, temporal, *objects), -1))
        return self.model.actor.policy_head(feature), self.model.value_head(feature).squeeze(-1)

    @torch.inference_mode()
    def encode(self, obs):
        length = obs["state_continuous"].shape[0]
        size = next((n for n in self.encoders if n >= length), None)
        if size is None:
            return self.model.actor.state_features(obs)
        buffers, graph, output = self.encoders[size]
        for name, buffer in buffers.items():
            buffer[:length].copy_(obs[name])
        graph.replay()
        return output[:length]

    @torch.inference_mode()
    def head(self, obs, state, temporal):
        if not self.heads:
            return self._head(obs, state, temporal)
        buffers, fixed_state, fixed_temporal, graph, output = self.heads[len(state)]
        for name, buffer in buffers.items():
            buffer.copy_(obs[name])
        fixed_state.copy_(state)
        fixed_temporal.copy_(temporal)
        graph.replay()
        return output
