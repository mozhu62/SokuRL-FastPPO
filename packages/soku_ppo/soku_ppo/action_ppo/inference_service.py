"""两个独立 CPU 采样器共用一个 CUDA 进程，避免多个 GPU 上下文交替等待。"""
from collections import deque
from multiprocessing.connection import wait
import os
import time
import traceback

import numpy as np
import torch

from soku_ppo.replay_precision import configure_policy_precision
from .frame_history import FRAME_HISTORY
from .keyframe_batch_cuda import KeyframeBatchCudaInference
from .keyframe_model import KeyframeActorCritic
from .keyframe_observation import KeyframeHistory
from .remote_learner import decode
from .sampling_distribution import masked_distribution


def inference_service(control, connections, setup):
    histories = [deque(maxlen=FRAME_HISTORY) for _ in connections]
    version = setup["version"]
    try:
        os.environ.pop(setup["token_env"], None)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        configure_policy_precision()
        weights = decode(setup["weights"])
        model = KeyframeActorCritic(setup["normalization"]).eval().requires_grad_(False)
        model.load_state_dict(weights, strict=True)
        if model.policy_contract() != setup["contract"]:
            raise ValueError("GPU 推理服务模型合同与采样器不一致")
        model.to(setup["device"])
        engine = KeyframeBatchCudaInference(model, setup["device"], len(connections))
        control.send(dict(type="ready", worker_pid=os.getpid()))
        active = list(connections)
        while True:
            ready = wait([control, *active])
            # 只合并当前已经到达的请求，不为凑批次等待另一局。
            ready.extend(connection for connection in active if connection not in ready and connection.poll())
            pending, received = {}, {}
            for connection in ready:
                try:
                    message = connection.recv()
                except EOFError:
                    if connection is control:
                        return
                    active.remove(connection)
                    continue
                if connection is control:
                    if message["type"] == "stop":
                        return
                    if message["type"] != "weights" or message["version"] != version+1:
                        raise ValueError("GPU 推理服务权重版本不连续")
                    weights = decode(message["weights"])
                    model.load_state_dict(weights, strict=True)
                    engine.reset()
                    for history in histories:
                        history.clear()
                    version = message["version"]
                    control.send(dict(type="weights_ready", version=version))
                    continue
                index = connections.index(connection)
                if message["version"] != version:
                    raise ValueError("GPU 推理请求与当前策略版本不一致")
                history = histories[index]
                if message["reset"]:
                    history.clear()
                    engine.reset(index)
                fields = message["frames"]
                count = len(next(iter(fields.values()))) if fields else 0
                for i in range(count):
                    history.append({name: values[i] for name, values in fields.items()})
                if len(history) != message["history_length"]:
                    raise ValueError("GPU 服务缺少请求对应的完整真实历史")
                pending[index] = [{name: values[i] for name, values in fields.items()} for i in range(count)]
                received[index] = (connection, message, time.perf_counter())
            if not pending:
                continue
            outputs, counts, timings = engine.forward(pending)
            for index, (connection, message, received_at) in received.items():
                logits, value = outputs[index]
                count = counts[index]
                connection.send(dict(type="result", sequence=message["sequence"], version=version,
                    stream=message["stream"], logits=logits.numpy(), value=value.numpy(),
                    cache=dict(reused_frames=message["history_length"]-count, encoded_frames=count,
                               tcn_frames=count, uploaded_frames=count),
                    timings=dict(timings, policy_service_queue=max(0., received_at-message["sent_at"]))))
    except BaseException:
        error = dict(type="error", error=traceback.format_exc())
        for connection in [control, *connections]:
            try:
                connection.send(error)
            except (BrokenPipeError, EOFError, OSError):
                pass
    finally:
        for connection in [control, *connections]:
            connection.close()


class InferenceProxy:
    def __init__(self, connection, normalization, contract, version, temperature=1.0):
        self.connection, self.normalization, self.contract = connection, normalization, contract
        self.policy_temperature = float(temperature)
        self.version, self.frames, self.stream, self.sequence = version, (), None, 0

    def new_history(self):
        return KeyframeHistory(self.normalization)

    def policy_contract(self):
        return self.contract

    def set_version(self, version):
        self.version, self.frames, self.stream = version, (), None

    @torch.inference_mode()
    def act(self, observation):
        frames = tuple(observation["frame_history"])
        stream = tuple(map(int, observation["history_stream"]))
        lookup = {id(frame): i for i, frame in enumerate(self.frames)} if stream == self.stream else {}
        start = lookup.get(id(frames[0]))
        overlap = min(len(self.frames)-start, len(frames)) if start is not None else 0
        if overlap and any(a is not b for a,b in zip(self.frames[start:start+overlap],frames[:overlap])):
            overlap = 0
        added = frames[overlap:]
        fields = {name: np.stack([frame[name] for frame in added]) for name in added[0]} if added else {}
        self.sequence += 1
        packed_at = time.perf_counter()
        self.connection.send(dict(type="infer", sequence=self.sequence, version=self.version, stream=stream,
            reset=not overlap, frames=fields, history_length=len(frames), sent_at=packed_at))
        if not self.connection.poll(10):
            raise RuntimeError("GPU 推理服务 10 秒没有返回，停止控制")
        result = self.connection.recv()
        if result["type"] == "error":
            raise RuntimeError(result["error"])
        if (result["sequence"] != self.sequence or result["version"] != self.version or result["stream"] != stream):
            raise ValueError("GPU 结果与当前窗口、请求或策略版本不一致")
        self.frames, self.stream = frames, stream
        self.last_inference_cache, self.last_inference_timings = result["cache"], result["timings"]
        logits = torch.from_numpy(result["logits"])
        mask = torch.as_tensor(observation["mask"], dtype=torch.bool).unsqueeze(0)
        if mask.shape != logits.shape or not mask.any():
            raise ValueError("实时 AgentAction Mask 不匹配或为空")
        distribution = masked_distribution(logits, mask, self.policy_temperature)
        action = distribution.sample()
        self.last_action_probabilities = distribution.probs[0].tolist()
        return int(action.item()), float(distribution.log_prob(action).item()), float(result["value"][0]), float(distribution.entropy().item())
