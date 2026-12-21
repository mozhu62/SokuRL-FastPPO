"""协调独立游戏采样进程；默认沿用旧 PPO 的同进程推理。"""
import multiprocessing as mp
from multiprocessing.connection import wait
import time
from pathlib import Path

from .independent_worker import sample_worker
from .inference_service import inference_service
from .model import contract
from .remote_learner import encode


class IndependentCollectors:
    def __init__(self, pids, actor, config, output, graph, revision, version, rng=None):
        self.children, self.connections = [], []
        self.windows = [{} for _ in pids]
        self.rng = rng or [None for _ in pids]
        self.closed = False
        self.output = Path(output)
        context = mp.get_context("spawn")
        weights = encode(actor.state_dict())
        backend = config["sampling"].get("inference_backend", "shared_cuda")
        if backend not in ("worker_cpu", "worker_cuda", "shared_cuda"):
            raise ValueError("未知采样推理后端："+backend)
        if (backend == "worker_cpu") != (config["sampling"]["device"] == "cpu"):
            raise ValueError("采样设备和推理后端不匹配")
        self.local_inference = backend != "shared_cuda"
        self.backend = ("legacy_ppo_independent_cpu_graph" if backend == "worker_cpu" else
            "legacy_ppo_independent_cuda" if self.local_inference else "legacy_ppo_shared_cuda")
        self.gpu_control = self.gpu_process = None
        self.gpu_ready, self.gpu_version = self.local_inference, version
        channels = []
        if not self.local_inference:
            channels = [context.Pipe() for _ in pids]
            self.gpu_control, child_control = context.Pipe()
            self.gpu_process = context.Process(target=inference_service, args=(child_control,
                [pair[1] for pair in channels], dict(weights=weights, normalization=actor.normalization, contract=contract(actor),
                    version=version, device=config["sampling"]["device"],
                    token_env=config.get("learner", {}).get("token_env", "SOKU_ACTION_PPO_TOKEN"))), name="action-ppo-cuda")
            self.gpu_process.start()
            child_control.close()
            for _, service_end in channels:
                service_end.close()
        for index, pid in enumerate(pids):
            parent, child = context.Pipe()
            setup = dict(index=index, pid=pid, normalization=actor.normalization,
                contract=contract(actor), config=config, output=str(output),
                inference_pid=self.gpu_process.pid if self.gpu_process else None, sampling_backend=self.backend,
                graph_hash=graph.digest, revision=revision, version=version, rng=self.rng[index])
            if self.local_inference:
                setup["weights"] = weights
            process = context.Process(target=sample_worker,
                args=(child, channels[index][0] if channels else None, setup), name=f"action-ppo-env-{index}")
            process.start()
            child.close()
            if channels:
                channels[index][0].close()
            self.children.append(process)
            self.connections.append(parent)

    def poll(self, timeout=.05):
        ready = wait(([self.gpu_control] if self.gpu_control else []) + self.connections, timeout=timeout)
        messages = []
        for connection in ready:
            if connection is self.gpu_control:
                message = connection.recv()
                if message["type"] == "error":
                    raise RuntimeError("GPU 推理服务失败：\n"+message["error"])
                if message["type"] != "ready":
                    raise RuntimeError("GPU 推理服务返回未知初始化状态")
                self.gpu_ready = True
                continue
            index = self.connections.index(connection)
            try:
                message = connection.recv()
            except (EOFError, OSError):
                raise RuntimeError(f"独立采样进程 {self.children[index].pid} 通道关闭")
            if message.get("snapshot"):
                self.windows[index] = message["snapshot"]
            if message.get("rng") is not None:
                self.rng[index] = message["rng"]
            if message["type"] == "error":
                raise RuntimeError(f"窗口 {index+1} 独立采样失败：\n{message['error']}")
            if message["type"] == "interrupted":
                raise KeyboardInterrupt
            messages.append((index, message))
        for process in ([self.gpu_process] if self.gpu_process else []) + self.children:
            if process.exitcode is not None and not self.closed and not (self.output/"STOP").exists():
                raise RuntimeError(f"独立采样进程 {process.pid} 已退出：{process.exitcode}")
        return messages

    def resume(self, actor, version, changed):
        weights = encode(actor.state_dict()) if changed else None
        if changed and not self.local_inference:
            self.gpu_control.send(dict(type="weights", version=version, weights=weights))
            if not self.gpu_control.poll(60):
                raise RuntimeError("GPU 推理服务没有确认新权重")
            result = self.gpu_control.recv()
            if result.get("type") != "weights_ready" or result.get("version") != version:
                raise RuntimeError("GPU 推理服务拒绝权重更新："+str(result))
            self.gpu_version = version
        if self.local_inference:
            self.gpu_version = version
        if self.gpu_version != version:
            raise ValueError("GPU 推理服务和采样版本不同，拒绝恢复控制")
        for connection in self.connections:
            message = dict(type="continue", version=version)
            if changed and self.local_inference:
                message["weights"] = weights
            connection.send(message)

    def close(self):
        self.closed = True
        for connection in self.connections:
            try:
                connection.send(dict(type="stop"))
            except (BrokenPipeError, EOFError, OSError):
                pass
        # 先持续领取消息，不能在子进程写轨迹时仅 join，造成管道填满后互相等待。
        deadline = time.monotonic()+15
        remaining = list(self.connections)
        while remaining and time.monotonic() < deadline:
            for connection in wait(remaining, timeout=.1):
                try:
                    message = connection.recv()
                    index = self.connections.index(connection)
                    if message.get("rng") is not None:
                        self.rng[index] = message["rng"]
                    if message.get("snapshot"):
                        self.windows[index] = message["snapshot"]
                    if message["type"] == "stopped":
                        remaining.remove(connection)
                except (EOFError, OSError):
                    remaining.remove(connection)
        for process in self.children:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
        for connection in self.connections:
            connection.close()
        if self.gpu_process is None:
            return
        try:
            self.gpu_control.send(dict(type="stop"))
        except (BrokenPipeError, EOFError, OSError):
            pass
        self.gpu_process.join(timeout=5)
        if self.gpu_process.is_alive():
            self.gpu_process.terminate()
            self.gpu_process.join(timeout=3)
        self.gpu_control.close()
