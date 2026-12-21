"""当前 TCN256 Action PPO 的远端更新；本机只采样，不创建优化器。"""
import argparse
import hmac
import io
import json
import os
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from .update_rpc import submit_update, request_id

import torch
import numpy as np

from .rollout_codec import pack_rows, unpack_rows


PROTOCOL = "keyframe_action_ppo_remote_v1"
MAX_BYTES = 512*1024*1024


def encode(value):
    def basic(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, dict):
            return {key: basic(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return type(item)(basic(value) for value in item)
        return item
    stream = io.BytesIO()
    # 统计中的 NumPy 标量先转成基础类型，不能迫使接收端关闭 weights_only 校验。
    torch.save(basic(value), stream)
    return stream.getvalue()


def decode(body):
    if len(body) > MAX_BYTES:
        raise ValueError("PPO 通信包超过 512 MiB")
    return torch.load(io.BytesIO(body), map_location="cpu", weights_only=True)


def token(settings):
    value = os.environ.get(settings.get("token_env", "SOKU_ACTION_PPO_TOKEN"), "")
    if len(value) < 24:
        raise ValueError("远端 Action PPO 缺少有效认证令牌")
    return value


class OptimizerState:
    """兼容检查点保存接口；仅保管服务器返回的状态，不执行本机优化。"""
    def __init__(self):
        self.state = {}

    @property
    def param_groups(self):
        return self.state.get("param_groups", [])

    def state_dict(self):
        return self.state

    def load_state_dict(self, state):
        self.state = state


class RemoteLearner:
    def __init__(self, model, config, settings):
        self.model, self.config, self.settings = model, config, settings
        self.optimizer, self.updates, self.state = OptimizerState(), 0, {}
        self.producer_revision = None
        model.requires_grad_(False)
        token(settings)

    def state_dict(self):
        return self.state

    def load_state_dict(self, state):
        self.state = state or {}

    def update(self, rollout):
        request = dict(protocol=PROTOCOL, contract=self.model.policy_contract(),
            normalization=self.model.normalization, weights=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(), learner_state=self.state, updates=self.updates,
            config=self.config, rows=pack_rows(rollout.rows), rng=torch.get_rng_state(),
            producer_revision=self.producer_revision)
        body = encode(request)
        if len(body) > MAX_BYTES:
            raise ValueError("PPO 轨迹过大，请缩小采样批次")
        directory = getattr(self, "recovery_output", None)
        if directory:
            temporary = directory/"last_update_request.tmp"
            temporary.write_bytes(body)
            temporary.replace(directory/"last_update_request.pt")
        return self._submit(body, request)

    def recover_pending_update(self):
        directory = getattr(self, "recovery_output", None)
        path = directory/"last_update_request.pt" if directory else None
        if not path or not path.is_file():
            return None
        if path.stat().st_size > MAX_BYTES:
            raise ValueError("待恢复请求超过协议上限")
        body = path.read_bytes()
        request = decode(body)
        reason = None
        if request.get("updates") != self.updates:
            reason = "请求并非当前检查点的下一次更新"
        elif request.get("protocol") != PROTOCOL or request.get("contract") != self.model.policy_contract():
            reason = "请求的模型或输入合同不匹配"
        elif request.get("config") != self.config:
            reason = "训练参数已改变，旧批次仅保留用于诊断比较"
        elif not self.producer_revision or request.get("producer_revision") != self.producer_revision:
            reason = "采样版本缺失或控制代码已改变，不能自动当成当前策略的新数据"
        else:
            current = self.model.state_dict()
            saved = request.get("weights", {})
            if saved.keys() != current.keys() or any(not torch.equal(current[name].cpu(), value)
                    for name, value in saved.items()):
                reason = "待恢复批次并非由当前权重采样"
        if reason:
            (directory/"pending_update_recovery.json").write_text(json.dumps(dict(status="skipped",
                reason=reason, checkpoint_update=self.updates, request_update=request.get("updates")),
                ensure_ascii=False, indent=2), encoding="utf-8")
            print("未自动复用待恢复批次："+reason, flush=True)
            return None
        print(f"复用已采集的待完成批次，恢复第{self.updates+1}次服务器更新；无需重复对战。", flush=True)
        metrics = self._submit(body, request)
        metrics["recovered_pending_update"] = True
        return metrics

    def _submit(self, body, request):
        response_body = submit_update(self.settings, body, token(self.settings), MAX_BYTES)
        directory = getattr(self, "recovery_output", None)
        if directory:
            temporary = directory/"last_update_response.tmp"
            temporary.write_bytes(response_body)
            temporary.replace(directory/"last_update_response.pt")
        result = decode(response_body)
        if (result.get("protocol") != PROTOCOL or result.get("contract") != request["contract"]
                or result.get("config") != self.config or result.get("updates") != self.updates+1
                or result.get("producer_revision") != request.get("producer_revision")):
            raise ValueError("远端返回的模型、配置或更新版本不匹配；原策略未替换")
        current = self.model.state_dict()
        if result["weights"].keys() != current.keys() or any(
                value.shape != current[name].shape or not torch.isfinite(value).all()
                for name, value in result["weights"].items()):
            raise ValueError("远端返回损坏权重；原策略未替换")
        self.model.load_state_dict(result["weights"], strict=True)
        self.model.clear_inference_cache()
        self.optimizer.load_state_dict(result["optimizer"])
        self.state, self.updates = result["learner_state"], result["updates"]
        torch.set_rng_state(result["rng"])
        return dict(result["metrics"], learner_location="remote", local_optimizer_created=False,
                    transfer_bytes=len(body))


def create_learner(model, config, output=None):
    model.policy_temperature = float(config["ppo"].get("policy_temperature", 1.0))
    settings = config.get("learner", {"mode": "local"})
    if settings.get("mode", "local") == "remote":
        learner = RemoteLearner(model, config["ppo"], settings)
        learner.recovery_output = Path(output) if output is not None else None
        return learner
    if settings.get("mode", "local") != "local":
        raise ValueError("learner.mode 必须为 local 或 remote")
    from .learner import Learner
    return Learner(model, config["ppo"])


def perform_update(request, device):
    from .keyframe_model import KeyframeActorCritic, FORMAT
    from .learner import Learner, Rollout
    from soku_ppo.replay_precision import configure_policy_precision
    if request.get("protocol") != PROTOCOL or request["contract"].get("format") != FORMAT:
        raise ValueError("只接受当前 BC/IQL 同架构的 Action PPO")
    configure_policy_precision()
    torch.set_num_threads(2)
    model = KeyframeActorCritic(request["normalization"])
    if model.policy_contract() != request["contract"]:
        raise ValueError("服务器输入、动作或控制合同与采样端不一致")
    model.load_state_dict(request["weights"], strict=True)
    model.to(device).eval()
    learner = Learner(model, request["config"])
    if request["optimizer"]:
        learner.optimizer.load_state_dict(request["optimizer"])
        from .resume import apply_learning_rates
        apply_learning_rates(learner.optimizer, request["config"])
        for state in learner.optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and key != "step":
                    state[key] = value.to(device)
    learner.updates = request["updates"]
    learner.load_state_dict(request["learner_state"])
    torch.set_rng_state(request["rng"])
    torch.cuda.manual_seed_all(20261018+learner.updates)
    rollout = Rollout()
    for row in unpack_rows(request["rows"]):
        rollout.append(row)
    metrics = learner.update(rollout)
    return dict(protocol=PROTOCOL, contract=request["contract"], config=request["config"],
        producer_revision=request.get("producer_revision"),
        weights={key: value.detach().cpu() for key, value in model.state_dict().items()},
        optimizer=learner.optimizer.state_dict(), learner_state=learner.state_dict(),
        updates=learner.updates, rng=torch.get_rng_state(), metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18769)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--token-env", default="SOKU_ACTION_PPO_TOKEN")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    secret = token(dict(token_env=args.token_env))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/update":
                self.send_error(404)
                return
            if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer "+secret):
                self.send_error(401)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MAX_BYTES:
                    raise ValueError("无效 PPO 通信包长度")
                self.connection.settimeout(1800)
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("PPO 通信包不完整")
                digest = request_id(body)
                if self.headers.get("X-Soku-Update-Id", digest) != digest:
                    raise ValueError("更新请求身份与内容不一致")
                cache = args.ready_file.parent/"update_cache" if args.ready_file else None
                cached = cache/(digest+".pt") if cache else None
                if cached and cached.is_file():
                    result = cached.read_bytes()
                else:
                    result = encode(perform_update(decode(body), args.device))
                    if cached:
                        cache.mkdir(exist_ok=True)
                        temporary = cached.with_suffix(".tmp")
                        temporary.write_bytes(result)
                        temporary.replace(cached)
                        # 仅保留最近两个已完成响应；文件名来自服务端 SHA256，不接受客户端路径。
                        for old in sorted(cache.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)[2:]:
                            old.unlink()
                self.send_response(200)
                self.send_header("Content-Length", str(len(result)))
                self.end_headers()
                self.wfile.write(result)
            except Exception as error:
                print(f"Action PPO 更新失败：{type(error).__name__}: {error}", flush=True)
                self.send_error(400, "Action PPO update rejected")

    with HTTPServer((args.host, args.port), Handler) as server:
        if args.ready_file:
            args.ready_file.write_text(json.dumps(dict(pid=os.getpid(), port=server.server_address[1],
                device=args.device, protocol=PROTOCOL)), encoding="utf-8")
        print(f"Action PPO 学习器：{args.host}:{args.port} / {args.device}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
