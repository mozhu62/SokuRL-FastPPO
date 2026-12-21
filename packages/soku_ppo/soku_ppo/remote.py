from __future__ import annotations

import hmac
import io
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import Request, urlopen

import torch

from .config import validate
from .trainer import update
from .decision_rules import DECISION_RULE_VERSION
from .network_config import NETWORK_VERSION
from .training_controls import CONTROL_VERSION

MAX_BYTES = 512 * 1024 * 1024


def encode(value: dict) -> bytes:
    stream = io.BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def decode(raw: bytes) -> dict:
    if len(raw) > MAX_BYTES:
        raise ValueError("通信包超过 512 MiB 限制")
    # 网络端只接受张量和基础类型；绝不使用普通 pickle 加载远端对象。
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def token_for(name: str) -> str:
    token = os.environ.get(name, "")
    if len(token) < 16:
        raise ValueError(f"请设置环境变量 {name}，令牌至少 16 个字符")
    return token


def remote_update(package: dict, rollout: dict) -> tuple[dict, dict]:
    cfg = package["config"]["learner"]
    body = encode({"package": package, "rollout": rollout, "training_control_version": CONTROL_VERSION})
    if len(body) > MAX_BYTES:
        raise ValueError("轨迹包过大，请减小 rollout_steps")
    request = Request(cfg["url"].rstrip("/") + "/update", data=body, method="POST",
                      headers={"Authorization": "Bearer " + token_for(cfg["token_env"]), "Content-Type": "application/octet-stream"})
    with urlopen(request, timeout=float(cfg["timeout_seconds"])) as response:
        result = decode(response.read(MAX_BYTES + 1))
    candidate = result["package"]
    if result.get("metrics", {}).get("training_control_version") != CONTROL_VERSION:
        raise ValueError("远程学习器不支持当前冻结/诊断机制，请同步代码后重启；旧模型保留")
    if rollout.get("decision_rule_version") and result.get("metrics", {}).get("decision_rule_version") != DECISION_RULE_VERSION:
        raise ValueError("远端学习器尚未支持动作遮罩/策略样本过滤，请同步代码并重启学习器；旧策略未替换")
    if (candidate.get("format") != NETWORK_VERSION or candidate["updates"] != package["updates"] + 1 or
            candidate["policy_version"] != package["policy_version"] + 1 or candidate["spec"] != package["spec"] or
            candidate["config"] != package["config"]):
        raise ValueError("远端返回了不匹配的策略版本或模型规格")
    return candidate, result["metrics"]


def serve(host: str, port: int, device: str, token_env: str) -> None:
    token = token_for(token_env)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/update":
                self.send_error(404)
                return
            if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                self.send_error(401)
                return
            self.connection.settimeout(120)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BYTES:
                    self.send_error(413)
                    return
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError("通信包未完整接收")
                request = decode(raw)
                if request.get("training_control_version") != CONTROL_VERSION:
                    raise ValueError("采样端与学习器实验控制版本不一致")
                package = request["package"]
                if package.get("format") != NETWORK_VERSION:
                    raise ValueError("学习器只接受 Baseline v2，请同步两端代码并显式迁移旧模型")
                validate(package["config"])
                result, metrics = update(package, request["rollout"], device)
                body = encode({"package": result, "metrics": metrics})
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as error:
                self.send_error(400, "PPO update rejected")
                print(f"更新失败：{type(error).__name__}: {error}", flush=True)

        def log_message(self, fmt, *args):
            print(fmt % args, flush=True)

    print(f"PPO 学习器监听 {host}:{port}，device={device}。仅通过可信网络/SSH 隧道访问。", flush=True)
    with HTTPServer((host, port), Handler) as server:
        server.serve_forever()
