from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ROOT
from .macro_actions import COMMAND_BY_ID
from .training_controls import MODULES, PRESETS, frozen_names
from .reward_trace import reward_entries, reward_credit
from .workbench_storage import json_safe

WEB_DIST = ROOT / "web" / "dist"


class Command(BaseModel):
    id: str = Field(min_length=8, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    name: str
    value: dict = Field(default_factory=dict)


class Repository:
    """仅注册已知输出目录中的文件；浏览器不能提交任意路径。"""
    def __init__(self, output):
        self.output = output.resolve()
        self.registry = {}
        self.lock = threading.RLock()
        self.cache = OrderedDict()
        self.catalog_at = 0.0
        self.catalog = {}

    def read_json(self, path):
        stamp = path.stat().st_mtime_ns
        with self.lock:
            cached = self.cache.get(str(path))
            if cached and cached[0] == stamp:
                # 缓存对象发布后只读；端点只切片或生成新字典，避免分页也复制整份日志。
                return cached[1]
        if path.stat().st_size > 128 * 1024 * 1024:
            raise ValueError("记录超过浏览器读取上限，请离线查看")
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        with self.lock:
            self.cache[str(path)] = (stamp, result)
            self.cache.move_to_end(str(path))
            while len(self.cache) > 5:
                self.cache.popitem(last=False)
        return result

    def list_files(self):
        with self.lock:
            if time.monotonic() - self.catalog_at < 2:
                return copy.deepcopy(self.catalog)
            registry, result = {}, {"models": [], "traces": [], "experiments": [], "evaluations": [], "configs": []}
            roots = {self.output}
            if (ROOT / "outputs").exists():
                roots.update(path.resolve() for path in (ROOT / "outputs").iterdir() if path.is_dir())
            patterns = {"models": ("last.pt", "best.pt", "snapshots/*.pt", "workbench/best_damage_v1.pt", "experiments/*/model.pt"),
                        "traces": ("train_/*/reward_traces/*.json",), "experiments": ("experiments/*/report.json",),
                        "evaluations": ("eval_/*/evaluation.json",), "configs": ("workbench/configs/*.json",)}
            for root in roots:
                for kind, globs in patterns.items():
                    if root != self.output and kind != "models":
                        continue
                    for pattern in globs:
                        for path in root.glob(pattern):
                            resolved = path.resolve()
                            if not resolved.is_relative_to(root) or not resolved.is_file():
                                continue
                            identifier = hashlib.sha256(str(resolved).encode()).hexdigest()[:24]
                            registry[identifier] = (kind, resolved)
                            result[kind].append({"id": identifier, "name": f"{root.name}/{path.relative_to(root).as_posix()}",
                                                 "modified": path.stat().st_mtime, "bytes": path.stat().st_size})
            for rows in result.values():
                rows.sort(key=lambda row: row["modified"], reverse=True)
            self.registry, self.catalog = registry, result
            self.catalog_at = time.monotonic()
            return copy.deepcopy(result)

    def resolve(self, identifier, kind=None):
        self.list_files()
        with self.lock:
            registered = self.registry.get(identifier)
        if not registered or (kind and registered[0] != kind):
            raise HTTPException(404, "文件未登记或类型不符，请刷新列表")
        if not registered[1].is_file():
            raise HTTPException(404, "文件已不存在")
        if registered[1].resolve() != registered[1]:
            raise HTTPException(403, "登记后文件路径发生变化，请重新启动服务")
        return registered[1]


def selected_snapshot(runtime, keys=None):
    with runtime.lock:
        published = runtime.status
        selected = {key: value for key, value in published.items()
                    if key in keys} if keys is not None else {
                        key: value for key, value in published.items() if key not in ("dashboard", "combat_timeline")}
    # 先筛选再复制，实时网页不能以 5Hz 深拷贝整个跨会话历史。
    return copy.deepcopy(selected)


def public_status(runtime):
    state = selected_snapshot(runtime)
    cfg = state.get("runtime_config", {})
    for key in ("dashboard", "combat_timeline", "runtime_config"):
        state.pop(key, None)
    ppo = cfg.get("ppo", {})
    if ppo:
        state["freeze"] = {"preset": ppo.get("training_preset", "legacy"),
                           "modules": sorted(frozen_names(ppo, warmup=state.get("updates", 0) < max(
                               ppo.get("critic_only_updates", 0), state.get("critic_warmup_until", 0)), updates=state.get("updates", 0)))}
    return json_safe(state)


def create_app(runtime, token: str):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    repository = Repository(runtime.output)
    origin = "http://127.0.0.1:8766"

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        from fastapi.responses import JSONResponse
        if request.headers.get("host") != "127.0.0.1:8766":
            return JSONResponse({"detail": "仅允许本机地址"}, status_code=403)
        if request.headers.get("origin") not in (None, origin):
            return JSONResponse({"detail": "拒绝跨来源请求"}, status_code=403)
        if request.url.path.startswith("/api/") and not secrets.compare_digest(
                request.headers.get("authorization", ""), "Bearer " + token):
            return JSONResponse({"detail": "控制令牌无效，请使用启动时的完整链接"}, status_code=401)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; connect-src 'self' ws://127.0.0.1:8766; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'"
        return response

    @app.get("/api/status")
    def status():
        return public_status(runtime)

    @app.get("/api/config")
    def configuration():
        state = selected_snapshot(runtime, {"runtime_config", "runtime_config_hash", "workbench", "rollout_size", "staged_rollout_size"})
        return {"config": state.get("runtime_config"), "hash": state.get("runtime_config_hash"),
                "source": "当前运行配置（续训默认来自 checkpoint；显式 --config 则使用 YAML）",
                "locks": state.get("workbench", {}).get("locked_parameters", []),
                "modules": MODULES, "presets": PRESETS,
                "discard_samples": state.get("rollout_size", 0) + state.get("staged_rollout_size", 0)}

    @app.get("/api/files")
    def files():
        return repository.list_files()

    @app.get("/api/history")
    def history(kind: str = "rounds", limit: int = 100, offset: int = 0):
        if kind not in ("rounds", "updates", "rejections"):
            raise HTTPException(400, "未知历史类型")
        path = runtime.output / "metrics_history.json"
        data = repository.read_json(path) if path.exists() else {}
        rows = data.get(kind, [])
        limit, offset = max(1, min(limit, 2000)), max(0, offset)
        end = max(0, len(rows) - offset)
        return {"rows": json_safe(rows[max(0, end - limit):end]), "total": len(rows)}

    @app.get("/api/actions")
    def actions():
        state = selected_snapshot(runtime, {"action_probabilities", "exploration", "training", "round_action_counts"})
        return {"actions": [{"id": raw, "name": command.name} for raw, command in COMMAND_BY_ID.items()],
                "live": state.get("action_probabilities", []), "exploration": state.get("exploration", {}),
                "training": state.get("training", {}), "round_counts": state.get("round_action_counts", [])}

    @app.get("/api/records/{identifier}")
    def record(identifier: str):
        path = repository.resolve(identifier)
        if path.suffix != ".json" or "reward_traces" in path.parts:
            raise HTTPException(400, "请使用轨迹分页或模型下载接口")
        return json_safe(repository.read_json(path))

    @app.get("/api/traces/{identifier}")
    def trace(identifier: str, offset: int = 0, limit: int = 150, selected: int = -1,
              before: int = 20, after: int = 10, whole: bool = False, event_index: int = -1):
        data = repository.read_json(repository.resolve(identifier, "traces"))
        steps = data.get("steps", [])
        if selected >= 0:
            if selected >= len(steps):
                raise HTTPException(400, "决策下标越界")
            segment = steps[selected]["segment"]
            lo, hi = max(0, selected - max(0, min(before, 200))), min(len(steps), selected + max(0, min(after, 200)) + 1)
            if whole:
                lo = next(i for i, step in enumerate(steps) if step["segment"] == segment)
                hi = next((i for i in range(selected + 1, len(steps)) if steps[i]["segment"] != segment), len(steps))
                lo += max(0, offset)
                hi = min(hi, lo + max(1, min(limit, 500)))
            rows = [step for step in steps[lo:hi] if step["segment"] == segment]
        else:
            lo = max(0, offset)
            rows = steps[lo:lo + max(1, min(limit, 500))]
        entries = reward_entries(data)
        credit = reward_credit(data, entries[event_index]) if 0 <= event_index < len(entries) else {}
        rows = [{**row, "credit": credit.get(row["index"])} for row in rows]
        return json_safe({"rows": rows, "total": len(steps), "warnings": data.get("warnings", []),
                          "policy_version": data.get("policy_version"), "context": data.get("context"),
                          "state": data.get("state")})

    @app.get("/api/trace-events/{identifier}")
    def trace_events(identifier: str, offset: int = 0, limit: int = 150):
        data = repository.read_json(repository.resolve(identifier, "traces"))
        entries = reward_entries(data)
        offset = max(0, offset)
        rows = []
        for index, entry in enumerate(entries[offset:offset + max(1, min(limit, 500))], offset):
            sources = entry.get("damage_sources") or []
            note = "；".join(source.get("reason", source.get("confidence", "未记录")) for source in sources if isinstance(source, dict))
            rows.append({**entry, "entry_index": index, "source_note": note or "仅有奖励/HP记录，未确认招式来源"})
        return json_safe({"rows": rows, "total": len(entries)})

    @app.get("/api/download/{identifier}")
    def download(identifier: str):
        path = repository.resolve(identifier)
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")

    @app.get("/api/commands/{identifier}")
    def command_status(identifier: str):
        row = runtime.workbench.request(identifier)
        if row is None:
            raise HTTPException(404, "未知请求")
        return json_safe(row)

    @app.post("/api/commands")
    def command(request: Command):
        values = copy.deepcopy(request.value)
        if request.name == "evaluate":
            values.pop("model_path", None)
            if values.get("model_id"):
                values["model_path"] = repository.resolve(values.pop("model_id"), "models")
        try:
            return runtime.workbench.submit(request.id, request.name, values)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    @app.get("/api/experiment")
    def experiment():
        with runtime.workbench.lock:
            return json_safe(copy.deepcopy(runtime.workbench.experiment))

    @app.websocket("/api/stream")
    async def stream(socket: WebSocket):
        protocols = socket.headers.get("sec-websocket-protocol", "").split(",")
        if (socket.headers.get("host") != "127.0.0.1:8766" or socket.headers.get("origin") != origin or
                len(protocols) != 2 or protocols[0].strip() != "soku-workbench" or
                not secrets.compare_digest(protocols[1].strip(), token)):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol="soku-workbench")
        try:
            while True:
                await socket.send_json(await asyncio.to_thread(public_status, runtime))
                await asyncio.sleep(.2)
        except (WebSocketDisconnect, RuntimeError):
            pass

    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="workbench")
    return app


def run_workbench(runtime):
    import uvicorn
    if not (WEB_DIST / "index.html").is_file():
        raise RuntimeError("浏览器前端尚未构建。请在 web 目录运行 npm install 和 npm run build；或使用 --ui tk")
    token = secrets.token_urlsafe(32)
    app = create_app(runtime, token)
    print(f"本机训练工作台：http://127.0.0.1:8766/#token={token}", flush=True)
    print("请复制完整链接到浏览器；F10 暂停，Ctrl+C 停止并保存。", flush=True)
    runtime.start()
    try:
        uvicorn.run(app, host="127.0.0.1", port=8766, access_log=False)
    finally:
        runtime.command("stop")
        runtime.thread.join(timeout=15)
