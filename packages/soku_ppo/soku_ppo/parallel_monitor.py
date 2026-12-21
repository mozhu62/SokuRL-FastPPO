from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from .config import ROOT
from .reward_feed import RewardFeed


ASSETS = ROOT / "web" / "parallel_monitor"
UPDATE_FIELDS = (
    "samples", "policy_samples", "critic_only", "completed_epochs", "early_stop",
    "optimization_seconds", "policy_loss", "value_loss", "approx_kl", "entropy",
    "critic_before_ev", "critic_after_ev", "critic_mse_improvement",
    "policy_parameter_delta_l2", "optimized_policy_coverage",
)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError, TypeError):
        return {}


def _tail_jsonl(path: Path, *, max_lines: int = 24, max_bytes: int = 4 * 1024 * 1024) -> list[dict]:
    if not path.is_file():
        return []
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            start = max(0, size - max_bytes)
            stream.seek(start)
            data = stream.read()
        lines = data.splitlines()
        if start:
            lines = lines[1:]
        result = []
        for raw in lines[-max_lines:]:
            try:
                row = json.loads(raw)
                if isinstance(row, dict):
                    result.append(row)
            except (UnicodeDecodeError, ValueError):
                continue
        return result
    except OSError:
        return []


def _latest_dir(root: Path) -> Path | None:
    try:
        return max((path for path in root.iterdir() if path.is_dir()),
                   key=lambda path: path.name, default=None)
    except OSError:
        return None


def _metric(metrics: dict, name: str) -> float | None:
    row = metrics.get(name)
    return row.get("p95") if isinstance(row, dict) else None


def _forward_p95(report: dict) -> float | None:
    metrics = report.get("inference", {}).get("metrics", {})
    return _metric(metrics, "steady_forward_ms") or _metric(metrics, "roundtrip_ms")


class ParallelMonitor:
    """只读取训练输出；监控进程不接管游戏、模型或训练锁。"""

    def __init__(self, output: Path) -> None:
        self.output = output.resolve()
        self.history_cache: dict[str, tuple[int, dict]] = {}

    def _history(self, path: Path) -> dict:
        try:
            stamp = path.stat().st_mtime_ns
            if path.stat().st_size > 32 * 1024 * 1024:
                return {}
        except OSError:
            return {}
        key = str(path)
        cached = self.history_cache.get(key)
        if cached and cached[0] == stamp:
            return cached[1]
        data = _read_json(path)
        self.history_cache[key] = stamp, data
        if len(self.history_cache) > 8:
            self.history_cache.pop(next(iter(self.history_cache)))
        return data

    def snapshot(self) -> dict:
        now = time.time()
        status = _read_json(self.output / "parallel_status.json")
        age = now - status.get("time", 0) if status else None
        stage = status.get("stage", "unknown")
        if age is not None and age > 15 and stage not in ("stopped", "error"):
            stage = "stale"
        env_ids = [row["env_id"] for row in status.get("envs", [])]
        if not env_ids:
            env_ids = [0, 1]
        envs = []
        for env_id in env_ids:
            base = self.output / "workers" / f"env_{env_id}"
            session = _latest_dir(base / "train_")
            diagnostics = _tail_jsonl(session / "live_diagnostics.jsonl", max_lines=30) if session else []
            latest = diagnostics[-1] if diagnostics else {}
            expected = next((row for row in status.get("envs", []) if row["env_id"] == env_id), {})
            # 旧会话诊断不能伪装成本次在线数据。
            current = bool(latest and status and latest.get("time", 0) >= status.get("started_at", 0)
                           and (not expected.get("worker_pid") or latest.get("worker_pid") == expected["worker_pid"]))
            fresh = bool(current and now - latest["time"] <= 15 and stage not in ("stopped", "error", "stale"))
            runtime = latest.get("runtime", {}) if current else {}
            counts = latest.get("interval_counts", {}) if current else {}
            rounds = self._history(base / "metrics_history.json").get("rounds", [])
            # 历史文件跨会话累计，只展示本次 Worker 会话的小局。
            session_key = f"train_/{session.name}" if current and session else None
            recent = [row for row in rounds if row.get("session") == session_key
                      and not row.get("evaluation")][-24:]
            envs.append({
                **expected, "env_id": env_id, "diagnostic_time": latest.get("time") if current else None,
                "fresh": fresh, "session": session.name if session else None,
                "state": expected.get("state", latest.get("state", "unknown")),
                "inference_mode": latest.get("inference_mode") if current else None,
                "policy_version": latest.get("policy_version") if current else None,
                "send_hz": latest.get("sent_per_second") if fresh else None,
                "capture_hz": counts.get("captured_frames", 0) / latest["interval_s"]
                if fresh and latest.get("interval_s") else None,
                "forward_p95_ms": _forward_p95(latest) if fresh else None,
                "decision_p95_ms": _metric(runtime.get("metrics", {}), "decide_total_ms") if fresh else None,
                "sampling_p95_ms": _metric(runtime.get("metrics", {}), "policy_sampling_ms") if fresh else None,
                "ack_count": counts.get("readback_confirmed") if fresh else None,
                "mismatch_count": counts.get("unconfirmed:input_mismatch") if fresh else None,
                "no_post_frame_count": counts.get("unconfirmed:no_post_send_frame") if fresh else None,
                "lag_discard_count": counts.get("discard_lag") if fresh else None,
                "diagnostics": [{"time": row.get("time"), "send_hz": row.get("sent_per_second"),
                                 "forward_p95_ms": _forward_p95(row)}
                                for row in diagnostics if row.get("time", 0) >= status.get("started_at", 0)],
                "rounds": [{"round": row.get("round_number"), "outcome": row.get("outcome"),
                            "complete": row.get("complete"), "damage_dealt": row.get("damage_dealt"),
                            "damage_taken": row.get("damage_taken"), "reward": row.get("reward"),
                            "wrong_block": row.get("events", {}).get("wrong_block", 0),
                            "pressure": row.get("events", {}).get("pressure", 0),
                            "combo_continue": row.get("events", {}).get("combo_continue", 0),
                            "policy_version": row.get("policy_version"), "session": row.get("session")}
                           for row in recent],
            })
        session_name = status.get("session")
        # 会话名只能是训练器生成的单层目录名，不能被用来读取输出目录之外的文件。
        valid_session = isinstance(session_name, str) and Path(session_name).name == session_name
        update_path = self.output / "parallel" / session_name / "updates.jsonl" if valid_session else None
        updates = _tail_jsonl(update_path, max_lines=16) if update_path else []
        return {"now": now, "status": {**status, "stage": stage, "age_s": age},
                "envs": envs,
                "updates": [{"version": row.get("version"),
                             **{key: row.get("metrics", {}).get(key) for key in UPDATE_FIELDS}}
                            for row in updates]}


def create_parallel_monitor(output: Path, port: int = 8767) -> FastAPI:
    monitor = ParallelMonitor(output)
    rewards = RewardFeed(output.resolve())
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.headers.get("host") != f"127.0.0.1:{port}":
            return JSONResponse({"detail": "仅允许本机地址"}, status_code=403)
        if request.headers.get("origin") not in (None, f"http://127.0.0.1:{port}"):
            return JSONResponse({"detail": "拒绝跨来源请求"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/api/snapshot")
    def snapshot():
        return monitor.snapshot()

    @app.get("/api/rewards")
    def reward_events():
        return rewards.snapshot()

    @app.get("/")
    def index():
        return FileResponse(ASSETS / "index.html")

    @app.get("/app.js")
    def javascript():
        return FileResponse(ASSETS / "app.js", media_type="text/javascript")

    @app.get("/rewards.js")
    def reward_javascript():
        return FileResponse(ASSETS / "rewards.js", media_type="text/javascript")

    @app.get("/style.css")
    def stylesheet():
        return FileResponse(ASSETS / "style.css", media_type="text/css")

    return app
