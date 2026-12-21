"""本地只读监控服务；启动界面不会恢复训练。"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .dashboard_data import DashboardData
from .live_feed import LiveFeed


ASSETS = Path(__file__).resolve().parents[2] / "web" / "action_monitor"


def main():
    parser = argparse.ArgumentParser(description="AgentAction 探索与执行审计界面（只读）")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    if not args.output.is_dir():
        parser.error("实验目录不存在")
    data = DashboardData(args.output)
    live = LiveFeed(args.output)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            params = parse_qs(url.query)
            try:
                if url.path == "/api/events":
                    self.stream_events(params)
                    return
                if url.path == "/api/state":
                    payload = data.snapshot(**{key: params.get(key, ["all"])[0] for key in ("window", "action", "result")})
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    content_type = "application/json; charset=utf-8"
                elif url.path == "/api/detail":
                    body = json.dumps(data.detail(params.get("id", [""])[0]), ensure_ascii=False).encode("utf-8")
                    content_type = "application/json; charset=utf-8"
                else:
                    assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                              "/live.js": ("live.js", "text/javascript"),
                              "/outcomes.js": ("outcomes.js", "text/javascript"),
                              "/learning.js": ("learning.js", "text/javascript"),
                              "/action_names.js": ("action_names.js", "text/javascript"),
                              "/style.css": ("style.css", "text/css")}
                    if url.path not in assets:
                        self.send_error(404)
                        return
                    name, content_type = assets[url.path]
                    content_type += "; charset=utf-8"
                    body = (ASSETS / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (ValueError, KeyError, OSError) as error:
                self.send_error(400, str(type(error).__name__))

        def stream_events(self, params):
            last_id = self.headers.get("Last-Event-ID") or params.get("cursor", ["0"])[0]
            if ":" in last_id:
                generation, number = last_id.split(":", 1)
                cursor = int(number) if generation == live.generation else 0
            else:
                cursor = int(last_id)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            last_sent = 0.
            try:
                while True:
                    payload = live.snapshot(cursor)
                    if payload["events"] or time.monotonic() - last_sent >= 1:
                        cursor = payload["cursor"]
                        encoded = json.dumps(payload, ensure_ascii=False)
                        self.wfile.write(f"id: {live.generation}:{cursor}\ndata: {encoded}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        last_sent = time.monotonic()
                    time.sleep(.1)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"AgentAction 只读监控：http://127.0.0.1:{args.port}，实验：{data.output}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
