"""仅在本机运行的萃香对战页，默认只监听回环地址。"""
from __future__ import annotations

import argparse
from collections import deque
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import battle_hub as hub
from suika_vnext import live_catalog as catalog

PAGE = ROOT / "suika_vnext" / "web" / "index.html"
SERVICE = "suika-battle-web-v1"
MODES = {"local": "本地对战", "netplay": "联机网战", "duel": "双 AI 观战"}
FIELDS = {"local": {"model", "side", "greedy", "reaction_frames"}, "netplay": {"model", "launch", "reaction_frames"},
          "duel": {"p1", "p2", "swap_sides"}}
INFER = re.compile(r"推理\s*p50/p99\s*=\s*(\d+(?:\.\d+)?)\s*/\s*\d+(?:\.\d+)?\s*ms")


class RequestError(Exception):
    def __init__(self, message, code=400):
        super().__init__(message)
        self.code = code


def model_list(root=ROOT):
    rows = catalog.pool_models(root)
    mains = [path.stem for _, kind, path in rows if kind == "main_g"]
    exps = [path.stem for _, kind, path in rows if kind == "exp_g"]
    leader = root / catalog.LEAGUE / catalog.CHAMPION
    champion = catalog.champion_info(root).get("champion_id") if leader.is_file() else None
    return dict(champion_id=champion, champion=leader.is_file(), latest=mains[0] if mains else None,
                mains=mains, exploiters=exps, bc=catalog.resolve_model("bc",root).is_file(),
                extra_models=[dict(alias=m.alias, label=m.label) for m in catalog.extra_models(root)],
                yidhar_b88=catalog.YIDHAR.is_file())


def local_path(value):
    if not isinstance(value, str) or not 0 < len(value) <= 2048 or any(ord(c) < 32 for c in value):
        raise RequestError("请填写有效的本机路径。")
    value = value.strip().strip('"')
    if not value or value.startswith(("-", "\\", "//")):
        raise RequestError("请选择本机文件或目录。")
    path = Path(value)
    if not path.is_absolute():
        raise RequestError("请填写完整路径。")
    return path


def checked_model(value, root, duel):
    if not isinstance(value, str) or not value or len(value) > 2048:
        raise RequestError("请选择模型。")
    value = value.strip().strip('"')
    if value.lower().endswith(".pt"):
        value = str(local_path(value))
    elif not re.fullmatch(r"champion|latest|bc|s4|stage3|yidhar(_b88)?|(main_g|g|exp_g|exp)[0-9]{1,9}", value, re.I):
        # 只接受目录扫描得到的代号，不能由请求拼接文件路径。
        try:
            model = catalog.extra_model(value, root)
        except (OSError, ValueError):
            raise RequestError("没有这个模型，请刷新列表再选。") from None
        return str(model.path.resolve()), model.label
    if not duel and catalog.model_kind(value) != "vnext":
        raise RequestError("Yidhar 只能在双 AI 观战里使用。")
    try:
        path = catalog.resolve_model(value, root)
    except (ValueError, OSError):
        raise RequestError("没有找到模型，请刷新列表再试。") from None
    if not path.is_file():
        raise RequestError("没有找到模型文件，请刷新列表或手动填路径。")
    name = path.stem
    if path.name == catalog.CHAMPION:
        name = catalog.champion_info(root).get("champion_id") or "当前冠军"
    elif catalog.model_kind(value) == "yidhar_v13":
        name = "yidhar_b88"
    elif path == catalog.resolve_model("bc",root):
        name = "人类 BC"
    return value, name


def command_for(data, root=ROOT):
    mode = data.get("mode")
    if not isinstance(mode, str) or mode not in FIELDS or data.keys() - FIELDS[mode] - {"mode"}:
        raise RequestError("对战模式或参数不正确。")
    args = hub.build_parser().parse_args(["--non-interactive", "--mode", mode])
    for key in ("greedy", "launch", "swap_sides"):
        if key in data:
            if type(data[key]) is not bool:
                raise RequestError("选项只能是开或关。")
            setattr(args, key, data[key])
    if "side" in data:
        if type(data["side"]) is not int or data["side"] not in (0, 1):
            raise RequestError("请选择 1P 或 2P。")
        args.side = data["side"]
    reaction = data.get("reaction_frames", 0)
    if type(reaction) is not int or not 0 <= reaction <= 30:
        raise RequestError("AI 反应帧须为 0 到 30 的整数。")
    args.reaction_frames = reaction
    names = []
    for key in (("p1", "p2") if mode == "duel" else ("model",)):
        value, name = checked_model(data.get(key, getattr(args, key)), root, mode == "duel")
        setattr(args, key, value)
        names.append(name)
    command = hub.build_command(args)
    # pythonw 启动网页，控制器改用同一环境的 python 以便重定向标准流。
    if Path(command[0]).name.lower() == "pythonw.exe":
        command[0] = str(Path(command[0]).with_name("python.exe"))
    return command, f"{MODES[mode]}（{' vs '.join(names)}）"


def live_state(stage="idle"):
    return dict(stage=stage, port=None, seat=None, me_id=None, me_name=None, opp_id=None,
                opp_name=None, raw_p1=None, raw_p2=None, scene=None, last_score=None,
                k_eff=None, k_source=None, echo_lag=None,
                reaction=None, confirmed=None, net_lag=None, rb_total=None, rb_max=None)


def parse_live_state(line):
    if not line.startswith("[LIVE_STATE] "):
        return None
    # 比分是唯一允许包含空格的尾字段。每次构造完整状态，避免上一局席位残留。
    fields, _, score = line[len("[LIVE_STATE] "):].partition(" last_score=")
    try:
        parts = fields.split()
        values = dict(part.split("=", 1) for part in parts)
        if len(values) != len(parts):
            return None
        stage = values["stage"]
        if stage not in ("waiting_game", "connected", "in_match"):
            return None
        state = live_state(stage)
        if "port" in values:
            state["port"] = int(values["port"])
        if stage == "connected" and score:
            state["last_score"] = score
        if stage == "in_match":
            state["seat"] = {"P1": "1P", "P2": "2P"}[values["seat"]]
            for key in ("me_id", "opp_id", "raw_p1", "raw_p2", "scene"):
                state[key] = int(values[key])
            for key in ("me_name", "opp_name"):
                state[key] = values[key]
            if "k_eff" in values:
                k = int(values["k_eff"])
                source = values["k_source"]
                if not 0 <= k <= 4 or source not in ("local", "ext_net", "cli", "ini", "default"):
                    return None
                state.update(k_eff=k, k_source=source)
            if "echo_lag" in values:
                lag = int(values["echo_lag"])
                if 1 <= lag <= 9:
                    state["echo_lag"] = lag
        if "reaction" in values:
            if stage != "in_match" or not re.fullmatch(r"[1-9]|[12][0-9]|30", values["reaction"]):
                return None
            state["reaction"] = int(values["reaction"])
        for key, limit in (("confirmed", 1), ("net_lag", 0xffffffff),
                           ("rb_total", 0xffffffff), ("rb_max", 255)):
            if key not in values:
                continue
            if (stage != "in_match" or state["scene"] not in (13, 14)
                    or not re.fullmatch(r"[0-9]{1,10}", values[key])):
                return None
            value = int(values[key])
            if value > limit:
                return None
            state[key] = value
        if state["net_lag"] is not None and state["confirmed"] != 1:
            return None
        return state
    except (KeyError, ValueError):
        return None


class Controller:
    def __init__(self, root=ROOT):
        self.root = root
        self.lock = threading.Lock()
        self.actions = threading.Lock()
        self.closing = False
        self.process = None
        self.reader = None
        self.mode = self.label = self.started_at = self.infer_ms = None
        self.live = live_state()
        self.lines = deque(maxlen=200)
        self.stopped = False

    def _collect(self, proc):
        with proc.stdout as stream:
            for line in stream:
                line = line.rstrip("\r\n")
                match = INFER.search(line)
                state = parse_live_state(line)
                with self.lock:
                    # 上一场尚未读完的尾部日志不能流入下一场。
                    if self.process is not proc:
                        return
                    self.lines.append(line)
                    if state is not None and self.mode != "duel":
                        if state["stage"] != "in_match" or self.live["stage"] != "in_match":
                            self.infer_ms = None
                        self.live = state
                    if match:
                        self.infer_ms = float(match[1])

    def status(self):
        with self.lock:
            proc = self.process
            rc = proc.poll() if proc else None
            running = proc is not None and rc is None
            if not running:
                self.live = live_state()
                self.infer_ms = None
            return dict(running=running, mode=self.mode, label=self.label, pid=proc.pid if running else None,
                        returncode=rc, started_at=self.started_at, infer_ms=self.infer_ms,
                        stopped=self.stopped, lines=list(self.lines), **self.live)

    def start(self, data):
        with self.actions:
            if self.closing:
                raise RequestError("对战页正在关闭。", 503)
            if self.status()["running"]:
                raise RequestError("已有一场对战在运行，请先停止。", 409)
            cmd, label = command_for(data, self.root)
            if self.process:
                self.process.stdin.close()
            env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                       SUIKA_WEB_CHILD="1")
            proc = subprocess.Popen(cmd, cwd=self.root, env=env, shell=False,
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            with self.lock:
                self.process = proc
                self.started_at = time.time()
                self.mode, self.label = data["mode"], label
                self.live = live_state("starting")
                self.stopped = False
                self.infer_ms = None
                self.lines.clear()
            self.reader = threading.Thread(target=self._collect, args=(proc,), daemon=True)
            self.reader.start()
            return self.status()

    def stop(self, closing=False):
        with self.actions:
            self.closing |= closing
            proc = self.process
            if proc:
                if proc.poll() is None:
                    with self.lock:
                        self.stopped = True
                # 关闭专用管道请求控制器自行退出。只允许操作持有的子进程句柄。
                proc.stdin.close()
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
                self.reader.join(timeout=1)
            return self.status()


def check_directory(data, root=ROOT):
    if set(data) != {"game_dir"}:
        raise RequestError("请填写游戏目录。")
    game = local_path(data["game_dir"])
    if not game.is_dir():
        raise RequestError("找不到这个目录，请选择 th123.exe 所在的文件夹。")
    result = catalog.check_bridge_dir(game, root=root, mode="netplay")
    details = result["errors"] + result["warnings"]
    return dict(ok=result["ok"], details=details,
                message="配置正常，可以直接打网战。" if result["ok"] else "这个目录还需要调整。")


class BattleServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def __init__(self, address, root=ROOT):
        self.controller = Controller(root)
        super().__init__(address, BattleHandler)

    def server_close(self):
        try:
            self.controller.stop(closing=True)
        finally:
            super().server_close()


class BattleHandler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        pass

    def _reply(self, code, payload):
        html = isinstance(payload, bytes)
        body = payload if html else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Suika-Battle", SERVICE)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _trusted(self, post):
        # 对照连接实际到达的本机地址，不能只比较两个可由请求方指定的头。
        ip, port = self.connection.getsockname()[:2]
        names = {ip}
        if ipaddress.ip_address(ip).is_loopback:
            names.add("localhost")
        suffix = f":{port}" if port != 80 else ""
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in {h + suffix for h in names}:
            return False
        if not post:
            return True
        origins = self.headers.get_all("Origin", [])
        if not origins:
            return (ipaddress.ip_address(self.client_address[0]).is_loopback
                    and self.headers.get("Sec-Fetch-Site") != "cross-site")
        return len(origins) == 1 and origins[0].lower() == "http://" + hosts[0].lower()

    def do_GET(self):
        if not self._trusted(False):
            self._reply(403, {"error": "请从本机对战页打开。"})
            return
        path = self.path.partition("?")[0]
        if path == "/":
            self._reply(200, PAGE.read_bytes())
        elif path == "/api/models":
            self._reply(200, model_list(self.server.controller.root))
        elif path == "/api/status":
            self._reply(200, self.server.controller.status())
        else:
            self._reply(404, {"error": "找不到该页面。"})

    def do_POST(self):
        try:
            trusted = self._trusted(True)
            # Windows 上带未读请求体关闭连接可能丢失 403，先消费限长正文，再决定是否解析。
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 <= size <= 16384:
                raise RequestError("请求长度不正确。")
            body = self.rfile.read(size)
            if not trusted:
                raise RequestError("请从同一个对战页面操作。", 403)
            if not body and self.path == "/api/stop":
                data = {}
            elif self.headers.get_content_type() != "application/json":
                raise RequestError("请使用 JSON 提交。", 415)
            else:
                data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise RequestError("参数格式不正确。")
            controller = self.server.controller
            if self.path == "/api/start":
                result = controller.start(data)
            elif self.path == "/api/stop":
                if data:
                    raise RequestError("停止时无需传入参数。")
                result = controller.stop()
            elif self.path == "/api/check-bridge":
                result = check_directory(data, controller.root)
            else:
                raise RequestError("没有这个操作。", 404)
            self._reply(200, result)
        except RequestError as exc:
            self._reply(exc.code, {"error": str(exc)})
        except (ValueError, UnicodeError):
            self._reply(400, {"error": "请检查输入的内容。"})
        except (OSError, subprocess.SubprocessError) as exc:
            self._reply(500, {"error": f"操作失败，请检查路径和程序权限。{exc}"})


def already_running(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", "/api/status")
        response = conn.getresponse()
        if response.status != 200 or response.getheader("X-Suika-Battle") != SERVICE:
            return False
        response.read()
        return True
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="萃香对战")
    parser.add_argument("--host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1",
                        help="0.0.0.0 允许同一网络的其他设备访问，限可信网络使用")
    parser.add_argument("--port", type=int, default=17080)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("端口必须在 1 到 65535 之间")
    url = f"http://127.0.0.1:{args.port}/"
    try:
        server = BattleServer((args.host, args.port))
    except OSError as exc:
        if args.open and already_running(args.port):
            webbrowser.open(url)
            return 0
        parser.error(f"无法监听 {args.host}:{args.port}，请换个端口。{exc}")
    with server:
        if args.open:
            webbrowser.open(url)
        if sys.stdout:
            print(f"萃香对战  {url}  按 Ctrl+C 退出")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
