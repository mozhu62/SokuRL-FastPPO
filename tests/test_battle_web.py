"""只连回环测试服务。控制器由短命 Python 子进程代替，不加载权重或游戏。"""
import concurrent.futures
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import battle_web as web
from suika_vnext import live_catalog as catalog


FAKE = [sys.executable, "-B", "-u", "-c", """
import os, sys, time
sys.path.insert(0,sys.argv[1])
from scripts.battle_hub import listen_for_web_stop
assert os.environ['PYTHONUTF8'] == os.environ['PYTHONUNBUFFERED'] == '1'
try:
    assert listen_for_web_stop()
    for i in range(220):
        print('input', i)
    print('推理 p50/p99=0.203/0.501ms',flush=True)
    print('推理 p50/p99=0.142/0.265ms | 整帧 p50/p99=0.501/0.888ms',file=sys.stderr,flush=True)
    while True:
        time.sleep(.03)
except KeyboardInterrupt:
    print('stopped normally')
""", str(ROOT)]


class WebTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.league = self.root/catalog.LEAGUE
        (self.league/"pool").mkdir(parents=True)
        (self.league/catalog.CHAMPION).touch()
        (self.league/"CHAMPION.json").write_text('{"champion_id":"main_g20"}')
        for file in ("main_g20","main_g9","exp_g17"):
            (self.league/"pool"/(file+".pt")).touch()
        self.server = web.BattleServer(("127.0.0.1",0),self.root)
        self.port = self.server.server_address[1]
        self.origin = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(.03,), daemon=True)
        self.thread.start()
        self.addCleanup(self.shutdown)

    def shutdown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.assertFalse(self.thread.is_alive())

    def request(self, path, data=None, **extra):
        conn = http.client.HTTPConnection("127.0.0.1",self.port,timeout=12)
        try:
            headers = {"Content-Type":"application/json",**extra}
            conn.request("GET" if data is None else "POST", path,
                         None if data is None else json.dumps(data), headers)
            res = conn.getresponse()
            raw = res.read().decode("utf-8")
            self.assertEqual(res.getheader("Cache-Control"),"no-store")
            return res.status, raw if path == "/" else json.loads(raw)
        finally:
            conn.close()

    def wait_status(self, predicate):
        deadline = time.monotonic()+6
        while time.monotonic()<deadline:
            _, status = self.request("/api/status")
            if predicate(status):
                return status
            time.sleep(.04)
        self.fail(f"子进程状态未更新 {status}")

    def test_page_and_status(self):
        code,html = self.request("/")
        self.assertEqual(code,200)
        for title in ("萃香对战","本地对战","联机网战","双 AI 观战","开始本地对战","展开日志"):
            self.assertIn(title,html)
        self.assertNotIn("transition: all",html)
        self.assertNotIn("<script src",html)
        code,status = self.request("/api/status")
        self.assertFalse(status["running"])
        self.assertIsNone(status["pid"])
        self.assertEqual(status["lines"],[])
        self.assertIsNone(status["infer_ms"])
        self.assertEqual(self.request("/api/stop",{})[0],200)

    def test_live_status_stream(self):
        # 逐行驱动真实的管道读取线程，每次通过 HTTP 观察状态，避免靠固定延时猜测。
        command = [sys.executable, "-B", "-u", "-c",
                   "import sys\nfor line in sys.stdin: print(line, end='', flush=True)"]
        with patch.object(web.hub, "build_command", return_value=command):
            _, start = self.request("/api/start", {"mode":"netplay"})
        self.assertEqual(start["stage"],"starting")
        proc = self.server.controller.process

        def send(line):
            proc.stdin.write(line+"\n")
            proc.stdin.flush()
            return self.wait_status(lambda s: s["lines"] and s["lines"][-1]==line)

        waiting = send("[LIVE_STATE] stage=waiting_game port=17023")
        self.assertEqual((waiting["stage"],waiting["port"]),("waiting_game",17023))
        self.assertIsNone(waiting["seat"])
        self.assertEqual(send("[LIVE_STATE] stage=connected port=17023")["stage"],"connected")
        match = send("[LIVE_STATE] stage=in_match seat=P1 me_id=9 me_name=萃香 "
                     "opp_id=0 opp_name=灵梦 raw_p1=9 raw_p2=0 scene=14 k_eff=2 k_source=ini")
        self.assertEqual((match["k_eff"],match["k_source"],match["echo_lag"]),(2,"ini",None))
        fields = ("stage","seat","me_id","me_name","opp_id","opp_name","raw_p1","raw_p2","scene")
        self.assertEqual(tuple(match[k] for k in fields),("in_match","1P",9,"萃香",0,"灵梦",9,0,14))
        self.assertIsNone(match["infer_ms"])
        send("推理 p50/p99=0.142/0.265ms")
        changed = send("[LIVE_STATE] stage=in_match seat=P2 me_id=-1 me_name=未知 "
                       "opp_id=25 opp_name=未知 raw_p1=25 raw_p2=-1 scene=14 k_eff=0 k_source=ext_net echo_lag=3")
        self.assertEqual((changed["k_eff"],changed["k_source"],changed["echo_lag"]),(0,"ext_net",3))
        self.assertEqual(tuple(changed[k] for k in fields),("in_match","2P",-1,"未知",25,"未知",25,-1,14))
        self.assertEqual(changed["infer_ms"],0.142)
        self.assertEqual(send("[LIVE_STATE] stage=in_match seat=P2")["me_id"],-1)
        end = send("[LIVE_STATE] stage=connected last_score=P1 2:1 P2")
        self.assertEqual((end["stage"],end["last_score"]),("connected","P1 2:1 P2"))
        for k in (*fields[1:], "infer_ms", "k_eff", "k_source", "echo_lag"):
            self.assertIsNone(end[k])
        self.request("/api/stop",{})
        _, idle = self.request("/api/status")
        self.assertEqual(idle["stage"],"idle")
        self.assertIsNone(idle["last_score"])

    def test_dynamic_models(self):
        code, models = self.request("/api/models")
        self.assertEqual(code,200)
        self.assertEqual(models["champion_id"],"main_g20")
        self.assertEqual(models["mains"],["main_g20","main_g9"])
        self.assertEqual(models["exploiters"],["exp_g17"])
        self.assertFalse(models["bc"])
        (self.league/"pool/main_g100.pt").touch()
        bc=self.root/catalog.BC
        bc.parent.mkdir(parents=True)
        bc.touch()
        _, updated = self.request("/api/models")
        self.assertEqual(updated["latest"],"main_g100")
        self.assertTrue(updated["bc"])

    def test_check_readonly(self):
        game=self.root/"external"
        folder=game/"modules/soku_bridge"
        folder.mkdir(parents=True)
        reference=self.root/"build/vnext_soku_bridge.dll"
        reference.parent.mkdir()
        reference.write_bytes(b"version")
        (folder/"soku_bridge.dll").write_bytes(b"version")
        (game/"SWRSToys.ini").write_text("[Module]\nMod2=modules/soku_bridge/soku_bridge.dll")
        ini=folder/"soku_bridge.ini"
        ini.write_text("[bridge]\nenabled=1\nmode=agent_control\nport=17023\nside=1\next=1\next_seq=1\n")
        def snapshot():
            return {p:(p.stat().st_mtime_ns,p.read_bytes()) for p in game.rglob("*") if p.is_file()}
        before=snapshot()
        code,result=self.request("/api/check-bridge",dict(game_dir=str(game)),Origin=self.origin)
        self.assertEqual(code,200)
        self.assertFalse(result["ok"])
        self.assertIn("allow_netplay=1",str(result["details"]))
        self.assertEqual(snapshot(),before)
        ini.write_text(ini.read_text()+"allow_netplay=1\n")
        before=snapshot()
        self.assertTrue(self.request("/api/check-bridge",dict(game_dir=str(game)))[1]["ok"])
        self.assertEqual(snapshot(),before)

    def test_origin_host(self):
        for path in ["/api/start","/api/stop","/api/check-bridge"]:
            for headers in [dict(Origin="https://example.org"),dict(Origin="null"),
                            dict(Host=f"example.org:{self.port}", Origin=f"http://example.org:{self.port}"),
                            dict(Origin="http://127.0.0.1:1"),{"Sec-Fetch-Site":"cross-site"}]:
                self.assertEqual(self.request(path,{},**headers)[0],403)
        self.assertEqual(self.request("/api/status",Host="example.org")[0],403)
        self.assertEqual(self.request("/api/stop",{},Origin=self.origin)[0],200)
        self.assertEqual(self.request("/api/stop",{},**{"Content-Type":"text/plain"})[0],415)

    def test_whitelist(self):
        with patch.object(web.subprocess,"Popen") as popen:
            for args in [[],{},dict(mode="local",side=True),dict(mode="local",side=3),
                         dict(mode="local",model="--help"),dict(mode="local",model="g20 & echo"),
                         dict(mode="netplay",game_dir=str(self.root)),dict(mode="local",model="yidhar"),
                         dict(mode="local",greedy="true"),dict(mode="duel",swap_sides=1),
                         dict(mode="duel",p2="bad"),dict(mode="local",argv=[]),dict(mode="other")]:
                self.assertEqual(self.request("/api/start",args)[0],400,args)
            self.assertEqual(self.request("/api/stop",{"pid":100})[0],400)
            popen.assert_not_called()

    def test_commands(self):
        path=self.root/"test & name.pt"
        path.touch()
        cmd,label=web.command_for(dict(mode="local",model=str(path),side=0,greedy=True),self.root)
        self.assertEqual(cmd[cmd.index("--model")+1],str(path))
        self.assertIn("--greedy",cmd)
        self.assertIn("--launch-game",cmd)
        self.assertEqual(cmd[cmd.index("--side")+1],"0")
        for launch in (True,False):
            cmd,_=web.command_for(dict(mode="netplay",model="g20",launch=launch),self.root)
            self.assertIn("--launch-game" if launch else "--attach-only",cmd)
            self.assertEqual(cmd[cmd.index("--backend")+1],"auto")
        with patch.object(catalog,"YIDHAR",path):
            cmd,_=web.command_for(dict(mode="duel",p1="latest",p2="yidhar_b88",swap_sides=False),self.root)
            self.assertIn("--no-swap-sides",cmd)
            self.assertIn("yidhar_v13",cmd)

    def test_concurrent_start_log_stop(self):
        with patch.object(web.hub,"build_command",return_value=FAKE):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                codes=list(pool.map(lambda _:self.request("/api/start",dict(mode="local"))[0],range(4)))
            self.assertEqual(sorted(codes),[200,409,409,409])
            state=self.wait_status(lambda s:s["infer_ms"]==.142)
            self.assertTrue(state["running"])
            self.assertEqual(len(state["lines"]),200)
            self.assertIn("main_g20",state["label"])
            self.assertEqual(state["pid"],self.server.controller.process.pid)
            code,state=self.request("/api/stop",{})
            self.assertEqual(code,200)
            self.assertFalse(state["running"])
            self.assertEqual(state["returncode"],0)
            self.assertIn("stopped normally",state["lines"])
            self.assertTrue(state["stopped"])

    def test_failed_exit_then_shutdown(self):
        with patch.object(web.hub,"build_command",return_value=[sys.executable,"-B","-c","raise SystemExit(3)"]):
            self.assertEqual(self.request("/api/start",dict(mode="netplay"))[0],200)
        self.wait_status(lambda s:s["returncode"]==3)
        with patch.object(web.hub,"build_command",return_value=FAKE):
            self.request("/api/start",dict(mode="local"))
            self.wait_status(lambda s:s["infer_ms"]==.142)
        proc=self.server.controller.process
        self.shutdown()
        self.assertEqual(proc.poll(),0)

    def test_reopen(self):
        with patch.object(web.webbrowser,"open") as browser:
            self.assertEqual(web.main(["--open","--port",str(self.port)]),0)
            browser.assert_called_once_with(self.origin+"/")
            with socket.socket() as other:
                other.bind(("127.0.0.1",0))
                self.assertFalse(web.already_running(other.getsockname()[1]))


if __name__=="__main__":
    unittest.main(verbosity=2)
