"""双窗口启动器的 SSH 部署与转发；密码和令牌只存在于会话内存。"""
from datetime import datetime
import getpass
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import select
import shlex
import socketserver
import tarfile
import threading
import time

from .ssh_connection import RetryingSSHClient


class RemoteSession:
    def __init__(self, root, output, settings):
        self.root, self.output, self.settings = Path(root), Path(output), settings
        self.client = self.forwarder = None
        self.ready = None
        self.remote_root = None
        self.token_env = settings.get("token_env", "SOKU_ACTION_PPO_TOKEN")
        self.old_token = os.environ.get(self.token_env)

    def _python(self, code, payload=None):
        command = shlex.quote(self.settings["python"])+" -c "+shlex.quote(code)
        stdin, stdout, stderr = self.client.exec_command(command, timeout=120)
        if payload is not None:
            stdin.write(json.dumps(payload))
        stdin.close()
        text, error = stdout.read().decode(), stderr.read().decode()
        if stdout.channel.recv_exit_status():
            raise RuntimeError("远程学习器准备失败："+error[-2000:])
        return json.loads(text) if text.strip() else None

    def _archive(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for project in (self.root, self.root.parent/"soku_iql", self.root.parent/"soku_ai"):
                for path in (project/project.name).rglob("*.py"):
                    if "__pycache__" not in path.parts:
                        archive.add(path, arcname=path.relative_to(project).as_posix())
            for path in (self.root/"configs").glob("*"):
                if path.suffix in (".json", ".yaml"):
                    archive.add(path, arcname="configs/"+path.name)
            path = self.root/"research/reimu_loaded_recovery_patterns.json"
            archive.add(path, arcname="research/"+path.name)
        return stream.getvalue()

    def start(self):
        password = os.environ.pop("SOKU_ACTION_PPO_SSH_PASSWORD", None)
        if not password:
            password = getpass.getpass(f"服务器 {self.settings['user']}@{self.settings['host']} SSH 密码（不保存）：")
        self.client = RetryingSSHClient(self.settings, password)
        self.client.get_transport()
        password = None
        secret = secrets.token_urlsafe(32)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.remote_root = self.settings["root"].rstrip("/")+"/"+stamp
        self._python("import pathlib,sys,json; p=pathlib.Path(json.load(sys.stdin)['root']); p.mkdir(parents=True,mode=0o700)",
                     dict(root=self.remote_root))
        body = self._archive()
        digest = hashlib.sha256(body).hexdigest()
        with self.client.open_sftp() as sftp:
            with sftp.open(self.remote_root+"/source.tar.gz", "wb") as file:
                file.write(body)
        code = """
import compileall,hashlib,json,os,pathlib,subprocess,sys,tarfile
r=json.load(sys.stdin); root=pathlib.Path(r['root']); archive=root/'source.tar.gz'
if hashlib.sha256(archive.read_bytes()).hexdigest()!=r['sha256']: raise ValueError('source hash mismatch')
with tarfile.open(archive) as source:
 for member in source:
  destination=(root/member.name).resolve()
  if not member.isfile() or not destination.is_relative_to(root.resolve()): raise ValueError('invalid source path')
  destination.parent.mkdir(parents=True,exist_ok=True)
  destination.write_bytes(source.extractfile(member).read())
if not compileall.compile_dir(str(root),quiet=1): raise ValueError('compile failed')
environment=dict(os.environ,PYTHONPATH=str(root),PYTHONUNBUFFERED='1')
environment[r['token_env']]=r['token']
with (root/'learner.log').open('wb') as log:
 process=subprocess.Popen([sys.executable,'-u','-m','soku_ppo.action_ppo.remote_learner','--port','0',
  '--device',r['device'],'--token-env',r['token_env'],'--ready-file',str(root/'ready.json')],
  cwd=root,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=process.pid,root=str(root))))
"""
        launched = self._python(code, dict(root=self.remote_root, sha256=digest, token_env=self.token_env,
            token=secret, device=self.settings.get("device", "cuda:1")))
        self.ready = launched
        deadline = time.monotonic()+60
        while time.monotonic() < deadline:
            with self.client.open_sftp() as sftp:
                try:
                    with sftp.open(self.remote_root+"/ready.json") as file:
                        self.ready = dict(launched, **json.load(file))
                    break
                except FileNotFoundError:
                    pass
            time.sleep(.25)
        if "port" not in self.ready:
            raise RuntimeError("服务器学习器未就绪，请检查："+self.remote_root+"/learner.log")
        ssh_client, remote_port = self.client, self.ready["port"]

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                channel = ssh_client.open_forward(remote_port, self.request.getpeername())
                try:
                    while True:
                        readable, _, _ = select.select([self.request, channel], [], [], 30)
                        for source in readable:
                            block = source.recv(65536)
                            if not block:
                                return
                            (channel if source is self.request else self.request).sendall(block)
                finally:
                    channel.close()

        class Forwarder(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.forwarder = Forwarder(("127.0.0.1", self.settings.get("local_port", 18769)), Handler)
        threading.Thread(target=self.forwarder.serve_forever, daemon=True).start()
        os.environ[self.token_env] = secret
        (self.output/"remote_session.json").write_text(json.dumps(dict(self.ready,
            host=self.settings["host"], local_port=self.forwarder.server_address[1], source_sha256=digest,
            local_training=False), ensure_ascii=False, indent=2), encoding="utf-8")
        print("服务器学习器已就绪；本机只进行双窗口采样和推理。", flush=True)
        return self

    def close(self):
        if self.forwarder:
            self.forwarder.shutdown()
            self.forwarder.server_close()
        if self.client:
            try:
                if self.ready and self.client.is_connected():
                    # 只关闭本会话刚启动且工作目录仍匹配的服务，不能按进程名批量停止。
                    self._python("import json,os,pathlib,signal,sys; r=json.load(sys.stdin); p=pathlib.Path('/proc')/str(r['pid']); "
                        "os.kill(r['pid'],signal.SIGTERM) if p.exists() and str((p/'cwd').resolve())==r['root'] else None",
                        dict(pid=self.ready["pid"], root=self.remote_root))
                elif self.ready:
                    print("SSH已断开，远端进程状态保留待核对；本机采样和转发照常关闭。", flush=True)
            finally:
                self.client.close()
        if self.old_token is None:
            os.environ.pop(self.token_env, None)
        else:
            os.environ[self.token_env] = self.old_token
