"""短暂断线后重建同一学习器的SSH通道；重连本身绝不启动新的远端任务。"""
from pathlib import Path
import socket
import threading
import time
import paramiko


class RetryingSSHClient:
    def __init__(self, settings, password):
        self.settings, self._password = settings, password
        self._client = None
        self._lock = threading.RLock()
        self._closed = False
        self._stop = threading.Event()
        self._connecting_client = None

    def _get(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("SSH会话已关闭")
            transport = self._client.get_transport() if self._client else None
            if transport and transport.is_active():
                return self._client
            if self._client:
                self._client.close()
                self._client = None
            attempts = int(self.settings.get("connect_attempts", 5))
            if not 1 <= attempts <= 10:
                raise ValueError("SSH连接尝试次数须为1至10")
            for attempt in range(attempts):
                if self._closed:
                    raise RuntimeError("SSH会话已关闭")
                client = paramiko.SSHClient()
                self._connecting_client = client
                client.load_host_keys(str(Path.home()/".ssh/known_hosts"))
                try:
                    client.connect(self.settings["host"], port=self.settings.get("port", 220),
                        username=self.settings["user"], password=self._password, look_for_keys=False,
                        allow_agent=False, timeout=12, banner_timeout=15, auth_timeout=15)
                    if self._closed:
                        client.close()
                        raise RuntimeError("SSH会话已关闭")
                    transport = client.get_transport()
                    transport.set_keepalive(15)
                    # TCP探测负责发现黑洞连接，不用“GPU更新期间无响应”误判学习器已死亡。
                    try:
                        transport.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                        if hasattr(socket, "SIO_KEEPALIVE_VALS"):
                            transport.sock.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 15000, 5000))
                    except OSError:
                        pass
                    self._client = client
                    self._connecting_client = None
                    return client
                except (paramiko.AuthenticationException, paramiko.BadHostKeyException):
                    client.close()
                    raise
                except (OSError, EOFError, paramiko.SSHException):
                    client.close()
                    if attempt+1 == attempts:
                        raise
                    delay = min(5*2**attempt, 30)
                    print(f"SSH暂时不可达，{delay}秒后重试（{attempt+2}/{attempts}）；保留当前权重与批次。", flush=True)
                    if self._stop.wait(delay):
                        raise RuntimeError("SSH会话已关闭")

    def is_connected(self):
        client = self._client
        transport = client.get_transport() if client else None
        return bool(not self._closed and transport and transport.is_active())

    def get_transport(self):
        return self._get().get_transport()

    def exec_command(self, *args, **kwargs):
        # 远端命令一旦提交，不自动重放；启动任务的副作用必须由调用方显式核验。
        return self._get().exec_command(*args, **kwargs)

    def open_sftp(self):
        return self._get().open_sftp()

    def open_forward(self, port, origin):
        for attempt in range(2):
            client = self._get()
            try:
                return client.get_transport().open_channel("direct-tcpip", ("127.0.0.1", port), origin, timeout=20)
            except paramiko.ChannelException:
                raise  # SSH可达但学习器端口拒绝连接，不擅自重启进程。
            except (OSError, EOFError, paramiko.SSHException):
                with self._lock:
                    if self._client is client:
                        client.close()
                        self._client = None
                if attempt:
                    raise

    def close(self):
        self._closed = True
        self._stop.set()
        if self._connecting_client:
            self._connecting_client.close()
        with self._lock:
            if self._client:
                self._client.close()
            self._client = None
            self._password = None
