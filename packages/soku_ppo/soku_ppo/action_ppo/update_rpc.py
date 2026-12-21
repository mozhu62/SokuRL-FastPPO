"""同一更新请求可重试；服务器缓存响应，断线不会累积执行多次 PPO 更新。"""
import hashlib
from http.client import RemoteDisconnected, IncompleteRead
import socket
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request_id(body):
    return hashlib.sha256(body).hexdigest()


def submit_update(settings, body, secret, max_bytes):
    attempts = int(settings.get("update_attempts", 3))
    if not 1 <= attempts <= 5:
        raise ValueError("远端更新重试次数须为1至5")
    for attempt in range(attempts):
        call = Request(settings["url"].rstrip("/")+"/update", data=body, method="POST",
            headers={"Authorization": "Bearer "+secret, "Content-Type": "application/octet-stream",
                     "X-Soku-Update-Id": request_id(body)})
        try:
            with urlopen(call, timeout=settings.get("timeout_seconds", 1800)) as response:
                result = response.read(max_bytes+1)
            if len(result) > max_bytes:
                raise ValueError("远端响应超过协议上限")
            return result
        except HTTPError as error:
            # 验证失败重试无益；只重试临时服务错误，且始终复用完全相同的请求体。
            if error.code not in (502, 503, 504) or attempt+1 == attempts:
                raise
        except (RemoteDisconnected, IncompleteRead, URLError, socket.timeout, ConnectionError):
            if attempt+1 == attempts:
                raise
        print(f"远端更新连接暂时中断，重试同一请求 {attempt+2}/{attempts}", flush=True)
        time.sleep(min(2**(attempt+1), 8))
