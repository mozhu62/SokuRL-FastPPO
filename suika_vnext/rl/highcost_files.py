"""专项实验的只读来源、独立输出目录和暂停检查。"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEAGUE = ROOT / "runs/league_suika_mirror_v1"
EXPERIMENT = ROOT / "runs/sparring_highcost_v1"
DECKS = ROOT / "configs/high_cost_decks.json"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def deck_digest(pool):
    return hashlib.sha256(json.dumps(pool, separators=(",", ":")).encode()).hexdigest()


def fresh_output(path, sources):
    out = Path(path).resolve()
    protected = [LEAGUE, ROOT/"runs/bc_v1_curriculum"]
    if any(out.is_relative_to(p.resolve()) for p in protected) or any(
            out == Path(src).resolve().parent for src in sources):
        raise ValueError("专项实验必须使用独立目录")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"拒绝覆盖已有实验：{out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _running(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    # Windows 下仅查询句柄。不能用 os.kill(pid, 0) 探活。
    import ctypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = ctypes.c_void_p
    h = k.OpenProcess(0x00100000, False, pid)
    if not h:
        return ctypes.get_last_error() != 87
    try:
        return k.WaitForSingleObject(ctypes.c_void_p(h), 0) != 0
    finally:
        k.CloseHandle(ctypes.c_void_p(h))


def check_paused(league):
    if not (league/"STOP").is_file():
        raise RuntimeError("请先优雅暂停联赛并保留 STOP 文件")
    for name in ("league_child.pid", "supervisor.pid", "blind_exam_watcher.pid"):
        p = league/name
        if p.is_file():
            pid = int(p.read_text(encoding="utf-8-sig").strip())
            if pid <= 0 or _running(pid):
                raise RuntimeError(f"联赛进程尚未退出或无法确认：{name}={pid}")


@contextmanager
def paused_transaction(root, *, recovering=False):
    """注册与回滚共用停机锁。锁住 STOP 文件尾以外的一个字节，不写入或改变备份清单。"""
    check_paused(root)
    with (root/"STOP").open("rb") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(1 << 30)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not recovering and (root/".lineage-repair-pending.json").exists():
            raise RuntimeError("离线修复未完成，请保持 STOP 并执行 --recover")
        check_paused(root)
        yield


@contextmanager
def exclusive_file(path):
    """同一时间只允许一个专项任务占用受保护资源，进程退出时由系统释放锁。"""
    with path.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
