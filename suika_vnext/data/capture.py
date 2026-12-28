"""
Headless Win32 `th123.exe` worker staging, Kill-On-Close Job Object guard,
persistent multi-replay daemon, and C++ AVX2 zero-copy wire stream unpacker.
"""
from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
from .wire_ext import FLAGS_OFFSET, decode_ext_vnext, max_ext_size, read_ext_vnext, with_confirmed

from .types import (
    ABOVE_NORMAL_PRIORITY,
    BELOW_NORMAL_PRIORITY,
    READONLY_DATS,
    REPO_ROOT,
    InMemoryMatchBlock,
    _wrap_i8,
    _wrap_i16,
    _wrap_u16,
    ensure_soku_ref_path,
)


@contextlib.contextmanager
def owned_headless_game(cmd: Sequence[str], **popen_kwargs: Any):
    """Launch `th123.exe` inside a Windows Kill-On-Close Job Object so zero orphan processes survive."""
    if os.name != "nt":
        proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
        return

    import ctypes as c
    from ctypes import wintypes as w

    class _Basic(c.Structure):
        _fields_ = [
            ("process_time", c.c_int64),
            ("job_time", c.c_int64),
            ("flags", w.DWORD),
            ("min_ws", c.c_size_t),
            ("max_ws", c.c_size_t),
            ("active", w.DWORD),
            ("affinity", c.c_size_t),
            ("priority", w.DWORD),
            ("scheduling", w.DWORD),
        ]

    class _Extended(c.Structure):
        _fields_ = [("basic", _Basic), ("io", c.c_uint64 * 6), ("memory", c.c_size_t * 4)]

    k32 = c.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
    k32.CreateJobObjectW.restype = w.HANDLE
    k32.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, w.LPVOID, w.DWORD]
    k32.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k32.CloseHandle.argtypes = [w.HANDLE]

    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    proc = None
    try:
        lim = _Extended()
        lim.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, c.byref(lim), c.sizeof(lim)):
            raise c.WinError(c.get_last_error())
        proc = subprocess.Popen(cmd, **popen_kwargs)
        if not k32.AssignProcessToJobObject(job, int(proc._handle)):
            raise c.WinError(c.get_last_error())
        yield proc
    finally:
        k32.CloseHandle(job)
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _install_vnext_bridge_plugin(worker_dir: Path, bridge_dll: Path) -> None:
    """
    Idempotently deploy `vnext_soku_bridge.dll` as `modules/soku_bridge/soku_bridge.dll` inside a private
    worker tree and remove any legacy `vnext_fastboot.dll` entry so hooks are never double-installed.
    Never touches `readonly_src`.
    """
    # 1. Clean legacy `vnext_fastboot` directory and loader entries if present
    legacy_dir = worker_dir / "modules" / "vnext_fastboot"
    if legacy_dir.exists():
        shutil.rmtree(legacy_dir, ignore_errors=True)

    fastboot_key = "modules/vnext_fastboot/vnext_fastboot.dll"
    bridge_key = "modules/soku_bridge/soku_bridge.dll"
    mls_path = worker_dir / "ModLoaderSettings.json"
    if mls_path.is_file():
        mls = json.loads(mls_path.read_text(encoding="utf-8"))
        mods = mls.setdefault("modules", {})
        changed = False
        if fastboot_key in mods:
            mods.pop(fastboot_key, None)
            changed = True
        if mods.get(bridge_key) != {"enabled": True, "priority": 0}:
            mods[bridge_key] = {"enabled": True, "priority": 0}
            changed = True
        if changed:
            mls_path.write_text(json.dumps(mls, indent=2) + "\n", encoding="utf-8")

    ini_path = worker_dir / "SWRSToys.ini"
    if ini_path.is_file():
        ini_lines = ini_path.read_text(encoding="utf-8", errors="replace").splitlines()
        cleaned_lines = [ln for ln in ini_lines if "vnext_fastboot" not in ln]
        if len(cleaned_lines) != len(ini_lines):
            ini_path.write_text("\n".join(cleaned_lines).rstrip() + "\n", encoding="utf-8")

    # 2. Deploy zero-alloc `vnext_soku_null.dll` -> `soku_null.dll` if built
    null_dll = bridge_dll.parent / "vnext_soku_null.dll"
    if null_dll.is_file():
        dst_null = worker_dir / "soku_null.dll"
        null_bytes = null_dll.read_bytes()
        if not dst_null.is_file() or dst_null.read_bytes() != null_bytes:
            tmp_null = dst_null.with_suffix(".dll.tmp")
            tmp_null.write_bytes(null_bytes)
            os.replace(tmp_null, dst_null)

    # 3. Deploy persistent-capable `vnext_soku_bridge.dll` if built
    if not bridge_dll.is_file():
        return
    dst_dll = worker_dir / "modules" / "soku_bridge" / "soku_bridge.dll"
    src_bytes = bridge_dll.read_bytes()
    if not dst_dll.is_file() or dst_dll.read_bytes() != src_bytes:
        dst_dll.parent.mkdir(parents=True, exist_ok=True)
        tmp_dll = dst_dll.with_suffix(".dll.tmp")
        tmp_dll.write_bytes(src_bytes)
        os.replace(tmp_dll, dst_dll)


def ensure_private_workers(
    num_workers: int,
    workers_root: Path = Path(os.environ.get("SOKU_WORKERS_ROOT", "data/workers")),
    readonly_src: Path = Path(os.environ.get("SOKU_HEADLESS_DIR", REPO_ROOT/"runtime_headless")),
) -> list[Path]:
    """
    Create `num_workers` private headless `th123` trees under `workers_root`.
    Reads `readonly_src` strictly read-only once into `worker0`, NTFS-hardlinks the 1.12 GB
    `th123{a,b,c}.dat` archives from `worker0` into `worker1..N-1`, removes any legacy `vnext_fastboot`,
    and deploys `build/vnext_soku_bridge.dll` into `modules/soku_bridge/soku_bridge.dll`.
    """
    if not readonly_src.is_dir():
        raise FileNotFoundError(f"Set SOKU_HEADLESS_DIR to a headless game template. Missing: {readonly_src}")
    workers_root.mkdir(parents=True, exist_ok=True)
    w0 = workers_root / "worker0"
    bridge_dll = REPO_ROOT / "build" / "vnext_soku_bridge.dll"

    def _populate_tree(src: Path, dst: Path, hardlink_from: Path | None) -> None:
        tmp = dst.with_name(dst.name + "_staging_tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        for root_str, dirs, files in os.walk(src):
            rel = Path(root_str).relative_to(src)
            parts_low = tuple(p.lower() for p in rel.parts)
            if parts_low and parts_low[0] in ("replay", "crashes"):
                dirs[:] = []
                continue
            target_dir = tmp / rel
            target_dir.mkdir(parents=True, exist_ok=True)
            for fn in files:
                if fn in (".rl-worker.lock", "currentModule.txt", "rl_last_match.log") or fn.endswith(".dmp"):
                    continue
                sp = Path(root_str) / fn
                dp = target_dir / fn
                if hardlink_from is not None and rel == Path(".") and fn in READONLY_DATS:
                    os.link(hardlink_from / fn, dp)
                else:
                    shutil.copy2(sp, dp)
        (tmp / "replay" / "dataset_v1").mkdir(parents=True, exist_ok=True)
        (tmp / "crashes").mkdir(parents=True, exist_ok=True)
        (tmp / ".vnext-worker-ready").write_text("suika_vnext_worker_v1\n", encoding="utf-8")
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(tmp, dst)

    if not (w0 / ".vnext-worker-ready").is_file():
        _populate_tree(readonly_src, w0, hardlink_from=None)
    _install_vnext_bridge_plugin(w0, bridge_dll)

    paths = [w0]
    for idx in range(1, int(num_workers)):
        wi = workers_root / f"worker{idx}"
        if not (wi / ".vnext-worker-ready").is_file():
            _populate_tree(w0, wi, hardlink_from=w0)
        _install_vnext_bridge_plugin(wi, bridge_dll)
        paths.append(wi)
    return paths


def _wait_port_free(port: int, limit_s: float = 120.0) -> None:
    deadline = time.monotonic() + limit_s
    while True:
        try:
            with socket.socket() as probe:
                if os.name == "nt":
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                probe.bind(("127.0.0.1", port))
            return
        except OSError as ex:
            if time.monotonic() > deadline:
                raise RuntimeError(f"TCP port {port} busy for >{limit_s}s: {ex!r}") from ex
            time.sleep(0.02)


def capture_replay_stream(
    rep_path: Path,
    expected_sha256: str,
    p1_char: int,
    p2_char: int,
    worker_dir: Path,
    worker_id: int,
    port: int,
    *,
    match_timeout_s: float = 60.0,
    frame_stall_timeout_s: float = 3.0,
    require_two_wins: bool = True,
    max_frames: int = 65535,
) -> tuple[list[Any], list[Any]]:
    """
    Simulate one `.rep` in an isolated headless worker with `SOKU_BRIDGE_FAST_REPLAY=1` & `SOKU_BRIDGE_EXT=1`.
    Returns `(frames, exts)` verified for SHA256, character match, contiguous `seq`, and 1:1 `Ext` alignment.
    """
    ensure_soku_ref_path()
    from soku_ai import protocol as w

    raw_bytes = rep_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
    if expected_sha256 and actual_sha != expected_sha256.lower():
        raise ValueError(f"SHA256 mismatch on {rep_path}: got {actual_sha}, expected {expected_sha256}")

    # bridge.cpp requires strictly lowercase [0-9a-z_.-] ending in .rep and < 128 chars
    rep_slot_name = f"vnext_w{int(worker_id)}.rep"
    target_rep = worker_dir / "replay" / "dataset_v1" / rep_slot_name
    target_rep.parent.mkdir(parents=True, exist_ok=True)
    target_rep.write_bytes(raw_bytes)

    env = {k: v for k, v in os.environ.items() if not k.startswith("SOKU_BRIDGE_") and k != "SOKU_BATCH_REP"}
    env.update(
        SOKU_BATCH_REP=rep_slot_name,
        SOKU_BRIDGE_MODE="telemetry_only",
        SOKU_BRIDGE_PORT=str(port),
        SOKU_BRIDGE_SIDE="0",
        SOKU_BRIDGE_HEADLESS="1",
        SOKU_BRIDGE_FAST_REPLAY="1",
        SOKU_BRIDGE_EXT="1",
        SOKU_BRIDGE_EXT_SEQ="1",
    )

    launch_kw: dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = subprocess.SW_HIDE
        launch_kw.update(startupinfo=si, creationflags=BELOW_NORMAL_PRIORITY)

    (worker_dir / "currentModule.txt").unlink(missing_ok=True)
    exe = worker_dir / "th123_rl.exe"
    if not exe.is_file():
        exe = worker_dir / "th123.exe"
    crashes = worker_dir / "crashes"
    old_dumps = set(crashes.glob("*.dmp"))

    frames: list[Any] = []
    exts: list[Any] = []
    _wait_port_free(port)

    try:
        with owned_headless_game([str(exe)], cwd=str(worker_dir), env=env, **launch_kw) as proc:
            t_start = time.monotonic()
            sock = None
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"th123 exited before listening (rc={proc.returncode})")
                try:
                    sock = socket.create_connection(("127.0.0.1", port), timeout=0.5)
                    break
                except OSError:
                    if time.monotonic() - t_start > 25.0:
                        raise TimeoutError("th123 bridge listener did not start within 25s")
                    time.sleep(0.05)

            with sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.sendall(b"REP2")
                sock.settimeout(20.0)
                mode, _ = w.handshake(sock, True)
                if mode != 0:
                    raise RuntimeError(f"Expected telemetry_only mode=0, got mode={mode}")

                sock.settimeout(frame_stall_timeout_s)
                last_seq = 0
                for i in range(max_frames):
                    if time.monotonic() - t_start > match_timeout_s:
                        raise TimeoutError(f"Match deadline {match_timeout_s}s exceeded at frame {i}")
                    try:
                        kind, seq, body = w.receive(sock)
                    except (EOFError, TimeoutError, socket.timeout) as ex:
                        if not require_two_wins and len(frames) >= 600:
                            break
                        raise RuntimeError(f"Replay ended before terminal score at frame {i}: {ex}") from ex

                    if kind != 2:
                        raise ValueError(f"Expected Frame kind=2, got kind={kind} at idx {i}")
                    f = w.decode(seq, body)
                    if i == 0:
                        if f.seq != 1 or f.scene_id != 5 or f.sub_mode != 2:
                            raise ValueError(f"Invalid initial replay frame: seq={f.seq} scene={f.scene_id} sub={f.sub_mode}")
                        if (f.players[0].character, f.players[1].character) != (p1_char, p2_char):
                            raise ValueError(
                                f"Character mismatch: replay={(f.players[0].character, f.players[1].character)} vs manifest={(p1_char, p2_char)}"
                            )
                    elif f.seq != last_seq + 1:
                        raise ValueError(f"Frame seq gap: {last_seq} -> {f.seq}")

                    e = read_ext_vnext(sock, f.seq)

                    frames.append(f)
                    exts.append(e)
                    last_seq = f.seq
                    if max(f.p1_wins, f.p2_wins) >= 2:
                        break
                else:
                    raise RuntimeError(f"Frame cap {max_frames} reached before match end")

            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()

        new_dumps = set(crashes.glob("*.dmp")) - old_dumps
        if new_dumps:
            for d in new_dumps:
                d.unlink(missing_ok=True)
            raise RuntimeError("Game wrote crash dump during replay")
    finally:
        target_rep.unlink(missing_ok=True)

    if require_two_wins and (not frames or max(frames[-1].p1_wins, frames[-1].p2_wins) < 2):
        raise RuntimeError("Replay did not reach 2 round wins")
    return frames, exts


# ---------------------------------------------------------------------------
# 1B. Zero-Object Raw TCP Stream Capture + Native C++ Direct-to-NumPy Unpacker
# ---------------------------------------------------------------------------

_FAST_UNPACK_DLL: Any = False  # False = unprobed, None = unavailable, CDLL = loaded
_REUSABLE_STREAM_BUF: bytearray | None = None


class _VNextUnpackBuffersC(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in (
        "frame_seq", "frame_meta", "p_f32", "p_u16", "p_i16", "p_i8", "p_cards",
        "obj_offsets", "obj_f32", "obj_u8",
        "ext_flags", "obj_start", "obj_count",
        "p_frame", "p_attack_flags", "p_hitstop", "p_n_attack", "p_n_hurt", "p_attack_rot",
        "p_hurt", "p_attack", "p_attack_rot_box",
        "p_time_stop", "p_correction", "p_card_count",
        "p_combo_rate", "p_combo_limit", "p_card_gauge",
        "p_speed_power", "p_attack_power", "p_defense_power",
        "p_card_cost", "p_skills", "p_sor_timer", "p_heal_timer",
        "p_grimoires", "p_fans", "p_dolls", "p_rod",
        "p_dragon_star", "p_drops", "p_drop_timer", "p_keys",
        "o_id", "o_x", "o_y", "o_vx", "o_vy",
        "o_frame", "o_image", "o_frame_flags", "o_attack_flags",
        "o_action", "o_hp", "o_hitstop", "o_direction",
        "o_n_hurt", "o_attack_rot", "o_active",
        "o_collision_type", "o_collision_limit", "o_graze_counter", "o_projectile_hits",
        "o_box_start", "o_box_n", "box",
    )]


def _get_fast_unpack_dll() -> Any:
    global _FAST_UNPACK_DLL
    if _FAST_UNPACK_DLL is not False:
        return _FAST_UNPACK_DLL
    dll_path = REPO_ROOT / "build" / "vnext_fast_unpack.dll"
    if not dll_path.is_file():
        _FAST_UNPACK_DLL = None
        return None
    lib = ctypes.CDLL(str(dll_path))
    lib.vnext_scan_wire_stream.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64)]
    lib.vnext_scan_wire_stream.restype = ctypes.c_int
    lib.vnext_unpack_wire_stream.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(_VNextUnpackBuffersC)]
    lib.vnext_unpack_wire_stream.restype = ctypes.c_int
    if hasattr(lib, "vnext_unpack_wire_stream_seq"):
        lib.vnext_unpack_wire_stream_seq.argtypes = [
            *lib.vnext_unpack_wire_stream.argtypes, ctypes.c_void_p]
        lib.vnext_unpack_wire_stream_seq.restype = ctypes.c_int
    _FAST_UNPACK_DLL = lib
    return lib


def unpack_raw_wire_stream_to_block(raw_buf: bytearray | bytes, total_bytes: int) -> InMemoryMatchBlock:
    """Unpack contiguous `(Frame, Ext)` wire v3 packet bytes directly into `InMemoryMatchBlock` via C++ AVX2 DLL."""
    lib = _get_fast_unpack_dll()
    if lib is None:
        raise RuntimeError("vnext_fast_unpack.dll is not built")

    if isinstance(raw_buf, bytearray):
        c_buf = (ctypes.c_uint8 * total_bytes).from_buffer(raw_buf)
        buf_ptr = ctypes.cast(c_buf, ctypes.c_void_p)
    else:
        buf_ptr = ctypes.c_char_p(raw_buf)

    counts = (ctypes.c_int64 * 4)()
    rc_scan = int(lib.vnext_scan_wire_stream(buf_ptr, ctypes.c_size_t(total_bytes), counts))
    if rc_scan != 0:
        raise ValueError(f"vnext_scan_wire_stream failed with rc={rc_scan}")

    F = int(counts[0])
    O_frame = int(counts[1])
    E = int(counts[2])
    B_boxes = int(counts[3])
    if F <= 0:
        raise ValueError("Empty replay wire stream (F=0)")

    frame_seq = np.empty(F, dtype=np.uint32)
    frame_meta = np.empty((F, 9), dtype=np.int32)
    p_f32 = np.empty((F, 2, 4), dtype=np.float32)
    p_u16 = np.empty((F, 2, 13), dtype=np.uint16)
    p_i16 = np.empty((F, 2, 3), dtype=np.int16)
    p_i8 = np.empty((F, 2, 7), dtype=np.int8)
    p_cards = np.empty((F, 2, 5), dtype=np.uint16)
    obj_offsets = np.zeros(F + 1, dtype=np.int64)
    obj_f32 = np.empty((max(O_frame, 1), 6), dtype=np.float32)
    obj_u8 = np.empty((max(O_frame, 1), 4), dtype=np.uint8)

    ext_ok = np.ones(F, dtype=np.bool_)
    ext_flags = np.empty(F, dtype=np.uint8)
    obj_start = np.empty((F, 2), dtype=np.int32)
    obj_count = np.empty((F, 2), dtype=np.uint16)
    p_frame = np.empty((F, 2), dtype=np.uint32)
    p_attack_flags = np.empty((F, 2), dtype=np.uint32)
    p_hitstop = np.empty((F, 2), dtype=np.int16)
    p_n_attack = np.empty((F, 2), dtype=np.uint8)
    p_n_hurt = np.empty((F, 2), dtype=np.uint8)
    p_attack_rot = np.empty((F, 2), dtype=np.uint8)
    p_hurt = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_attack = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_attack_rot_box = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_time_stop = np.empty((F, 2), dtype=np.int16)
    p_correction = np.empty((F, 2), dtype=np.uint8)
    p_card_count = np.empty((F, 2), dtype=np.uint8)
    p_combo_rate = np.empty((F, 2), dtype=np.float32)
    p_combo_limit = np.empty((F, 2), dtype=np.uint16)
    p_card_gauge = np.empty((F, 2), dtype=np.uint16)
    p_speed_power = np.empty((F, 2), dtype=np.float32)
    p_attack_power = np.empty((F, 2), dtype=np.float32)
    p_defense_power = np.empty((F, 2), dtype=np.float32)
    p_card_cost = np.empty((F, 2, 5), dtype=np.uint16)
    p_skills = np.empty((F, 2, 16), dtype=np.uint8)
    p_sor_timer = np.empty((F, 2), dtype=np.int16)
    p_heal_timer = np.empty((F, 2), dtype=np.int16)
    p_grimoires = np.empty((F, 2), dtype=np.uint16)
    p_fans = np.empty((F, 2), dtype=np.uint16)
    p_dolls = np.empty((F, 2), dtype=np.float32)
    p_rod = np.empty((F, 2), dtype=np.float32)
    p_dragon_star = np.empty((F, 2), dtype=np.uint16)
    p_drops = np.empty((F, 2), dtype=np.uint16)
    p_drop_timer = np.empty((F, 2), dtype=np.uint16)
    p_keys = np.zeros((F, 2, 8), dtype=np.int16)

    E_alloc = max(E, 1)
    B_alloc = max(B_boxes, 1)
    o_id = np.empty(E_alloc, dtype=np.uint32)
    o_x = np.empty(E_alloc, dtype=np.float32)
    o_y = np.empty(E_alloc, dtype=np.float32)
    o_vx = np.empty(E_alloc, dtype=np.float32)
    o_vy = np.empty(E_alloc, dtype=np.float32)
    o_frame = np.empty(E_alloc, dtype=np.uint32)
    o_image = np.empty(E_alloc, dtype=np.uint32)
    o_frame_flags = np.empty(E_alloc, dtype=np.uint32)
    o_attack_flags = np.empty(E_alloc, dtype=np.uint32)
    o_action = np.empty(E_alloc, dtype=np.uint16)
    o_hp = np.empty(E_alloc, dtype=np.int16)
    o_hitstop = np.empty(E_alloc, dtype=np.int16)
    o_direction = np.empty(E_alloc, dtype=np.int8)
    o_n_hurt = np.empty(E_alloc, dtype=np.uint8)
    o_attack_rot = np.empty(E_alloc, dtype=np.uint8)
    o_active = np.empty(E_alloc, dtype=np.uint8)
    o_collision_type = np.empty(E_alloc, dtype=np.int8)
    o_collision_limit = np.empty(E_alloc, dtype=np.int8)
    o_graze_counter = np.empty(E_alloc, dtype=np.int16)
    o_projectile_hits = np.empty(E_alloc, dtype=np.int16)
    o_box_start = np.empty(E_alloc, dtype=np.int32)
    o_box_n = np.empty((E_alloc, 3), dtype=np.uint8)
    box_arr = np.empty((B_alloc, 4), dtype=np.int32)

    ptrs = _VNextUnpackBuffersC(
        frame_seq=frame_seq.ctypes.data,
        frame_meta=frame_meta.ctypes.data,
        p_f32=p_f32.ctypes.data,
        p_u16=p_u16.ctypes.data,
        p_i16=p_i16.ctypes.data,
        p_i8=p_i8.ctypes.data,
        p_cards=p_cards.ctypes.data,
        obj_offsets=obj_offsets.ctypes.data,
        obj_f32=obj_f32.ctypes.data,
        obj_u8=obj_u8.ctypes.data,
        ext_flags=ext_flags.ctypes.data,
        obj_start=obj_start.ctypes.data,
        obj_count=obj_count.ctypes.data,
        p_frame=p_frame.ctypes.data,
        p_attack_flags=p_attack_flags.ctypes.data,
        p_hitstop=p_hitstop.ctypes.data,
        p_n_attack=p_n_attack.ctypes.data,
        p_n_hurt=p_n_hurt.ctypes.data,
        p_attack_rot=p_attack_rot.ctypes.data,
        p_hurt=p_hurt.ctypes.data,
        p_attack=p_attack.ctypes.data,
        p_attack_rot_box=p_attack_rot_box.ctypes.data,
        p_time_stop=p_time_stop.ctypes.data,
        p_correction=p_correction.ctypes.data,
        p_card_count=p_card_count.ctypes.data,
        p_combo_rate=p_combo_rate.ctypes.data,
        p_combo_limit=p_combo_limit.ctypes.data,
        p_card_gauge=p_card_gauge.ctypes.data,
        p_speed_power=p_speed_power.ctypes.data,
        p_attack_power=p_attack_power.ctypes.data,
        p_defense_power=p_defense_power.ctypes.data,
        p_card_cost=p_card_cost.ctypes.data,
        p_skills=p_skills.ctypes.data,
        p_sor_timer=p_sor_timer.ctypes.data,
        p_heal_timer=p_heal_timer.ctypes.data,
        p_grimoires=p_grimoires.ctypes.data,
        p_fans=p_fans.ctypes.data,
        p_dolls=p_dolls.ctypes.data,
        p_rod=p_rod.ctypes.data,
        p_dragon_star=p_dragon_star.ctypes.data,
        p_drops=p_drops.ctypes.data,
        p_drop_timer=p_drop_timer.ctypes.data,
        p_keys=p_keys.ctypes.data,
        o_id=o_id.ctypes.data,
        o_x=o_x.ctypes.data,
        o_y=o_y.ctypes.data,
        o_vx=o_vx.ctypes.data,
        o_vy=o_vy.ctypes.data,
        o_frame=o_frame.ctypes.data,
        o_image=o_image.ctypes.data,
        o_frame_flags=o_frame_flags.ctypes.data,
        o_attack_flags=o_attack_flags.ctypes.data,
        o_action=o_action.ctypes.data,
        o_hp=o_hp.ctypes.data,
        o_hitstop=o_hitstop.ctypes.data,
        o_direction=o_direction.ctypes.data,
        o_n_hurt=o_n_hurt.ctypes.data,
        o_attack_rot=o_attack_rot.ctypes.data,
        o_active=o_active.ctypes.data,
        o_collision_type=o_collision_type.ctypes.data,
        o_collision_limit=o_collision_limit.ctypes.data,
        o_graze_counter=o_graze_counter.ctypes.data,
        o_projectile_hits=o_projectile_hits.ctypes.data,
        o_box_start=o_box_start.ctypes.data,
        o_box_n=o_box_n.ctypes.data,
        box=box_arr.ctypes.data,
    )
    o_sequence = np.full(E_alloc, -1, dtype=np.int16)
    args = (buf_ptr, ctypes.c_size_t(total_bytes), ctypes.byref(ptrs))
    if hasattr(lib, "vnext_unpack_wire_stream_seq"):
        rc_unp = int(lib.vnext_unpack_wire_stream_seq(*args, o_sequence.ctypes.data))
    else:
        rc_unp = int(lib.vnext_unpack_wire_stream(*args))
    if rc_unp != 0:
        raise ValueError(f"vnext_unpack_wire_stream failed with rc={rc_unp}")

    cache = SimpleNamespace(
        frame_seq=frame_seq,
        frame_meta=frame_meta,
        p_f32=p_f32,
        p_u16=p_u16,
        p_i16=p_i16,
        p_i8=p_i8,
        p_cards=p_cards,
        obj_offsets=obj_offsets,
        obj_f32=obj_f32[:O_frame],
        obj_u8=obj_u8[:O_frame],
    )
    x = SimpleNamespace(
        ok=ext_ok,
        flags=ext_flags,
        obj_start=obj_start,
        obj_count=obj_count,
        p_frame=p_frame,
        p_attack_flags=p_attack_flags,
        p_hitstop=p_hitstop,
        p_n_attack=p_n_attack,
        p_n_hurt=p_n_hurt,
        p_attack_rot=p_attack_rot,
        p_hurt=p_hurt,
        p_attack=p_attack,
        p_attack_rot_box=p_attack_rot_box,
        p_time_stop=p_time_stop,
        p_correction=p_correction,
        p_card_count=p_card_count,
        p_combo_rate=p_combo_rate,
        p_combo_limit=p_combo_limit,
        p_card_gauge=p_card_gauge,
        p_speed_power=p_speed_power,
        p_attack_power=p_attack_power,
        p_defense_power=p_defense_power,
        p_card_cost=p_card_cost,
        p_skills=p_skills,
        p_sor_timer=p_sor_timer,
        p_heal_timer=p_heal_timer,
        p_grimoires=p_grimoires,
        p_fans=p_fans,
        p_dolls=p_dolls,
        p_rod=p_rod,
        p_dragon_star=p_dragon_star,
        p_drops=p_drops,
        p_drop_timer=p_drop_timer,
        p_keys=p_keys,
        o_id=o_id[:E],
        o_x=o_x[:E],
        o_y=o_y[:E],
        o_vx=o_vx[:E],
        o_vy=o_vy[:E],
        o_frame=o_frame[:E],
        o_image=o_image[:E],
        o_frame_flags=o_frame_flags[:E],
        o_attack_flags=o_attack_flags[:E],
        o_action=o_action[:E],
        o_sequence=o_sequence[:E],
        o_hp=o_hp[:E],
        o_hitstop=o_hitstop[:E],
        o_direction=o_direction[:E],
        o_n_hurt=o_n_hurt[:E],
        o_attack_rot=o_attack_rot[:E],
        o_active=o_active[:E],
        o_collision_type=o_collision_type[:E],
        o_collision_limit=o_collision_limit[:E],
        o_graze_counter=o_graze_counter[:E],
        o_projectile_hits=o_projectile_hits[:E],
        o_box_start=o_box_start[:E],
        o_box_n=o_box_n[:E],
        box=box_arr[:B_boxes],
    )
    return InMemoryMatchBlock(cache=cache, x=x, n_frames=F)


def capture_replay_to_memory_block(
    rep_path: Path,
    expected_sha256: str,
    p1_char: int,
    p2_char: int,
    worker_dir: Path,
    worker_id: int,
    port: int,
    *,
    match_timeout_s: float = 60.0,
    frame_stall_timeout_s: float = 5.0,
    require_two_wins: bool = True,
    max_frames: int = 65535,
) -> tuple[InMemoryMatchBlock, float]:
    """
    Fast path: captures raw TCP packets into a reusable contiguous buffer with zero Python object creation
    and unpacks directly into `InMemoryMatchBlock` via `vnext_fast_unpack.dll` (falls back cleanly if DLL absent).
    Returns `(raw_blk, capture_seconds)`.
    """
    global _REUSABLE_STREAM_BUF
    t_cap0 = time.perf_counter()
    if _get_fast_unpack_dll() is None:
        frames, exts = capture_replay_stream(
            rep_path=rep_path,
            expected_sha256=expected_sha256,
            p1_char=p1_char,
            p2_char=p2_char,
            worker_dir=worker_dir,
            worker_id=worker_id,
            port=port,
            match_timeout_s=match_timeout_s,
            frame_stall_timeout_s=frame_stall_timeout_s,
            require_two_wins=require_two_wins,
            max_frames=max_frames,
        )
        t_cap1 = time.perf_counter()
        return frames_exts_to_memory_block(frames, exts), (t_cap1 - t_cap0)

    ensure_soku_ref_path()
    from soku_ai import protocol as w

    raw_bytes = rep_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
    if expected_sha256 and actual_sha != expected_sha256.lower():
        raise ValueError(f"SHA256 mismatch on {rep_path}: got {actual_sha}, expected {expected_sha256}")

    rep_slot_name = f"vnext_w{int(worker_id)}.rep"
    target_rep = worker_dir / "replay" / "dataset_v1" / rep_slot_name
    target_rep.parent.mkdir(parents=True, exist_ok=True)
    target_rep.write_bytes(raw_bytes)

    env = {k: v for k, v in os.environ.items() if not k.startswith("SOKU_BRIDGE_") and k != "SOKU_BATCH_REP"}
    env.update(
        SOKU_BATCH_REP=rep_slot_name,
        SOKU_BRIDGE_MODE="telemetry_only",
        SOKU_BRIDGE_PORT=str(port),
        SOKU_BRIDGE_SIDE="0",
        SOKU_BRIDGE_HEADLESS="1",
        SOKU_BRIDGE_FAST_REPLAY="1",
        SOKU_BRIDGE_EXT="1",
        SOKU_BRIDGE_EXT_SEQ="1",
    )

    launch_kw: dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = subprocess.SW_HIDE
        launch_kw.update(startupinfo=si, creationflags=BELOW_NORMAL_PRIORITY)

    (worker_dir / "currentModule.txt").unlink(missing_ok=True)
    exe = worker_dir / "th123_rl.exe"
    if not exe.is_file():
        exe = worker_dir / "th123.exe"
    crashes = worker_dir / "crashes"
    old_dumps = set(crashes.glob("*.dmp"))

    if _REUSABLE_STREAM_BUF is None:
        _REUSABLE_STREAM_BUF = bytearray(48 * 1024 * 1024)
    buf = _REUSABLE_STREAM_BUF
    write_pos = 0
    n_captured = 0
    final_max_wins = 0
    hdr_unpack = w.HEADER.unpack_from

    def _recv_exact_into(sock_obj: socket.socket, n_bytes: int) -> int:
        nonlocal buf, write_pos
        if write_pos + n_bytes > len(buf):
            new_cap = max(len(buf) * 2, write_pos + n_bytes + 8 * 1024 * 1024)
            grown = bytearray(new_cap)
            grown[:write_pos] = buf[:write_pos]
            buf = _REUSABLE_STREAM_BUF_SET(grown)
        start_off = write_pos
        mv = memoryview(buf)
        rem = n_bytes
        cur = start_off
        while rem > 0:
            got = sock_obj.recv_into(mv[cur : cur + rem], rem)
            if got <= 0:
                raise EOFError("bridge disconnected")
            cur += got
            rem -= got
        write_pos = cur
        return start_off

    def _REUSABLE_STREAM_BUF_SET(new_b: bytearray) -> bytearray:
        global _REUSABLE_STREAM_BUF
        _REUSABLE_STREAM_BUF = new_b
        return new_b

    _wait_port_free(port)
    try:
        with owned_headless_game([str(exe)], cwd=str(worker_dir), env=env, **launch_kw) as proc:
            t_start = time.monotonic()
            sock = None
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"th123 exited before listening (rc={proc.returncode})")
                try:
                    sock = socket.create_connection(("127.0.0.1", port), timeout=0.5)
                    break
                except OSError:
                    if time.monotonic() - t_start > 25.0:
                        raise TimeoutError("th123 bridge listener did not start within 25s")
                    time.sleep(0.005)

            with sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
                except OSError:
                    pass
                sock.sendall(b"REP2")
                sock.settimeout(20.0)
                mode, _ = w.handshake(sock, True)
                if mode != 0:
                    raise RuntimeError(f"Expected telemetry_only mode=0, got mode={mode}")

                sock.settimeout(frame_stall_timeout_s)
                last_seq = 0
                for i in range(max_frames):
                    if time.monotonic() - t_start > match_timeout_s:
                        raise TimeoutError(f"Match deadline {match_timeout_s}s exceeded at frame {i}")
                    frame_pkt_mark = write_pos
                    try:
                        fh_off = _recv_exact_into(sock, 16)
                        m_tag, ver, kind, flen, seq = hdr_unpack(buf, fh_off)
                        if m_tag != w.MAGIC or ver != w.VERSION or kind != 2 or not (w.FRAME_SIZE <= flen <= w.FRAME_SIZE + w.CAP * w.OBJECT.size):
                            raise ValueError(f"Invalid Frame header at idx {i}: {(m_tag, ver, kind, flen, seq)}")
                        fb_off = _recv_exact_into(sock, flen)
                    except (EOFError, TimeoutError, socket.timeout) as ex:
                        write_pos = frame_pkt_mark
                        if not require_two_wins and n_captured >= 600:
                            break
                        raise RuntimeError(f"Replay ended before terminal score at frame {i}: {ex}") from ex

                    if i == 0:
                        scene_id, sub_mode = struct.unpack_from("<2H", buf, fb_off + 8)
                        c1, c2 = buf[fb_off + 36], buf[fb_off + 101]
                        if seq != 1 or scene_id != 5 or sub_mode != 2:
                            raise ValueError(f"Invalid initial replay frame: seq={seq} scene={scene_id} sub={sub_mode}")
                        if (c1, c2) != (p1_char, p2_char):
                            raise ValueError(f"Character mismatch: replay={(c1, c2)} vs manifest={(p1_char, p2_char)}")
                    elif seq != last_seq + 1:
                        raise ValueError(f"Frame seq gap: {last_seq} -> {seq}")

                    eh_off = _recv_exact_into(sock, 16)
                        # Validate Ext header
                    em_tag, ever, ekind, elen, eseq = hdr_unpack(buf, eh_off)
                    if em_tag != w.MAGIC or ever != w.VERSION or ekind != w.EXT_KIND or eseq != seq or not (w.EXT_MIN <= elen <= max_ext_size(w)):
                        raise ValueError(f"Ext packet mismatch: {(em_tag, ever, ekind, elen, eseq)} after frame {seq}")
                    eb = _recv_exact_into(sock, elen)
                    # 确认快照不作为额外回放帧写入离线流，须读完整包以对齐下一帧。
                    if buf[eb + FLAGS_OFFSET] & w.EXT_CONFIRMED:
                        with_confirmed(sock, w, decode_ext_vnext(seq, buf[eb:eb + elen]))

                    last_seq = seq
                    n_captured += 1
                    final_max_wins = max(buf[fb_off + 17], buf[fb_off + 18])
                    if final_max_wins >= 2:
                        break
                else:
                    raise RuntimeError(f"Frame cap {max_frames} reached before match end")

            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()

        new_dumps = set(crashes.glob("*.dmp")) - old_dumps
        if new_dumps:
            for d in new_dumps:
                d.unlink(missing_ok=True)
            raise RuntimeError("Game wrote crash dump during replay")
    finally:
        target_rep.unlink(missing_ok=True)

    if require_two_wins and (n_captured == 0 or final_max_wins < 2):
        raise RuntimeError("Replay did not reach 2 round wins")

    t_cap1 = time.perf_counter()
    blk = unpack_raw_wire_stream_to_block(buf, write_pos)
    return blk, (t_cap1 - t_cap0)


class PersistentReplayDaemon:
    """
    Persistent multi-replay `th123.exe` worker (`SOKU_BRIDGE_PERSISTENT_BATCH=1`).

    Eliminates per-match `th123.exe` process spawn, DirectInput/D3D9 init, and `.dat`/`.cv2` Title
    archive decompression by keeping one Job-Object-owned `th123.exe` resident in `SCENE_TITLE`
    across hundreds of consecutive replays:
      - Zero orphan guarantee: bound to a Win32 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` handle + `atexit.register`.
      - Proactive 32-bit address-space hygiene: recycles cleanly every `recycle_every` matches (default 400).
      - Automatic cold-boot retry isolation: if any error occurs on a warm daemon (`attempt == 0`), kills
        and respawns a fresh `th123.exe` for `attempt == 1` so transient glitches never lose a match and
        genuinely incomplete/corrupt `.rep` files never contaminate subsequent matches.
    """

    def __init__(
        self,
        worker_dir: Path,
        worker_id: int,
        port: int,
        *,
        recycle_every: int = 400,
    ) -> None:
        self.worker_dir = Path(worker_dir)
        self.worker_id = int(worker_id)
        self.port = int(port)
        self.recycle_every = max(1, int(recycle_every))
        self.rep_slot_name = f"vnext_w{self.worker_id}.rep"
        self.target_rep = self.worker_dir / "replay" / "dataset_v1" / self.rep_slot_name
        self.crashes_dir = self.worker_dir / "crashes"
        self._proc: subprocess.Popen[Any] | None = None
        self._job_handle: int = 0
        self._matches_on_proc: int = 0
        self._boot_count: int = 0
        atexit.register(self.close)

    def close(self) -> None:
        proc = self._proc
        job = self._job_handle
        self._proc = None
        self._job_handle = 0
        self._matches_on_proc = 0
        if os.name == "nt" and job:
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
                k32.CloseHandle(job)
            except Exception:
                pass
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        with contextlib.suppress(OSError):
            self.target_rep.unlink(missing_ok=True)

    def _ensure_started(self) -> bool:
        """Ensure resident `th123.exe` is alive and healthy. Returns `True` if newly cold-booted."""
        if (
            self._proc is not None
            and self._proc.poll() is None
            and self._matches_on_proc < self.recycle_every
        ):
            return False

        self.close()
        self.target_rep.parent.mkdir(parents=True, exist_ok=True)
        self.crashes_dir.mkdir(parents=True, exist_ok=True)
        for dmp in self.crashes_dir.glob("*.dmp"):
            with contextlib.suppress(OSError):
                dmp.unlink(missing_ok=True)
        (self.worker_dir / "currentModule.txt").unlink(missing_ok=True)

        exe = self.worker_dir / "th123_rl.exe"
        if not exe.is_file():
            exe = self.worker_dir / "th123.exe"

        env = {k: v for k, v in os.environ.items() if not k.startswith("SOKU_BRIDGE_") and k != "SOKU_BATCH_REP"}
        env.update(
            SOKU_BATCH_REP=self.rep_slot_name,
            SOKU_BRIDGE_MODE="telemetry_only",
            SOKU_BRIDGE_PORT=str(self.port),
            SOKU_BRIDGE_SIDE="0",
            SOKU_BRIDGE_HEADLESS="1",
            SOKU_BRIDGE_FAST_REPLAY="1",
            SOKU_BRIDGE_EXT="1",
            SOKU_BRIDGE_EXT_SEQ="1",
            SOKU_BRIDGE_PERSISTENT_BATCH="1",
        )

        launch_kw: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = subprocess.SW_HIDE
            # Use ABOVE_NORMAL_PRIORITY_CLASS (0x8000) so resident workers preempt runaway
            # Windows background WidgetService/WidgetBoard threads without touching other processes.
            launch_kw.update(startupinfo=si, creationflags=ABOVE_NORMAL_PRIORITY)

        if self._boot_count == 0 and self.worker_id > 0:
            time.sleep(min(self.worker_id * 0.15, 2.0))
        self._boot_count += 1
        _wait_port_free(self.port)

        if os.name == "nt":
            import ctypes as c
            from ctypes import wintypes as wt

            class _Basic(c.Structure):
                _fields_ = [
                    ("process_time", c.c_int64),
                    ("job_time", c.c_int64),
                    ("flags", wt.DWORD),
                    ("min_ws", c.c_size_t),
                    ("max_ws", c.c_size_t),
                    ("active", wt.DWORD),
                    ("affinity", c.c_size_t),
                    ("priority", wt.DWORD),
                    ("scheduling", wt.DWORD),
                ]

            class _Extended(c.Structure):
                _fields_ = [("basic", _Basic), ("io", c.c_uint64 * 6), ("memory", c.c_size_t * 4)]

            k32 = c.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
            k32.CreateJobObjectW.restype = wt.HANDLE
            k32.SetInformationJobObject.argtypes = [wt.HANDLE, c.c_int, wt.LPVOID, wt.DWORD]
            k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
            k32.CloseHandle.argtypes = [wt.HANDLE]

            job = k32.CreateJobObjectW(None, None)
            if not job:
                raise c.WinError(c.get_last_error())
            try:
                lim = _Extended()
                lim.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                if not k32.SetInformationJobObject(job, 9, c.byref(lim), c.sizeof(lim)):
                    raise c.WinError(c.get_last_error())
                proc = subprocess.Popen([str(exe)], cwd=str(self.worker_dir), env=env, **launch_kw)
                if not k32.AssignProcessToJobObject(job, int(proc._handle)):
                    proc.kill()
                    raise c.WinError(c.get_last_error())
                self._job_handle = int(job)
                self._proc = proc
            except Exception:
                k32.CloseHandle(job)
                raise
        else:
            self._proc = subprocess.Popen([str(exe)], cwd=str(self.worker_dir), env=env, **launch_kw)

        self._matches_on_proc = 0
        return True

    def capture_match(
        self,
        rep_path: Path,
        expected_sha256: str,
        p1_char: int,
        p2_char: int,
        *,
        match_timeout_s: float = 45.0,
        frame_stall_timeout_s: float = 5.0,
        require_two_wins: bool = True,
        max_frames: int = 65535,
    ) -> tuple[InMemoryMatchBlock, float]:
        global _REUSABLE_STREAM_BUF
        if _get_fast_unpack_dll() is None:
            return capture_replay_to_memory_block(
                rep_path=rep_path,
                expected_sha256=expected_sha256,
                p1_char=p1_char,
                p2_char=p2_char,
                worker_dir=self.worker_dir,
                worker_id=self.worker_id,
                port=self.port,
                match_timeout_s=match_timeout_s,
                frame_stall_timeout_s=frame_stall_timeout_s,
                require_two_wins=require_two_wins,
                max_frames=max_frames,
            )

        ensure_soku_ref_path()
        from soku_ai import protocol as w

        raw_bytes = rep_path.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
        if expected_sha256 and actual_sha != expected_sha256.lower():
            raise ValueError(f"SHA256 mismatch on {rep_path}: got {actual_sha}, expected {expected_sha256}")

        hdr_unpack = w.HEADER.unpack_from
        last_exc: Exception | None = None

        for attempt in range(2):
            t_cap0 = time.perf_counter()
            cold_boot = self._ensure_started()
            assert self._proc is not None
            proc = self._proc

            try:
                self.target_rep.write_bytes(raw_bytes)
                if _REUSABLE_STREAM_BUF is None:
                    _REUSABLE_STREAM_BUF = bytearray(48 * 1024 * 1024)
                buf = _REUSABLE_STREAM_BUF
                mv = memoryview(buf)
                raw_end = 0
                parse_pos = 0
                n_captured = 0
                final_max_wins = 0

                def _recv_exact_into(sock_obj: socket.socket, n_bytes: int) -> int:
                    nonlocal buf, mv, raw_end, parse_pos
                    start_off = parse_pos
                    need_end = start_off + n_bytes
                    while raw_end < need_end:
                        chunk_cap = max(need_end, raw_end + 262144)
                        if chunk_cap > len(buf):
                            mv.release()
                            new_cap = max(len(buf) * 2, chunk_cap + 8 * 1024 * 1024)
                            grown = bytearray(new_cap)
                            grown[:raw_end] = buf[:raw_end]
                            buf = _set_global_buf(grown)
                            mv = memoryview(buf)
                        got = sock_obj.recv_into(mv[raw_end : raw_end + 262144], 262144)
                        if got <= 0:
                            raise EOFError("bridge disconnected")
                        raw_end += got
                    parse_pos = need_end
                    return start_off

                def _set_global_buf(new_b: bytearray) -> bytearray:
                    global _REUSABLE_STREAM_BUF
                    _REUSABLE_STREAM_BUF = new_b
                    return new_b

                t_start = time.monotonic()
                connect_deadline = 25.0 if cold_boot else 10.0
                sock: socket.socket | None = None
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f"th123 exited before connect (rc={proc.returncode})")
                    try:
                        sock = socket.create_connection(("127.0.0.1", self.port), timeout=0.5)
                        break
                    except OSError:
                        if time.monotonic() - t_start > connect_deadline:
                            raise TimeoutError(f"th123 persistent listener did not accept within {connect_deadline}s")
                        time.sleep(0.003)

                with sock:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    with contextlib.suppress(OSError):
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
                    sock.sendall(b"REP2")
                    sock.settimeout(40.0 if cold_boot else 25.0)
                    mode, _ = w.handshake(sock, True)
                    if mode != 0:
                        raise RuntimeError(f"Expected telemetry_only mode=0, got mode={mode}")

                    sock.settimeout(frame_stall_timeout_s)
                    last_seq = 0
                    for i in range(max_frames):
                        if time.monotonic() - t_start > match_timeout_s:
                            raise TimeoutError(f"Match deadline {match_timeout_s}s exceeded at frame {i}")
                        frame_pkt_mark = parse_pos
                        try:
                            fh_off = _recv_exact_into(sock, 16)
                            m_tag, ver, kind, flen, seq = hdr_unpack(buf, fh_off)
                            if (
                                m_tag != w.MAGIC
                                or ver != w.VERSION
                                or kind != 2
                                or not (w.FRAME_SIZE <= flen <= w.FRAME_SIZE + w.CAP * w.OBJECT.size)
                            ):
                                raise ValueError(f"Invalid Frame header at idx {i}: {(m_tag, ver, kind, flen, seq)}")
                            fb_off = _recv_exact_into(sock, flen)
                        except (EOFError, TimeoutError, socket.timeout) as ex:
                            parse_pos = frame_pkt_mark
                            if not require_two_wins and n_captured >= 600:
                                break
                            raise RuntimeError(f"Replay ended before terminal score at frame {i}: {ex}") from ex

                        if i == 0:
                            scene_id, sub_mode = struct.unpack_from("<2H", buf, fb_off + 8)
                            c1, c2 = buf[fb_off + 36], buf[fb_off + 101]
                            if seq != 1 or scene_id != 5 or sub_mode != 2:
                                raise ValueError(f"Invalid initial replay frame: seq={seq} scene={scene_id} sub={sub_mode}")
                            if (c1, c2) != (p1_char, p2_char):
                                raise ValueError(
                                    f"Character mismatch: replay={(c1, c2)} vs manifest={(p1_char, p2_char)}"
                                )
                        elif seq != last_seq + 1:
                            raise ValueError(f"Frame seq gap: {last_seq} -> {seq}")

                        eh_off = _recv_exact_into(sock, 16)
                        em_tag, ever, ekind, elen, eseq = hdr_unpack(buf, eh_off)
                        if (
                            em_tag != w.MAGIC
                            or ever != w.VERSION
                            or ekind != w.EXT_KIND
                            or eseq != seq
                            or not (w.EXT_MIN <= elen <= max_ext_size(w))
                        ):
                            raise ValueError(f"Ext packet mismatch: {(em_tag, ever, ekind, elen, eseq)} after frame {seq}")
                        eb = _recv_exact_into(sock, elen)
                        if buf[eb + FLAGS_OFFSET] & w.EXT_CONFIRMED:
                            with_confirmed(sock, w, decode_ext_vnext(seq, buf[eb:eb + elen]))

                        last_seq = seq
                        n_captured += 1
                        final_max_wins = max(buf[fb_off + 17], buf[fb_off + 18])
                        if final_max_wins >= 2:
                            break
                    else:
                        raise RuntimeError(f"Frame cap {max_frames} reached before match end")

                new_dumps = list(self.crashes_dir.glob("*.dmp"))
                if new_dumps:
                    for d in new_dumps:
                        with contextlib.suppress(OSError):
                            d.unlink(missing_ok=True)
                    raise RuntimeError("Game wrote crash dump during replay")

                if require_two_wins and (n_captured == 0 or final_max_wins < 2):
                    raise RuntimeError("Replay did not reach 2 round wins")

                self._matches_on_proc += 1
                mv.release()
                t_cap1 = time.perf_counter()
                blk = unpack_raw_wire_stream_to_block(buf, parse_pos)
                return blk, (t_cap1 - t_cap0)
            except Exception as ex:
                with contextlib.suppress(Exception):
                    mv.release()
                last_exc = ex
                # Always hard-reset the daemon after any error so zero residual state can leak;
                # if the failure occurred on a warm reused daemon (`not cold_boot` and `attempt == 0`),
                # retry once on a clean cold-booted `th123.exe`.
                self.close()
                if cold_boot or attempt >= 1:
                    raise
        assert last_exc is not None
        raise last_exc


def frames_exts_to_memory_block(frames: Sequence[Any], exts: Sequence[Any]) -> InMemoryMatchBlock:
    """Convert raw `(Frame, Ext)` lists of one match into lossless numpy arrays."""
    F = len(frames)
    assert len(exts) == F and F > 0

    frame_seq = np.empty(F, dtype=np.uint32)
    frame_meta = np.empty((F, 9), dtype=np.int32)
    p_f32 = np.empty((F, 2, 4), dtype=np.float32)
    p_u16 = np.empty((F, 2, 13), dtype=np.uint16)
    p_i16 = np.empty((F, 2, 3), dtype=np.int16)
    p_i8 = np.empty((F, 2, 7), dtype=np.int8)
    p_cards = np.empty((F, 2, 5), dtype=np.uint16)

    ext_ok = np.ones(F, dtype=np.bool_)
    ext_flags = np.empty(F, dtype=np.uint8)
    obj_start = np.empty((F, 2), dtype=np.int32)
    obj_count = np.empty((F, 2), dtype=np.uint16)

    p_frame = np.empty((F, 2), dtype=np.uint32)
    p_attack_flags = np.empty((F, 2), dtype=np.uint32)
    p_hitstop = np.empty((F, 2), dtype=np.int16)
    p_n_attack = np.empty((F, 2), dtype=np.uint8)
    p_n_hurt = np.empty((F, 2), dtype=np.uint8)
    p_attack_rot = np.empty((F, 2), dtype=np.uint8)
    p_hurt = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_attack = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_attack_rot_box = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_time_stop = np.empty((F, 2), dtype=np.int16)
    p_correction = np.empty((F, 2), dtype=np.uint8)
    p_card_count = np.empty((F, 2), dtype=np.uint8)
    p_combo_rate = np.empty((F, 2), dtype=np.float32)
    p_combo_limit = np.empty((F, 2), dtype=np.uint16)
    p_card_gauge = np.empty((F, 2), dtype=np.uint16)
    p_speed_power = np.empty((F, 2), dtype=np.float32)
    p_attack_power = np.empty((F, 2), dtype=np.float32)
    p_defense_power = np.empty((F, 2), dtype=np.float32)
    p_card_cost = np.empty((F, 2, 5), dtype=np.uint16)
    p_skills = np.empty((F, 2, 16), dtype=np.uint8)
    p_sor_timer = np.empty((F, 2), dtype=np.int16)
    p_heal_timer = np.empty((F, 2), dtype=np.int16)
    p_grimoires = np.empty((F, 2), dtype=np.uint16)
    p_fans = np.empty((F, 2), dtype=np.uint16)
    p_dolls = np.empty((F, 2), dtype=np.float32)
    p_rod = np.empty((F, 2), dtype=np.float32)
    p_dragon_star = np.empty((F, 2), dtype=np.uint16)
    p_drops = np.empty((F, 2), dtype=np.uint16)
    p_drop_timer = np.empty((F, 2), dtype=np.uint16)
    p_keys = np.zeros((F, 2, 8), dtype=np.int16)

    E = sum(len(e.objects[0]) + len(e.objects[1]) for e in exts)
    O_frame = sum(len(f.objects) for f in frames)
    obj_offsets = np.zeros(F + 1, dtype=np.int64)
    obj_f32 = np.empty((O_frame, 6), dtype=np.float32)
    obj_u8 = np.empty((O_frame, 4), dtype=np.uint8)
    o_id = np.empty(E, dtype=np.uint32)
    o_x = np.empty(E, dtype=np.float32)
    o_y = np.empty(E, dtype=np.float32)
    o_vx = np.empty(E, dtype=np.float32)
    o_vy = np.empty(E, dtype=np.float32)
    o_frame = np.empty(E, dtype=np.uint32)
    o_image = np.empty(E, dtype=np.uint32)
    o_frame_flags = np.empty(E, dtype=np.uint32)
    o_attack_flags = np.empty(E, dtype=np.uint32)
    o_action = np.empty(E, dtype=np.uint16)
    o_sequence = np.full(E, -1, dtype=np.int16)
    o_hp = np.empty(E, dtype=np.int16)
    o_hitstop = np.empty(E, dtype=np.int16)
    o_direction = np.empty(E, dtype=np.int8)
    o_n_hurt = np.empty(E, dtype=np.uint8)
    o_attack_rot = np.empty(E, dtype=np.uint8)
    o_active = np.empty(E, dtype=np.uint8)
    o_collision_type = np.empty(E, dtype=np.int8)
    o_collision_limit = np.empty(E, dtype=np.int8)
    o_graze_counter = np.empty(E, dtype=np.int16)
    o_projectile_hits = np.empty(E, dtype=np.int16)
    o_box_start = np.empty(E, dtype=np.int32)
    o_box_n = np.empty((E, 3), dtype=np.uint8)
    boxes_list: list[tuple[int, int, int, int]] = []

    oc = 0
    bc = 0
    foc = 0
    for i, (f, e) in enumerate(zip(frames, exts)):
        frame_seq[i] = f.seq
        obj_offsets[i] = foc
        for fo in f.objects:
            obj_f32[foc] = (fo.x, fo.y, fo.vx, fo.vy, fo.w, fo.h)
            obj_u8[foc] = (fo.owner & 0xFF, fo.alive & 0xFF, fo.graze & 0xFF, fo.collision & 0xFF)
            foc += 1
        frame_meta[i] = (
            f.weather,
            f.displayed_weather,
            f.weather_counter,
            f.scene_id,
            f.sub_mode,
            f.match_state,
            f.current_round,
            f.p1_wins,
            f.p2_wins,
        )
        ext_flags[i] = e.flags & 0xFF
        for s in (0, 1):
            pf = f.players[s]
            pe = e.players[s]
            p_f32[i, s] = (pf.x, pf.y, pf.vx, pf.vy)
            p_u16[i, s] = (
                _wrap_u16(pf.action),
                _wrap_u16(pf.sequence),
                _wrap_u16(pf.pose),
                _wrap_u16(pf.sub),
                _wrap_u16(pf.spirit),
                _wrap_u16(pf.untech),
                _wrap_u16(pf.limit),
                _wrap_u16(pf.air),
                _wrap_u16(pf.hits),
                _wrap_u16(pf.damage),
                _wrap_u16(pf.max_spirit),
                _wrap_u16(pf.spirit_regen_delay),
                _wrap_u16(pf.time_with_broken_orb),
            )
            p_i16[i, s] = (_wrap_i16(pf.hp), _wrap_i16(pf.flight), _wrap_i16(pf.graze_timer))
            p_i8[i, s] = (
                _wrap_i8(pf.face),
                _wrap_i8(pf.character),
                _wrap_i8(pf.kx),
                _wrap_i8(pf.ky),
                _wrap_i8(pf.buttons),
                _wrap_i8(pf.graze_frame),
                _wrap_i8(pf.ground_dash_count),
            )
            p_cards[i, s] = pf.cards

            p_frame[i, s] = pe.frame
            p_attack_flags[i, s] = pe.attack_flags
            p_hitstop[i, s] = _wrap_i16(pe.hitstop)
            p_n_attack[i, s] = min(int(pe.n_attack), 5)
            p_n_hurt[i, s] = min(int(pe.n_hurt), 5)
            p_attack_rot[i, s] = pe.attack_rot & 0xFF
            if pe.n_hurt:
                p_hurt[i, s] = pe.hurt
            if pe.n_attack:
                p_attack[i, s] = pe.attack
                if pe.attack_rot:
                    p_attack_rot_box[i, s] = pe.attack_rot_box
            p_time_stop[i, s] = _wrap_i16(pe.time_stop)
            p_correction[i, s] = pe.correction & 0xFF
            p_card_count[i, s] = pe.card_count & 0xFF
            p_combo_rate[i, s] = pe.combo_rate
            p_combo_limit[i, s] = _wrap_u16(pe.combo_limit)
            p_card_gauge[i, s] = _wrap_u16(pe.card_gauge)
            p_speed_power[i, s] = pe.speed_power
            p_attack_power[i, s] = pe.attack_power
            p_defense_power[i, s] = pe.defense_power
            p_card_cost[i, s] = pe.card_cost
            p_skills[i, s] = np.frombuffer(pe.skills, dtype=np.uint8)
            p_sor_timer[i, s] = _wrap_i16(pe.sor_timer)
            p_heal_timer[i, s] = _wrap_i16(pe.heal_timer)
            p_grimoires[i, s] = _wrap_u16(pe.grimoires)
            p_fans[i, s] = _wrap_u16(pe.fans)
            p_dolls[i, s] = pe.dolls
            p_rod[i, s] = pe.rod
            p_dragon_star[i, s] = _wrap_u16(pe.dragon_star)
            p_drops[i, s] = _wrap_u16(pe.drops)
            p_drop_timer[i, s] = _wrap_u16(pe.drop_timer)
            p_keys[i, s] = np.clip(pe.keys, -32768, 32767)

            objs_s = e.objects[s]
            sequences = getattr(e, "object_sequences", None)
            if sequences is not None:
                o_sequence[oc:oc + len(objs_s)] = sequences[s]
            obj_start[i, s] = oc
            obj_count[i, s] = len(objs_s)
            for o in objs_s:
                o_id[oc] = o.id
                o_x[oc] = o.x
                o_y[oc] = o.y
                o_vx[oc] = o.vx
                o_vy[oc] = o.vy
                o_frame[oc] = o.frame
                o_image[oc] = o.image
                o_frame_flags[oc] = o.frame_flags
                o_attack_flags[oc] = o.attack_flags
                o_action[oc] = _wrap_u16(o.action)
                o_hp[oc] = _wrap_i16(o.hp)
                o_hitstop[oc] = _wrap_i16(o.hitstop)
                o_direction[oc] = _wrap_i8(o.direction)
                o_n_hurt[oc] = min(int(o.n_hurt), 5)
                o_attack_rot[oc] = o.attack_rot & 0xFF
                o_active[oc] = 1 if o.active else 0
                o_collision_type[oc] = _wrap_i8(o.collision_type)
                o_collision_limit[oc] = _wrap_i8(o.collision_limit)
                o_graze_counter[oc] = _wrap_i16(o.graze_counter)
                o_projectile_hits[oc] = _wrap_i16(o.projectile_hits)
                nh = len(o.hurt)
                na = len(o.attack)
                nr = len(o.attack_rot_box)
                o_box_start[oc] = bc
                o_box_n[oc] = (nh, na, nr)
                if nh:
                    boxes_list.extend(o.hurt)
                if na:
                    boxes_list.extend(o.attack)
                if nr:
                    boxes_list.extend(o.attack_rot_box)
                bc += nh + na + nr
                oc += 1

    obj_offsets[F] = foc
    box_arr = np.asarray(boxes_list, dtype=np.int32).reshape((-1, 4)) if boxes_list else np.zeros((0, 4), dtype=np.int32)
    cache = SimpleNamespace(
        frame_seq=frame_seq,
        frame_meta=frame_meta,
        p_f32=p_f32,
        p_u16=p_u16,
        p_i16=p_i16,
        p_i8=p_i8,
        p_cards=p_cards,
        obj_offsets=obj_offsets,
        obj_f32=obj_f32,
        obj_u8=obj_u8,
    )
    x = SimpleNamespace(
        ok=ext_ok,
        flags=ext_flags,
        obj_start=obj_start,
        obj_count=obj_count,
        p_frame=p_frame,
        p_attack_flags=p_attack_flags,
        p_hitstop=p_hitstop,
        p_n_attack=p_n_attack,
        p_n_hurt=p_n_hurt,
        p_attack_rot=p_attack_rot,
        p_hurt=p_hurt,
        p_attack=p_attack,
        p_attack_rot_box=p_attack_rot_box,
        p_time_stop=p_time_stop,
        p_correction=p_correction,
        p_card_count=p_card_count,
        p_combo_rate=p_combo_rate,
        p_combo_limit=p_combo_limit,
        p_card_gauge=p_card_gauge,
        p_speed_power=p_speed_power,
        p_attack_power=p_attack_power,
        p_defense_power=p_defense_power,
        p_card_cost=p_card_cost,
        p_skills=p_skills,
        p_sor_timer=p_sor_timer,
        p_heal_timer=p_heal_timer,
        p_grimoires=p_grimoires,
        p_fans=p_fans,
        p_dolls=p_dolls,
        p_rod=p_rod,
        p_dragon_star=p_dragon_star,
        p_drops=p_drops,
        p_drop_timer=p_drop_timer,
        p_keys=p_keys,
        o_id=o_id,
        o_x=o_x,
        o_y=o_y,
        o_vx=o_vx,
        o_vy=o_vy,
        o_frame=o_frame,
        o_image=o_image,
        o_frame_flags=o_frame_flags,
        o_attack_flags=o_attack_flags,
        o_action=o_action,
        o_sequence=o_sequence,
        o_hp=o_hp,
        o_hitstop=o_hitstop,
        o_direction=o_direction,
        o_n_hurt=o_n_hurt,
        o_attack_rot=o_attack_rot,
        o_active=o_active,
        o_collision_type=o_collision_type,
        o_collision_limit=o_collision_limit,
        o_graze_counter=o_graze_counter,
        o_projectile_hits=o_projectile_hits,
        o_box_start=o_box_start,
        o_box_n=o_box_n,
        box=box_arr,
    )
    return InMemoryMatchBlock(cache=cache, x=x, n_frames=F)
