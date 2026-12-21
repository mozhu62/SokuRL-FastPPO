# -*- coding: utf-8 -*-
"""
Soku AI Local Web Control Panel & Unified Hot-Swap 60FPS Battle Engine (1P + 2P + Netplay Ready!).

Features:
  - Auto-detects Local vs Online Netplay side via SokuLib::BattleMode:
      * BATTLE_MODE_VSCLIENT (4): Online Client -> AI automatically takes 2P (side=1) & reads 1P as opponent!
      * BATTLE_MODE_VSSERVER (5): Online Host   -> AI automatically takes 1P (side=0) & reads 2P as opponent!
      * BATTLE_MODE_VSWATCH  (6): Online Spectate -> automatically stays idle!
      * Local VS PLAYER / VS COM / PRACTICE: supports BOTH 1P (default) and manual 2P (play 1P vs AI 2P)!
  - Smart Input Backend Routing:
      * Local modes -> Zero-focus background SokuDataBridge injection (PpoControl for 1P, OpponentBridge for 2P).
      * Online Netplay (VSCLIENT / VSSERVER) -> Foreground Hardware-ScanCode SendInput (works natively with
        SokuLobbies + giuroll rollback netcode, auto-releases all keys the instant window loses focus or F10!).
      * Reads real in-game DirectInput key bindings straight from th123.exe Profile memory on demand!
  - 10ms Hot-Swap Neural Models (v3 FiLM / v2 / v1 / BC / any .pt) WITHOUT closing th123.exe.
  - Auto-Follow 20-Character Full-Violence Super-Reaction God AI on opponent side in local VS PLAYER.
"""

from __future__ import annotations

import argparse
from collections import deque
import ctypes
from ctypes import wintypes
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
from urllib.parse import urlparse
import webbrowser
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
_ensure_repo_sys_path()

from char_registry import (
    CANONICAL_CHARS,
    UNKNOWN_CHAR_ID,
    CharIdMapper,
    char_label,
    parse_char_spec,
    parse_remap_str,
)
from fast_resolver import FastLegalActionResolver
from netplay_executor import NetplayOpenLoopExecutor, OnlineDelayEstimator
from league_ppo_fast import (
    FastCppSideHistory,
    GRAPH_PATH,
    INFER_DLL_PATH,
    NUM_ACTIONS,
    OBS_DLL_PATH,
    build_norm_params,
)
from pack_infer_weights import pack_actor_weights
from soku_ppo.action_level.actions import ACTION_ORDER, RawKeyState
from soku_ppo.action_level.gate import DecisionGate
from soku_ppo.action_level.graph import ActionGraph
from soku_ppo.action_level.input_debug import InputDebugClient
from soku_ppo.action_level.live_profiles import _read_string
from soku_ppo.action_level.patterns import PatternLockReader
from soku_ppo.action_level.state import from_payload
from soku_ppo.action_ppo.buffered_executor import BufferedActionExecutor
from soku_ppo.bridge_control import BridgeControl
from soku_ppo.frame_stream import FrameStream
from soku_ppo.opponent_bridge import OpponentBridge

BASE_DIR = Path(__file__).resolve().parent
HTML_PATH = BASE_DIR / "soku_web_panel.html"
SETTINGS_PATH = BASE_DIR / "web_panel_settings.json"
DEFAULT_GAME_EXE = Path(os.environ.get("SOKU_GAME_EXE", r"C:\Games\th123\th123.exe"))
ORIG_GODAI_SRC = Path(os.environ.get("SOKU_GODAI_SRC", str(Path(__file__).resolve().parent / "godai_pack")))
ORIG_GODAI_EXE = Path(os.environ.get("SOKU_GODAI_EXE", str(Path(__file__).resolve().parent / "godai_pack" / "th123_ai_bridge.exe")))
LIVE_GODAI_PACK = BASE_DIR / "live_godai_pack"

# Exact SokuLib::BattleMode enum values (verified from SokuLib-dev/src/BattleMode.hpp)
BATTLE_MODE_STORY = 0
BATTLE_MODE_ARCADE = 1
BATTLE_MODE_VSCOM = 2
BATTLE_MODE_VSPLAYER = 3
BATTLE_MODE_VSCLIENT = 4   # Online Client = 2P (side=1, opponent is 1P!)
BATTLE_MODE_VSSERVER = 5   # Online Host   = 1P (side=0, opponent is 2P!)
BATTLE_MODE_VSWATCH = 6    # Online Spectate (do not control!)
BATTLE_MODE_TIME_TRIAL = 7
BATTLE_MODE_PRACTICE = 8

BATTLE_MODE_NAMES = {
    0: "剧情模式 (Story)",
    1: "街机模式 (Arcade)",
    2: "本地人机 (VS COM)",
    3: "本地双人 (VS PLAYER)",
    4: "联机客机 (VS CLIENT · 2P)",
    5: "联机主机 (VS SERVER · 1P)",
    6: "联机观战 (VS WATCH)",
    7: "计时模式 (Time Trial)",
    8: "练习模式 (Practice)",
}

PROFILE_ADDRESSES = (0x898868, 0x899054)  # profile1, profile2 in th123.exe 1.10a

# DirectInput DIK code <-> readable key name mapping (for reading th123 Profile::keyboardBindings!)
DIK_TO_NAME: dict[int, str] = {
    0x01: "ESC", 0x02: "1", 0x03: "2", 0x04: "3", 0x05: "4", 0x06: "5", 0x07: "6", 0x08: "7", 0x09: "8", 0x0A: "9", 0x0B: "0",
    0x0F: "TAB", 0x10: "Q", 0x11: "W", 0x12: "E", 0x13: "R", 0x14: "T", 0x15: "Y", 0x16: "U", 0x17: "I", 0x18: "O", 0x19: "P",
    0x1C: "ENTER", 0x1D: "LCTRL", 0x1E: "A", 0x1F: "S", 0x20: "D", 0x21: "F", 0x22: "G", 0x23: "H", 0x24: "J", 0x25: "K", 0x26: "L",
    0x2A: "LSHIFT", 0x2C: "Z", 0x2D: "X", 0x2E: "C", 0x2F: "V", 0x30: "B", 0x31: "N", 0x32: "M",
    0x33: "COMMA", 0x34: "PERIOD", 0x35: "SLASH", 0x36: "RSHIFT", 0x38: "LALT", 0x39: "SPACE",
    0x47: "NUM7", 0x48: "NUM8", 0x49: "NUM9", 0x4B: "NUM4", 0x4C: "NUM5", 0x4D: "NUM6", 0x4F: "NUM1", 0x50: "NUM2", 0x51: "NUM3", 0x52: "NUM0",
    0x9D: "RCTRL", 0xB8: "RALT",
    0xC8: "UP", 0xCB: "LEFT", 0xCD: "RIGHT", 0xD0: "DOWN",
}
NAME_TO_DIK: dict[str, int] = {v: k for k, v in DIK_TO_NAME.items()}
NAME_TO_DIK.update({"SHIFT": 0x2A, "CTRL": 0x1D, "ALT": 0x38, ",": 0x33, ".": 0x34, "/": 0x35})

DEFAULT_KEY_NAMES = {
    "up": "UP", "down": "DOWN", "left": "LEFT", "right": "RIGHT",
    "a": "Z", "b": "X", "c": "C", "d": "A",
}

DEFAULT_GODAI_SCRIPTS: dict[int, str] = {
    0: "script/00_reimuEX1_main.ai",
    1: "script/01_marisa_main.ai",
    2: "script/02_sakuya_main.ai",
    3: "script/03_alice_main.ai",
    4: "script/04_patchouli_main.ai",
    5: "script/05_youmu_main.ai",
    6: "script/06_remilia_main.ai",
    7: "script/07_yuyuko_main.ai",
    8: "script/08_yukari_main.ai",
    9: "script/09_suica_main.ai",
    10: "script/10_udonge_main.ai",
    11: "script/11_aya_main.ai",
    12: "script/12_komachi_main.ai",
    13: "script/13_iku_main.ai",
    14: "script/14_tenshi_main.ai",
    15: "script/15_sanae_main.ai",
    16: "script/16_chirno_main.ai",
    17: "script/17_meirin_main.ai",
    18: "script/18_utsuho_main.ai",
    19: "script/19_suwako_main.ai",
}

CURATED_MODELS: list[dict] = [
    {
        "id": "v3_super",
        "name": "v3 超反应 FiLM 灵梦（综合最强推荐）",
        "badge": "v3 FiLM",
        "side_hint": "both",
        "desc": "5神AI 100局实测 76% 胜率 / 通用槽 84%（妖梦100% / 魔理沙100% / 咲夜95% / 灵梦EX1 85%）",
        "path": str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v3.pt"),
    },
    {
        "id": "v4_suika",
        "name": "v4 萃香专精 FiLM 灵梦 (#9 对策槽)",
        "badge": "v4 FiLM·萃香",
        "side_hint": "both",
        "desc": "基于 v3 热启动 FiLM #9 萃香槽，脚本萃香 30/30 全胜（亦为真人复盘对照权重）",
        "path": str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_suika_v4.pt"),
    },
    {
        "id": "v2_league",
        "name": "v2 联赛灵梦（无 FiLM 对照）",
        "badge": "v2 联赛",
        "side_hint": "both",
        "desc": "无角色ID条件化，5神AI 100局实测 45% 胜率（妖梦90% / 魔理沙90% / 咲夜45%）",
        "path": str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v2.pt"),
    },
    {
        "id": "bc_human",
        "name": "BC 人类行为克隆底座灵梦",
        "badge": "BC 基线",
        "side_hint": "both",
        "desc": "纯监督模仿人类对局的基础模型，用于与 PPO 版本对比",
        "path": str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_pretrained.pt"),
    },
]


# ---------------------------------------------------------------------------
# Hardware-ScanCode Keyboard Injector (works natively in Online VS NETWORK 1P & 2P + giuroll!)
# ---------------------------------------------------------------------------
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
INPUT_KEYBOARD = 1


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", wintypes.WPARAM),
    ]


class _KeyboardInput(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD), ("dwExtraInfo", wintypes.WPARAM),
    ]


class _HardwareInput(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _InputUnion(ctypes.Union):
    _fields_ = [("mi", _MouseInput), ("ki", _KeyboardInput), ("hi", _HardwareInput)]


class _Input(ctypes.Structure):
    _anonymous_ = ("union",)
    _fields_ = [("type", wintypes.DWORD), ("union", _InputUnion)]


def parse_dik_key(spec: str | int) -> tuple[str, int]:
    """Parse key name or DIK int into (canonical_name, dik_code)."""
    if isinstance(spec, int):
        d = int(spec) & 0xFF
        return DIK_TO_NAME.get(d, f"0x{d:02X}"), d
    s = str(spec).strip().upper()
    if s in NAME_TO_DIK:
        d = NAME_TO_DIK[s]
        return DIK_TO_NAME.get(d, s), d
    if s.startswith("0X"):
        d = int(s, 16) & 0xFF
        return DIK_TO_NAME.get(d, f"0x{d:02X}"), d
    raise ValueError(f"不支持的键名: {spec!r}（支持 UP/DOWN/LEFT/RIGHT, A-Z, 0-9, SPACE, LSHIFT, NUM0-9 或 0xXX 扫描码）")


class ScanCodeKeyboardDriver:
    """Foreground-guarded DirectInput hardware scan-code injector (exact match to th123.exe!)."""

    def __init__(self, key_names: dict[str, str] | None = None):
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int]
        self.user32.SendInput.restype = wintypes.UINT
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self.user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self.user32.IsWindowVisible.restype = wintypes.BOOL
        self.user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        self.user32.BringWindowToTop.argtypes = [wintypes.HWND]
        self.user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        self.user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self.user32.GetAsyncKeyState.restype = ctypes.c_short

        self.names: dict[str, str] = {}
        self.diks: dict[str, int] = {}
        self._pressed: set[int] = set()
        self._f10_was_down = False
        self.set_bindings(key_names or DEFAULT_KEY_NAMES)

    def set_bindings(self, key_names: dict[str, str | int]):
        self.release_all()
        merged = dict(DEFAULT_KEY_NAMES)
        merged.update({k: v for k, v in key_names.items() if k in DEFAULT_KEY_NAMES and v is not None})
        new_names, new_diks = {}, {}
        for k in ("up", "down", "left", "right", "a", "b", "c", "d"):
            cname, dik = parse_dik_key(merged[k])
            new_names[k] = cname
            new_diks[k] = dik
        self.names = new_names
        self.diks = new_diks

    def poll_f10_edge(self) -> bool:
        down = bool(self.user32.GetAsyncKeyState(0x79) & 0x8000)
        edge = down and not self._f10_was_down
        self._f10_was_down = down
        return edge

    def foreground_pid(self) -> int:
        hwnd = self.user32.GetForegroundWindow()
        if not hwnd:
            return 0
        pid = wintypes.DWORD(0)
        self.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)

    def focus_pid(self, target_pid: int) -> bool:
        found: list[int] = []
        cb_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        @cb_t
        def _visit(hwnd, _):
            if self.user32.IsWindowVisible(hwnd):
                pid = wintypes.DWORD(0)
                self.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if int(pid.value) == int(target_pid):
                    found.append(int(hwnd))
                    return False
            return True

        self.user32.EnumWindows(_visit, 0)
        if not found:
            return False
        hwnd = found[0]
        self.user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        self.user32.BringWindowToTop(hwnd)
        self.user32.SetForegroundWindow(hwnd)
        return self.foreground_pid() == int(target_pid)

    def _send_diks(self, events: list[tuple[int, bool]]):
        if not events:
            return
        arr = (_Input * len(events))()
        for i, (dik, pressed) in enumerate(events):
            extended = bool(dik & 0x80)
            scan = dik & 0x7F
            flags = KEYEVENTF_SCANCODE
            if extended:
                flags |= KEYEVENTF_EXTENDEDKEY
            if not pressed:
                flags |= KEYEVENTF_KEYUP
            arr[i].type = INPUT_KEYBOARD
            arr[i].ki = _KeyboardInput(0, scan, flags, 0, 0)
        self.user32.SendInput(len(events), arr, ctypes.sizeof(_Input))

    def apply_raw(self, raw: RawKeyState):
        h, v, a, b, c, d = raw.signature
        wanted: set[int] = set()
        if h < 0:
            wanted.add(self.diks["left"])
        elif h > 0:
            wanted.add(self.diks["right"])
        if v < 0:
            wanted.add(self.diks["up"])
        elif v > 0:
            wanted.add(self.diks["down"])
        if a:
            wanted.add(self.diks["a"])
        if b:
            wanted.add(self.diks["b"])
        if c:
            wanted.add(self.diks["c"])
        if d:
            wanted.add(self.diks["d"])
        events = [(k, False) for k in sorted(self._pressed - wanted)] + [(k, True) for k in sorted(wanted - self._pressed)]
        if events:
            self._send_diks(events)
        self._pressed = wanted

    def release_all(self):
        if self._pressed:
            self._send_diks([(k, False) for k in sorted(self._pressed)])
            self._pressed.clear()


def read_profile_keybindings(pid: int, profile_slot: int = 0) -> tuple[dict[str, str], str]:
    """Read SokuLib::Profile::keyboardBindings (DirectInput DIK codes) & profile filename from th123.exe memory."""
    reader = PatternLockReader(pid)
    try:
        base = PROFILE_ADDRESSES[0 if profile_slot == 0 else 1]
        try:
            pname = _read_string(reader, base + 0x98).decode("gbk", errors="replace")
        except Exception:
            pname = f"Profile{profile_slot + 1}"
        raw = reader._read(base + 0x140, 52)
        vals = struct.unpack("<13i", raw)
        keys = ("up", "down", "left", "right", "a", "b", "c", "d")
        out = {}
        for name, dik in zip(keys, vals[1:9]):
            if 0 < dik <= 0xFF:
                out[name] = DIK_TO_NAME.get(dik, f"0x{dik:02X}")
            else:
                out[name] = DEFAULT_KEY_NAMES[name]
        return out, pname
    finally:
        reader.close()


class CleanGameBridge:
    """
    Zero-interference, pure READ-ONLY attach to th123.exe (FrameStream + InputDebugClient + PatternLockReader).
    - NEVER opens BridgeControl (PpoControl SHM / Mutex) in online keyboard mode!
    - Opens BridgeControl lazily ONLY when driving local 1P bridge mode in active battle.
    - Reads NetObject (0x8986A0) profile1name/profile2name vs local Profile1.name (0x898868+0xB4)
      for authoritative 1P/2P identity even when SokuLobbies/giuroll flips Host/Client on rematch.
    - Reads live sceneId (0x8A0044) & battleMode (0x898688) directly when SokuLobbies custom lobby scene
      pauses SokuDataBridge frame publishing.
    """

    def __init__(self, pid: int):
        self.pid = int(pid)
        self.stream = FrameStream(self.pid)
        self.debug = InputDebugClient(self.pid)
        self.patterns = [PatternLockReader(self.pid), PatternLockReader(self.pid)]
        self.control: BridgeControl | None = None
        try:
            if not self.stream.connect():
                raise RuntimeError("SokuDataBridge.PPO.v3 共享内存尚未就绪")
        except BaseException:
            self.close()
            raise

    def reset_pattern_caches(self):
        for pr in self.patterns:
            pr.identity = None
            pr.cache = ()
            pr.sequence_cache.clear()
            pr.action_sequences.clear()

    def ensure_p1_bridge(self) -> BridgeControl:
        if self.control is None:
            self.control = BridgeControl(
                {"restart": {"hold_seconds": 0.1, "confirm_key": "A", "rules": []},
                 "environment": {"opponent": "dummy"}},
                self.pid,
            )
        return self.control

    def set_p1_bridge_active(self, active: bool):
        if active:
            ctrl = self.ensure_p1_bridge()
            if not ctrl.active.is_set():
                ctrl.resume(self.pid)
        elif self.control is not None and self.control.active.is_set():
            self.control.pause("释放1P桥接控制权")

    def send_p1_bridge(self, raw: RawKeyState):
        ctrl = self.ensure_p1_bridge()
        if not ctrl.active.is_set():
            ctrl.resume(self.pid)
        ctrl.apply(raw.joint144, True)

    def read_live_scene_mode(self) -> tuple[int | None, int | None]:
        """Direct 5us ReadProcessMemory probe of th123.exe globals (works inside SokuLobbies custom scene!)."""
        try:
            r = self.patterns[0]
            scene_id = struct.unpack("<I", r._read(0x8A0044, 4))[0]
            bmode = struct.unpack("<I", r._read(0x898688, 4))[0]
            return int(scene_id), int(bmode)
        except Exception:
            return None, None

    def read_net_profile_side(self) -> tuple[int | None, str]:
        """Compare local Profile1.name (0x898868+0xB4) against NetObject.profile1name/profile2name (0x8986A0)."""
        try:
            r = self.patterns[0]
            net_ptr = struct.unpack("<I", r._read(0x8986A0, 4))[0]
            if net_ptr < 0x10000:
                return None, ""
            local_name = _read_string(r, PROFILE_ADDRESSES[0] + 0xB4).split(b"\x00", 1)[0].strip()
            if not local_name:
                return None, ""
            p1_net = r._read(net_ptr + 0x04, 32).split(b"\x00", 1)[0].strip()
            p2_net = r._read(net_ptr + 0x24, 32).split(b"\x00", 1)[0].strip()
            m1 = (local_name == p1_net)
            m2 = (local_name == p2_net)
            if m1 and not m2:
                return 0, f"NetObject机签「{local_name.decode('gbk', errors='replace')}」=1P"
            if m2 and not m1:
                return 1, f"NetObject机签「{local_name.decode('gbk', errors='replace')}」=2P"
            return None, ""
        except Exception:
            return None, ""

    def close(self):
        if self.control is not None:
            try:
                self.control.pause("关闭1P桥接")
                self.control.close()
            except Exception:
                pass
            self.control = None
        for pr in self.patterns:
            try:
                pr.close()
            except Exception:
                pass
        try:
            self.debug.close()
        except Exception:
            pass
        try:
            self.stream.close()
        except Exception:
            pass


_NET_SCENES = frozenset((8, 9, 10, 11, 12, 13, 14, 15))
_MENU_SCENES = frozenset((0, 1, 2, 3, 6, 7))


def resolve_effective_side(
    side_pref: str,
    battle_mode: int,
    scene: int = 0,
    *,
    p1_char: int | None = None,
    p2_char: int | None = None,
    in_battle: bool = False,
    net_profile_side: int | None = None,
    net_profile_note: str = "",
    model_char_id: int = 0,
) -> tuple[int | None, bool, str, str]:
    """
    4-Layer Authoritative 1P/2P & Netplay Resolver (100% immune to SokuLobbies Host/Client swap on rematch!):
      1. Spectate guard: scene in (12, 15) or battle_mode == VSWATCH -> None (idle).
      2. Manual override ('p1' / 'p2'): always respected immediately.
      3. Exclusive Reimu (#0) identity during active battle:
         Our AI only plays Reimu (#0). If only 1P is #0 -> side=0; if only 2P is #0 -> side=1!
         Even when SokuLobbies/giuroll flips BATTLESV (13) <-> BATTLECL (14) on rematch!
      4. Online NetObject profile-name match (resolves Reimu #0 vs #0 mirror even on Host/Client swap!),
         falling back to scene (14->2P, 13->1P) / battle_mode / local 1P.
    Returns: (my_side_or_None, is_netplay, mode_display_name, side_note)
    """
    is_watch = (scene in (12, 15)) or (in_battle and battle_mode == BATTLE_MODE_VSWATCH)
    if is_watch:
        return None, True, "联机观战 (WATCH)", "联机观战（自动待机不介入）"

    is_netplay = (scene in _NET_SCENES) or (in_battle and battle_mode in (BATTLE_MODE_VSCLIENT, BATTLE_MODE_VSSERVER))

    if scene in (9, 11, 14):
        bmode_name = "联机对战 (BATTLECL)"
    elif scene in (8, 10, 13):
        bmode_name = "联机对战 (BATTLESV)"
    elif not in_battle and scene in _MENU_SCENES:
        bmode_name = "大厅 / 菜单待机"
    else:
        bmode_name = BATTLE_MODE_NAMES.get(battle_mode, f"模式#{battle_mode}")

    # Manual side override always wins
    if side_pref == "p1":
        return 0, is_netplay, bmode_name, f"{'联机' if is_netplay else '本地'}（手动锁定 1P）"
    if side_pref == "p2":
        return 1, is_netplay, bmode_name, f"{'联机' if is_netplay else '本地'}（手动锁定 2P）"

    # Auto Priority 1: Exclusive character match during battle (defeats SokuLobbies rematch SV/CL flip!)
    if in_battle and model_char_id >= 0 and p1_char is not None and p2_char is not None:
        if p1_char == model_char_id and p2_char != model_char_id:
            tag = "联机" if is_netplay else "本地"
            return 0, is_netplay, bmode_name, f"{tag} · 角色自动锁定 1P（仅1P为灵梦）"
        if p2_char == model_char_id and p1_char != model_char_id:
            tag = "联机" if is_netplay else "本地"
            return 1, is_netplay, bmode_name, f"{tag} · 角色自动锁定 2P（仅2P为灵梦）"

    # Auto Priority 2: Online NetObject profile1name/profile2name match (handles Reimu mirror on rematch!)
    if is_netplay and net_profile_side in (0, 1):
        side_str = "2P" if net_profile_side == 1 else "1P"
        return net_profile_side, True, bmode_name, f"联机 · {net_profile_note or ('机签锁定 ' + side_str)}"

    # Auto Priority 3: SokuLib::Scene / BattleMode fallback
    if scene in (9, 11, 14) or (in_battle and battle_mode == BATTLE_MODE_VSCLIENT):
        return 1, True, bmode_name, "联机客机 · 自动识别我方=2P（读取1P对手）"
    if scene in (8, 10, 13) or (in_battle and battle_mode == BATTLE_MODE_VSSERVER):
        return 0, True, bmode_name, "联机主机 · 自动识别我方=1P（读取2P对手）"

    return 0, False, bmode_name, "本地模式 · 我方=1P（读取2P对手）"


def resolve_effective_input_backend(input_pref: str, is_netplay: bool, my_side: int | None, battle_mode: int) -> str:
    """Choose 'bridge' or 'keyboard' (SendInput) automatically or per user preference."""
    if input_pref == "keyboard":
        return "keyboard"
    if input_pref == "bridge":
        return "bridge"
    if is_netplay:
        return "keyboard"
    if my_side == 1 and battle_mode != BATTLE_MODE_VSPLAYER:
        return "keyboard"
    return "bridge"


def is_pid_alive_fast(pid: int) -> bool:
    """Zero-subprocess Win32 PID liveness check (~2 microseconds; never stalls 60FPS loop!)."""
    SYNCHRONIZE = 0x00100000
    WAIT_TIMEOUT = 0x00000102
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(SYNCHRONIZE, False, int(pid))
    if not h:
        return False
    try:
        return k32.WaitForSingleObject(h, 0) == WAIT_TIMEOUT
    finally:
        k32.CloseHandle(h)


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


def _query_process_path(pid: int) -> str:
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(520)
        sz = wintypes.DWORD(520)
        if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(sz)):
            return buf.value
        return ""
    finally:
        k32.CloseHandle(h)


def _has_soku_bridge_shm(pid: int) -> bool:
    k32 = ctypes.windll.kernel32
    k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k32.OpenFileMappingW.restype = wintypes.HANDLE
    h = k32.OpenFileMappingW(0x0004, False, f"Local\\SokuDataBridge.PPO.v3.{int(pid)}")
    if h:
        k32.CloseHandle(h)
        return True
    return False


def scan_visible_th123_processes() -> list[dict]:
    """Pure Win32 CreateToolhelp32Snapshot scanner (~0.3ms, ZERO powershell.exe!)."""
    TH32CS_SNAPPROCESS = 0x00000002
    k32 = ctypes.windll.kernel32
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == wintypes.HANDLE(-1).value or not snap:
        return []
    out: list[dict] = []
    try:
        pe = _PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(pe))
        while ok:
            if pe.szExeFile.lower() == "th123.exe":
                pid = int(pe.th32ProcessID)
                exe_path = _query_process_path(pid)
                if exe_path.lower() != r"c:\fxtz_fast_game\th123.exe":
                    out.append({
                        "pid": pid,
                        "path": exe_path or "th123.exe",
                        "bridge_ready": _has_soku_bridge_shm(pid),
                    })
            ok = k32.Process32NextW(snap, ctypes.byref(pe))
    finally:
        k32.CloseHandle(snap)
    # Prefer bridge-ready processes first, then newest PID
    out.sort(key=lambda x: (1 if x["bridge_ready"] else 0, x["pid"]))
    return out


def find_running_visible_th123_pids() -> list[int]:
    return [p["pid"] for p in scan_visible_th123_processes()]


def ensure_live_godai_pack() -> Path:
    if not (LIVE_GODAI_PACK / "script" / "05_youmu_main.ai").exists():
        if LIVE_GODAI_PACK.exists():
            shutil.rmtree(LIVE_GODAI_PACK)
        LIVE_GODAI_PACK.mkdir(parents=True)
        shutil.copytree(ORIG_GODAI_SRC / "script", LIVE_GODAI_PACK / "script")
        for item in ORIG_GODAI_SRC.glob("*.txt"):
            shutil.copy2(item, LIVE_GODAI_PACK / item.name)
    try:
        import unlock_godai_super_reaction as _unlocker
        _unlocker.patch_dir(LIVE_GODAI_PACK / "script")
    except Exception:
        pass
    exe_src = ORIG_GODAI_EXE if ORIG_GODAI_EXE.exists() else (BASE_DIR / "godai_pack" / "th123_ai_fast_lockstep.exe")
    dst_exe = LIVE_GODAI_PACK / "th123_ai_bridge_live.exe"
    if not dst_exe.exists() or dst_exe.stat().st_mtime < exe_src.stat().st_mtime:
        try:
            shutil.copy2(exe_src, dst_exe)
        except PermissionError:
            pass
    (LIVE_GODAI_PACK / "dev.ini").write_text("[Option]\nPlayer=2\nMyWindowActive=0\nAppDownExit=0\n", encoding="ascii")
    return LIVE_GODAI_PACK


def scan_godai_scripts() -> dict:
    sc_dir = LIVE_GODAI_PACK / "script"
    if not sc_dir.exists():
        sc_dir = ORIG_GODAI_SRC / "script"
    by_char: dict[int, list[dict]] = {cid: [] for cid in range(20)}
    all_scripts: list[dict] = []
    for p in sorted(sc_dir.glob("*.ai")):
        m = re.match(r"^(\d{2})_(.+)\.ai$", p.name)
        if not m:
            continue
        cid = int(m.group(1))
        if not (0 <= cid <= 19):
            continue
        rel = f"script/{p.name}"
        item = {
            "char_id": cid,
            "char_name": CANONICAL_CHARS[cid][1],
            "char_en": CANONICAL_CHARS[cid][0],
            "filename": p.name,
            "script": rel,
            "is_default": (DEFAULT_GODAI_SCRIPTS.get(cid) == rel),
        }
        by_char[cid].append(item)
        all_scripts.append(item)
    return {"by_char": {str(k): v for k, v in by_char.items()}, "all": all_scripts}


def scan_models() -> list[dict]:
    items: list[dict] = []
    seen_paths: set[str] = set()
    for cm in CURATED_MODELS:
        p = Path(cm["path"])
        if p.exists():
            norm_p = str(p.resolve())
            seen_paths.add(norm_p.lower())
            st = p.stat()
            items.append({
                **cm,
                "path": norm_p,
                "filename": p.name,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime)),
                "curated": True,
            })
    for root in (
        BASE_DIR / "league_run" / "v4_suika",
        BASE_DIR / "league_run" / "main_v3_super",
        BASE_DIR / "league_run" / "main_v2",
        BASE_DIR / "ppo_godai_run",
    ):
        if not root.exists():
            continue
        for p in sorted(root.glob("*.pt")):
            if p.name.startswith("_sync"):
                continue
            norm_p = str(p.resolve())
            if norm_p.lower() in seen_paths:
                continue
            seen_paths.add(norm_p.lower())
            st = p.stat()
            parent = p.parent.name
            badge = "v4 西瓜存档" if "suika" in parent else ("v3 检查点" if "v3" in parent else ("v2 检查点" if "v2" in parent else "历史模型"))
            items.append({
                "id": f"extra_{parent}_{p.stem}",
                "name": f"{parent} / {p.name}",
                "badge": badge,
                "side_hint": "both",
                "desc": f"训练过程存档 ({p.name})",
                "path": norm_p,
                "filename": p.name,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime)),
                "curated": False,
            })
    return items


class LoadedCppModel:
    def __init__(self, ckpt_path: Path, version: int):
        import torch
        pkg = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.path = str(ckpt_path.resolve())
        self.filename = ckpt_path.name
        self.normalization = pkg["normalization"]
        self.norm_params = build_norm_params(self.normalization)
        weights = pkg["weights"]
        self.has_film = ("char_gamma.weight" in weights and "char_beta.weight" in weights)
        if self.has_film:
            gn = weights["char_gamma.weight"].detach().cpu().float().norm(dim=-1)
            bn = weights["char_beta.weight"].detach().cpu().float().norm(dim=-1)
            self.trained_char_ids: frozenset[int] = frozenset(
                i for i in range(20) if float(gn[i]) > 1e-4 or float(bn[i]) > 1e-4
            )
            self.has_trained_unknown: bool = bool(float(gn[UNKNOWN_CHAR_ID]) > 1e-4 or float(bn[UNKNOWN_CHAR_ID]) > 1e-4)
        else:
            self.trained_char_ids = frozenset()
            self.has_trained_unknown = False
        blob = pack_actor_weights(weights, version=version)
        self.w_arr = np.frombuffer(blob, dtype=np.uint8).copy()
        self.version = version

    def resolve_film_char(
        self,
        mapper: CharIdMapper,
        raw_opp_cid: int,
        is_netplay: bool = False,
        netplay_safe_unknown: bool = True,
    ) -> tuple[int, str]:
        """
        Resolve (film_slot_id, source_desc):
          - Manual force_id: uses exact trained FiLM slot if trained, else safely maps to trained #20 (UNKNOWN)
            instead of dead zero-init weights!
          - Auto in Online Netplay with netplay_safe_unknown=True: safely defaults to #20 (UNKNOWN) so a wrong
            online memory ID can never poison the policy unless the user explicitly clicks an opponent character.
          - Auto in Local mode: reads verified memory ID (trained exact, unseen -> #20).
        """
        if mapper.force_id is not None:
            chosen = mapper.force_id
            if chosen == UNKNOWN_CHAR_ID:
                return UNKNOWN_CHAR_ID, "手动指定: #20 通用槽"
            if self.has_film and self.has_trained_unknown and chosen not in self.trained_char_ids:
                return UNKNOWN_CHAR_ID, f"手动指定: {char_label(chosen)} (未专训→自动走通用槽#20)"
            return chosen, f"手动指定: {char_label(chosen)} (专属FiLM对策)"

        if is_netplay and netplay_safe_unknown and raw_opp_cid not in mapper.remap:
            if self.has_film and self.has_trained_unknown:
                return UNKNOWN_CHAR_ID, f"联机保护: 未手动选人→通用槽#20 (内存报{char_label(raw_opp_cid)})"

        cid = mapper.resolve(raw_opp_cid)
        if self.has_film and self.has_trained_unknown and cid < UNKNOWN_CHAR_ID and cid not in self.trained_char_ids:
            return UNKNOWN_CHAR_ID, f"自动读内存: {char_label(raw_opp_cid)} (未专训→通用槽#20)"
        return cid, f"自动读内存: {char_label(raw_opp_cid)}"


class LiveBattleEngine:
    """Single-process 60FPS Pure-C++ AVX2 live battle engine supporting 1P, 2P, Online Host/Client, and Hot-Swap!"""

    def __init__(self):
        self._lock = threading.RLock()
        self._stop_ev = threading.Event()
        self._events: deque[dict] = deque(maxlen=80)
        self._weight_ver = 1

        if Path(OBS_DLL_PATH).exists() and Path(INFER_DLL_PATH).exists():
            self.obs_dll = ctypes.CDLL(OBS_DLL_PATH)
            self.obs_dll.soku_obs_build_frame.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
            ]
            self.obs_dll.soku_obs_build_frame.restype = ctypes.c_int

            self.infer_dll = ctypes.CDLL(INFER_DLL_PATH)
            self.infer_dll.soku_infer_weights_size.restype = ctypes.c_int
            self.infer_dll.soku_infer_create_state.restype = ctypes.c_void_p
            self.infer_dll.soku_infer_destroy_state.argtypes = [ctypes.c_void_p]
            self.infer_dll.soku_infer_reset_state.argtypes = [ctypes.c_void_p]
            self.infer_dll.soku_infer_step.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            self.infer_dll.soku_infer_step.restype = ctypes.c_int
        elif os.environ.get("SOKU_PANEL_ALLOW_NO_DLL") == "1":
            self.obs_dll = None
            self.infer_dll = None
        else:
            raise FileNotFoundError(
                f"Missing compiled C++ DLLs ({OBS_DLL_PATH} / {INFER_DLL_PATH}). "
                "Please build them first via fast_engine/cpp/SokuFastObs/build_obs.bat and "
                "fast_engine/cpp/SokuFastInfer/build_infer.bat (see docs/FAST_ENGINE_GUIDE.md)."
            )

        # Set 1ms OS timer resolution so time.sleep(0.001) is truly 1ms (not 15.6ms!) -> zero dropped frames at 60FPS!
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass

        self.graph = ActionGraph(GRAPH_PATH)
        self.pack = None  # Lazy-prepared ONLY if user explicitly enables 2P God AI!

        self._k32 = ctypes.windll.kernel32
        self._k32.CreateEventW.restype = ctypes.c_void_p
        self._k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
        self._k32.CloseHandle.argtypes = [ctypes.c_void_p]
        self._gate_name = f"Local\\SokuWebPanelGate.{os.getpid()}.{time.time_ns()}"
        self._gate_ev = self._k32.CreateEventW(None, 1, 1, self._gate_name)

        # Load persisted keyboard bindings if present
        saved_keys = dict(DEFAULT_KEY_NAMES)
        if SETTINGS_PATH.exists():
            try:
                saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
                if isinstance(saved.get("key_bindings"), dict):
                    saved_keys.update(saved["key_bindings"])
            except Exception:
                pass
        self.kbd = ScanCodeKeyboardDriver(saved_keys)

        # My AI (main controllable fighter — can be 1P or 2P!)
        self.my_enabled = True
        self.f10_paused = False
        self.side_pref = "auto"         # auto | p1 | p2
        self.input_pref = "auto"        # auto | bridge | keyboard
        self.auto_sync_keys = True      # Auto-read Profile1 keyboard bindings from th123.exe on attach & round start!
        self.synced_profile_name = ""
        self._requested_attach_pid: int | None = None
        self._force_reattach = False
        self.my_selection = "greedy"
        self.my_temperature = 1.0
        self.opp_char_override = "auto"
        self.netplay_safe_unknown = True  # In online netplay, default to #20 UNKNOWN unless user manually picks opponent!
        self.netplay_open_loop = True     # High-delay online feedforward executor (zero per-step echo wait!)
        self.char_map_str = ""
        self.char_mapper = CharIdMapper()
        self.my_model: LoadedCppModel | None = None
        self.my_loading = False
        self._my_model_dirty = False

        # Local Opponent (DEFAULT OFF! User must explicitly switch ON so SokuLobbies / online entry is 100% clean!)
        self.p2_enabled = False
        self.p2_mode = "godai_auto"     # godai_auto | godai_manual | neural (only active when p2_enabled=True!)
        self.p2_manual_script = "script/00_reimuEX1_main.ai"
        self.p2_preferred_scripts: dict[int, str] = dict(DEFAULT_GODAI_SCRIPTS)
        self.p2_selection = "greedy"
        self.p2_temperature = 1.0
        self.p2_model: LoadedCppModel | None = None
        self.p2_loading = False
        self._p2_model_dirty = False
        self._p2_restart_requested = False

        # Runtime handles
        self._game_pid: int | None = None
        self._live: CleanGameBridge | None = None
        self._opp_bridge: OpponentBridge | None = None
        self._ai_proc: subprocess.Popen | None = None
        self._ai_log = None
        self._running_ai_script: str | None = None
        self._running_ai_char: int | None = None
        self._running_ai_pid: int | None = None

        self.telemetry: dict = {
            "game_connected": False,
            "game_pid": None,
            "game_focused": False,
            "bridge_status": "等待 th123.exe 启动",
            "f10_paused": False,
            "in_battle": False,
            "scene": 0,
            "battle_mode": -1,
            "battle_mode_name": "未进对战",
            "is_netplay": False,
            "effective_side": 0,          # 0 = 1P, 1 = 2P, None = spectate
            "effective_side_note": "自动检测（支持联机1P/2P）",
            "effective_input": "bridge",  # bridge | keyboard
            "round": 0,
            "frame": 0,
            "p1_hp": 10000,
            "p2_hp": 10000,
            "p1_score": 0,
            "p2_score": 0,
            "p1_char_id": None,
            "p1_char_label": "未进对战",
            "p2_char_id": None,
            "p2_char_label": "未进对战",
            "opp_side_label": "2P",
            "opp_mem_char_label": "未进战",
            "film_input_id": UNKNOWN_CHAR_ID,
            "film_input_label": char_label(UNKNOWN_CHAR_ID),
            "film_source_note": "自动读内存",
            "my_action": "WAIT",
            "my_infer_ms": 0.0,
            "my_exec_ok": 0,
            "my_exec_tot": 0,
            "my_exec_timeouts": 0,
            "exec_mode_label": "本地闭环",
            "open_loop_active": False,
            "est_delay_frames": None,
            "est_delay_samples": 0,
            "tcn_ring_len": 0,
            "frame_gaps": 0,
            "unseen_fallback": False,
            "p2_active_desc": "已关闭（不加载神AI，联机大厅无干扰）",
            "p2_warning": "",
            "input_warning": "",
            "wrong_side_hint": None,  # 0 or 1 if the other side is Reimu (#0)!
            "last_error": "",
        }

        models = scan_models()
        if models:
            self.load_my_model(models[0]["path"])
        self._log("info", "Soku AI 控制台引擎已启动（已支持联机自动识别 1P 主机 / 2P 客机 + 键盘/桥接双通道）。")

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _log(self, level: str, msg: str):
        entry = {"ts": time.strftime("%H:%M:%S"), "level": level, "msg": msg}
        with self._lock:
            self._events.appendleft(entry)
        print(f"[{entry['ts']}] [{level.upper()}] {msg}", flush=True)

    def _save_settings(self):
        try:
            SETTINGS_PATH.write_text(
                json.dumps({"key_bindings": dict(self.kbd.names)}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    def load_my_model(self, ckpt_path_str: str) -> dict:
        p = Path(ckpt_path_str)
        if not p.exists():
            raise FileNotFoundError(f"找不到模型文件: {ckpt_path_str}")
        with self._lock:
            self.my_loading = True
        try:
            t0 = time.perf_counter()
            with self._lock:
                self._weight_ver += 1
                ver = self._weight_ver
            mdl = LoadedCppModel(p, ver)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.my_model = mdl
                self._my_model_dirty = True
                self.my_loading = False
            ftag = "FiLM 角色对策" if mdl.has_film else "旧版兼容"
            self._log("ok", f"我方模型已热加载: {mdl.filename} [{ftag}] ({dt_ms:.0f}ms，免重启游戏)")
            return {"filename": mdl.filename, "path": mdl.path, "has_film": mdl.has_film, "load_ms": round(dt_ms, 1)}
        except Exception as e:
            with self._lock:
                self.my_loading = False
            self._log("err", f"模型加载失败: {e}")
            raise

    def load_model_2p(self, ckpt_path_str: str) -> dict:
        p = Path(ckpt_path_str)
        if not p.exists():
            raise FileNotFoundError(f"找不到 2P 模型文件: {ckpt_path_str}")
        with self._lock:
            self.p2_loading = True
        try:
            t0 = time.perf_counter()
            with self._lock:
                self._weight_ver += 1
                ver = self._weight_ver
            mdl = LoadedCppModel(p, ver)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.p2_model = mdl
                self._p2_model_dirty = True
                self.p2_loading = False
            self._log("ok", f"本地对手 2P 神经网络已热加载: {mdl.filename} ({dt_ms:.0f}ms)")
            return {"filename": mdl.filename, "path": mdl.path, "has_film": mdl.has_film, "load_ms": round(dt_ms, 1)}
        except Exception as e:
            with self._lock:
                self.p2_loading = False
            self._log("err", f"2P 模型加载失败: {e}")
            raise

    def update_my_config(self, cfg: dict):
        with self._lock:
            if "p1_enabled" in cfg:
                self.my_enabled = bool(cfg["p1_enabled"])
            if "my_enabled" in cfg:
                self.my_enabled = bool(cfg["my_enabled"])
            if "f10_paused" in cfg:
                self.f10_paused = bool(cfg["f10_paused"])
            if "side_pref" in cfg and cfg["side_pref"] in ("auto", "p1", "p2"):
                self.side_pref = cfg["side_pref"]
                if self.side_pref == "p2":
                    self._p2_restart_requested = True
            if "input_pref" in cfg and cfg["input_pref"] in ("auto", "bridge", "keyboard"):
                self.input_pref = cfg["input_pref"]
            if "selection" in cfg and cfg["selection"] in ("greedy", "sample"):
                self.my_selection = cfg["selection"]
            if "temperature" in cfg:
                self.my_temperature = max(0.05, min(3.0, float(cfg["temperature"])))
            if "opp_char_override" in cfg:
                ov = str(cfg["opp_char_override"]).strip() or "auto"
                force_cid = parse_char_spec(ov)
                self.opp_char_override = ov
                self.char_mapper = CharIdMapper(
                    remap=parse_remap_str(self.char_map_str),
                    force_id=force_cid,
                    strict_expected=False,
                )
            if "netplay_safe_unknown" in cfg:
                self.netplay_safe_unknown = bool(cfg["netplay_safe_unknown"])
            if "netplay_open_loop" in cfg:
                self.netplay_open_loop = bool(cfg["netplay_open_loop"])
            if "char_map" in cfg:
                cm = str(cfg["char_map"]).strip()
                remap = parse_remap_str(cm)
                self.char_map_str = cm
                self.char_mapper = CharIdMapper(
                    remap=remap,
                    force_id=parse_char_spec(self.opp_char_override),
                    strict_expected=False,
                )
            if "key_bindings" in cfg and isinstance(cfg["key_bindings"], dict):
                self.kbd.set_bindings(cfg["key_bindings"])
                self.auto_sync_keys = False
                self.synced_profile_name = "手动锁定"
                self._save_settings()
            if "auto_sync_keys" in cfg:
                self.auto_sync_keys = bool(cfg["auto_sync_keys"])
        self._log(
            "info",
            f"我方配置已更新: 接管={'开' if self.my_enabled else '关'} | 站位={self.side_pref} | 输入={self.input_pref} | 对手ID={self.opp_char_override}",
        )

    def read_keys_from_game(self, profile_slot: int = 0) -> dict:
        with self._lock:
            pid = self._game_pid
        if not pid:
            raise RuntimeError("请先启动或连接 th123.exe 后再读取游戏机签键位")
        kb, pname = read_profile_keybindings(pid, profile_slot=profile_slot)
        with self._lock:
            self.kbd.set_bindings(kb)
            self.auto_sync_keys = (profile_slot == 0)
            self.synced_profile_name = pname
            self._save_settings()
        self._log("ok", f"已从游戏机签「{pname}」同步键盘键位: {kb}")
        return {"key_bindings": dict(self.kbd.names), "profile_name": pname}

    def request_attach_pid(self, pid: int = 0) -> dict:
        with self._lock:
            self._requested_attach_pid = int(pid) if pid and int(pid) > 0 else None
            self._force_reattach = True
        procs = scan_visible_th123_processes()
        self._log("info", f"已请求重新扫描/连接游戏进程 (目标PID={'自动' if not pid else pid}, 发现 {len(procs)} 个 th123.exe)")
        return {"processes": procs}

    def focus_game_window(self) -> dict:
        with self._lock:
            pid = self._game_pid
        if not pid:
            raise RuntimeError("尚未检测到运行中的 th123.exe")
        ok = self.kbd.focus_pid(pid)
        return {"focused": ok, "pid": pid}

    def update_p2_config(self, cfg: dict):
        need_load_path = None
        with self._lock:
            old_en = self.p2_enabled
            old_mode = self.p2_mode
            if "p2_enabled" in cfg:
                self.p2_enabled = bool(cfg["p2_enabled"])
            if "p2_mode" in cfg and cfg["p2_mode"] in ("human", "godai_auto", "godai_manual", "neural"):
                if cfg["p2_mode"] == "human":
                    self.p2_enabled = False
                else:
                    self.p2_mode = cfg["p2_mode"]
                    if "p2_enabled" not in cfg:
                        self.p2_enabled = True
            if "p2_manual_script" in cfg and cfg["p2_manual_script"]:
                self.p2_manual_script = str(cfg["p2_manual_script"])
            if "p2_char_script" in cfg and isinstance(cfg["p2_char_script"], dict):
                for k, v in cfg["p2_char_script"].items():
                    cid = int(k)
                    if 0 <= cid <= 19 and isinstance(v, str) and v.startswith("script/"):
                        self.p2_preferred_scripts[cid] = v
            if "p2_selection" in cfg and cfg["p2_selection"] in ("greedy", "sample"):
                self.p2_selection = cfg["p2_selection"]
            if "p2_temperature" in cfg:
                self.p2_temperature = max(0.05, min(3.0, float(cfg["p2_temperature"])))
            if "p2_model_path" in cfg and cfg["p2_model_path"]:
                mpath = str(cfg["p2_model_path"])
                if self.p2_model is None or self.p2_model.path != str(Path(mpath).resolve()):
                    need_load_path = mpath
            elif self.p2_enabled and self.p2_mode == "neural" and self.p2_model is None:
                for cand in (
                    str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v2.pt"),
                    str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v2.pt"),
                ):
                    if Path(cand).exists():
                        need_load_path = cand
                        break
            if old_en != self.p2_enabled or old_mode != self.p2_mode or "p2_manual_script" in cfg or "p2_char_script" in cfg:
                self._p2_restart_requested = True

        # Load heavy .pt OUTSIDE self._lock so /api/state NEVER stalls!
        if need_load_path:
            self.load_model_2p(need_load_path)

        if not self.p2_enabled:
            self._log("info", "本地 2P 神 AI / 陪练已关闭（不加载任何 2P 进程，可自由进大厅/联机/手操）。")
        else:
            mode_names = {
                "godai_auto": "自动跟随20角色满血超反应神AI（换人免重启）",
                "godai_manual": f"指定神AI脚本 ({self.p2_manual_script})",
                "neural": f"2P 神经网络模型 ({self.p2_model.filename if self.p2_model else '未加载'})",
            }
            self._log("info", f"本地 2P 陪练已开启: {mode_names.get(self.p2_mode, self.p2_mode)}")

    def request_p2_restart(self):
        with self._lock:
            self._p2_restart_requested = True
        self._log("info", "已请求热重启本地 2P 神 AI 进程...")

    def launch_game(self) -> dict:
        pids = find_running_visible_th123_pids()
        if pids:
            self._log("info", f"游戏已在运行中 (PID={pids[-1]})，无需重复启动。")
            return {"launched": False, "pid": pids[-1], "msg": f"游戏已在运行中 (PID={pids[-1]})"}
        if not DEFAULT_GAME_EXE.exists():
            raise FileNotFoundError(f"找不到游戏主程序: {DEFAULT_GAME_EXE}")
        p = subprocess.Popen([str(DEFAULT_GAME_EXE)], cwd=str(DEFAULT_GAME_EXE.parent))
        self._log("ok", f"已启动 60FPS 游戏窗口: {DEFAULT_GAME_EXE.name} (PID={p.pid})")
        return {"launched": True, "pid": p.pid, "msg": f"已启动游戏 (PID={p.pid})"}

    def get_state_snapshot(self) -> dict:
        with self._lock:
            my_m = self.my_model
            p2_m = self.p2_model
            return {
                "telemetry": dict(self.telemetry),
                "p1": {
                    "enabled": self.my_enabled,
                    "side_pref": self.side_pref,
                    "input_pref": self.input_pref,
                    "key_bindings": dict(self.kbd.names),
                    "auto_sync_keys": self.auto_sync_keys,
                    "synced_profile_name": self.synced_profile_name,
                    "selection": self.my_selection,
                    "temperature": self.my_temperature,
                    "opp_char_override": self.opp_char_override,
                    "netplay_safe_unknown": self.netplay_safe_unknown,
                    "netplay_open_loop": self.netplay_open_loop,
                    "char_map": self.char_map_str,
                    "loading": self.my_loading,
                    "model": {
                        "filename": my_m.filename,
                        "path": my_m.path,
                        "has_film": my_m.has_film,
                        "trained_char_ids": sorted(my_m.trained_char_ids),
                        "version": my_m.version,
                    } if my_m else None,
                },
                "p2": {
                    "enabled": self.p2_enabled,
                    "mode": self.p2_mode,
                    "manual_script": self.p2_manual_script,
                    "preferred_scripts": {str(k): v for k, v in self.p2_preferred_scripts.items()},
                    "running_script": self._running_ai_script,
                    "running_char": self._running_ai_char,
                    "selection": self.p2_selection,
                    "temperature": self.p2_temperature,
                    "loading": self.p2_loading,
                    "model": {
                        "filename": p2_m.filename,
                        "path": p2_m.path,
                        "has_film": p2_m.has_film,
                    } if p2_m else None,
                },
                "events": list(self._events)[:30],
            }

    # --- Internal bridge / God AI helpers ---
    def _set_p1_bridge_active(self, active: bool):
        if self._live is None:
            return
        self._live.set_p1_bridge_active(active)

    def _stop_godai_proc(self, release_bridge: bool = True):
        if self._ai_proc is not None:
            if self._ai_proc.poll() is None:
                try:
                    self._ai_proc.terminate()
                    self._ai_proc.wait(timeout=1.5)
                except Exception:
                    try:
                        self._ai_proc.kill()
                    except Exception:
                        pass
            self._ai_proc = None
        if self._ai_log is not None:
            try:
                self._ai_log.close()
            except Exception:
                pass
            self._ai_log = None
        self._running_ai_script = None
        self._running_ai_char = None
        self._running_ai_pid = None
        if release_bridge and self._game_pid is not None:
            self._release_p2_bridge_cleanly(force_open=True)

    def _release_p2_bridge_cleanly(self, force_open: bool = False):
        """Release 2P OpponentBridge ONLY if opened (never open/spam OpponentBridge SHM in online mode!)."""
        try:
            if self._opp_bridge is None and force_open and self._game_pid is not None:
                self._opp_bridge = OpponentBridge(self._game_pid)
            if self._opp_bridge is not None:
                self._opp_bridge.send(horizontal=0, vertical=0, buttons=0, enabled=False)
        except Exception:
            pass

    def _ensure_godai_script(self, pid: int, script_rel: str, char_id: int | None):
        if (
            self._ai_proc is not None
            and self._ai_proc.poll() is None
            and self._running_ai_pid == pid
            and self._running_ai_script == script_rel
        ):
            return
        self._stop_godai_proc(release_bridge=True)
        if self._opp_bridge is not None:
            try:
                self._opp_bridge.close()
            except Exception:
                pass
            self._opp_bridge = None

        if self.pack is None:
            self.pack = ensure_live_godai_pack()
        exe_path = self.pack / "th123_ai_bridge_live.exe"
        if not (self.pack / script_rel).exists():
            self._log("err", f"找不到神 AI 脚本: {script_rel}")
            return
        self._ai_log = open(BASE_DIR / "live_godai_web.log", "wb")
        self._ai_proc = subprocess.Popen(
            [
                str(exe_path),
                "--pid", str(pid),
                "--player", "2",
                "--input-backend", "bridge",
                "--script", script_rel,
                "--start-gate", self._gate_name,
            ],
            cwd=str(self.pack),
            stdin=subprocess.DEVNULL,
            stdout=self._ai_log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self._running_ai_script = script_rel
        self._running_ai_char = char_id
        self._running_ai_pid = pid
        cname = char_label(char_id) if char_id is not None else "手动指定"
        self._log("ok", f"2P 满血超反应神 AI 已热挂载: {Path(script_rel).name} (目标={cname}, PID={pid})")

    def _disconnect_game(self, reason: str = ""):
        self.kbd.release_all()
        self._stop_godai_proc(release_bridge=False)
        if self._opp_bridge is not None:
            try:
                self._opp_bridge.send(horizontal=0, vertical=0, buttons=0, enabled=False)
                self._opp_bridge.close()
            except Exception:
                pass
            self._opp_bridge = None
        if self._live is not None:
            try:
                self._live.close()
            except Exception:
                pass
            self._live = None
        if self._game_pid is not None and reason:
            self._log("warn", f"已断开游戏连接 (PID={self._game_pid}): {reason}")
        self._game_pid = None
        with self._lock:
            self.telemetry["game_connected"] = False
            self.telemetry["game_pid"] = None
            self.telemetry["game_focused"] = False
            self.telemetry["in_battle"] = False
            self.telemetry["wrong_side_hint"] = None
            self.telemetry["input_warning"] = ""
            self.telemetry["bridge_status"] = "等待 th123.exe 启动"
            self.telemetry["p2_active_desc"] = "等待游戏连接"

    def _sync_profile_keys_silent(self, pid: int):
        if not self.auto_sync_keys:
            return
        try:
            kb, pname = read_profile_keybindings(pid, profile_slot=0)
            if kb != self.kbd.names or pname != self.synced_profile_name:
                with self._lock:
                    self.kbd.set_bindings(kb)
                    self.synced_profile_name = pname
                    self._save_settings()
                self._log(
                    "ok",
                    f"已自动同步游戏机签「{pname}」键位: "
                    f"{kb['up']}/{kb['down']}/{kb['left']}/{kb['right']} + A={kb['a']} B={kb['b']} C={kb['c']} D={kb['d']}",
                )
        except Exception:
            pass

    def _try_attach_game(self, target_pid: int | None = None) -> bool:
        procs = scan_visible_th123_processes()
        if not procs:
            return False
        if target_pid is not None:
            cand = [p for p in procs if p["pid"] == target_pid]
            if not cand:
                return False
            chosen = cand[0]
        else:
            chosen = procs[-1]
        pid = chosen["pid"]
        try:
            live = CleanGameBridge(pid)
            self._live = live
            self._game_pid = pid
            self._sync_profile_keys_silent(pid)
            with self._lock:
                self.telemetry["game_connected"] = True
                self.telemetry["game_pid"] = pid
                self.telemetry["bridge_status"] = f"已连接 PID={pid} (只读观测就绪)"
                self.telemetry["last_error"] = ""
            self._log("ok", f"已自动连接游戏 th123.exe (PID={pid}) 与 SokuDataBridge（联机零写入模式）！")
            return True
        except Exception as e:
            with self._lock:
                self.telemetry["bridge_status"] = f"发现 PID={pid}，等待 SokuDataBridge 就绪... ({e})"
            return False

    def _loop(self):
        if self.infer_dll is None or self.obs_dll is None:
            return
        resv_my = FastLegalActionResolver(self.graph)
        gate_my = DecisionGate(resv_my, free_selection=False)
        delay_est = OnlineDelayEstimator(initial_delay=2.0)
        exec_my_open_loop = False
        exec_my = BufferedActionExecutor()
        infer_st_my = self.infer_dll.soku_infer_create_state()
        rng_my = ctypes.c_uint64((os.getpid() * 0x9E3779B97F4A7C15 + 101) & 0xFFFFFFFFFFFFFFFF)
        hist_my: FastCppSideHistory | None = None
        hist_my_side: int = -1

        resv_p2 = FastLegalActionResolver(self.graph)
        gate_p2 = DecisionGate(resv_p2, free_selection=False)
        exec_p2 = BufferedActionExecutor()
        infer_st_p2 = self.infer_dll.soku_infer_create_state()
        rng_p2 = ctypes.c_uint64((os.getpid() * 0x9E3779B97F4A7C15 + 202) & 0xFFFFFFFFFFFFFFFF)
        hist_p2: FastCppSideHistory | None = None

        c_act = ctypes.c_int(0)
        c_lp = ctypes.c_float(0.0)
        mask_buf = np.zeros(NUM_ACTIONS, dtype=np.uint8)

        round_active = False
        active_round_key: tuple[int, int, int] | None = None
        last_battle_frame = -1
        last_eff_side: int | None = None
        cur_raw_my = RawKeyState()
        cur_raw_p2 = RawKeyState()
        last_act_my = "WAIT"
        last_infer_ms_my = 0.0
        exec_ok_my = exec_tot_my = exec_to_my = 0
        cur_opp_cid_my = UNKNOWN_CHAR_ID
        last_battle_t = 0.0
        last_scan_t = 0.0
        last_frame_arrival_t = 0.0
        last_idle_ui_t = 0.0
        last_scene_seen = 0
        last_bmode_seen = -1
        frame_gaps = 0
        last_valid_res = None
        last_valid_res_key = None
        missing_res_streak = 0
        cached_net_side: int | None = None
        cached_net_note = ""
        net_probe_key = None
        last_err_log_t = 0.0

        def _reset_to_idle(want_ol: bool = False):
            nonlocal round_active, active_round_key, last_battle_frame
            nonlocal cur_raw_my, cur_raw_p2, exec_my, exec_p2, exec_my_open_loop
            nonlocal last_valid_res, last_valid_res_key, missing_res_streak, net_probe_key
            round_active = False
            active_round_key = None
            last_battle_frame = -1
            last_valid_res = None
            last_valid_res_key = None
            missing_res_streak = 0
            net_probe_key = None
            delay_est.reset_edges()
            exec_my_open_loop = want_ol
            exec_my = NetplayOpenLoopExecutor(delay_estimator=delay_est) if exec_my_open_loop else BufferedActionExecutor()
            exec_p2 = BufferedActionExecutor()
            cur_raw_my = RawKeyState()
            cur_raw_p2 = RawKeyState()
            if hist_my is not None:
                hist_my.clear()
            if hist_p2 is not None:
                hist_p2.clear()
            self.infer_dll.soku_infer_reset_state(infer_st_my)
            self.infer_dll.soku_infer_reset_state(infer_st_p2)
            self.kbd.release_all()
            self._set_p1_bridge_active(False)
            self._release_p2_bridge_cleanly(force_open=False)

        try:
            while not self._stop_ev.is_set():
              try:
                now = time.monotonic()

                # Edge-triggered F10 global toggle (works in BOTH local bridge AND online keyboard modes!)
                if self.kbd.poll_f10_edge():
                    with self._lock:
                        self.f10_paused = not self.f10_paused
                        paused_now = self.f10_paused
                    self.kbd.release_all()
                    self._set_p1_bridge_active(False)
                    self._log("warn" if paused_now else "ok", "按下 F10：已暂停 AI 按键接管（再按 F10 恢复）" if paused_now else "按下 F10：已恢复 AI 控制！")

                with self._lock:
                    my_mdl = self.my_model
                    my_dirty = self._my_model_dirty
                    self._my_model_dirty = False
                    p2_mdl = self.p2_model
                    p2_dirty = self._p2_model_dirty
                    self._p2_model_dirty = False

                    my_en = self.my_enabled and (not self.f10_paused)
                    f10_p = self.f10_paused
                    side_pref = self.side_pref
                    input_pref = self.input_pref
                    my_sel = self.my_selection
                    my_temp = self.my_temperature
                    mapper = self.char_mapper
                    np_safe_unk = self.netplay_safe_unknown
                    np_open_loop = self.netplay_open_loop

                    p2_en = self.p2_enabled
                    p2_mode = self.p2_mode
                    p2_manual = self.p2_manual_script
                    p2_pref = dict(self.p2_preferred_scripts)
                    p2_sel = self.p2_selection
                    p2_temp = self.p2_temperature
                    p2_restart = self._p2_restart_requested
                    self._p2_restart_requested = False

                    force_reattach = self._force_reattach
                    req_pid = self._requested_attach_pid
                    self._force_reattach = False

                if force_reattach:
                    _reset_to_idle(False)
                    self._disconnect_game("手动重新扫描/切换游戏进程")
                    self._try_attach_game(req_pid)
                    last_frame_arrival_t = now
                    time.sleep(0.05)
                    continue

                if self._live is None:
                    if now - last_scan_t >= 0.6:
                        last_scan_t = now
                        if self._try_attach_game(req_pid):
                            last_frame_arrival_t = now
                    time.sleep(0.04)
                    continue

                # Poll stream & ultra-fast 2us Win32 PID check (ZERO powershell subprocess inside 60FPS loop!)
                try:
                    frames, _ = self._live.stream.read(require_resources=False)
                except Exception as e:
                    _reset_to_idle(False)
                    self._disconnect_game(f"SokuDataBridge 读取异常 ({e})")
                    time.sleep(0.4)
                    continue

                if now - last_scan_t >= 0.5:
                    last_scan_t = now
                    if not is_pid_alive_fast(self._game_pid):
                        _reset_to_idle(False)
                        self._disconnect_game("游戏窗口已关闭")
                        continue

                if p2_restart:
                    self._stop_godai_proc(release_bridge=True)

                game_focused = (self.kbd.foreground_pid() == self._game_pid)

                # Handle silence when game is in SokuLobbies custom lobby scene (SokuDataBridge does not hook lobby!)
                if not frames:
                    silent_s = now - last_frame_arrival_t
                    if silent_s >= 0.18:
                        ls, lb = self._live.read_live_scene_mode()
                        if ls is not None:
                            last_scene_seen = ls
                        if lb is not None:
                            last_bmode_seen = lb
                        if round_active and (ls not in (5, 13, 14) or silent_s >= 0.6):
                            _reset_to_idle(exec_my_open_loop)
                        if self._ai_proc is not None and (not p2_en or ls not in (5, 13, 14)) and (now - last_battle_t) > 1.2:
                            self._stop_godai_proc(release_bridge=True)
                        if now - last_idle_ui_t >= 0.08:
                            last_idle_ui_t = now
                            eff_s, is_np, bm_name, s_note = resolve_effective_side(
                                side_pref, last_bmode_seen, last_scene_seen, in_battle=False
                            )
                            eff_in = resolve_effective_input_backend(input_pref, is_np, eff_s, last_bmode_seen)
                            if my_mdl is not None and mapper.force_id is not None:
                                pre_fid, pre_note = my_mdl.resolve_film_char(mapper, mapper.force_id, is_np, np_safe_unk)
                            elif is_np and np_safe_unk:
                                pre_fid, pre_note = UNKNOWN_CHAR_ID, "联机保护: 等待手动选人或走通用槽#20"
                            else:
                                pre_fid, pre_note = UNKNOWN_CHAR_ID, "等待进入对战"
                            with self._lock:
                                self.telemetry.update({
                                    "game_focused": game_focused,
                                    "f10_paused": f10_p,
                                    "in_battle": False,
                                    "scene": last_scene_seen,
                                    "battle_mode": last_bmode_seen,
                                    "battle_mode_name": bm_name,
                                    "is_netplay": is_np,
                                    "effective_side": eff_s,
                                    "effective_side_note": s_note,
                                    "effective_input": eff_in,
                                    "open_loop_active": bool(eff_in == "keyboard" and np_open_loop),
                                    "exec_mode_label": "联机前馈 Open-Loop" if (eff_in == "keyboard" and np_open_loop) else "本地闭环 Buffered",
                                    "est_delay_frames": round(delay_est.estimated_delay, 1) if delay_est.sample_count > 0 else None,
                                    "est_delay_samples": delay_est.sample_count,
                                    "opp_side_label": "1P" if eff_s == 1 else "2P",
                                    "opp_mem_char_label": "未进战",
                                    "film_input_id": pre_fid,
                                    "film_input_label": char_label(pre_fid),
                                    "film_source_note": pre_note,
                                    "bridge_status": (
                                        f"PID={self._game_pid} · F10 暂停中" if f10_p
                                        else f"PID={self._game_pid} · {bm_name}（进战自动接管）"
                                    ),
                                    "p2_active_desc": self._describe_opp(is_np, eff_s, p2_en, p2_mode),
                                    "input_warning": "",
                                    "wrong_side_hint": None,
                                })
                    time.sleep(0.001)
                    continue

                last_frame_arrival_t = now
                payload = frames[-1][1]
                s_left = from_payload(payload, self._live.debug.read_matching(payload, 0), 0)
                bmode = int(payload.battleMode)
                scene_id = int(s_left.scene)
                last_scene_seen = scene_id
                last_bmode_seen = bmode
                raw_p1_cid = int(payload.left.characterId)
                raw_p2_cid = int(payload.right.characterId)

                # s_left.in_battle already checks payload.inBattle and payload.matchState == 2!
                raw_in_battle = bool(s_left.in_battle and s_left.hp > 0 and s_left.opponent_hp > 0)
                cur_rk = (int(s_left.pid), scene_id, int(s_left.round))

                # Resolve matching resources_frame with 12-frame transient cache (prevents 1-frame TCN wipe!)
                if payload.resources_frame is None:
                    payload.resources_frame = self._live.stream._read_matching_resources(payload)
                if raw_in_battle:
                    if payload.resources_frame is not None:
                        last_valid_res = payload.resources_frame
                        last_valid_res_key = cur_rk
                        missing_res_streak = 0
                    elif last_valid_res is not None and last_valid_res_key == cur_rk and missing_res_streak < 12:
                        payload.resources_frame = last_valid_res
                        missing_res_streak += 1

                # Probe NetObject profile names ONCE per online round (handles Reimu mirror even on SV/CL flip!)
                if raw_in_battle and scene_id in (13, 14) and net_probe_key != cur_rk:
                    cached_net_side, cached_net_note = self._live.read_net_profile_side()
                    net_probe_key = cur_rk
                elif not raw_in_battle:
                    cached_net_side, cached_net_note = None, ""
                    net_probe_key = None

                eff_side, is_netplay, bmode_name, side_note = resolve_effective_side(
                    side_pref,
                    bmode,
                    scene_id,
                    p1_char=raw_p1_cid if raw_in_battle else None,
                    p2_char=raw_p2_cid if raw_in_battle else None,
                    in_battle=raw_in_battle,
                    net_profile_side=cached_net_side,
                    net_profile_note=cached_net_note,
                    model_char_id=0,
                )
                eff_input = resolve_effective_input_backend(input_pref, is_netplay, eff_side, bmode)
                want_open_loop = (eff_input == "keyboard" and np_open_loop)

                # Safety: ONLY run local 2P God AI / neural if user EXPLICITLY enabled p2_enabled AND local VS PLAYER AND we are 1P!
                allow_local_p2_opp = p2_en and (not is_netplay) and (eff_side == 0) and (bmode == BATTLE_MODE_VSPLAYER)
                if not allow_local_p2_opp and self._ai_proc is not None:
                    self._stop_godai_proc(release_bridge=True)

                if scene_id in (5, 13, 14):
                    last_battle_t = now
                elif self._ai_proc is not None and (now - last_battle_t) > 1.2:
                    self._log("info", "检测到退出对战返回选人/大厅，已释放 2P 神 AI，选新角色开战将自动切换！")
                    self._stop_godai_proc(release_bridge=True)

                in_active_battle = bool(raw_in_battle and payload.resources_frame is not None)

                # --- NON-BATTLE / PAUSED / SPECTATE STATE (NEVER skip telemetry updates!) ---
                if not in_active_battle or eff_side is None or f10_p:
                    if round_active:
                        _reset_to_idle(want_open_loop)
                    elif not my_en or f10_p:
                        self.kbd.release_all()
                        self._set_p1_bridge_active(False)
                    if not p2_en and self._ai_proc is not None:
                        self._stop_godai_proc(release_bridge=True)

                    if now - last_idle_ui_t >= 0.05:
                        last_idle_ui_t = now
                        if my_mdl is not None and mapper.force_id is not None:
                            pre_fid, pre_note = my_mdl.resolve_film_char(mapper, mapper.force_id, is_netplay, np_safe_unk)
                        elif is_netplay and np_safe_unk:
                            pre_fid, pre_note = UNKNOWN_CHAR_ID, "联机保护: 等待手动选人或走通用槽#20"
                        else:
                            pre_fid, pre_note = UNKNOWN_CHAR_ID, "等待进入对战"
                        with self._lock:
                            self.telemetry.update({
                                "game_focused": game_focused,
                                "f10_paused": f10_p,
                                "in_battle": False,
                                "scene": scene_id,
                                "battle_mode": bmode,
                                "battle_mode_name": bmode_name,
                                "is_netplay": is_netplay,
                                "effective_side": eff_side,
                                "effective_side_note": side_note,
                                "effective_input": eff_input,
                                "open_loop_active": want_open_loop,
                                "exec_mode_label": "联机前馈 Open-Loop" if want_open_loop else "本地闭环 Buffered",
                                "est_delay_frames": round(delay_est.estimated_delay, 1) if delay_est.sample_count > 0 else None,
                                "est_delay_samples": delay_est.sample_count,
                                "p1_hp": int(s_left.hp),
                                "p2_hp": int(s_left.opponent_hp),
                                "p1_score": int(s_left.score),
                                "p2_score": int(payload.right.score),
                                "opp_side_label": "1P" if eff_side == 1 else "2P",
                                "opp_mem_char_label": "未进战",
                                "film_input_id": pre_fid,
                                "film_input_label": char_label(pre_fid),
                                "film_source_note": pre_note,
                                "bridge_status": (
                                    f"PID={self._game_pid} · F10 暂停中" if f10_p
                                    else f"PID={self._game_pid} · {bmode_name}（进战自动接管）"
                                ),
                                "p2_active_desc": self._describe_opp(is_netplay, eff_side, p2_en, p2_mode),
                                "input_warning": "",
                                "wrong_side_hint": None,
                            })
                    time.sleep(0.003)
                    continue

                # --- ACTIVE BATTLE FRAME: Build my-side state (0 = 1P, 1 = 2P!) ---
                if my_mdl is not None and (hist_my is None or my_dirty or hist_my_side != eff_side):
                    hist_my = FastCppSideHistory(self.obs_dll, my_mdl.norm_params, side=eff_side)
                    hist_my_side = eff_side
                    self.infer_dll.soku_infer_reset_state(infer_st_my)
                if p2_mdl is not None and (hist_p2 is None or p2_dirty):
                    hist_p2 = FastCppSideHistory(self.obs_dll, p2_mdl.norm_params, side=1)
                    self.infer_dll.soku_infer_reset_state(infer_st_p2)

                s_my = s_left if eff_side == 0 else from_payload(payload, self._live.debug.read_matching(payload, 1), 1)
                my_cid = int(s_my.character)
                opp_cid = int(s_my.opponent_character)
                cur_frame = int(s_my.frame)
                if my_mdl is not None:
                    mapped_opp_cid, film_note = my_mdl.resolve_film_char(mapper, opp_cid, is_netplay, np_safe_unk)
                else:
                    mapped_opp_cid, film_note = mapper.resolve(opp_cid), "默认"
                opp_side_lbl = "1P" if eff_side == 1 else "2P"
                my_side_lbl = "2P" if eff_side == 1 else "1P"

                # Cleanly distinguish: (A) Rematch / New Round vs (B) True giuroll rollback (1..15f back) vs (C) Same stalled frame!
                is_frame_wrap_rematch = (round_active and last_battle_frame >= 0 and cur_frame + 15 < last_battle_frame)
                is_new_round_or_rematch = (
                    (not round_active)
                    or (cur_rk != active_round_key)
                    or (last_eff_side != eff_side)
                    or is_frame_wrap_rematch
                )
                is_same_frame = (not is_new_round_or_rematch) and (cur_frame == last_battle_frame)
                is_true_rollback = (not is_new_round_or_rematch) and (0 < last_battle_frame - cur_frame <= 15)

                if is_same_frame or is_true_rollback:
                    if eff_input == "keyboard" and not game_focused:
                        self.kbd.release_all()
                        delay_est.reset_edges()
                    time.sleep(0.001)
                    continue

                if is_new_round_or_rematch:
                    is_fresh_match = (not round_active) or (int(s_my.round) == 0) or is_frame_wrap_rematch
                    if is_fresh_match:
                        exec_ok_my = exec_tot_my = exec_to_my = 0
                        last_act_my = "WAIT"
                    round_active = True
                    active_round_key = cur_rk
                    last_eff_side = eff_side
                    last_battle_frame = cur_frame
                    frame_gaps = 0
                    self._live.reset_pattern_caches()
                    delay_est.reset_edges()
                    exec_my_open_loop = want_open_loop
                    exec_my = NetplayOpenLoopExecutor(delay_estimator=delay_est) if exec_my_open_loop else BufferedActionExecutor()
                    exec_p2 = BufferedActionExecutor()
                    cur_raw_my = RawKeyState()
                    cur_raw_p2 = RawKeyState()
                    if hist_my is not None:
                        hist_my.clear()
                    if hist_p2 is not None:
                        hist_p2.clear()
                    self.infer_dll.soku_infer_reset_state(infer_st_my)
                    self.infer_dll.soku_infer_reset_state(infer_st_p2)
                    if eff_input == "keyboard" and self._game_pid:
                        self._sync_profile_keys_silent(self._game_pid)
                    cur_opp_cid_my = mapped_opp_cid
                    exec_tag = "联机前馈Open-Loop" if exec_my_open_loop else "本地闭环Buffered"
                    self._log(
                        "info",
                        f"开战 R{s_my.round + 1} [{bmode_name}] | 我方({my_side_lbl})={char_label(my_cid)} [{side_note}] vs "
                        f"对手({opp_side_lbl})内存={char_label(opp_cid)} | FiLM={char_label(cur_opp_cid_my)} [{film_note}] | 通道={eff_input} · {exec_tag}",
                    )
                else:
                    # Same active round advancing forward: preserve strictly-ordered intermediate frames into TCN!
                    if len(frames) > 1 and hist_my is not None and my_mdl is not None and my_en and my_cid == 0:
                        for frame_item in frames[:-1]:
                            mid_pl = frame_item[1]
                            if (int(mid_pl.gameProcessId), int(mid_pl.sceneId), int(mid_pl.currentRound)) != active_round_key:
                                continue
                            mf = int(mid_pl.battleFrame)
                            if not (last_battle_frame < mf < cur_frame):
                                continue
                            if mid_pl.resources_frame is None:
                                mid_pl.resources_frame = self._live.stream._read_matching_resources(mid_pl) or last_valid_res
                            if mid_pl.resources_frame is not None:
                                ms = from_payload(mid_pl, self._live.debug.read_matching(mid_pl, hist_my_side), hist_my_side)
                                if ms.in_battle and ms.hp > 0 and ms.opponent_hp > 0:
                                    delay_est.observe_state(ms)
                                    hist_my.push(exec_my.decorate_state(ms), mid_pl, cur_opp_cid_my)
                                    last_battle_frame = mf
                    if cur_frame > last_battle_frame + 1:
                        frame_gaps += 1
                    last_battle_frame = cur_frame
                    cur_opp_cid_my = mapped_opp_cid
                    if want_open_loop != exec_my_open_loop:
                        exec_my_open_loop = want_open_loop
                        delay_est.reset_edges()
                        exec_my = NetplayOpenLoopExecutor(delay_estimator=delay_est) if exec_my_open_loop else BufferedActionExecutor()
                        cur_raw_my = RawKeyState()
                        self._log("ok", f"执行器已热切换为: {'联机高延迟前馈 Open-Loop' if exec_my_open_loop else '原版闭环 Buffered'}")

                # --- Local Opponent 2P Dispatch (ONLY when we are 1P in local VS PLAYER) ---
                p2_warn = ""
                if allow_local_p2_opp:
                    if p2_mode == "human":
                        if self._ai_proc is not None:
                            self._stop_godai_proc(release_bridge=True)
                    elif p2_mode == "godai_auto":
                        target_script = p2_pref.get(raw_p2_cid, DEFAULT_GODAI_SCRIPTS.get(raw_p2_cid, "script/05_youmu_main.ai"))
                        self._ensure_godai_script(self._game_pid, target_script, raw_p2_cid)
                    elif p2_mode == "godai_manual":
                        self._ensure_godai_script(self._game_pid, p2_manual, raw_p2_cid)
                    elif p2_mode == "neural":
                        if self._ai_proc is not None:
                            self._stop_godai_proc(release_bridge=True)
                        if raw_p2_cid != 0:
                            p2_warn = f"2P 当前是 {char_label(raw_p2_cid)}（神经网络仅支持灵梦 #0，2P已待机）"
                            self._release_p2_bridge_cleanly(force_open=False)
                        elif p2_mdl is not None and hist_p2 is not None:
                            if self._opp_bridge is None:
                                self._opp_bridge = OpponentBridge(self._game_pid)
                            pat_p2 = self._live.patterns[1]
                            s2 = from_payload(payload, self._live.debug.read_matching(payload, 1), 1)
                            if s2.combat_valid:
                                addr2 = int(payload.combat.players[1].address)
                                s2 = replace(s2, pattern_locks=pat_p2.read(addr2, s2.round))
                                seqs2, h2, g2, pf2 = pat_p2.input_phase_data(
                                    addr2, s2.action, s2.action_block, s2.x, s2.pose, s2.action_frame,
                                    snapshot_pose_frame=s2.pose_frame,
                                )
                                s2 = replace(s2, loaded_sequences=seqs2, ground_height=h2, gravity_y=g2, pose_frame=pf2)
                            s2d = exec_p2.decorate_state(s2)
                            hist_p2.push(s2d, payload, raw_p1_cid if 0 <= raw_p1_cid <= 19 else UNKNOWN_CHAR_ID)
                            if exec_p2.busy and exec_p2.awaiting_activation and exec_p2._pending is None:
                                r2 = resv_p2.update_executor_permission(exec_p2, s2d)
                                if r2:
                                    exec_p2.interrupt(r2)
                            cur_raw_p2 = exec_p2.tick(s2d)
                            s2d = exec_p2.decorate_state(s2d)
                            if gate_p2.should_request_action(s2d, exec_p2):
                                skip2 = False
                                if exec_p2.busy:
                                    exec_p2.finish_verification(s2d)
                                    cur_raw_p2 = exec_p2.output
                                    if exec_p2.input_recovery_active(s2d):
                                        cur_raw_p2 = RawKeyState()
                                        skip2 = True
                                if not skip2:
                                    mask_buf[:] = np.asarray(gate_p2.mask.values, dtype=bool)
                                    nf2, rc2_rst = hist_p2.get_incremental_frames()
                                    n2 = len(nf2) if nf2 is not None else 0
                                    rc2 = self.infer_dll.soku_infer_step(
                                        infer_st_p2, p2_mdl.w_arr.ctypes.data,
                                        nf2.ctypes.data if n2 > 0 else 0, n2, rc2_rst,
                                        mask_buf.ctypes.data, 1 if p2_sel == "greedy" else 0, float(p2_temp),
                                        ctypes.byref(rng_p2), ctypes.byref(c_act), ctypes.byref(c_lp), 0,
                                    )
                                    if rc2 == 0:
                                        act2 = ACTION_ORDER[int(c_act.value)]
                                        exec_p2.start(act2, s2d, resv_p2.execution_context(act2, s2d))
                                        r2 = resv_p2.update_executor_permission(exec_p2, s2d)
                                        if r2:
                                            exec_p2.interrupt(r2)
                                        cur_raw_p2 = exec_p2.tick(s2d)
                            hk, vk, ak, bk, ck, dk = cur_raw_p2.signature
                            self._opp_bridge.send(horizontal=hk, vertical=vk, buttons=ak | (bk << 1) | (ck << 2) | (dk << 3), enabled=True)

                # --- My AI Inference & Dual-Channel Injection (Supports 1P & 2P, Local & Online!) ---
                input_warn = ""
                wrong_side_hint: int | None = None
                if not my_en or my_cid != 0 or my_mdl is None or hist_my is None:
                    cur_raw_my = RawKeyState()
                    self.kbd.release_all()
                    self._set_p1_bridge_active(False)
                    if eff_side == 1:
                        self._release_p2_bridge_cleanly(force_open=False)
                    if my_en and my_cid != 0:
                        if eff_side == 0 and raw_p2_cid == 0:
                            wrong_side_hint = 1
                            input_warn = f"站位不匹配：当前锁定 1P ({char_label(raw_p1_cid)})，但 2P 才是灵梦！点右侧按钮立刻切到 2P。"
                        elif eff_side == 1 and raw_p1_cid == 0:
                            wrong_side_hint = 0
                            input_warn = f"站位不匹配：当前锁定 2P ({char_label(raw_p2_cid)})，但 1P 才是灵梦！点右侧按钮立刻切到 1P。"
                        else:
                            input_warn = f"我方({my_side_lbl})当前是 {char_label(my_cid)}，当前模型仅支持博丽灵梦 (#0)，AI 已安全待机。"
                else:
                    if s_my.combat_valid:
                        pat_reader = self._live.patterns[eff_side]
                        addr_my = int(payload.combat.players[eff_side].address)
                        s_my = replace(s_my, pattern_locks=pat_reader.read(addr_my, s_my.round))
                        seqs, h_g, g_y, pf = pat_reader.input_phase_data(
                            addr_my, s_my.action, s_my.action_block, s_my.x, s_my.pose, s_my.action_frame,
                            snapshot_pose_frame=s_my.pose_frame,
                        )
                        s_my = replace(s_my, loaded_sequences=seqs, ground_height=h_g, gravity_y=g_y, pose_frame=pf)

                    smd = exec_my.decorate_state(s_my)
                    hist_my.push(smd, payload, cur_opp_cid_my)

                    if exec_my.busy and exec_my.awaiting_activation and exec_my._pending is None:
                        r_int = resv_my.update_executor_permission(exec_my, smd)
                        if r_int:
                            exec_my.interrupt(r_int)

                    cur_raw_my = exec_my.tick(smd)
                    smd = exec_my.decorate_state(smd)
                    if exec_my.record is not None and not exec_my.busy:
                        exec_tot_my += 1
                        res_str = str(exec_my.record.result)
                        if res_str == "SUCCESS":
                            exec_ok_my += 1
                        elif res_str == "TIMEOUT":
                            exec_to_my += 1
                        exec_my.record = None

                    if gate_my.should_request_action(smd, exec_my):
                        skip_m = False
                        if exec_my.busy:
                            exec_my.finish_verification(smd)
                            cur_raw_my = exec_my.output
                            if exec_my.record is not None and not exec_my.busy:
                                exec_tot_my += 1
                                res_str = str(exec_my.record.result)
                                if res_str == "SUCCESS":
                                    exec_ok_my += 1
                                elif res_str == "TIMEOUT":
                                    exec_to_my += 1
                                exec_my.record = None
                            if exec_my.input_recovery_active(smd):
                                cur_raw_my = RawKeyState()
                                skip_m = True
                        if not skip_m:
                            mask_buf[:] = np.asarray(gate_my.mask.values, dtype=bool)
                            ti0 = time.perf_counter()
                            nf, rst_c = hist_my.get_incremental_frames()
                            n_f = len(nf) if nf is not None else 0
                            rc_i = self.infer_dll.soku_infer_step(
                                infer_st_my, my_mdl.w_arr.ctypes.data,
                                nf.ctypes.data if n_f > 0 else 0, n_f, rst_c,
                                mask_buf.ctypes.data, 1 if my_sel == "greedy" else 0, float(my_temp),
                                ctypes.byref(rng_my), ctypes.byref(c_act), ctypes.byref(c_lp), 0,
                            )
                            last_infer_ms_my = (time.perf_counter() - ti0) * 1000.0
                            if rc_i == 0:
                                act = ACTION_ORDER[int(c_act.value)]
                                last_act_my = act.value
                                exec_my.start(act, smd, resv_my.execution_context(act, smd))
                                r_int = resv_my.update_executor_permission(exec_my, smd)
                                if r_int:
                                    exec_my.interrupt(r_int)
                                cur_raw_my = exec_my.tick(smd)

                    # Send action through the chosen channel!
                    if eff_input == "keyboard":
                        self._set_p1_bridge_active(False)
                        if not allow_local_p2_opp:
                            self._release_p2_bridge_cleanly(force_open=False)
                        if game_focused:
                            self.kbd.apply_raw(cur_raw_my)
                            delay_est.record_sent(cur_frame, cur_raw_my)
                        else:
                            self.kbd.release_all()
                            delay_est.reset_edges()
                            input_warn = "联机/键盘注入模式需要游戏窗口在前台（切回 th123.exe 立刻出招，失焦已自动松键防误触）"
                    else:
                        self.kbd.release_all()
                        if eff_side == 0:
                            self._live.send_p1_bridge(cur_raw_my)
                        else:
                            # Local 2P via OpponentBridge (leaves 1P keyboard 100% free for human!)
                            self._set_p1_bridge_active(False)
                            if self._opp_bridge is None:
                                self._opp_bridge = OpponentBridge(self._game_pid)
                            hk, vk, ak, bk, ck, dk = cur_raw_my.signature
                            self._opp_bridge.send(horizontal=hk, vertical=vk, buttons=ak | (bk << 1) | (ck << 2) | (dk << 3), enabled=True)

                with self._lock:
                    self.telemetry.update({
                        "game_focused": game_focused,
                        "f10_paused": f10_p,
                        "in_battle": True,
                        "scene": scene_id,
                        "battle_mode": bmode,
                        "battle_mode_name": bmode_name,
                        "is_netplay": is_netplay,
                        "effective_side": eff_side,
                        "effective_side_note": side_note,
                        "effective_input": eff_input,
                        "round": int(s_my.round) + 1,
                        "frame": cur_frame,
                        "p1_hp": int(payload.left.hp),
                        "p2_hp": int(payload.right.hp),
                        "p1_score": int(payload.left.score),
                        "p2_score": int(payload.right.score),
                        "p1_char_id": raw_p1_cid,
                        "p1_char_label": char_label(raw_p1_cid),
                        "p2_char_id": raw_p2_cid,
                        "p2_char_label": char_label(raw_p2_cid),
                        "opp_side_label": opp_side_lbl,
                        "opp_mem_char_label": char_label(opp_cid),
                        "film_input_id": cur_opp_cid_my,
                        "film_input_label": char_label(cur_opp_cid_my),
                        "film_source_note": film_note,
                        "my_action": last_act_my if my_en else "PAUSED",
                        "my_infer_ms": round(last_infer_ms_my, 2),
                        "my_exec_ok": exec_ok_my,
                        "my_exec_tot": exec_tot_my,
                        "my_exec_timeouts": exec_to_my,
                        "open_loop_active": exec_my_open_loop,
                        "exec_mode_label": "联机前馈 Open-Loop" if exec_my_open_loop else "本地闭环 Buffered",
                        "est_delay_frames": round(delay_est.estimated_delay, 1) if delay_est.sample_count > 0 else None,
                        "est_delay_samples": delay_est.sample_count,
                        "tcn_ring_len": int(hist_my.ring_len) if hist_my is not None else 0,
                        "frame_gaps": frame_gaps,
                        "unseen_fallback": (mapped_opp_cid == UNKNOWN_CHAR_ID and mapper.force_id != UNKNOWN_CHAR_ID),
                        "bridge_status": (
                            f"PID={self._game_pid} · 我方({my_side_lbl})非灵梦待机"
                            if my_cid != 0
                            else (f"PID={self._game_pid} · {bmode_name} · 我方{my_side_lbl}接管中" if my_en else f"PID={self._game_pid} · AI已暂停")
                        ),
                        "p2_active_desc": self._describe_opp(is_netplay, eff_side, p2_en, p2_mode),
                        "p2_warning": p2_warn,
                        "input_warning": input_warn,
                        "wrong_side_hint": wrong_side_hint,
                    })
              except Exception:
                err = traceback.format_exc()
                now_e = time.monotonic()
                if now_e - last_err_log_t > 2.0:
                    last_err_log_t = now_e
                    self._log("err", f"单帧异常已自动恢复（引擎保持运行）:\n{err}")
                    with self._lock:
                        self.telemetry["last_error"] = err
                time.sleep(0.05)
        finally:
            self._disconnect_game("引擎退出")
            try:
                self.infer_dll.soku_infer_destroy_state(infer_st_my)
                self.infer_dll.soku_infer_destroy_state(infer_st_p2)
            except Exception:
                pass
            if self._gate_ev:
                self._k32.CloseHandle(self._gate_ev)

    def _describe_opp(self, is_netplay: bool, eff_side: int | None, p2_en: bool, mode: str) -> str:
        if is_netplay:
            return "联机远端对手（本地神AI已停用）"
        if eff_side == 1:
            return "本地 1P 人类手操（我方 AI 接管 2P）"
        if not p2_en:
            return "已关闭（不加载神AI · 2P 手操 / CPU / 联机自由）"
        if mode == "godai_auto":
            if self._running_ai_script:
                return f"自动神AI · {Path(self._running_ai_script).name}"
            return "自动跟随满血超反应神AI（进战自动挂载）"
        if mode == "godai_manual":
            return f"指定神AI · {Path(self.p2_manual_script).name}"
        if mode == "neural":
            return f"2P 神经网络 · {self.p2_model.filename if self.p2_model else '未加载'}"
        return mode

    def shutdown(self):
        self._stop_ev.set()
        self._thread.join(timeout=3.0)


def make_handler(engine: LiveBattleEngine):
    class PanelHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj: dict, status: int = 200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                if not HTML_PATH.exists():
                    self.send_error(404, "Missing soku_web_panel.html")
                    return
                body = HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/state":
                self._send_json(engine.get_state_snapshot())
                return
            if path == "/api/catalog":
                chars = [{"id": cid, "en": en, "zh": zh, "label": char_label(cid)} for cid, (en, zh) in sorted(CANONICAL_CHARS.items())]
                self._send_json({
                    "models": scan_models(),
                    "scripts": scan_godai_scripts(),
                    "chars": chars,
                    "default_game_exe": str(DEFAULT_GAME_EXE),
                })
                return
            self.send_error(404)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                data = self._read_json()
                if path == "/api/p1/model":
                    res = engine.load_my_model(data["path"])
                    self._send_json({"ok": True, **res})
                    return
                if path == "/api/p1/config":
                    engine.update_my_config(data)
                    self._send_json({"ok": True})
                    return
                if path == "/api/p1/read_keys":
                    res = engine.read_keys_from_game(int(data.get("profile_slot", 0)))
                    self._send_json({"ok": True, **res})
                    return
                if path == "/api/p2/config":
                    engine.update_p2_config(data)
                    self._send_json({"ok": True})
                    return
                if path == "/api/p2/restart":
                    engine.request_p2_restart()
                    self._send_json({"ok": True})
                    return
                if path == "/api/game/launch":
                    res = engine.launch_game()
                    self._send_json({"ok": True, **res})
                    return
                if path == "/api/game/focus":
                    res = engine.focus_game_window()
                    self._send_json({"ok": True, **res})
                    return
                if path == "/api/game/attach":
                    res = engine.request_attach_pid(int(data.get("pid", 0)))
                    self._send_json({"ok": True, **res})
                    return
                if path == "/api/game/processes":
                    self._send_json({"ok": True, "processes": scan_visible_th123_processes()})
                    return
                self.send_error(404)
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=400)

    return PanelHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description="Soku AI Local Web Control Panel")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=12380)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    engine = LiveBattleEngine()
    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print("=" * 72, flush=True)
    print(f"  非想天则 Soku AI 本地网页控制台已启动: {url}", flush=True)
    print("  特性: 联机自动识别 1P 主机 / 2P 客机 + 免重启热切模型 + 20 角色自动神 AI", flush=True)
    print("  退出: 本窗口按 Ctrl+C 即可安全释放按键并关闭控制台", flush=True)
    print("=" * 72, flush=True)

    if args.open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[EXIT] 正在安全停止控制台并释放所有按键与桥接通道...", flush=True)
    finally:
        server.shutdown()
        engine.shutdown()
        print("[DONE] 已安全退出。", flush=True)


if __name__ == "__main__":
    main()
