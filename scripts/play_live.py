"""
Layer 4: Live 60fps `th123.exe` (`soku_bridge.dll`) Game Client for `SuikaPolicyVNext`.

Connects `LiveFeatureBuilderVNext` (Layer 1A) + `LiveAgentSession` (Layer 3) to `soku_bridge.dll`
over TCP `127.0.0.1:17023` (`ext=1`), supporting both:
  1. Local `[VS PLAYER]` sparring (default `side=1` -> Human 1P vs Suika V-Next 2P, `K=0`, 0 input lag)
  2. Online `giuroll` Netplay (`scene_id in {13, 14}` with `SideEcho`, `match_state==4` stall immunity,
     confirmed opponent snapshots, and dynamic `K = local_delay` in-flight action compensation).

Guarantees:
  - Pre-warms ROCm/CUDA & CPU kernels before opening the bridge socket (`0.0 ms` Round-1 Frame-1 stutter).
  - Runs `LiveAgentSession.step_frame` on 100% of simulated 60fps frames (busy macro frames AND decision frames).
  - Enforces two-level reset hierarchy:
      * `session.reset_round()` between Round 1 -> Round 2 -> Round 3 (preserves `RG-LRU` opponent memory!).
      * `session.reset_match()` on new BO3 / rematch (`0-0`) / opponent character switch.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import errno
import gc
import os
import subprocess
import select
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from suika_vnext.config import ID_TO_CHAR, SUIKA_CHAR_ID, SuikaVNextConfig
from suika_vnext.data.live_features import LiveFeatureBuilderVNext, VNEXT_NET_LAG_CAP
from suika_vnext.data.types import ensure_soku_ref_path
from suika_vnext.model import SuikaPolicyVNext
from suika_vnext.fast_infer import VNextFastInferLib, is_cfg_compatible_with_fast_infer
from suika_vnext.live_catalog import (
    CHAMPION, LEAGUE, BC, bridge_report, champion_label, check_bridge_dir,
    model_kind, model_listing, resolve_model, bridge_game_dir, giuroll_delay,
)
from suika_vnext.session import LIVE_INPUT_KEYS, CppLiveAgentSession, LiveAgentSession
from suika_vnext.training.checkpoint import load_bc_checkpoint

DEFAULT_LEAGUE_CHAMPION = PROJECT_ROOT / LEAGUE / CHAMPION


def resolve_default_checkpoint(project_root: Path = PROJECT_ROOT) -> Path:
    return resolve_model("champion", project_root)


DEFAULT_CHECKPOINT = resolve_default_checkpoint()
CHAR_NAMES = ("灵梦", "魔理沙", "咲夜", "爱丽丝", "帕秋莉", "妖梦", "蕾米莉亚", "幽幽子", "紫", "萃香",
              "铃仙", "文", "小町", "衣玖", "天子", "早苗", "琪露诺", "美铃", "空", "诹访子")


def _character_name(raw_id: int) -> str:
    return CHAR_NAMES[raw_id] if 0 <= raw_id < len(CHAR_NAMES) else "未知"


def _report_match(scene, side, raw, k_eff, k_source, echo_lag, net_status=""):
    # 这里保留桥接层原值，不能用模型的 unknown 编号覆盖观战诊断信息。
    me, opp = raw[side], raw[1-side]
    print(f"[LIVE_STATE] stage=in_match seat=P{side+1} me_id={me} me_name={_character_name(me)} "
          f"opp_id={opp} opp_name={_character_name(opp)} raw_p1={raw[0]} raw_p2={raw[1]} scene={scene} "
          f"k_eff={k_eff} k_source={k_source}" + (f" echo_lag={echo_lag}" if echo_lag is not None else "") + net_status,
          flush=True)


def _resolve_k(network_scene, ext, fallback, configured):
    if not network_scene:
        return 0, "local"
    actual = getattr(getattr(ext, "net", None), "local_delay", None)
    for value, source in ((actual, "ext_net"), (fallback, "cli"), (configured, "ini")):
        if value is not None:
            return max(0, min(4, int(value))), source
    return 2, "default"


def _raise_priority():
    if os.name == "nt":
        try:
            import ctypes
            kernel = ctypes.windll.kernel32
            if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), subprocess.ABOVE_NORMAL_PRIORITY_CLASS):
                print("[实机] 无法提高进程优先级，继续使用原优先级。", flush=True)
        except (OSError, AttributeError):
            pass


@contextlib.contextmanager
def _match_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()
        gc.collect()


@dataclasses.dataclass
class _BattleClock:
    """seq 标记桥接包，游戏时钟仅作诊断。暂停、淡入、KO 不计入战斗帧率。"""
    phase: str = "lobby"
    last_wall: float | None = None
    active_seconds: float = 0.
    intervals: int = 0
    active_frames: int = 0
    duplicates: int = 0
    stalls: int = 0
    pauses: int = 0
    pause_seconds: float = 0.
    gaps: int = 0
    same_time: int = 0
    rewinds: int = 0
    late: int = 0
    net_frames: int = 0
    confirmed: int = 0
    rb_total: int = 0
    rb_max: int = 0
    rb_unlocks: int = 0
    clamp_stall: int = 0
    rb_misses: int = 0
    stall_ticks: int = 0
    wall_stalls: int = 0

    def observe_net(self, net, view, reaction_frames=0):
        self.net_frames += 1
        self.confirmed += int(view is not None)
        self.clamp_stall += int(view is not None and (view["raw_lag"] > max(VNEXT_NET_LAG_CAP, reaction_frames)
            or view.get("network_lag", 0) > VNEXT_NET_LAG_CAP))
        self.rb_total += int(getattr(net, "rollbacks", 0))
        self.rb_max = max(self.rb_max, int(getattr(net, "rollback_depth", 0)))
        self.stall_ticks += int(getattr(net, "stall_ticks", 0))


    def advance(self, frame, prev, now, cur_time, prev_time):
        same_scene = prev is not None and frame.scene_id == prev.scene_id
        if _net_stall_tick(frame):
            self.stalls += 1
            self.phase = "stall"
            return "skip"
        if same_scene and frame.seq == prev.seq:
            self.duplicates += 1
            return "skip"
        gap = same_scene and ((int(prev.seq) + 1) & 0xffffffff) != int(frame.seq)
        if gap:
            self.gaps += 1
        if same_scene and cur_time is not None and prev_time is not None:
            self.same_time += int(cur_time == prev_time)
            self.rewinds += int(cur_time < prev_time)
        dt = now - self.last_wall if self.last_wall is not None else 0.
        paused = dt > .5
        # 桥接静默但模拟时钟未跳跃时，保持原有段和记忆，只剔除这段墙钟时间。
        if (paused and same_scene and frame.scene_id in (13,14) and prev_time is not None
                and cur_time is not None and 0 <= cur_time-prev_time <= 1):
            self.wall_stalls += 1
        elif paused and self.phase == "battle" and int(frame.match_state) == 2:
            self.pauses += 1
            self.pause_seconds += dt
        state = int(frame.match_state)
        phase = "opening" if state < 2 else "battle" if state == 2 else "ko"
        if phase == "battle":
            self.active_frames += 1
            if self.phase == "battle" and same_scene and not gap and not paused and dt > 0:
                self.active_seconds += dt
                self.intervals += 1
        self.phase, self.last_wall = phase, now
        return "gap" if gap else "advance"

    @property
    def hz(self):
        return self.intervals / self.active_seconds if self.active_seconds else 0.

    def summary(self):
        net = (f"，确认帧={self.confirmed}/{self.net_frames} ({self.confirmed/self.net_frames:.1%})，"
               f"回滚={self.rb_total} 次，最深={self.rb_max}f，回滚解宏={self.rb_unlocks}，"
               f"clamp_stall={self.clamp_stall}，缓存不足={self.rb_misses}，"
               f"网络停顿={self.stall_ticks} ticks，长停顿={self.wall_stalls}" if self.net_frames else "")
        return (f"有效战斗={self.active_frames} 帧，超 16.67ms={self.late}，停顿包={self.stalls}，"
                f"收包暂停={self.pauses} 次/{self.pause_seconds:.2f}s，重复包={self.duplicates}，"
                f"跳号={self.gaps}，同时间={self.same_time}，时间回退={self.rewinds}{net}")


class _InterruptibleReader:
    """Allow clean Ctrl+C handling on Windows while waiting in menus / character select."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.frame_start: float | None = None

    def recv(self, size: int) -> bytes:
        while not select.select([self.sock], [], [], 0.25)[0]:
            pass
        # 首批数据可读到按键发出，涵盖解包与特征构建，剔除等下一帧的时间。
        if self.frame_start is None:
            self.frame_start = time.perf_counter()
        return self.sock.recv(size)


def _terminal(f: Any) -> bool:
    return max(int(f.p1_wins), int(f.p2_wins)) >= 2


def _controllable_frame(f: Any) -> bool:
    return int(f.sub_mode) != 2 and int(f.scene_id) != 15


def _net_stall_tick(f: Any) -> bool:
    return int(f.scene_id) in (13, 14) and int(f.match_state) == 4


def _effective_side(f: Any, default_side: int) -> int:
    if int(f.scene_id) == 13:
        return 0
    if int(f.scene_id) == 14:
        return 1
    return int(default_side)


def _reaction_view(f, side, old):
    # Delay 的普通视角会用实时血量覆盖对手，反射判断必须重新匹配同一历史帧。
    players = list(f.players)
    objects = tuple(o for o in f.objects if o.owner == side)
    if old is None:
        players[1-side] = type(players[1-side])(face=0, hp=0, spirit=0)
    else:
        players[1-side] = dataclasses.replace(old.players[1-side], kx=0, ky=0, buttons=0, flight=0, sub=0)
        objects += tuple(o for o in old.objects if o.owner != side)
    return dataclasses.replace(f, players=tuple(players), objects=objects)


def _confirmed_view(f: Any, side: int, old: Any) -> Any:
    p = list(f.players)
    p[1 - side] = dataclasses.replace(
        old.players[1 - side],
        hp=f.players[1 - side].hp,
        spirit=f.players[1 - side].spirit,
        cards=(65535,) * 5,
        kx=0,
        ky=0,
        buttons=0,
        flight=0,
        sub=0,
    )
    objects = tuple(o for o in f.objects if o.owner == side) + tuple(o for o in old.objects if o.owner != side)
    return dataclasses.replace(f, players=tuple(p), objects=objects)


class _SideEcho:
    """Detect which fighter seat our inputs actually drive in giuroll lobby/relay netplay."""

    WINDOW = 90
    LAGS = range(1, 10)
    EVERY = 15

    def __init__(self) -> None:
        self.sent: collections.deque[tuple[int, int, int]] = collections.deque(maxlen=self.WINDOW)
        self.seen: collections.deque[tuple[tuple[int, int, int], ...]] = collections.deque(maxlen=self.WINDOW)
        self.t = 0
        self.lag: int | None = None

    def push(self, sent_cmd: tuple[int, int, int]) -> None:
        self.sent.append((int(sent_cmd[0]), int(sent_cmd[1]), int(sent_cmd[2])))

    def feed(self, f: Any) -> int | None:
        self.seen.append(tuple((int(p.kx), int(p.ky), int(p.buttons)) for p in f.players))
        self.t += 1
        if self.t % self.EVERY or len(self.seen) < self.WINDOW or len(self.sent) < self.WINDOW:
            return None
        self.lag = None
        sent_l, seen_l = list(self.sent), list(self.seen)
        if sum(v != (0, 0, 0) for v in sent_l) < 20 or sum(a != b for a, b in zip(sent_l, sent_l[1:])) < 4:
            return None
        scores = [[], []]
        for lag in self.LAGS:
            for s in (0, 1):
                hits = sum(seen_l[k][s] == sent_l[k + 1 - lag] for k in range(lag - 1, self.WINDOW))
                scores[s].append(hits / (self.WINDOW + 1 - lag))
        best = [max(row) for row in scores]
        lead = 0 if best[0] >= best[1] else 1
        if best[lead] < 0.85 or best[lead] - best[1 - lead] < 0.30:
            return None
        # 两个延迟候选难以区分时，只纠正席位，不显示伪精确的帧数。
        if best[lead] - sorted(scores[lead])[-2] >= .05:
            self.lag = self.LAGS[scores[lead].index(best[lead])]
        return lead


def prewarm_session(session: LiveAgentSession | CppLiveAgentSession, cfg: SuikaVNextConfig) -> float:
    """在连接前预热，原生路径不消耗正式对局的采样随机数。"""
    t0 = time.perf_counter()
    g = cfg.group_dims
    dummy: dict[str, Any] = {
        "self": np.zeros((1, g["self"]), dtype=np.float32),
        "opp": np.zeros((1, g["opp"]), dtype=np.float32),
        "rel": np.zeros((1, g["rel"]), dtype=np.float32),
        "card": np.zeros((1, g["card"]), dtype=np.float32),
        "weather": np.zeros((1, g["weather"]), dtype=np.float32),
        "ids": np.array([[1, 1, SUIKA_CHAR_ID + 1, 1]], dtype=np.int64),
        "card_idx": np.zeros((1, 10), dtype=np.int64),
        "weather_ids": np.array([[22, 22]], dtype=np.int64),
        "obj_e": np.zeros((1, 24, g["obj"]), dtype=np.float32),
        "obj_e_act": np.zeros((1, 24), dtype=np.int64),
        "obj_e_mask": np.zeros((1, 24), dtype=np.bool_),
        "obj_b": np.zeros((1, 24, g["obj"]), dtype=np.float32),
        "obj_b_act": np.zeros((1, 24), dtype=np.int64),
        "obj_b_mask": np.zeros((1, 24), dtype=np.bool_),
        "extra": np.zeros((1, cfg.extra_dim), dtype=np.float32),
    }
    dummy["obj_e_mask"][0, 0] = True
    dummy["obj_b_mask"][0, 0] = True
    assert tuple(dummy.keys()) == LIVE_INPUT_KEYS
    if isinstance(session, CppLiveAgentSession):
        greedy = session.greedy
        try:
            session.greedy = True
            for _ in range(5):
                session.step_frame(dummy)
        finally:
            session.greedy = greedy
    else:
        session.enable_jit(dummy)
        for _ in range(5):
            session.step_frame(dummy)
        if session.device.type == "cuda":
            torch.cuda.synchronize(session.device)
    session.reset_match()
    return (time.perf_counter() - t0) * 1000.0


def _rewind_delay(delay, stamp, wire_seq):
    """同步回退猜测视角。Delay 校验连续包号，重排本地历史副本，不改真实发送序号。"""
    frames = delay.history
    exts = getattr(delay, "ext_history", None)
    if exts is None:
        frames.clear()
        return
    while exts and getattr(exts[-1], "time", stamp) >= stamp:
        frames.pop()
        exts.pop()
    for i, frame in enumerate(frames):
        frames[i] = dataclasses.replace(frame, seq=wire_seq-len(frames)+i)


def _rewind_netplay(ring, session, builder, delay, stamp, last, depth, replace,
                    prev_view, frame, side, clock):
    if last is None:
        return
    if replace or stamp <= last:
        # 缓存记录的是执行该帧前的状态，同帧重复重算也只能消费一次在途输入。
        key = next((k for k in ring if k >= stamp), None)
        if key is not None:
            if stamp < next(iter(ring)):
                clock.rb_misses += 1
            session.restore_state(ring[key])
        while ring and next(reversed(ring)) > stamp:
            ring.popitem(last=True)
        builder.rewind_to(stamp)
        _rewind_delay(delay, stamp, int(frame.seq))
    elif depth:
        # 对端纠正了预测，但本机已实际发出的命令无法撤回。
        key = next((k for k in reversed(ring) if k <= stamp-depth), None)
        if key is None:
            clock.rb_misses += 1
            key = next(iter(ring), None)
        if key is not None:
            session.restore_temporal_state(ring[key])
        if session.reconcile_silent_hold(prev_view, frame, side):
            clock.rb_unlocks += 1


class SuikaVNextLiveClient:
    """Persistent 60fps TCP bridge agent driving `SuikaPolicyVNext` via `LiveAgentSession`."""

    def __init__(
        self,
        session: LiveAgentSession | CppLiveAgentSession,
        *,
        port: int = 17023,
        loop: bool = True,
        ckpt_label: str = "",
        mode: str = "local",
        side: int = 1,
        netplay_k_fallback: int | None = None,
        reaction_frames: int = 0,
        game_dir: Path | None = None,
    ) -> None:
        self.mode = mode
        self.side = side
        if type(reaction_frames) is not int or not 0 <= reaction_frames <= 30:
            raise ValueError("反应帧须为 0 到 30 的整数")
        self.reaction_frames = reaction_frames
        self.k_fallback = netplay_k_fallback
        self.game_dir = game_dir
        self.configured_k = None
        ensure_soku_ref_path()
        from soku_ai import protocol as w

        self.w = w
        self.session = session
        self.port = int(port)
        self.loop = bool(loop)
        self.ckpt_label = ckpt_label
        self.live_fb = LiveFeatureBuilderVNext(max_lag=max(24, reaction_frames+4))
        self.net_side: dict[int, int] = {}
        self.cur_ext: Any = None
        self.confirmed = (w.ConfirmedHistory(maxlen=max(64, reaction_frames+48)) if reaction_frames else w.ConfirmedHistory()) if hasattr(w, "ConfirmedHistory") else None
        self._last_wait_msg: str | None = None

    def _load_netplay_settings(self):
        # 查询端口归属可能较慢，不能阻塞握手；重连后丢弃前一次查询结果。
        token = self._lookup_token = object()
        self.configured_k = giuroll_delay(getattr(self, "game_dir", None))

        def lookup():
            directory = bridge_game_dir(self.port)
            if directory is not None:
                delay = giuroll_delay(directory)
                if self._lookup_token is token:
                    self.configured_k = delay

        threading.Thread(target=lookup, daemon=True, name="giuroll-config").start()

    def _read_frame(self, reader: Any) -> Any:
        from suika_vnext.data.wire_ext import frame_ext_vnext
        reader.frame_start = None
        f, self.cur_ext = frame_ext_vnext(reader, history=self.confirmed)
        return f

    def _netplay_confirmed_view(self, last_time: int | None, seg_start: int | None, *, clamp_stall: bool = True) -> dict[str, Any] | None:
        e, hist = self.cur_ext, self.confirmed
        if e is None or getattr(e, "net", None) is None or hist is None or hist.confirmed is None:
            return None
        if hasattr(e, "flags") and not e.flags & 0x04:
            return None
        F = int(e.time)
        reaction = getattr(self, "reaction_frames", 0)
        network_lag = F - int(hist.confirmed)
        L = max(network_lag, 2, reaction)
        snap = hist.get(F - L) or hist.at_most(F - L)
        if snap is None or (seg_start is not None and snap.frame < seg_start):
            return None
        raw_lag = F - int(snap.frame)
        if not clamp_stall and (network_lag > VNEXT_NET_LAG_CAP or raw_lag > max(VNEXT_NET_LAG_CAP, reaction)):
            return None
        opp_snap = (snap.state, None if snap.truncated else snap.ext)
        prev = hist.get(int(snap.frame) - 1)
        opp_prev = prev.state if prev is not None and (seg_start is None or prev.frame >= seg_start) else None
        return {
            "opp_snapshot": opp_snap,
            "lag": min(raw_lag, VNEXT_NET_LAG_CAP),
            "raw_lag": raw_lag,
            "network_lag": network_lag,
            "rb_depth": int(getattr(e.net, "rollback_depth", 0)),
            "rollbacks": int(getattr(e.net, "rollbacks", 0)),
            "spec_frames": int(getattr(e.net, "spec_frames", 0)),
            "giuroll_flags": int(getattr(e.net, "giuroll", 0)),
            "k": int(e.net.local_delay),
            "replace": (last_time == F),
            "opp_prev": opp_prev,
        }

    def play_connection(self, sock: socket.socket) -> None:
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[V-Next] 已连接游戏桥接端口 127.0.0.1:{self.port}，等待进入对战...", flush=True)
        # 大厅里 TCP 已连通，桥接要等到进局才会发送 HELLO。
        self._last_wait_msg = None
        print(f"[LIVE_STATE] stage=connected port={self.port}", flush=True)
        if self.mode == "netplay" and getattr(self, "k_fallback", None) is None:
            self._load_netplay_settings()
        self.net_side = {}
        if getattr(self, "confirmed", None) is not None:
            self.confirmed.clear()
        reader = _InterruptibleReader(sock)
        mode, bridge_side = self.w.handshake(reader, True)
        if mode not in (1, 2, 3):
            raise RuntimeError(f"桥接拒绝控制 (mode={mode})，请检查 mode=agent_control 及网战 allow_netplay=1")
        if self.mode == "local" and bridge_side != self.side:
            raise RuntimeError(f"客户端控制 P{bridge_side+1}，请求 P{self.side+1}，请调整 --side 或重启游戏。")
        if mode == 2:
            sock.sendall(self.w.packet(4, 0, b"\x01"))

        f = self._read_frame(reader)
        while True:
            if not (self.loop and (_terminal(f) or not _controllable_frame(f))):
                self.play_match(sock, reader, mode, bridge_side, f)
            if not self.loop or mode != 1:
                return
            f = self._read_frame(reader)
            while _terminal(f) or not _controllable_frame(f):
                f = self._read_frame(reader)

    @_match_gc()
    def play_match(self, sock: socket.socket, reader: Any, mode: int, default_side: int, f: Any) -> None:
        from soku_ai.env import Delay, is_true_round_start

        prev: Any = None
        prev_side: int | None = None
        prev_opp_char: int | None = None
        prev_time: int | None = None
        last_ext_time: int | None = None
        seg_start: int | None = None
        delay: Any = None
        sent: tuple[int, int, int] = (0, 0, 0)
        echo = _SideEcho()
        verified_side = None
        last_report = None

        t_frames = 0
        match_resets = 0
        round_resets = 0
        step_ms_window: list[float] = []
        infer_ms_window: list[float] = []
        net_metadata_warning = False
        clock = _BattleClock()
        last_round_score = 0
        rb_ring = collections.OrderedDict()
        prev_iview = None
        last_net_report = None
        last_net_tick = -120
        reaction = getattr(self, "reaction_frames", 0)
        reported_rollback = False

        while not _terminal(f):
            if not _controllable_frame(f):
                if self.loop and mode == 1:
                    break
                prev, prev_time = None, None
                f = self._read_frame(reader)
                continue

            scene = int(f.scene_id)
            network_scene = scene in (13, 14)
            if network_scene != (self.mode == "netplay"):
                raise RuntimeError("对局场景与 --mode 不符，已停止发送输入，请选择正确的开战模式")
            now = reader.frame_start if isinstance(reader, _InterruptibleReader) else None
            if now is None:
                now = time.perf_counter()
            cur_time = int(self.cur_ext.time) if self.cur_ext is not None else None
            progress = clock.advance(f, prev, now, cur_time, prev_time)
            if progress == "skip":
                sock.sendall(self.w.packet(3, f.seq, self.w.INPUT.pack(*sent)))
                f = self._read_frame(reader)
                continue
            raw = (int(f.players[0].character), int(f.players[1].character))
            cur_side = _effective_side(f, default_side)
            if network_scene:
                if last_report is not None and (last_report[0] != scene or progress == "gap"):
                    echo = _SideEcho()
                    if last_report[0] != scene or int(f.match_state) == 0:
                        verified_side = None
                # 先用唯一萃香定位，可靠的实际按键回读在本场内始终优先。
                if verified_side is not None:
                    cur_side = verified_side
                elif reaction and prev_side is not None and last_report and last_report[0] == scene and progress != "gap":
                    cur_side = prev_side
                elif raw.count(SUIKA_CHAR_ID) == 1:
                    cur_side = raw.index(SUIKA_CHAR_ID)
                else:
                    cur_side = self.net_side.get(scene, cur_side)
                driven = echo.feed(f)
                if driven is not None:
                    if driven != cur_side:
                        print(f"[V-Next] 自动修正网战席位 -> P{driven + 1}", flush=True)
                        echo = _SideEcho()
                    self.net_side[scene] = verified_side = cur_side = driven

            k_eff, k_source = _resolve_k(network_scene, self.cur_ext, getattr(self, "k_fallback", None),
                                         getattr(self, "configured_k", None))
            echo_lag = echo.lag if network_scene and isinstance(echo.lag, int) else None
            me_p = f.players[cur_side]
            opp_p = f.players[1 - cur_side]
            cur_opp_char = int(opp_p.character)

            side_changed = prev_side is not None and cur_side != prev_side
            scene_changed = prev is not None and int(prev.scene_id) != int(f.scene_id)
            opp_changed = not reaction and prev_opp_char is not None and cur_opp_char != prev_opp_char

            wins_now = int(f.p1_wins) + int(f.p2_wins)
            wins_prev = (int(prev.p1_wins) + int(prev.p2_wins)) if prev is not None else 0
            rematch = wins_now == 0 and (wins_prev > 0 or (
                progress == "gap" and (int(f.match_state) == 0 or
                (prev_time is not None and cur_time is not None and cur_time < prev_time))))
            is_new_match = prev is None or side_changed or scene_changed or opp_changed or rematch
            started = not is_new_match and is_true_round_start(prev, f)
            # 首局淡入结束仍按训练约定清局部缓存，但只有比分推进才计作下一局。
            next_round = (not is_new_match and wins_now > last_round_score
                          and int(f.match_state) in (1, 2))
            segment = is_new_match or started or next_round or progress == "gap"
            wire_seq = int(f.seq)
            if segment:
                rb_ring.clear()
                prev_iview = None
                if network_scene and self.confirmed is not None:
                    # 当前包已经由 _read_frame 入库，切段后只允许该包及本段后续快照。
                    self.confirmed.clear()
                    if self.cur_ext is not None:
                        self.confirmed.push(self.cur_ext)
                delay = Delay(max(4, reaction), cur_side, min_delay=max(2, reaction))
                last_ext_time = None
                seg_start = cur_time
                if is_new_match:
                    self.session.reset_match()
                    self.live_fb.reset()
                    last_round_score = wins_now
                    match_resets += 1
                    me_name = ID_TO_CHAR.get(int(me_p.character), f"char_{me_p.character}")
                    opp_name = ID_TO_CHAR.get(cur_opp_char, f"char_{cur_opp_char}")
                    print(
                        f"\n[新对局开始] AI 控制 P{cur_side + 1} ({me_name}) vs 对手 P{2 - cur_side} ({opp_name}) | "
                        f"模型={self.ckpt_label} | dirT={self.session.temperature:.2f} btnT={(self.session.btn_temp or self.session.temperature):.2f} "
                        f"intT={self.session.intent_temp:.2f}", flush=True)
                else:
                    self.session.reset_round()
                    self.live_fb.new_segment()
                    if next_round:
                        last_round_score = wins_now
                        round_resets += 1
                        print(f"[下一小局 R{wins_now + 1}] 比分 {int(f.p1_wins)}:{int(f.p2_wins)} | "
                              f"保留对手记忆 (||h||={self.session.rglru_norm():.2f})", flush=True)
                if progress == "gap":
                    print(f"[帧序号跳变] {prev.seq} → {wire_seq}，重新建立观测历史", flush=True)
            assert delay is not None
            nv = self._netplay_confirmed_view(last_ext_time, seg_start) if network_scene else None
            net = getattr(self.cur_ext, "net", None)
            status = ""
            # 只有 local_delay 的老适配器不提供可回放的时钟，保留其逐包推进语义。
            can_rewind = network_scene and (self.confirmed is not None or hasattr(net, "rollback_depth"))
            if network_scene:
                clock.observe_net(net, nv, reaction)
                if can_rewind and cur_time is not None:
                    _rewind_netplay(rb_ring, self.session, self.live_fb, delay, cur_time, last_ext_time,
                                    int(getattr(net, "rollback_depth", 0)), bool(nv and nv["replace"]),
                                    prev_iview, f, cur_side, clock)
                if can_rewind:
                    status = f" confirmed={int(nv is not None)}"
                    if nv is not None:
                        status += f" net_lag={nv['raw_lag']}"
                    status += f" rb_total={clock.rb_total} rb_max={clock.rb_max}"

            report = (scene, cur_side, raw, k_eff, k_source, echo_lag)
            # 席位和 K 立即上报。仅网络遥测变化时合并刷新，首次拿到确认帧立即显示。
            net_changed = (status != last_net_report and
                           (t_frames-last_net_tick >= 15 or
                            (clock.rb_total > 0 and not reported_rollback) or
                            (nv is not None and clock.confirmed == 1)))
            if report != last_report or net_changed:
                if last_report is not None and raw != last_report[2]:
                    old = last_report[2]
                    print(f"[角色 ID 变化] 帧 {f.seq}，1P {old[0]} → {raw[0]}，2P {old[1]} → {raw[1]}", flush=True)
                _report_match(*report, net_status=status + (f" reaction={reaction}" if reaction else ""))
                if network_scene and report != last_report:
                    measured = f"，按键回读 {echo_lag} 帧" if echo_lag is not None else ""
                    print(f"[网战] K={k_eff}，来源 {k_source}{measured}", flush=True)
                last_report, last_net_report, last_net_tick = report, status, t_frames
                reported_rollback = clock.rb_total > 0

            view = delay.push(f, self.cur_ext)
            self.live_fb.push(f, self.cur_ext)
            if reaction:
                # 两条路径共用一次选帧，确认延迟和反应帧只取较大值。
                lag = nv["raw_lag"] if nv else int(delay.lag)
                old = nv["opp_snapshot"][0] if nv else (
                    delay.history[-1-lag] if len(delay.history) > lag else None)
                x_step = self.live_fb.features(
                    cur_side, lag=lag, feature_lag=min(lag,VNEXT_NET_LAG_CAP),
                    strict_opp_delay=True, ready_override=old is not None,
                    K=k_eff, pend_world=self.session.inflight_pend_world(k_eff)[0] if k_eff else None,
                    opp_snapshot=nv["opp_snapshot"] if nv else None,
                    opp_prev_frame=nv["opp_prev"] if nv else None)
                iview = _reaction_view(f, cur_side, old)
            elif nv is not None:
                pend_w = self.session.inflight_pend_world(k_eff)[0]
                x_step = self.live_fb.features(
                    cur_side,
                    lag=int(nv["lag"]),
                    K=k_eff,
                    pend_world=pend_w,
                    opp_snapshot=nv["opp_snapshot"],
                    opp_prev_frame=nv["opp_prev"],
                )
                iview = _confirmed_view(f, cur_side, nv["opp_snapshot"][0])
            else:
                if network_scene and not net_metadata_warning:
                    print("[网战] 暂无可用确认帧，使用延迟观测。", flush=True)
                    net_metadata_warning = True
                x_step = self.live_fb.features(
                    cur_side, lag=int(delay.lag), ready_override=(len(delay.history) > delay.lag),
                    K=k_eff, pend_world=self.session.inflight_pend_world(k_eff)[0] if k_eff else None,
                )
                iview = view

            if can_rewind and cur_time is not None:
                rb_ring[cur_time] = self.session.clone_state()
                rb_ring.move_to_end(cur_time)
                while len(rb_ring) > 16:
                    rb_ring.popitem(last=False)
            last_ext_time = cur_time
            prev_iview = iview

            infer_start = time.perf_counter()
            tick = self.session.step_frame(
                x_step,
                face=int(me_p.face),
                action_id=int(me_p.action),
                sequence=int(me_p.sequence),
                pose=int(me_p.pose),
                inflight_delay=k_eff,
                cur_view=iview,
                side=cur_side,
            )
            inference_ms = (time.perf_counter() - infer_start) * 1000.
            sent = (tick.kx, tick.ky, tick.buttons_mask)
            sock.sendall(self.w.packet(3, wire_seq, self.w.INPUT.pack(*sent)))
            echo.push(sent)

            dt_ms = (time.perf_counter() - now) * 1000.0
            t_frames += 1
            if clock.phase == "battle":
                infer_ms_window.append(inference_ms)
                step_ms_window.append(dt_ms)
                clock.late += int(dt_ms > 16.67)
            elif clock.phase == "ko" and prev is not None and int(prev.match_state) < 3:
                gc.collect()

            if len(step_ms_window) == 120:
                p50, p99 = np.percentile(step_ms_window, (50,99))
                i50, i99 = np.percentile(infer_ms_window, (50,99))
                infer_ms_window.clear()
                step_ms_window.clear()
                hz = clock.hz
                busy_pct = 100.0 * self.session.busy_frames / max(1, self.session.total_frames)
                print(
                    f"[实战 60fps] 帧={wire_seq:5d} P{cur_side + 1} | 帧率={hz:4.1f}Hz | "
                    f"推理 p50/p99={i50:.3f}/{i99:.3f}ms | 整帧 p50/p99={p50:.3f}/{p99:.3f}ms | 宏保持率={busy_pct:.0f}% | "
                    f"HP {int(f.players[0].hp):5d}:{int(f.players[1].hp):5d} | {clock.summary()}",
                    flush=True,
                )

            prev_time = cur_time
            prev, prev_side, prev_opp_char = f, cur_side, cur_opp_char
            f = self._read_frame(reader)

        score = f" last_score=P1 {int(f.p1_wins)}:{int(f.p2_wins)} P2" if _terminal(f) else ""
        print(f"[LIVE_STATE] stage=connected{score}", flush=True)
        print(
            f"[对局结束] 最终比分 P1 {int(f.p1_wins)} : {int(f.p2_wins)} P2 | "
            f"总帧数={t_frames} (新局重置={match_resets}, 小局继承={round_resets}) | {clock.summary()}",
            flush=True,
        )

    def run_forever(self, proc=None) -> None:
        # 新游戏可能还未完成模块加载。单场模式仅限制对局次数，也应允许首次连接重试。
        startup_deadline = time.monotonic() + 60.0 if proc is not None else 0.0
        while True:
            if proc is not None and proc.poll() is not None:
                if proc.returncode:
                    raise RuntimeError(f"游戏已退出 (rc={proc.returncode})")
                return
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=5.0) as sock:
                    startup_deadline = 0.0
                    self.play_connection(sock)
                    if not self.loop:
                        return
            except (EOFError, ConnectionError, TimeoutError, OSError) as exc:
                if not self.loop and time.monotonic() >= startup_deadline:
                    raise
                msg = f"[等待游戏窗口] 尚未连接到 127.0.0.1:{self.port} ({type(exc).__name__})，请保持窗口开启并打开 th123.exe..."
                if self._last_wait_msg is None:
                    print(f"[LIVE_STATE] stage=waiting_game port={self.port}", flush=True)
                if msg != self._last_wait_msg:
                    print(msg, flush=True)
                    self._last_wait_msg = msg
                time.sleep(0.8)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="萃香实机控制器 · 本地对战与 giuroll 网战")
    p.add_argument("--model", "--checkpoint", "--ckpt", dest="checkpoint", default="champion",
                   help="champion / latest / g20 / r:champion / main_r13 / r:v1:main_r13 / bc / .pt 路径")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--check-bridge", type=Path, metavar="DIR")
    p.add_argument("--backend", choices=("auto","cpp","torch"), default="auto")
    p.add_argument("--device", default="cpu", choices=("auto","cuda","cpu"),
                   help="Torch 回退默认 CPU 1T，仅显式选 cuda 时使用 GPU")
    p.add_argument("--reaction-frames", type=int, choices=range(31), default=0, metavar="0..30",
                   help="只延迟对手观测，0 保留原有行为，不改变自身输入延迟 K")
    p.add_argument("--netplay-k-fallback", type=int, help="网战无实测输入延迟时指定 K，限 0～4 帧")
    p.add_argument("--mode", choices=("local","netplay"), default="local")
    p.add_argument("--side", type=int, choices=(0,1), default=1, help="本地 AI 席位，0 为 1P，1 为 2P")
    p.add_argument("--game-dir", type=Path, default=Path(os.environ.get("SOKU_GAME_DIR", PROJECT_ROOT/"runtime_gui")).resolve())
    p.add_argument("--port", type=int, default=17023)
    start = p.add_mutually_exclusive_group()
    start.add_argument("--launch-game", action="store_true")
    start.add_argument("--attach-only", action="store_true", help="只接入已有客户端（默认）")
    p.add_argument("--seed", type=int, default=2026)
    for flag in ("temperature","btn-temp","intent-temp","hold-temp"):
        p.add_argument("--"+flag, type=float, default=None)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--loop", action=argparse.BooleanOptionalAction, default=True)
    return p


def resolve_temperatures(pkg, args):
    defaults = (1.,1.,1.,1.) if pkg.get("algorithm") == "suika_vnext_ppo" else (.85,1.,1.,.90)
    overrides = (args.temperature, args.btn_temp, args.intent_temp, args.hold_temp)
    values = tuple(d if v is None else v for d,v in zip(defaults, overrides))
    if not all(np.isfinite(t) and t > 0 for t in values):
        raise ValueError("采样温度必须为正且有限")
    return values


def bridge_environment(args):
    # 不向 GUI 继承训练进程的无头、双输入、回放及锁步设置。
    env = {k:v for k,v in os.environ.items()
           if not k.upper().startswith("SOKU_BRIDGE_") and k.upper() != "SOKU_BATCH_REP"}
    env.update(SOKU_BRIDGE_MODE="agent_control", SOKU_BRIDGE_PORT=str(args.port),
               SOKU_BRIDGE_SIDE=str(args.side), SOKU_BRIDGE_EXT="1", SOKU_BRIDGE_EXT_SEQ="1",
               SOKU_BRIDGE_ALLOW_NETPLAY=str(int(args.mode == "netplay")),
               SOKU_BRIDGE_HEADLESS="0", SOKU_BRIDGE_RL_LOCKSTEP="0",
               SOKU_BRIDGE_FAST_REPLAY="0", SOKU_BRIDGE_GUI_SELFPLAY="0",
               SOKU_BRIDGE_MATCH_MODE="")
    return env


def port_listening(port):
    # 不主动连接或发送探测包，避免消耗单客户端桥接的握手。
    if os.name == "nt":
        query = (
            "$ErrorActionPreference='Stop'; "
            "$all=[Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners(); "
            "if ($all | Where-Object { $_.Port -eq " + str(int(port)) +
            " -and $_.Address.ToString() -in @('127.0.0.1','0.0.0.0','::') }) {exit 10}; exit 0"
        )
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",query],
                                creationflags=subprocess.CREATE_NO_WINDOW,timeout=12,capture_output=True)
        if result.returncode not in (0,10):
            raise RuntimeError("无法确认本机监听端口，取消自动启动")
        return result.returncode == 10
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            if exc.errno in (errno.EADDRINUSE, errno.EACCES):
                return True
            raise
        return False


def game_running(game_dir):
    exe = (Path(game_dir)/"th123.exe").resolve()
    if os.name != "nt":
        return False
    # 只比较完整路径。不能以进程名判断，也不能终止其他窗口或控制器。
    script = (
        "$ErrorActionPreference='Stop'; "
        "if (Get-CimInstance Win32_Process -Filter \"Name='th123.exe'\" | "
        "Where-Object { $_.ExecutablePath -eq $env:VNEXT_TARGET_EXE }) { exit 10 }; exit 0"
    )
    result = subprocess.run(
        ["powershell.exe","-NoProfile","-NonInteractive","-Command",script],
        env=dict(os.environ,VNEXT_TARGET_EXE=str(exe)), creationflags=subprocess.CREATE_NO_WINDOW,
        timeout=12, capture_output=True)
    if result.returncode not in (0,10):
        raise RuntimeError("无法确认目标游戏进程，已取消自动启动。可以使用 --attach-only")
    return result.returncode == 10


def start_or_attach(args):
    game = args.game_dir.resolve()
    listening = port_listening(args.port)
    running = game_running(game) if args.launch_game else False
    if args.launch_game and not listening and not running:
        exe = game/"th123.exe"
        if not exe.is_file():
            raise FileNotFoundError(f"找不到 {exe}，请指定 --game-dir")
        report = check_bridge_dir(game, mode=args.mode, port=args.port, side=args.side)
        if not report["dll_exists"] or not report["module_enabled"] or report["config"].get("enabled") == "0":
            raise RuntimeError(bridge_report(report))
        if not report["sha_match"]:
            print("[提示] 桥接 DLL 与项目构建不一致，请核对 0x10 协议支持。")
        # 游戏窗口独立于控制器的停止管道和日志，控制器退出时不结束游戏。
        proc = subprocess.Popen([str(exe)], cwd=str(game), env=bridge_environment(args),
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[启动游戏] {exe}  PID={proc.pid}  端口 {args.port}")
        return proc
    if running and not listening:
        print(f"[等待] 目标客户端已运行，端口 {args.port} 尚未就绪，不会重复启动。")
    if listening:
        print(f"[接入] 127.0.0.1:{args.port} 已被占用，将通过桥接握手确认。")
    if args.mode == "netplay":
        print("[网战] 已有窗口不会继承新环境变量。请确认启动时 allow_netplay=1；"
              "若原先关闭，请在客户端启用后重启，或关闭该窗口后使用 --launch-game。")
    return None


def make_session(net, pkg, args):
    temps = resolve_temperatures(pkg, args)
    cfg = pkg.get("train_cfg") or {}
    ppo = pkg.get("algorithm") == "suika_vnext_ppo"
    threshold = 2.0 if ppo and not cfg.get("enable_charge_hysteresis",False) else (
        float(cfg.get("charge_continue_threshold",.55)) if ppo else .55)
    opts = dict(greedy=args.greedy, temperature=temps[0], btn_temp=temps[1], intent_temp=temps[2],
                hold_temp=temps[3], charge_continue_threshold=threshold)
    if args.backend == "cpp" or (args.backend == "auto" and args.device != "cuda"):
        try:
            if not VNextFastInferLib.is_available() or not is_cfg_compatible_with_fast_infer(net.cfg):
                raise RuntimeError("缺少 VNextFastInfer.dll 或模型结构不兼容")
            return CppLiveAgentSession(net,seed=args.seed,**opts)
        except (OSError, RuntimeError, ValueError, AttributeError, ImportError) as exc:
            if args.backend == "cpp":
                raise
            print(f"[回退] C++ 不可用：{exc}，改用 PyTorch CPU")
    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 CUDA/ROCm 设备")
    return LiveAgentSession(net.to(device),device=device,**opts)


def run(args):
    if args.list_models:
        print(model_listing())
        return 0
    if args.check_bridge is not None:
        result = check_bridge_dir(args.check_bridge, mode=args.mode, port=args.port)
        print(bridge_report(result))
        return 0 if result["ok"] else 1
    if not 1 <= args.port <= 65535 or 17320 <= args.port <= 17340:
        raise ValueError("请选择有效的实机端口，17320～17340 留给训练、盲测及观战")
    if model_kind(args.checkpoint) != "vnext":
        raise ValueError("Yidhar 是独立观战基准，请用双 AI 观战入口")
    path = resolve_model(args.checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"找不到模型 {path}，请用 --list-models 检查本机权重")
    torch.set_num_threads(1)
    pkg = load_bc_checkpoint(path, map_location="cpu")
    cfg = SuikaVNextConfig(**pkg["model_cfg"])
    net = SuikaPolicyVNext(cfg).eval()
    net.load_state_dict(pkg["model"], strict=True)
    session = make_session(net,pkg,args)
    try:
        cpp = isinstance(session, CppLiveAgentSession)
        if not cpp:
            torch.manual_seed(args.seed)
        warm_ms = prewarm_session(session,cfg)
        backend = ("C++ AVX2 (VNextFastInfer.dll)" if cpp else
                   ("PyTorch CPU (1T)" if session.device.type == "cpu" else f"PyTorch {session.device}"))
        algorithm = "PPO" if pkg.get("algorithm") == "suika_vnext_ppo" else "BC"
        label = f"{path.name} ({algorithm} step={pkg.get('step', '?')})"
        if path == PROJECT_ROOT/LEAGUE/CHAMPION:
            label += " " + champion_label()
        source = f"{algorithm} 默认" + (" + 命令行覆盖" if any(
            x is not None for x in (args.temperature,args.btn_temp,args.intent_temp,args.hold_temp)) else "")
        mode = "giuroll 网战 · 自动识别本机席位" if args.mode=="netplay" else f"本地 VS PLAYER · AI 控制 P{args.side+1}"
        print(f"[实机] {mode}  |  {backend}  |  预热 {warm_ms:.1f} ms\n"
              f"[权重] {label}\n       {path}\n"
              f"[采样] {'贪婪' if args.greedy else '随机'}  {source}  方向/按键/意图/保持 {resolve_temperatures(pkg,args)}"
              f"  蓄力阈值 {session.charge_continue_threshold:g}", flush=True)
        if args.reaction_frames:
            print(f"反应延迟 {args.reaction_frames} 帧（约 {args.reaction_frames*1000/60:.0f} ms，仅延迟对手视野）", flush=True)
        client = SuikaVNextLiveClient(session,reaction_frames=args.reaction_frames,port=args.port,loop=args.loop,ckpt_label=label,
                                      mode=args.mode,side=args.side,netplay_k_fallback=args.netplay_k_fallback,
                                      game_dir=args.game_dir if args.game_dir != PROJECT_ROOT/"runtime_gui" else None)
        proc = start_or_attach(args)
        if proc is not None:
            client.game_dir = args.game_dir
        _raise_priority()
        client.run_forever(proc)
    finally:
        if isinstance(session, CppLiveAgentSession):
            session.close()
    return 0


def main() -> int:
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_arg_parser().parse_args()
    try:
        from scripts.battle_hub import listen_for_web_stop
        listen_for_web_stop()
        return run(args)
    except KeyboardInterrupt:
        print("\n[V-Next] 已停止实机控制器。")
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        print(f"[无法开战] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
