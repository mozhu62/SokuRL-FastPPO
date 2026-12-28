"""独立窗口内的萃香镜像观战。复用盲测控制器和逐物理帧的环境处理。"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import math
import os
from pathlib import Path
import random
import socket
import struct
import subprocess
import sys
import time
import traceback
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
                  OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True

import numpy as np
import torch
from scripts.blind_exam_watcher import (
    DEFAULT_YIDHAR_B88, SuikaPolicyVNext, SuikaVNextConfig, VNextFastInferLib,
    _CppVNextSeat, _PyTorchVNextSeat, is_cfg_compatible_with_fast_infer,
    load_bc_checkpoint, pack_vnext_weights,
)
from suika_vnext.rl import headless_env as he
from suika_vnext.rl.combat_diagnostics import CombatDiagnostics
from suika_vnext.live_catalog import model_kind, resolve_model
from suika_vnext.data.wire_ext import frame_ext_vnext
from suika_vnext.rl.decks import (
    PF_DECK_BYTES, PF_DECK_SLOTS, PF_HEADER_BYTES, PF_EXPECTED_SIZE,
    draw_suika_deck, set_worker_match_decks,
)

DEFAULT_GAME = Path(os.environ.get("SOKU_GAME_DIR", ROOT/"runtime_gui")).resolve()
WATCH_DIR = ROOT / "runs" / "watch_duel"
G10 = ROOT / "runs" / "league_suika_mirror_v1" / "pool" / "main_g10.pt"
PORT = 17340
BUTTONS = ("A", "B", "C", "D", "换卡", "符卡")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description="萃香双 AI 可视化观战")
    for side, path in (("p1", G10), ("p2", DEFAULT_YIDHAR_B88)):
        parser.add_argument("--" + side, default=str(path), help="模型别名或 .pt 路径")
        parser.add_argument("--" + side + "-kind", choices=("vnext", "yidhar_v13"))
    parser.add_argument("--game-dir", type=Path, default=DEFAULT_GAME)
    parser.add_argument("--port", type=int, choices=[PORT], default=PORT)
    parser.add_argument("--matches", type=int, default=0, help="0 为无限连打")
    parser.add_argument("--swap-sides", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fps", type=float, default=60., help="物理帧率上限，0 关闭额外限速")
    parser.add_argument("--delay-range", nargs=2, type=int, default=(4, 2), metavar=("MAX", "MIN"))
    parser.add_argument("--seed", type=int, default=20260)
    parser.add_argument("--yidhar-native-holds", action="store_true", help="对照组，使用预测器声明的长按表")
    args = parser.parse_args(argv)
    for side, default in (("p1", "vnext"), ("p2", "yidhar_v13")):
        value = getattr(args, side)
        kind = getattr(args, side + "_kind") or model_kind(value, default)
        setattr(args, side + "_kind", kind)
        try:
            setattr(args, side, resolve_model(value))
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
    if args.matches < 0 or args.fps < 0 or not math.isfinite(args.fps):
        parser.error("场次及帧率必须为非负有限值")
    if not 0 <= args.delay_range[1] <= args.delay_range[0] <= 24:
        parser.error("延迟范围要求 0 ≤ MIN ≤ MAX ≤ 24")
    return args


def ensure_duel(path):
    # 原 GUI 的 th105 是只读资源联接。只检查实际需要写卡组的目录与桥接文件。
    game = path.resolve(strict=True)
    if game != DEFAULT_GAME or not (game / "th123.exe").is_file():
        raise ValueError(f"请检查 SOKU_GAME_DIR 或项目 runtime_gui，当前为 {game}")
    for part in ("profile", "modules/soku_bridge/soku_bridge.dll", "th123.exe"):
        if (game / part).resolve(strict=True) != game / part:
            raise ValueError(f"目录没有物理隔离：{part}")
    for f in (game / "profile").glob("*.pf"):
        if f.resolve() != f or f.stat().st_nlink != 1:
            raise ValueError(f"不允许共享玩家档案：{f}")
    return game


def restore_decks(profile, journal):
    if not journal.exists():
        return
    # 只恢复本次观战改过的萃香第一卡组，保留其他存档内容。异常退出后下次启动可恢复。
    offset = PF_HEADER_BYTES + he.SUIKA_CHAR_ID * PF_DECK_SLOTS * PF_DECK_BYTES
    files = {f.name: f for f in profile.glob("*.pf")}
    for name, (before, injected) in json.loads(journal.read_text(encoding="utf-8")).items():
        f = files[name]
        data = f.read_bytes()
        current = data[offset:offset + PF_DECK_BYTES].hex()
        if current == before:
            continue
        if current != injected or len(data) != PF_EXPECTED_SIZE or len(bytes.fromhex(before)) != PF_DECK_BYTES:
            raise RuntimeError(f"检测到存档另有改动，已保留恢复记录：{journal}")
        tmp = f.with_suffix(f".{os.getpid()}.restore")
        with tmp.open("xb") as out:
            out.write(data[:offset] + bytes.fromhex(before) + data[offset + PF_DECK_BYTES:])
        os.replace(tmp, f)
    journal.unlink()


@contextlib.contextmanager
def temporary_decks(profile, decks, journal):
    restore_decks(profile, journal)
    offset = PF_HEADER_BYTES + he.SUIKA_CHAR_ID * PF_DECK_SLOTS * PF_DECK_BYTES
    records = {}
    for f in profile.glob("*.pf"):
        data = f.read_bytes()
        if len(data) != PF_EXPECTED_SIZE or data[offset] != 20:
            raise ValueError(f"存档格式不匹配：{f}")
        target = decks[int(f.name.lower() == "profile2p.pf")]
        records[f.name] = (data[offset:offset + PF_DECK_BYTES].hex(), struct.pack("<B20H", 20, *target).hex())
    tmp = journal.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8") as out:
        json.dump(records, out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, journal)
    try:
        set_worker_match_decks(profile, *decks)
        yield
    finally:
        restore_decks(profile, journal)


class GuiDuel(he.HeadlessSuikaMirrorEnv):
    """单独管理 GUI 的初始化和启动，沿用原环境的延迟、特征、换局、输入与退出处理。"""

    def __init__(self, game, port, seed):
        # 不调用父类构造函数，它会自动创建并刷新训练 Worker。
        self._stack = self._proc = self._sock = None
        self._terminal_closed = self._match_done = True
        self.worker_dir, self.port = game, port
        self._dir_lock = he._WorkerDirFileLock(WATCH_DIR / ".watch-duel.lock")
        self._dir_lock.acquire()
        he.ensure_soku_ref_path()
        from soku_ai import protocol
        self.w = protocol
        self.rng = random.Random(seed)
        self.live_fb = tuple(he.LiveFeatureBuilderVNext(max_lag=24) for _ in range(2))
        self.detectors = tuple(he.SuikaCombatDetector(i) for i in range(2))
        self.rewards_fn = tuple(he.SuikaMirrorReward("zero_sum_v1") for _ in range(2))
        self.max_round_frames = 9600
        self._k_delays = (0, 0)

    def start(self, decks, delay):
        self._close_active_game()
        he._wait_port_free(self.port, limit_s=5.0)
        # 人机进程与观战共用玩家档案，不在有人机窗口时替换卡组。
        check = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             "$ErrorActionPreference='Stop'; if (Get-CimInstance Win32_Process -Filter \"Name='th123.exe'\" "
             "| Where-Object { $_.ExecutablePath -eq $env:SOKU_WATCH_EXE }) {exit 2}"],
            env=dict(os.environ, SOKU_WATCH_EXE=str(self.worker_dir / "th123.exe")),
            creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
        if check.returncode:
            raise RuntimeError("请先关闭本项目的游戏窗口" if check.returncode == 2 else "无法确认游戏窗口状态")
        # 角色选定且首帧送达时游戏已经读入卡组，立刻恢复，无需等整场结束。
        with temporary_decks(self.worker_dir / "profile", decks, WATCH_DIR / "decks.pending.json"):
            return self._launch(decks, delay)

    def _launch(self, decks, delay):
        self.current_decks = decks
        self._delay_ranges = (tuple(delay), tuple(delay))
        self._make_side_delays()
        for i in range(2):
            self.live_fb[i].reset()
            self.detectors[i].reset_match()
            self.rewards_fn[i].reset_round()

        env = {k:v for k,v in os.environ.items() if not k.startswith("SOKU_BRIDGE_") and k != "SOKU_BATCH_REP"}
        env.update(SOKU_BRIDGE_MODE="agent_control", SOKU_BRIDGE_PORT=str(self.port),
                   SOKU_BRIDGE_SIDE="0", SOKU_BRIDGE_HEADLESS="0", SOKU_BRIDGE_FAST_REPLAY="0",
                   SOKU_BRIDGE_EXT="1", SOKU_BRIDGE_EXT_SEQ="1", SOKU_BRIDGE_MATCH_MODE="selfplay", SOKU_BRIDGE_RL_LOCKSTEP="1",
                   SOKU_BRIDGE_GUI_SELFPLAY="1", SOKU_BRIDGE_ALLOW_NETPLAY="0",
                   SOKU_BRIDGE_P1_CHAR="9", SOKU_BRIDGE_P2_CHAR="9", SOKU_BRIDGE_COM_DIFFICULTY="3")
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 1  # SW_SHOWNORMAL
        self._stack = contextlib.ExitStack()
        self._proc = self._stack.enter_context(he.owned_headless_game(
            [str(self.worker_dir / "th123.exe")], cwd=str(self.worker_dir), env=env,
            startupinfo=startup, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        report(f"游戏 PID {self._proc.pid}，等待可见窗口与端口 {self.port}…")
        deadline = time.monotonic() + 60
        while True:
            if self._proc.poll() is not None:
                raise RuntimeError(f"游戏启动期间退出，返回码 {self._proc.returncode}")
            try:
                sock = socket.create_connection(("127.0.0.1", self.port), timeout=.35)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("未收到观战桥连接，请检查观战目录 DLL 及加载器")
                time.sleep(.05)
        self._sock = sock
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(60.)
        sock.sendall(b"RL3!")
        mode, side = self.w.handshake(sock, True)
        if (mode, side) != (4, 0):
            raise RuntimeError(f"桥接模式不符：{mode}, {side}")
        f, ext = frame_ext_vnext(sock)
        chars = tuple(int(x.character) for x in f.players)
        if chars != (9, 9) or f.seq != 1:
            raise RuntimeError(f"预期萃香镜像首帧，收到 {chars} seq={f.seq}")
        self._prev_frame, self._cur_ext, self._cur_seq = f, ext, int(f.seq)
        self._round_frames = 1
        self._terminal_closed = self._match_done = False
        report(f"双输入握手成功 mode={mode} side={side} chars={chars} seq=1")
        active = f.match_state in (1, 2) or (not f.scene_id and not f.match_state)
        return self._build_obs_pair(f, ext, is_new_match=True, is_new_round=False, active_battle=active)


def load_player(path, kind, seed, native_holds):
    if kind == "yidhar_v13":
        agent = he.YidharV13SuikaRival(path, temperature=1., greedy=False, input_delay=0)
        native = tuple(getattr(agent.predict, "hold_durations", (1, 2, 3, 4)))
        if native_holds:
            agent.macro.hold_durations = native
        # 只计真正被宏执行器接受的长按，队列繁忙时被丢弃的预测不计入。
        agent.hold_counts = Counter()
        tick = agent.macro.tick

        def count_tick(action, face):
            if not agent.macro.q and action[2] == 0:
                agent.hold_counts[int(action[3])] += 1
            return tick(action, face)

        agent.macro.tick = count_tick
        report(f"{path.stem}  V13 CPU  长按表={agent.macro.hold_durations}  预测器声明={native} "
               f"可打断={agent.macro.interruptible}  输入延迟={agent.input_delay}")
        return agent
    pkg = load_bc_checkpoint(path, map_location="cpu")
    cfg = SuikaVNextConfig(**pkg["model_cfg"])
    net = SuikaPolicyVNext(cfg).eval()
    net.load_state_dict(pkg["model"], strict=True)
    train = pkg.get("train_cfg") or {}
    ppo = pkg.get("algorithm") == "suika_vnext_ppo"
    threshold = 2.0 if ppo and not train.get("enable_charge_hysteresis", False) else (
        float(train.get("charge_continue_threshold", .55)) if ppo else .55)
    fast = VNextFastInferLib.is_available() and is_cfg_compatible_with_fast_infer(cfg)
    report(f"{path.stem}  {'C++ AVX2' if fast else 'PyTorch CPU'}  step={pkg.get('step')}  蓄力阈值={threshold}")
    if fast:
        lib = VNextFastInferLib.get()
        buf = pack_vnext_weights(net, version=1, expected_size=lib.weights_size)
        return _CppVNextSeat(lib, np.frombuffer(buf, dtype=np.uint8).copy(), seed=seed, charge_thresh=threshold)
    return _PyTorchVNextSeat(net, charge_thresh=threshold)


class FrameClock:
    def __init__(self, fps):
        self.period = 1 / fps if fps else 0.
        self.next = time.perf_counter()

    def wait(self):
        if self.period:
            self.next += self.period
            now = time.perf_counter()
            if self.next > now:
                time.sleep(self.next - now)
            elif now - self.next > self.period:
                self.next = now


class InputStats:
    def __init__(self):
        self.damage = self.hits = self.active = self.exact = self.motion = 0
        self.buttons = Counter()
        self.lags = Counter()
        self.holds = Counter()

    def observe(self, obs, cmd, fighter, dealt):
        self.damage += int(dealt)
        self.hits += int(dealt > 0)
        if not obs.active_battle:
            return
        self.active += 1
        self.lags[int(obs.lag)] += 1
        # 用游戏回包的实际键值统计，不能只统计策略发出的指令。
        actual = (int(fighter.kx), int(fighter.ky), int(fighter.buttons) & 63)
        self.exact += int(tuple(cmd) == actual)
        self.motion += int(bool(actual[0] or actual[1]))
        for i, key in enumerate(BUTTONS):
            if actual[2] & (1 << i):
                self.buttons[key] += 1

    def summary(self):
        return (f"伤害 {self.damage}  造成伤害帧 {self.hits}  输入回读一致 {self.exact}/{self.active}  "
                f"方向帧 {self.motion}  " + " ".join(f"{k}={self.buttons[k]}" for k in BUTTONS)
                + f"  延迟分布={dict(self.lags)}" + (f"  V13长按索引={dict(self.holds)}" if self.holds else ""))


def play(env, agents, decks, args):
    obs = env.start(decks, args.delay_range)
    stats = [InputStats(), InputStats()]
    combat = CombatDiagnostics()
    for i, agent in enumerate(agents):
        if hasattr(agent, "hold_counts"):
            agent.hold_counts.clear()
            stats[i].holds = agent.hold_counts
    clock = FrameClock(args.fps)
    t0 = last = time.perf_counter()
    frames = 0
    previous = (0, 0)
    while True:
        cmd = [a.step_obs(o) for a, o in zip(agents, obs)]
        clock.wait()
        out = env.step(*cmd, frame_timeout_s=60.)
        combat.step(obs, out)
        frames += 1
        f = env._prev_frame
        for i in (0, 1):
            stats[i].observe(obs[i], cmd[i], f.players[i], out.events[i].dealt)
        score = (out.p1_wins, out.p2_wins)
        now = time.perf_counter()
        if now - last >= 2 or previous != score or out.match_done or frames == 1:
            report(f"帧 {frames:5}  小局 {score[0]}:{score[1]}  HP {out.obs[0].hp:5}:{out.obs[1].hp:5}  "
                   f"伤害 {stats[0].damage}:{stats[1].damage}  实测 {frames/max(.001,now-t0):.1f} fps")
            last = now
            previous = score
        if out.match_done:
            for i, state in enumerate(stats):
                report(f"{i+1}P  {state.summary()}")
            for i, row in enumerate(combat.export(), 1):
                report(f"{i}P 飞行 {row['flight_rate']:.1%}，最长 {row.get('longest_flight',0)} 帧，"
                       f"高于 500px 共 {row.get('above_500_frames',0)} 帧，耗尽灵力 {row.get('flight_exhaustions',0)} 次，"
                       f"长飞后净伤害 {row.get('after_flight_net_hp',0):+d}，"
                       f"大鬼净伤害 {row.get('giant_net_hp',0):+d}，"
                       f"对手大鬼 {row.get('vs_giant_frames',0)} 帧，净伤害 {row.get('vs_giant_net_hp',0):+d}")
                spells = sorted(int(k.split("_")[1]) for k in row if k.startswith("held_"))
                if spells:
                    report(f"{i}P 符卡（持有帧 / 首卡费用足够帧 / 宣言次数） " + "  ".join(
                        f"{c} {row[f'held_{c}_frames']}/{row.get(f'ready_{c}_frames',0)}/{row.get(f'cast_{c}',0)}"
                        for c in spells))
            # 旧环境的外部截断也会设置 match_done。单列，禁止伪造完整 BO3。
            if max(score) != 2 or score[0] == score[1]:
                report("本场外部截断或未分胜负，不记入完整 BO3 比分。")
                return None
            return int(score[1] > score[0])
        obs = out.obs


def run(args, game):
    if not args.p1.is_file() or not args.p2.is_file():
        raise FileNotFoundError(f"请检查两份权重路径：{args.p1} 和 {args.p2}")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    labels = (args.p1.stem, args.p2.stem)
    scores = [0, 0]
    report(f"观战模式  帧率上限={args.fps or '关闭'}  观察延迟={tuple(args.delay_range)}  "
           f"换边={args.swap_sides}  V13长按=预测器声明")
    report("按 Ctrl+C 或关闭游戏窗口停止。双方均使用温度 1.0 随机采样。")
    with contextlib.ExitStack() as stack:
        env = GuiDuel(game, args.port, args.seed)
        stack.callback(env.close)
        players = []
        for i, (file, kind) in enumerate(((args.p1,args.p1_kind), (args.p2,args.p2_kind))):
            player = load_player(file, kind, args.seed + i, args.yidhar_native_holds)
            players.append(player)
            if hasattr(player, "close"):
                stack.callback(player.close)
        # V13 的初始化会将全局线程数改成 1，加载后恢复观战进程的 CPU 预算。
        torch.set_num_threads(2)
        n = 0
        while not args.matches or n < args.matches:
            reverse = args.swap_sides and n % 2 == 1
            if not reverse:
                decks = tuple(draw_suika_deck(rng, skill_variant_mix_prob=0.) for _ in range(2))
            order = (1,0) if reverse else (0,1)
            n += 1
            report(f"\n第 {n} 场  1P {labels[order[0]]}   vs   2P {labels[order[1]]}")
            report(f"1P 卡组 {decks[order[0]]}  2P 卡组 {decks[order[1]]}")
            winner = play(env, [players[i] for i in order], tuple(decks[i] for i in order), args)
            if winner is not None:
                scores[order[winner]] += 1
                report(f"胜者 {winner+1}P {labels[order[winner]]}")
            report(f"累计完整 BO3  {labels[0]} {scores[0]} : {scores[1]} {labels[1]}")
            if not args.matches or n < args.matches:
                time.sleep(1.)


_log = None


def report(line):
    print(line, flush=True)
    if _log:
        print(line, file=_log, flush=True)


def main():
    global _log
    args = arguments()
    if os.name != "nt":
        raise RuntimeError("观战需要 Windows 交互桌面")
    sid = ctypes.c_ulong()
    if not ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(sid)) or not sid.value:
        raise RuntimeError("请在登录桌面双击启动脚本，不能在 Session 0 运行")
    game = ensure_duel(args.game_dir)
    WATCH_DIR.mkdir(parents=True, exist_ok=True)
    log_path = WATCH_DIR / f"watch_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log"
    with log_path.open("x", encoding="utf-8") as _log:
        report(f"Session {sid.value}   日志 {log_path}")
        try:
            from scripts.battle_hub import listen_for_web_stop
            listen_for_web_stop()
            run(args, game)
        except KeyboardInterrupt:
            report("用户中止观战。")
        except (OSError, EOFError, RuntimeError, ValueError) as exc:
            report(f"观战结束：{exc}")
            traceback.print_exc(file=_log)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
