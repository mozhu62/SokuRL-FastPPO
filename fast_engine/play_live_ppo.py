"""
Real-Time 60fps Live Battle Controller for PPO/BC/League-v2/FiLM-v3 Reimu.

Uses the EXACT same Pure-C++ AVX2+FMA3 inference pipeline (SokuFastObs.dll + SokuFastInfer.dll +
FastLegalActionResolver + Control-Layer CharIdMapper) as the high-speed training & benchmark engine:
  - 0.12 ms per decision on CPU (zero frame drop at 60 FPS!)
  - 100% seamless compatibility with BC / v1 / v2 (legacy) AND v3 (Opponent-Character-Aware FiLM) checkpoints!
  - Control-layer Opponent Character ID verification, custom remap (--char-map), and override (--opp-char-override).

Works with ANY visible normal-speed th123.exe that has SokuDataBridge.dll loaded
(e.g. C:\\Games\\th123\\th123.exe or SokuLauncher -> SokuLobbies).

Controls:
  - Press F10 in game to pause/resume AI control at any time (built into SokuDataBridge).
  - Press Ctrl+C in this console to safely release 1P control and exit.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import replace
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
_ensure_repo_sys_path()

from char_registry import CharIdMapper, char_label, parse_char_spec, parse_remap_str
from fast_resolver import FastLegalActionResolver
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
from soku_ppo.action_level.live import LiveSession
from soku_ppo.action_level.state import from_payload
from soku_ppo.action_ppo.buffered_executor import BufferedActionExecutor

DEFAULT_V3_CKPT = Path(str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v3.pt"))
DEFAULT_V2_CKPT = Path(str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v2.pt"))
DEFAULT_PPO_CKPT = DEFAULT_V3_CKPT if DEFAULT_V3_CKPT.exists() else DEFAULT_V2_CKPT
DEFAULT_GAME_EXE = Path(os.environ.get("SOKU_GAME_EXE", r"C:\Games\th123\th123.exe"))
ORIG_GODAI_SRC = Path(os.environ.get("SOKU_GODAI_SRC", str(Path(__file__).resolve().parent / "godai_pack")))
ORIG_GODAI_EXE = Path(os.environ.get("SOKU_GODAI_EXE", str(Path(__file__).resolve().parent / "godai_pack" / "th123_ai_bridge.exe")))
LIVE_GODAI_PACK = Path(__file__).resolve().parent / "live_godai_pack"


def find_running_th123_pids() -> list[int]:
    r = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq th123.exe", "/NH", "/FO", "CSV"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    pids = []
    for line in r.stdout.splitlines():
        parts = [p.strip().strip('"') for p in line.split(",")]
        if len(parts) >= 2 and parts[0].lower() == "th123.exe" and parts[1].isdigit():
            pids.append(int(parts[1]))
    return pids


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
    except Exception as e:
        print(f"  [WARN] unlock_godai_super_reaction skipped: {e}", flush=True)
    exe_src = ORIG_GODAI_EXE if ORIG_GODAI_EXE.exists() else Path(os.environ.get("SOKU_GODAI_EXE", str(Path(__file__).resolve().parent / "godai_pack" / "th123_ai_fast_lockstep.exe")))
    shutil.copy2(exe_src, LIVE_GODAI_PACK / "th123_ai_bridge_live.exe")
    (LIVE_GODAI_PACK / "dev.ini").write_text("[Option]\nPlayer=2\nMyWindowActive=0\nAppDownExit=0\n", encoding="ascii")
    return LIVE_GODAI_PACK


def parse_script_expected_char(ai_script: str) -> int | None:
    name = Path(ai_script).name
    m = re.match(r"^(\d{2})_", name)
    if m:
        cid = int(m.group(1))
        if 0 <= cid <= 19:
            return cid
    return None


def load_cpp_weights(ckpt_path: Path):
    import torch
    pkg = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    norm = pkg["normalization"]
    weights = pkg["weights"]
    has_film = ("char_gamma.weight" in weights and "char_beta.weight" in weights)
    trained_chars: frozenset[int] = frozenset()
    if has_film:
        gn = weights["char_gamma.weight"].detach().cpu().float().norm(dim=-1)
        bn = weights["char_beta.weight"].detach().cpu().float().norm(dim=-1)
        trained_chars = frozenset(i for i in range(20) if float(gn[i]) > 1e-4 or float(bn[i]) > 1e-4)
    blob = pack_actor_weights(weights, version=1)
    w_arr = np.frombuffer(blob, dtype=np.uint8).copy()
    return w_arr, norm, has_film, trained_chars


def main():
    parser = argparse.ArgumentParser(description="60fps Real-Time C++ AVX2 Battle Controller for PPO/FiLM-v3 Reimu")
    parser.add_argument("--mode", choices=("p1", "godai"), default="p1")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_PPO_CKPT)
    parser.add_argument("--selection", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--pid", type=int, default=0, help="Target th123.exe PID (0 = auto-detect)")
    parser.add_argument("--auto-launch", action="store_true", help="Launch AIFXTZ1\\th123\\th123.exe if none running")
    parser.add_argument("--ai-script", type=str, default="script/05_youmu_main.ai")
    parser.add_argument("--opp-char-override", type=str, default="auto", help="Force opponent char ID (e.g. auto, unknown, 0..20, remilia, youmu)")
    parser.add_argument("--char-map", type=str, default="", help="Optional control-layer remap e.g. '1:1,5:5'")
    parser.add_argument("--dry-run", action="store_true", help="Load checkpoint & C++ DLLs and exit (self-test)")
    args = parser.parse_args()

    force_cid = parse_char_spec(args.opp_char_override)
    char_remap = parse_remap_str(args.char_map)
    char_mapper = CharIdMapper(remap=char_remap, force_id=force_cid, strict_expected=False)

    print("=" * 72, flush=True)
    print("  非想天则 实时 60FPS AI 对战控制器 (Pure-C++ AVX2+FMA3 极速推理引擎)", flush=True)
    print(f"  模型: {args.checkpoint.name}  |  模式: {args.mode}  |  决策: {args.selection}", flush=True)
    ov_str = "自动识别游戏内存ID" if force_cid is None else f"手动强制={char_label(force_cid)}"
    rm_str = f" | 自定义映射={char_remap}" if char_remap else ""
    print(f"  对手识别(控制层): {ov_str}{rm_str}", flush=True)
    print("  快捷键: 游戏内按 F10 随时暂停/恢复 AI；本窗口按 Ctrl+C 安全退出", flush=True)
    print("=" * 72, flush=True)

    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass
    print("[1/3] 正在加载模型权重与 C++ AVX2 推理引擎 (单次决策 ~0.12ms)...", flush=True)
    w_arr, normalization, has_film, trained_chars = load_cpp_weights(args.checkpoint)
    norm_params = build_norm_params(normalization)

    obs_dll = ctypes.CDLL(OBS_DLL_PATH)
    obs_dll.soku_obs_build_frame.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
    ]
    obs_dll.soku_obs_build_frame.restype = ctypes.c_int

    infer_dll = ctypes.CDLL(INFER_DLL_PATH)
    infer_dll.soku_infer_weights_size.restype = ctypes.c_int
    infer_dll.soku_infer_create_state.restype = ctypes.c_void_p
    infer_dll.soku_infer_destroy_state.argtypes = [ctypes.c_void_p]
    infer_dll.soku_infer_reset_state.argtypes = [ctypes.c_void_p]
    infer_dll.soku_infer_step.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    infer_dll.soku_infer_step.restype = ctypes.c_int
    assert len(w_arr) == infer_dll.soku_infer_weights_size(), "Weight blob size mismatch!"

    infer_state = infer_dll.soku_infer_create_state()
    rng_state = ctypes.c_uint64((os.getpid() * 0x9E3779B97F4A7C15 + int(time.time_ns())) & 0xFFFFFFFFFFFFFFFF)
    c_act = ctypes.c_int(0)
    c_lp = ctypes.c_float(0.0)
    mask_u8_buf = np.zeros(NUM_ACTIONS, dtype=np.uint8)

    graph = ActionGraph(GRAPH_PATH)
    resolver = FastLegalActionResolver(graph)
    gate = DecisionGate(resolver, free_selection=False)
    executor = BufferedActionExecutor()
    history = FastCppSideHistory(obs_dll, norm_params, side=0)
    film_tag = "已启用 FiLM 角色对策" if has_film else "旧版模型(FiLM零兼容)"
    print(f"      模型加载完成 [{film_tag}] | 权重缓冲={len(w_arr):,}B | C++ 引擎就绪！", flush=True)

    if args.dry_run:
        infer_dll.soku_infer_destroy_state(infer_state)
        print("[DRY-RUN PASS] play_live_ppo.py 引擎与权重加载校验通过！", flush=True)
        return

    pid = args.pid
    if pid <= 0:
        pids = find_running_th123_pids()
        if not pids and args.auto_launch:
            if not DEFAULT_GAME_EXE.exists():
                raise FileNotFoundError(f"找不到游戏: {DEFAULT_GAME_EXE}")
            print(f"[2/3] 未检测到运行中的 th123.exe，正在自动启动: {DEFAULT_GAME_EXE}", flush=True)
            subprocess.Popen([str(DEFAULT_GAME_EXE)], cwd=str(DEFAULT_GAME_EXE.parent))
            for _ in range(40):
                time.sleep(0.5)
                pids = find_running_th123_pids()
                if pids:
                    break
        if not pids:
            print("[2/3] 正在等待 th123.exe 启动... (请打开 AIFXTZ1 里的游戏或 SokuLauncher)", flush=True)
            while not pids:
                time.sleep(0.5)
                pids = find_running_th123_pids()
        pid = pids[-1]

    print(f"[2/3] 已锁定游戏进程 th123.exe (PID={pid})，正在连接 SokuDataBridge...", flush=True)
    live = None
    for attempt in range(40):
        try:
            live = LiveSession(pid, control_opponent=False)
            break
        except Exception as e:
            if attempt == 0:
                print(f"      等待 SokuDataBridge 初始化 ({e})...", flush=True)
            time.sleep(0.5)
    if live is None:
        infer_dll.soku_infer_destroy_state(infer_state)
        raise RuntimeError(f"无法连接 PID={pid} 的 SokuDataBridge！请确认使用的是 AIFXTZ1 或 AIFXTZ2 目录启动游戏。")

    ai_proc = None
    ai_log = None
    gate_ev = None
    gate_name = f"Local\\SokuLiveGodAiGate.{os.getpid()}.{time.time_ns()}"
    k32 = ctypes.windll.kernel32
    k32.CreateEventW.restype = ctypes.c_void_p
    k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    script_expected_char = parse_script_expected_char(args.ai_script) if args.mode == "godai" else None

    def ensure_godai_started():
        nonlocal ai_proc, ai_log, gate_ev
        if args.mode != "godai":
            return
        if ai_proc is not None and ai_proc.poll() is None:
            return
        pack = ensure_live_godai_pack()
        if gate_ev is None:
            gate_ev = k32.CreateEventW(None, 1, 1, gate_name)
        if ai_log is not None:
            try: ai_log.close()
            except Exception: pass
        ai_log = open(r"fast_engine\live_godai.log", "wb")
        print(f"  [神AI] 正在挂载满血超反应 2P 神 AI ({args.ai_script})...", flush=True)
        ai_proc = subprocess.Popen(
            [
                str(pack / "th123_ai_bridge_live.exe"),
                "--pid", str(pid),
                "--player", "2",
                "--input-backend", "bridge",
                "--script", args.ai_script,
                "--start-gate", gate_name,
            ],
            cwd=str(pack),
            stdin=subprocess.DEVNULL,
            stdout=ai_log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

    if args.mode == "godai":
        exp_str = f"（建议2P选 {char_label(script_expected_char)}）" if script_expected_char is not None else ""
        print(f"[3/3] 观战模式已就绪（超反应神 AI 脚本: {args.ai_script}）{exp_str}！", flush=True)
        print("      请在游戏窗口进入 [VS PLAYER]，1P 选灵梦、2P 选对应角色，进对战瞬间双方自动接管！", flush=True)
    else:
        print("[3/3] 1P 实战模式已就绪（自动识别2P对手角色并切换对策）！", flush=True)
        print("      - 本地打人机 / 你手操 2P vs AI 1P：进入 VS COM 或 VS PLAYER，1P 选灵梦即可！", flush=True)
        print("      - 天则联机大厅 (SokuLobbies)：由你自己开房 (Host=1P) 并选灵梦即可自动接管！", flush=True)

    last_token = None
    round_active = False
    current_raw = RawKeyState()
    last_action_name = "WAIT"
    cur_opp_cid = 20
    exec_ok = exec_tot = 0
    last_infer_ms = 0.0
    last_hud_t = 0.0
    was_paused = False
    greedy_flag = 1 if args.selection == "greedy" else 0

    try:
        while True:
            live.control.heartbeat = time.monotonic()
            if not live.control.ready():
                if not was_paused:
                    print("\n[PAUSE] 检测到 F10 暂停，已释放 1P 按键（再按 F10 恢复）", flush=True)
                    was_paused = True
                time.sleep(0.05)
                continue
            elif was_paused:
                print("[RESUME] 已恢复 1P AI 控制！", flush=True)
                was_paused = False

            frames, _ = live.stream.read(require_resources=False)
            if not frames:
                time.sleep(0.002)
                continue

            payload = frames[-1][1]
            if payload.resources_frame is None:
                payload.resources_frame = live.stream._read_matching_resources(payload)

            s = from_payload(payload, live.debug.read_matching(payload, 0), 0)
            token = (s.pid, s.scene, s.round, s.frame)
            if token == last_token:
                time.sleep(0.001)
                continue
            last_token = token

            # Non-battle or non-Reimu safety guard: release all keys immediately!
            if not s.in_battle or s.character != 0 or s.hp <= 0 or s.opponent_hp <= 0 or payload.resources_frame is None:
                if round_active:
                    round_active = False
                    executor = BufferedActionExecutor()
                    current_raw = RawKeyState()
                    history.clear()
                    infer_dll.soku_infer_reset_state(infer_state)
                    live.send(current_raw)
                now = time.monotonic()
                if now - last_hud_t >= 2.0:
                    if s.in_battle and s.character != 0:
                        print(f"[等待] 当前 1P 角色={char_label(int(s.character))}（非灵梦 #0），AI 保持待机不介入...", flush=True)
                    last_hud_t = now
                time.sleep(0.005)
                continue

            if not round_active:
                round_active = True
                executor = BufferedActionExecutor()
                current_raw = RawKeyState()
                history.clear()
                infer_dll.soku_infer_reset_state(infer_state)
                raw_opp = int(s.opponent_character)
                cur_opp_cid = char_mapper.resolve(raw_opp)
                if force_cid is None and raw_opp not in char_remap and has_film and cur_opp_cid < 20 and cur_opp_cid not in trained_chars:
                    cur_opp_cid = 20
                print(
                    f"\n[开战] Round {s.round + 1} | 1P 灵梦 vs 2P 内存={char_label(raw_opp)} "
                    f"-> 模型FiLM输入={char_label(cur_opp_cid)} [{film_tag}]",
                    flush=True,
                )
                if script_expected_char is not None and raw_opp != script_expected_char:
                    print(
                        f"  [提示] 2P神AI脚本({args.ai_script})对应 {char_label(script_expected_char)}，"
                        f"但当前游戏内2P是 {char_label(raw_opp)}！模型已自动按真实内存角色切换对策。",
                        flush=True,
                    )
                ensure_godai_started()

            if s.combat_valid:
                addr = int(payload.combat.players[0].address)
                s = replace(s, pattern_locks=live.patterns.read(addr, s.round))
                seqs, height, grav, pose_f = live.patterns.input_phase_data(
                    addr, s.action, s.action_block, s.x, s.pose, s.action_frame,
                    snapshot_pose_frame=s.pose_frame,
                )
                s = replace(s, loaded_sequences=seqs, ground_height=height, gravity_y=grav, pose_frame=pose_f)

            s0 = executor.decorate_state(s)
            history.push(s0, payload, cur_opp_cid)

            if executor.busy and executor.awaiting_activation and executor._pending is None:
                reason = resolver.update_executor_permission(executor, s0)
                if reason:
                    executor.interrupt(reason)

            current_raw = executor.tick(s0)
            s0 = executor.decorate_state(s0)
            if executor.record is not None and not executor.busy:
                exec_tot += 1
                if str(executor.record.result) == "SUCCESS":
                    exec_ok += 1
                executor.record = None

            if gate.should_request_action(s0, executor):
                skip = False
                if executor.busy:
                    executor.finish_verification(s0)
                    current_raw = executor.output
                    if executor.record is not None and not executor.busy:
                        exec_tot += 1
                        if str(executor.record.result) == "SUCCESS":
                            exec_ok += 1
                        executor.record = None
                    if executor.input_recovery_active(s0):
                        current_raw = RawKeyState()
                        skip = True
                if not skip:
                    mask_u8_buf[:] = np.asarray(gate.mask.values, dtype=bool)
                    ti0 = time.perf_counter()
                    new_f, rst_c = history.get_incremental_frames()
                    n_f = len(new_f) if new_f is not None else 0
                    f_ptr = new_f.ctypes.data if n_f > 0 else 0
                    rc = infer_dll.soku_infer_step(
                        infer_state,
                        w_arr.ctypes.data,
                        f_ptr,
                        n_f,
                        rst_c,
                        mask_u8_buf.ctypes.data,
                        greedy_flag,
                        float(args.temperature),
                        ctypes.byref(rng_state),
                        ctypes.byref(c_act),
                        ctypes.byref(c_lp),
                        0,
                    )
                    last_infer_ms = (time.perf_counter() - ti0) * 1000.0
                    if rc != 0:
                        raise RuntimeError(f"soku_infer_step failed rc={rc}")
                    act_idx = int(c_act.value)
                    action = ACTION_ORDER[act_idx]
                    last_action_name = action.value
                    executor.start(action, s0, resolver.execution_context(action, s0))
                    reason = resolver.update_executor_permission(executor, s0)
                    if reason:
                        executor.interrupt(reason)
                    current_raw = executor.tick(s0)

            live.send(current_raw)

            now = time.monotonic()
            if now - last_hud_t >= 1.5:
                rate = 100.0 * exec_ok / max(1, exec_tot)
                print(
                    f"  [R{s.round+1} F{s.frame:5d}] HP {s.hp:5d} vs {s.opponent_hp:5d} | "
                    f"Score {s.score}-{int(payload.right.score)} | 对手={char_label(cur_opp_cid)} | "
                    f"动作={last_action_name:14s} | 推理={last_infer_ms:.2f}ms | 执行={rate:5.1f}%",
                    flush=True,
                )
                last_hud_t = now

    except KeyboardInterrupt:
        print("\n[EXIT] 收到 Ctrl+C，正在安全释放按键并退出...", flush=True)
    except BaseException:
        err_txt = traceback.format_exc()
        print("\n[ERROR] 运行发生异常:\n" + err_txt, flush=True)
        try:
            Path(r"fast_engine\play_live_last_error.log").write_text(err_txt, encoding="utf-8")
        except Exception:
            pass
    finally:
        try:
            live.send(RawKeyState())
        except Exception:
            pass
        try:
            live.close()
        except Exception:
            pass
        try:
            infer_dll.soku_infer_destroy_state(infer_state)
        except Exception:
            pass
        if ai_proc is not None and ai_proc.poll() is None:
            try:
                ai_proc.terminate()
                ai_proc.wait(timeout=2)
            except Exception:
                ai_proc.kill()
        if ai_log is not None:
            try: ai_log.close()
            except Exception: pass
        if gate_ev:
            k32.CloseHandle(gate_ev)
        print("[DONE] 已安全退出。", flush=True)


if __name__ == "__main__":
    main()
