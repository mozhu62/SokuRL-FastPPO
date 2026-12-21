"""15-second Session-1 live verification of all 4 unlocked Super-Reaction God AIs
(01_marisa, 05_youmu, 02_sakuya, 00_reimuEX1) on Stage 0!
Verifies: zero Lua errors, Super-Reaction banner printed, zero react_wait sleeps, real combat HP changes.
"""
import ctypes
from dataclasses import replace
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
_ensure_repo_sys_path()

GAME_DIR = r"C:\FXTZ_FAST_GAME"
GAME_EXE = r"C:\FXTZ_FAST_GAME\th123.exe"
GODAI_PACK = Path(os.environ.get("SOKU_GODAI_PACK_DIR", str(Path(__file__).resolve().parent / "godai_pack")))
CKPT = Path(str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v2.pt"))
GRAPH_PATH = Path(str(Path(__file__).resolve().parent.parent / "configs" / "reimu_noncard_graph.json"))
LOG_DIR = Path(__file__).resolve().parent.parent / "outputs" / "verify_unlocked_logs"


def run_one(env_id: int, p2_char: int, ai_script: str, run_secs: float, gate_name: str, out_q):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
    _ensure_repo_sys_path()

    import torch
    torch.set_num_threads(1)

    from test_fast_soku import open_shm, close_shm
    from fast_ppo_mp import Side0KeyframeHistory
    from soku_ppo.action_level.actions import ACTION_ORDER, RawKeyState
    from soku_ppo.action_level.gate import DecisionGate
    from soku_ppo.action_level.graph import ActionGraph
    from soku_ppo.action_level.live import LiveSession
    from soku_ppo.action_level.resolver import LegalActionResolver
    from soku_ppo.action_level.state import from_payload
    from soku_ppo.action_ppo.buffered_executor import BufferedActionExecutor
    from soku_ppo.action_ppo.keyframe_model import KeyframeActorCritic

    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass

    k32 = ctypes.windll.kernel32
    k32.OpenEventW.restype = ctypes.c_void_p
    k32.OpenEventW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetEvent.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ai_log_path = LOG_DIR / f"env{env_id}_{Path(ai_script).stem}.log"
    game = ai_proc = live = None
    h = ptr = shm = obs_ev = act_ev = None
    ai_log_fh = None

    try:
        pkg = torch.load(CKPT, map_location="cpu", weights_only=False)
        norm = pkg["normalization"]
        actor = KeyframeActorCritic(norm).eval()
        actor.load_state_dict(pkg["weights"], strict=True)
        actor.clear_inference_cache()
        _orig_enc = actor.backbone.encode_objects
        def _fast_enc(obs_dict):
            return _orig_enc({k: v[:, -1:] for k, v in obs_dict.items() if "_object_" in k})
        actor.backbone.encode_objects = _fast_enc

        graph = ActionGraph(GRAPH_PATH)
        resolver = LegalActionResolver(graph)
        gate = DecisionGate(resolver, free_selection=False)
        ex = BufferedActionExecutor()
        hist = Side0KeyframeHistory(norm)

        env = os.environ.copy()
        env.update({
            "SOKU_FAST_PASSTHROUGH": "1",
            "SOKU_FAST_LOCKSTEP": "1",
            "SOKU_FAST_AI_LOCKSTEP": "0",
            "SOKU_FAST_INTERVAL": "1",
            "SOKU_FAST_MODE": "0",
            "SOKU_FAST_P1": "0",
            "SOKU_FAST_P2": str(p2_char),
            "SOKU_FAST_HIDE": "1",
            "SOKU_PATCH_NORENDER": "1",
            "SOKU_PATCH_UNCAP": "1",
        })
        game = subprocess.Popen([GAME_EXE], cwd=GAME_DIR, env=env)
        h, ptr, shm = open_shm(game.pid, timeout=25.0)
        if not shm:
            raise RuntimeError(f"SHM timeout pid={game.pid}")

        obs_ev = k32.OpenEventW(0x00100002, 0, f"Local\\SokuFastTrain.Obs.{game.pid}")
        act_ev = k32.OpenEventW(0x00100002, 0, f"Local\\SokuFastTrain.Act.{game.pid}")

        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 40.0:
            if game.poll() is not None:
                raise RuntimeError(f"game exited early rc={game.returncode}")
            if shm.obsSeq >= 1:
                break
            time.sleep(0.05)
        if shm.obsSeq < 1:
            raise TimeoutError(f"timed out waiting for Battle Frame 0 (scene={shm.sceneId})")

        stage_id = int(shm.stageId)
        live = LiveSession(game.pid, control_opponent=False)

        ai_log_fh = open(ai_log_path, "wb")
        ai_proc = subprocess.Popen(
            [
                str(GODAI_PACK / "th123_ai_fast_lockstep.exe"),
                "--pid", str(game.pid),
                "--player", "2",
                "--input-backend", "bridge",
                "--script", ai_script,
                "--start-gate", gate_name,
                "--lockstep",
            ],
            cwd=str(GODAI_PACK),
            stdin=subprocess.DEVNULL,
            stdout=ai_log_fh,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 20.0:
            if ai_proc.poll() is not None:
                raise RuntimeError(f"God AI exited early rc={ai_proc.returncode}")
            if shm.aiLockstepEnabled == 1:
                break
            time.sleep(0.02)
        if shm.aiLockstepEnabled != 1:
            raise TimeoutError("God AI failed to attach lockstep")

        cur_seq = int(shm.obsSeq)
        bf0 = int(shm.totalBattleFrames)
        t_battle0 = time.perf_counter()
        decisions = 0
        dmg_dealt = 0
        dmg_recv = 0
        prev_hp = None
        prev_opp_hp = None
        cur_raw = RawKeyState()

        while time.perf_counter() - t_battle0 < run_secs:
            live.control.heartbeat = time.monotonic()
            frames, _ = live.stream.read(require_resources=False)
            payload = frames[-1][1] if frames else None
            if payload is not None and payload.resources_frame is None:
                payload.resources_frame = live.stream._read_matching_resources(payload)

            if payload is not None and payload.resources_frame is not None:
                s = from_payload(payload, live.debug.read_matching(payload, 0), 0)
                if s.in_battle and s.hp > 0 and s.opponent_hp > 0:
                    if prev_hp is not None:
                        if s.hp < prev_hp:
                            dmg_recv += prev_hp - s.hp
                        if s.opponent_hp < prev_opp_hp:
                            dmg_dealt += prev_opp_hp - s.opponent_hp
                    prev_hp, prev_opp_hp = s.hp, s.opponent_hp
                    if s.combat_valid:
                        addr = int(payload.combat.players[0].address)
                        s = replace(s, pattern_locks=live.patterns.read(addr, s.round))
                        seqs, height, grav, pose_f = live.patterns.input_phase_data(
                            addr, s.action, s.action_block, s.x, s.pose, s.action_frame,
                            snapshot_pose_frame=s.pose_frame,
                        )
                        s = replace(s, loaded_sequences=seqs, ground_height=height, gravity_y=grav, pose_frame=pose_f)
                    st = ex.decorate_state(s)
                    hist.push(st, payload)
                    if ex.busy and ex.awaiting_activation and ex._pending is None:
                        reason = resolver.update_executor_permission(ex, st)
                        if reason:
                            ex.interrupt(reason)
                    cur_raw = ex.tick(st)
                    st = ex.decorate_state(st)
                    if gate.should_request_action(st, ex):
                        skip = False
                        if ex.busy:
                            ex.finish_verification(st)
                            cur_raw = ex.output
                            if ex.input_recovery_active(st):
                                cur_raw = RawKeyState()
                                skip = True
                        if not skip:
                            mask_vals = np.asarray(gate.mask.values, dtype=bool)
                            obs = hist.observation(st, mask_vals)
                            with torch.inference_mode():
                                dist, _ = actor.live_distribution(obs)
                                act_idx = int(dist.probs.argmax(-1).item())
                            decisions += 1
                            action = ACTION_ORDER[act_idx]
                            ex.start(action, st, resolver.execution_context(action, st))
                            reason = resolver.update_executor_permission(ex, st)
                            if reason:
                                ex.interrupt(reason)
                            cur_raw = ex.tick(st)
                else:
                    prev_hp = prev_opp_hp = None
                    cur_raw = RawKeyState()
                    ex = BufferedActionExecutor()
                    hist.clear()
                    actor.clear_inference_cache()
            else:
                cur_raw = RawKeyState()

            live.send(cur_raw)
            shm.actSeq = cur_seq
            k32.SetEvent(act_ev)
            t_w = time.perf_counter()
            while int(shm.obsSeq) == cur_seq and time.perf_counter() - t_w < 5.0:
                k32.WaitForSingleObject(obs_ev, 20)
            cur_seq = int(shm.obsSeq)

        elapsed = time.perf_counter() - t_battle0
        bf = int(shm.totalBattleFrames) - bf0
        out_q.put(dict(
            env_id=env_id, script=ai_script, p2_char=p2_char, stage_id=stage_id,
            bf=bf, elapsed=elapsed, fps=bf / max(elapsed, 1e-6),
            decisions=decisions, dmg_dealt=dmg_dealt, dmg_recv=dmg_recv,
            ai_log=str(ai_log_path), ai_rc=ai_proc.poll(),
        ))
    except Exception:
        out_q.put(dict(env_id=env_id, script=ai_script, error=traceback.format_exc(), ai_log=str(ai_log_path)))
    finally:
        try:
            if shm is not None:
                shm.lockstepEnabled = 0
                shm.aiLockstepEnabled = 0
                if act_ev:
                    k32.SetEvent(act_ev)
        except Exception:
            pass
        if live:
            try: live.close()
            except Exception: pass
        if obs_ev: k32.CloseHandle(obs_ev)
        if act_ev: k32.CloseHandle(act_ev)
        if h: close_shm(h, ptr)
        for p in (ai_proc, game):
            if p and p.poll() is None:
                try: p.terminate()
                except Exception: pass
        for p in (ai_proc, game):
            if p:
                try: p.wait(timeout=2)
                except Exception:
                    try: p.kill()
                    except Exception: pass
        if ai_log_fh:
            try: ai_log_fh.close()
            except Exception: pass


def main():
    k32 = ctypes.windll.kernel32
    k32.CreateEventW.restype = ctypes.c_void_p
    k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    gate_name = f"Local\\SokuVerifyGate.{os.getpid()}.{time.time_ns()}"
    gate_ev = k32.CreateEventW(None, 1, 1, gate_name)

    targets = [
        (0, 1, "script/01_marisa_main.ai"),
        (1, 5, "script/05_youmu_main.ai"),
        (2, 2, "script/02_sakuya_main.ai"),
        (3, 0, "script/00_reimuEX1_main.ai"),
    ]
    q = mp.Queue()
    procs = []
    for eid, ch, sc in targets:
        p = mp.Process(target=run_one, args=(eid, ch, sc, 15.0, gate_name, q))
        p.start()
        procs.append(p)
        time.sleep(0.5)

    results = []
    for _ in targets:
        results.append(q.get(timeout=90))
    for p in procs:
        p.join(timeout=10)
    k32.CloseHandle(gate_ev)

    results.sort(key=lambda r: r["env_id"])
    tot_fps = 0.0
    print("=== 4-SCRIPT UNLOCKED SUPER-REACTION LIVE VERIFICATION ===")
    for r in results:
        if "error" in r:
            print(f"[ENV {r['env_id']}] {r['script']} ERROR:\n{r['error']}")
            continue
        tot_fps += r["fps"]
        log_txt = Path(r["ai_log"]).read_bytes().decode("cp932", errors="replace")
        lines = log_txt.splitlines()
        has_super = any("\u8d85\u53cd\u5fdc" in l for l in lines[:40])
        has_normal = any("\u901a\u5e38\u30e2\u30fc\u30c9" in l for l in lines[:40])
        has_wait = any("\u53cd\u5fdc\u5f85\u3061" in l for l in lines)
        has_lua_err = any(("error" in l.lower() or "syntax" in l.lower() or "attempt to" in l.lower()) for l in lines)
        print(
            f"[ENV {r['env_id']}] {r['script']} (p2={r['p2_char']}, stage={r['stage_id']}): "
            f"bf={r['bf']} fps={r['fps']:.1f} dec={r['decisions']} dmg={r['dmg_dealt']}/{r['dmg_recv']} "
            f"| SUPER={has_super} NORMAL={has_normal} WAIT_SLEEP={has_wait} LUA_ERR={has_lua_err} ai_rc={r['ai_rc']}"
        )
        for l in lines[:14]:
            if l.strip():
                print("   |", l)
    print(f"TOTAL 4-WINDOW FPS = {tot_fps:.1f} ({tot_fps/4:.1f} FPS/window)")


if __name__ == "__main__":
    mp.freeze_support()
    main()
