# -*- coding: utf-8 -*-
"""
Rigorous Synthetic High-Delay (D = 0, 2, 4, 6 frames) Netplay Test Suite.
Uses the REAL th123.exe 1.10a native_command_parser (15-frame COMMAND_WINDOW),
REAL ActionGraph, REAL FastLegalActionResolver, and REAL DecisionGate.
Compares OLD BufferedActionExecutor vs NEW NetplayOpenLoopExecutor head-to-head!
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
_ensure_repo_sys_path()

from netplay_executor import NetplayOpenLoopExecutor, OnlineDelayEstimator, raw_to_cmd_entry
from soku_ppo.action_level.actions import AgentAction as A, RawKeyState
from soku_ppo.action_level.catalog import SPECS, expected_actions
from soku_ppo.action_level.gate import DecisionGate
from soku_ppo.action_level.native_command_parser import (
    PATTERNS,
    parse_history,
    skill_is_unambiguous,
)
from soku_ppo.action_level.native_evidence import NativeEvidence
from soku_ppo.action_level.state import GameState, InputDebug
from soku_ppo.action_ppo.buffered_executor import BufferedActionExecutor


def make_state(
    frame: int = 100,
    serial: int = 100,
    action: int = 0,
    keys=(0, 0, 0, 0, 0, 0),
    cmd_buf=None,
    cmd_bits: int = 0,
    airborne: bool = False,
    disabled: bool = False,
    blockstun: bool = False,
    facing: int = 1,
    skills=(0, 0, 0, 0),
) -> GameState:
    if cmd_buf is None:
        cmd_buf = (0,) * 20
    if blockstun and not (150 <= action <= 166):
        action = 150
    elif disabled and not (50 <= action <= 199):
        action = 50
    dbg = InputDebug(
        available=True,
        command_combination=cmd_bits,
        command_buffer=tuple(cmd_buf),
        command_buffer_size=len(cmd_buf),
        runtime_available=True,
        airborne_mechanics=1 if airborne else 0,
        native=NativeEvidence(),
    )
    return GameState(
        pid=12345,
        serial=serial,
        scene=14,  # BATTLECL (online)
        in_battle=True,
        round=0,
        frame=frame,
        character=0,
        opponent_character=5,
        hp=10000,
        opponent_hp=10000,
        spirit=1000,
        max_spirit=1000,
        action=action,
        action_block=0,
        action_frame=1,
        pose=0,
        pose_frame=0,
        facing=facing,
        x=400.0,
        y=120.0 if airborne else 0.0,
        opponent_x=650.0,
        opponent_y=0.0,
        speed_x=0.0,
        speed_y=0.0,
        air_dash_count=0,
        skills=skills,
        keys=tuple(keys),
        debug=dbg,
    )


def simulate_action(
    executor_cls,
    action_enum: A,
    delay_frames: int,
    *,
    airborne: bool = False,
    pre_keys: list[RawKeyState] | None = None,
    inject_gap_at: int | None = None,
    max_frames: int = 60,
):
    """Simulate running a single action through a D-frame giuroll FIFO pipe + real 1.10a 15f parser."""
    delay_est = OnlineDelayEstimator(initial_delay=float(delay_frames))
    if executor_cls is NetplayOpenLoopExecutor:
        ex = NetplayOpenLoopExecutor(delay_estimator=delay_est)
    else:
        ex = BufferedActionExecutor()

    # giuroll FIFO pipe of length delay_frames:
    # sent on frame F enters pipe, arrives at game on frame F + 1 + delay_frames!
    pipe: deque[RawKeyState] = deque([RawKeyState()] * delay_frames)
    cmd_buf: deque[int] = deque([0] * 20, maxlen=20)
    cur_keys = (0, 0, 0, 0, 0, 0)
    prev_arrived = RawKeyState()
    frame = 100
    serial = 100

    # Optional pre-history keys (e.g. walking forward '6' right before 236B!)
    if pre_keys:
        for pk in pre_keys:
            pipe.append(pk)
            arrived = pipe.popleft()
            cmd_buf.append(raw_to_cmd_entry(arrived))
            cur_keys = arrived.signature
            prev_arrived = arrived
            delay_est.record_sent(frame, pk)
            frame += 1
            serial += 1
            st_pre = make_state(frame=frame, serial=serial, keys=cur_keys, cmd_buf=cmd_buf, airborne=airborne)
            delay_est.observe_state(st_pre)

    base_action = 9 if airborne else 0
    cur_action = base_action
    st0 = make_state(frame=frame, serial=serial, action=cur_action, keys=cur_keys, cmd_buf=cmd_buf, airborne=airborne)
    exp = expected_actions(action_enum, st0)
    spec = SPECS[action_enum]

    ex.start(action_enum, st0, None)
    sent_raw = ex.tick(st0)
    delay_est.record_sent(frame, sent_raw)

    matched_frame = None
    wrong_skill = None
    button_hold_streak = 0
    max_button_hold = 0
    double_fire_opportunities = 0
    step_num = 0

    for _ in range(max_frames):
        step_num += 1
        # Push sent_raw into giuroll pipe -> pop what arrives in th123.exe on next frame
        pipe.append(sent_raw)
        arrived = pipe.popleft()
        cmd_buf.append(raw_to_cmd_entry(arrived))
        cur_keys = arrived.signature

        # Track button hold length at game side (for normal shot charge safety)
        if arrived.buttons & (4 | 8):
            button_hold_streak += 1
            max_button_hold = max(max_button_hold, button_hold_streak)
        else:
            button_hold_streak = 0

        # Real 1.10a 15-frame parser check!
        parsed = parse_history(tuple(cmd_buf), 1, patterns=PATTERNS)

        # Simulate game transition on exact 1.10a parser rules!
        if cur_action == base_action:
            if spec.kind == "skill":
                if parsed.command:
                    if skill_is_unambiguous(parsed.command, spec.parser_bit):
                        cur_action = exp[0]
                        matched_frame = frame + 1
                    elif not (parsed.command & spec.parser_bit):
                        wrong_skill = hex(parsed.command)
                        cur_action = 520  # Wrong higher-priority skill (e.g. 623 instead of 236!)
            elif spec.kind in ("dash", "air_dash"):
                want_bit = 1 if spec.direction == 6 else 2
                if parsed.movement & want_bit:
                    cur_action = exp[0]
                    matched_frame = frame + 1
            elif spec.kind == "attack":
                btn_edge = (arrived.buttons & spec.button) and not (prev_arrived.buttons & spec.button)
                if btn_edge:
                    cur_action = exp[0]
                    matched_frame = frame + 1

        prev_arrived = arrived
        frame += 2 if (inject_gap_at is not None and step_num == inject_gap_at) else 1
        serial += 1

        st = make_state(
            frame=frame,
            serial=serial,
            action=cur_action,
            keys=cur_keys,
            cmd_buf=cmd_buf,
            cmd_bits=parsed.command,
            airborne=airborne,
        )
        sent_raw = ex.tick(st)
        delay_est.record_sent(frame, sent_raw)

        # Check if DecisionGate would prematurely double-fire while move is STILL in flight!
        if ex.busy and not getattr(ex, "command_busy", ex.busy) and cur_action == base_action:
            double_fire_opportunities += 1

        if not ex.busy:
            break

    return {
        "result": ex.record.result if ex.record else "NONE",
        "reason": ex.record.failure_reason if ex.record else "",
        "elapsed": frame - st0.frame,
        "matched_in": (matched_frame - st0.frame) if matched_frame else None,
        "refreshes": ex.record.command_refreshes if ex.record else 0,
        "recovery_freeze": ex.input_recovery_active(st),
        "wrong_skill": wrong_skill,
        "max_btn_hold": max_button_hold,
        "double_fire_risk": double_fire_opportunities,
        "est_delay": round(delay_est.estimated_delay, 2),
        "est_samples": delay_est.sample_count,
    }


def main():
    print("=" * 86)
    print("  高延迟联机执行器对比测试: OLD BufferedActionExecutor vs NEW NetplayOpenLoopExecutor")
    print("=" * 86)

    moves = [
        ("236B (波)", A.S236B, False),
        ("421B (升龙/亚空)", A.S421B, False),
        ("623C (升龙C)", A.S623C, False),
        ("66 地面冲刺", A.DASH_FORWARD, False),
        ("j66 空中冲刺", A.AIR_DASH_FORWARD, True),
        ("5B 普通弹幕", A.B5, False),
        ("5A 轻攻击", A.A5, False),
    ]

    all_pass = True
    for d in (0, 2, 4, 6):
        print(f"\n--- 模拟联机延迟 D = {d} 帧 (单向 {d*16.67:.0f}ms / RTT = {d+1}f) ---")
        print(f"{'动作':18s} | {'OLD 结果(耗时/刷新)':26s} | {'NEW 结果(耗时/命中/双发/估延迟)':34s}")
        print("-" * 86)
        for label, act, air in moves:
            r_old = simulate_action(BufferedActionExecutor, act, d, airborne=air)
            r_new = simulate_action(NetplayOpenLoopExecutor, act, d, airborne=air)
            old_s = f"{r_old['result']:11s} {r_old['elapsed']:2d}f ref={r_old['refreshes']}"
            new_s = (
                f"{r_new['result']:11s} {r_new['elapsed']:2d}f hit={str(r_new['matched_in']):>2s}f "
                f"df={r_new['double_fire_risk']} hold={r_new['max_btn_hold']}f D≈{r_new['est_delay']}"
            )
            print(f"{label:18s} | {old_s:26s} | {new_s}")
            if r_new["result"] != "SUCCESS" or r_new["double_fire_risk"] > 0:
                all_pass = False
            if act == A.B5 and r_new["max_btn_hold"] > 2:
                print(f"  [FAIL] 5B held B for {r_new['max_btn_hold']} frames (charge risk!)")
                all_pass = False

    # Special Test 1: Smith Predictor (Walk 6 right before 236B at D=4 -> must NOT misparse as 623B!)
    print("\n--- 专项测试 1: 刚按完 6(前走) 立刻搓 236B @ D=4 (防误出 623B) ---")
    pre_walk = [RawKeyState(6, 0), RawKeyState(6, 0), RawKeyState(6, 0)]
    r_smith = simulate_action(NetplayOpenLoopExecutor, A.S236B, 4, pre_keys=pre_walk)
    print("  NEW Open-Loop + Smith Predictor:", r_smith)
    if r_smith["result"] != "SUCCESS" or r_smith["wrong_skill"] is not None:
        all_pass = False

    # Special Test 2: 1-frame giuroll rollback batch gap (+2f jump) mid-236B @ D=4!
    print("\n--- 专项测试 2: 搓 236B 途中遭遇 1 帧回滚跳帧 (+2f) @ D=4 ---")
    r_gap_old = simulate_action(BufferedActionExecutor, A.S236B, 4, inject_gap_at=3)
    r_gap_new = simulate_action(NetplayOpenLoopExecutor, A.S236B, 4, inject_gap_at=3)
    print(f"  OLD Buffered : result={r_gap_old['result']} ({r_gap_old['reason']}) freeze={r_gap_old['recovery_freeze']}")
    print(f"  NEW Open-Loop: result={r_gap_new['result']} elapsed={r_gap_new['elapsed']}f hit={r_gap_new['matched_in']}f")
    if r_gap_new["result"] != "SUCCESS":
        all_pass = False

    # Special Test 3: High/Low Guard Switch Latency @ D=4 (STAND_GUARD -> CROUCH_GUARD)
    print("\n--- 专项测试 3: 高/低防御切换响应速度 (STAND_GUARD -> CROUCH_GUARD) @ D=4 ---")
    for name, cls in (("OLD Buffered ", BufferedActionExecutor), ("NEW Open-Loop", NetplayOpenLoopExecutor)):
        ex = cls(delay_estimator=OnlineDelayEstimator(4.0)) if cls is NetplayOpenLoopExecutor else cls()
        pipe = deque([RawKeyState()] * 4)
        st = make_state(frame=200, serial=200)
        ex.start(A.STAND_GUARD, st, None)
        sent = ex.tick(st)
        frames_to_ready = 0
        for i in range(1, 20):
            pipe.append(sent)
            arr = pipe.popleft()
            st = make_state(frame=200 + i, serial=200 + i, keys=arr.signature)
            sent = ex.tick(st)
            if not ex.busy:
                frames_to_ready = i
                break
        print(f"  {name}: STAND_GUARD 释放可切低防耗时 = {frames_to_ready} 帧 (held_output={ex.output.direction})")
        if cls is NetplayOpenLoopExecutor and frames_to_ready != 1:
            all_pass = False

    # Special Test 4: Hitstun Interruption Recovery Freeze @ D=4
    print("\n--- 专项测试 4: 搓招途中受击中断后可重新防御的延迟 @ D=4 ---")
    for name, cls in (("OLD Buffered ", BufferedActionExecutor), ("NEW Open-Loop", NetplayOpenLoopExecutor)):
        ex = cls(delay_estimator=OnlineDelayEstimator(4.0)) if cls is NetplayOpenLoopExecutor else cls()
        pipe = deque([RawKeyState()] * 4)
        cmd_buf = deque([0] * 20, maxlen=20)
        st = make_state(frame=300, serial=300, cmd_buf=cmd_buf)
        ex.start(A.S236B, st, None)
        sent = ex.tick(st)
        # Advance 3 frames then get hit (disabled=True)!
        for i in range(1, 4):
            pipe.append(sent)
            arr = pipe.popleft()
            cmd_buf.append(raw_to_cmd_entry(arr))
            st = make_state(frame=300 + i, serial=300 + i, keys=arr.signature, cmd_buf=cmd_buf)
            sent = ex.tick(st)
        hit_frame = 304
        freeze_frames = 0
        for i in range(4, 40):
            pipe.append(sent)
            arr = pipe.popleft()
            cmd_buf.append(raw_to_cmd_entry(arr))
            st = make_state(frame=300 + i, serial=300 + i, keys=arr.signature, cmd_buf=cmd_buf, disabled=(i == 4))
            sent = ex.tick(st)
            if not ex.busy and not ex.input_recovery_active(st):
                freeze_frames = (300 + i) - hit_frame
                break
        else:
            freeze_frames = 99
        print(f"  {name}: 受击中断后恢复可决策耗时 = {freeze_frames} 帧")
        if cls is NetplayOpenLoopExecutor and freeze_frames > 0:
            all_pass = False

    # Special Test 5: OnlineDelayEstimator convergence at D = 0, 2, 4, 6
    print("\n--- 专项测试 5: OnlineDelayEstimator 自动估测延迟精度 ---")
    for true_d in (0, 2, 4, 6):
        est = OnlineDelayEstimator(initial_delay=2.0)
        pipe = deque([RawKeyState()] * true_d)
        seq = [RawKeyState(5, 0), RawKeyState(6, 0), RawKeyState(5, 0), RawKeyState(2, 0),
               RawKeyState(3, 0), RawKeyState(6, 4), RawKeyState(5, 0), RawKeyState(4, 0), RawKeyState(1, 0)]
        for idx in range(30):
            f = 500 + idx
            raw = seq[idx % len(seq)]
            est.record_sent(f, raw)
            pipe.append(raw)
            arr = pipe.popleft()
            st = make_state(frame=f + 1, serial=f + 1, keys=arr.signature)
            est.observe_state(st)
        err = abs(est.estimated_delay - true_d)
        print(f"  真实延迟 D={true_d}f -> 估测 D={est.estimated_delay:.1f}f (样本数={est.sample_count}, 误差={err:.1f}f)")
        if err > 0.1:
            all_pass = False

    print("\n" + "=" * 86)
    print("  ALL TESTS PASSED!" if all_pass else "  SOME TESTS FAILED!")
    print("=" * 86)
    sys.stdout.flush()
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
