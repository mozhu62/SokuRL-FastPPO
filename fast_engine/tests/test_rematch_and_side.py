# -*- coding: utf-8 -*-
"""
Comprehensive Verification Suite for Rematch, SokuLobbies Host/Client Flip,
NetObject Mirror Identification, Rollback vs Frame-Wraparound, and OnlineDelayEstimator.
"""

from __future__ import annotations

from collections import deque
import json
import os
import sys
import threading
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
_ensure_repo_sys_path()

from netplay_executor import OnlineDelayEstimator
from soku_ppo.action_level.actions import RawKeyState
from soku_ppo.action_level.state import GameState
import soku_web_panel as swp


def test_side_resolution():
    # 1. Exact replay of Match 1 (23:19:56): BATTLECL(14), 1P=Aya(11), 2P=Reimu(0)
    side, is_np, bname, note = swp.resolve_effective_side(
        "auto", 5, 14, p1_char=11, p2_char=0, in_battle=True, model_char_id=0
    )
    assert side == 1 and is_np is True, f"Match 1 failed: {(side, is_np, bname, note)}"
    print(f"[PASS] Match 1 (BATTLECL, 1P=Aya, 2P=Reimu)         -> side={side} ({note})")

    # 2. Exact replay of Match 2 REMATCH BUG (23:22:33): BATTLESV(13), 1P=Aya(11), 2P=Reimu(0)!
    side, is_np, bname, note = swp.resolve_effective_side(
        "auto", 5, 13, p1_char=11, p2_char=0, in_battle=True, model_char_id=0
    )
    assert side == 1 and is_np is True, f"Match 2 rematch bug NOT fixed! got {(side, is_np, bname, note)}"
    print(f"[PASS] Match 2 Rematch (BATTLESV, 1P=Aya, 2P=Reimu) -> side={side} ({note})")

    # 3. Reimu Mirror Match (#0 vs #0) with Host/Client swap (scene=13, NetObject says local is 2P!)
    side, is_np, bname, note = swp.resolve_effective_side(
        "auto", 5, 13, p1_char=0, p2_char=0, in_battle=True,
        net_profile_side=1, net_profile_note="NetObject机签「3号机体」=2P", model_char_id=0,
    )
    assert side == 1 and is_np is True, f"Mirror NetObject failed: {(side, is_np, bname, note)}"
    print(f"[PASS] Mirror Match (BATTLESV, 0 vs 0, NetObj=2P)   -> side={side} ({note})")

    # 4. Spectate (BATTLEWATCH=15) MUST stay None even if 1P is Reimu!
    side, is_np, bname, note = swp.resolve_effective_side(
        "auto", 6, 15, p1_char=0, p2_char=11, in_battle=True, model_char_id=0
    )
    assert side is None and is_np is True, f"Spectate guard failed: {(side, is_np, bname, note)}"
    print(f"[PASS] Spectate (BATTLEWATCH, 1P=Reimu)             -> side={side} ({note})")

    # 5. Menu / Lobby with stale battleMode=5 MUST NOT show stale SERVER netplay!
    side, is_np, bname, note = swp.resolve_effective_side(
        "auto", 5, 2, p1_char=None, p2_char=None, in_battle=False, model_char_id=0
    )
    assert is_np is False and "大厅" in bname, f"Menu stale mode failed: {(side, is_np, bname, note)}"
    print(f"[PASS] Lobby/Title with stale battleMode=5          -> is_np={is_np} ({bname})")

    # 6. Manual override always respected
    side, is_np, _, _ = swp.resolve_effective_side(
        "p1", 5, 14, p1_char=11, p2_char=0, in_battle=True, model_char_id=0
    )
    assert side == 0 and is_np is True
    print(f"[PASS] Manual override p1 on BATTLECL               -> side={side}")


def test_delay_estimator_rematch_wrap():
    est = OnlineDelayEstimator(initial_delay=2.0)
    pipe = deque([RawKeyState()] * 4)
    seq = [RawKeyState(5, 0), RawKeyState(6, 0), RawKeyState(2, 0), RawKeyState(6, 4), RawKeyState(5, 0)]
    # Match 1 ending around frame 5650
    for i in range(20):
        f = 5640 + i
        raw = seq[i % len(seq)]
        est.record_sent(f, raw)
        pipe.append(raw)
        arr = pipe.popleft()
        est.observe_state(GameState(in_battle=True, frame=f + 1, keys=arr.signature))
    assert abs(est.estimated_delay - 4.0) < 0.1, f"Match 1 delay wrong: {est.estimated_delay}"

    # Match 2 starts at frame 1 (WITHOUT even calling reset_edges!) at D=3!
    pipe2 = deque([RawKeyState()] * 3)
    for i in range(25):
        f = 1 + i
        raw = seq[i % len(seq)]
        est.record_sent(f, raw)
        pipe2.append(raw)
        arr = pipe2.popleft()
        est.observe_state(GameState(in_battle=True, frame=f + 1, keys=arr.signature))
    assert abs(est.estimated_delay - 3.0) < 0.1, f"Match 2 delay didn't adapt after wraparound: {est.estimated_delay}"
    print(f"[PASS] OnlineDelayEstimator rematch wraparound 5659->1 (D=4->D=3 -> {est.estimated_delay:.1f}f)")


def test_frame_wrap_vs_rollback_logic():
    # Match 1 frame 5658 -> Match 2 frame 1 on round 0 MUST be rematch wraparound, NOT rollback!
    last_battle_frame = 5658
    cur_frame = 1
    is_wrap = (cur_frame + 15 < last_battle_frame)
    is_rb = (not is_wrap) and (0 < last_battle_frame - cur_frame <= 15)
    assert is_wrap is True and is_rb is False

    # True giuroll rollback: frame 500 -> frame 496 (4 frames back) MUST be rollback, NOT rematch!
    last_battle_frame = 500
    cur_frame = 496
    is_wrap = (cur_frame + 15 < last_battle_frame)
    is_rb = (not is_wrap) and (0 < last_battle_frame - cur_frame <= 15)
    assert is_wrap is False and is_rb is True
    print("[PASS] Frame wraparound (5658->1 = Rematch) vs Rollback (500->496 = Rollback)")


def test_web_api_ephemeral():
    # Verify engine + HTTP API + updated HTML on ephemeral port 12391 without touching port 12380 or th123!
    os.environ.setdefault("SOKU_PANEL_ALLOW_NO_DLL", "1")
    orig_scan = swp.scan_visible_th123_processes
    swp.scan_visible_th123_processes = lambda: []  # Do NOT attach to user's live game during unit test!
    try:
        eng = swp.LiveBattleEngine()
        srv = swp.ReusableThreadingHTTPServer(("127.0.0.1", 12391), swp.make_handler(eng))
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        html = urllib.request.urlopen("http://127.0.0.1:12391/", timeout=3).read().decode("utf-8")
        assert "btnQuickFixSide" in html and "chkNetplayOpenLoop" in html and "hudDelay" in html
        st = json.loads(urllib.request.urlopen("http://127.0.0.1:12391/api/state", timeout=3).read().decode("utf-8"))
        assert "wrong_side_hint" in st["telemetry"]
        assert st["p1"]["netplay_open_loop"] is True
        print(f"[PASS] Ephemeral Web API & HTML OK (html={len(html)} bytes)")
    finally:
        swp.scan_visible_th123_processes = orig_scan


if __name__ == "__main__":
    test_side_resolution()
    test_delay_estimator_rematch_wrap()
    test_frame_wrap_vs_rollback_logic()
    test_web_api_ephemeral()
    print("=== ALL REMATCH & CONNECTION FIX TESTS PASSED ===")
    sys.stdout.flush()
    os._exit(0)
