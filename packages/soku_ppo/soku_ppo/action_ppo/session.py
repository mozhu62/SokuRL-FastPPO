"""读取双方状态，按对手模式分配输入所有权。"""
from dataclasses import replace
from collections import deque
import os
import time
from soku_ppo.action_level.actions import RawKeyState
from soku_ppo.action_level.state import from_payload
from .frame_history import FRAME_HISTORY


class DualSession:
    def __init__(self, pid, restart_config, opponent_spec):
        from soku_ppo.action_level.live import LiveSession
        from soku_ppo.action_level.patterns import PatternLockReader
        from soku_ppo.control import MenuRestart
        self.spec = opponent_spec
        self.base = LiveSession(pid, control_opponent=False)
        self.opponent = self.other_patterns = None
        self.last_token = None
        self.payload = None
        self.history_payloads = ()
        self._history_pending = deque(maxlen=FRAME_HISTORY)
        self._candidate = None
        self._sync_wait_since = None
        self.sync_waits = self.sync_releases = 0
        self.dropped = 0
        self.match_finished = False
        self.first_send = None
        self.opponent_receipts = 0
        self.input_receipts = 0
        self.first_self_send = None
        self.last_self_ack = None
        try:
            if self.spec.mode == "selfplay":
                from soku_ppo.opponent_bridge import OpponentBridge
                self.other_patterns = PatternLockReader(pid)
                self.opponent = OpponentBridge(pid)
                snapshot = self.opponent.snapshot()
                if snapshot["enabled"] and snapshot["heartbeat_age_ms"] < 2000:
                    self.opponent.close()
                    self.opponent = None
                    raise RuntimeError("2P 已有活跃控制器，不能覆盖")
            self.restart = MenuRestart(restart_config)
            self.base.control.confirm_key = restart_config["confirm_key"]
            self.base.control.external_opponent = self.spec.mode != "cpu"
            self.base.control.menu_hold_seconds = restart_config["hold_seconds"]
        except BaseException:
            self.close()
            raise

    def next_states(self, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.base.control.heartbeat = time.monotonic()
            if not self.base.control.ready():
                raise KeyboardInterrupt("F10 已暂停控制")
            frames, dropped = self.base.stream.read(require_resources=False)
            self.dropped += dropped
            if not frames and self._candidate is None:
                time.sleep(.001)
                continue
            # 批量读出的旧帧用于执行回执、奖励和感知历史，不再计作丢帧。
            for _, historical, _ in frames:
                historical.resources_frame = self.base.stream._read_matching_resources(historical)
                self.dropped += int(len(self._history_pending) == self._history_pending.maxlen)
                self._history_pending.append(historical)
            if frames:
                self._candidate = frames[-1][1]
            p = self._candidate
            if p.resources_frame is None:
                p.resources_frame = self.base.stream._read_matching_resources(p)
            if p.matchState == 2 and p.inBattle and p.resources_frame is None:
                self._wait_for_sync()
                continue
            states = []
            for side, reader in enumerate((self.base.patterns, self.other_patterns)):
                s = from_payload(p, self.base.debug.read_matching(p, side), side)
                if reader is not None and s.in_battle and s.combat_valid:
                    s = replace(s, pattern_locks=reader.read(int(p.combat.players[side].address), s.round))
                    sequences, height, gravity, pose_frame = reader.input_phase_data(int(p.combat.players[side].address), s.action, s.action_block, s.x, s.pose, s.action_frame, snapshot_pose_frame=s.pose_frame)
                    s = replace(s, loaded_sequences=sequences, ground_height=height, gravity_y=gravity, pose_frame=pose_frame)
                states.append(s)
            if states[0].in_battle:
                if self.base.debug.version != 2:
                    raise RuntimeError("非卡牌动作训练需要 InputDebug v2；请先部署新版 SokuDataBridge.dll 并重启游戏。旧 DLL 缺少受身/结界窗口，不能宣称完整动作训练已就绪")
                controlled = states if self.spec.mode == "selfplay" else states[:1]
                if any(not state.debug.native.observer_available for state in controlled):
                    raise RuntimeError("动作训练需要原生输入事件回读；请部署新版 DLL 并重启游戏，确认原生观测入口未被其他模组覆盖。")
                if any(not state.debug.runtime_available for state in controlled):
                    # 短暂发布错位时保持现有输入并重读同一候选，不用旧 flag 决策。
                    self._wait_for_sync()
                    continue
            if states[0].token == self.last_token:
                self._candidate = None
                continue
            self.payload, self.last_token = p, states[0].token
            self._candidate = None
            self._sync_wait_since = None
            if p.battleMode not in self.spec.battle_modes or (p.inBattle and p.matchState == 2 and p.battleSubMode not in self.spec.submodes):
                raise RuntimeError(f"对手模式 {self.spec.mode} 与游戏 mode={p.battleMode}/{p.battleSubMode} 不匹配")
            if states[0].in_battle and (states[0].character != 0 or
                    (self.spec.character is not None and states[1].character != self.spec.character)):
                raise RuntimeError(f"对局角色不匹配：1P 必须是灵梦，2P 需要 {self.spec.character}，实际角色为 {[s.character for s in states]}")
            if states[0].in_battle and self.first_self_send is not None:
                receipt = self.base.control.receipt()
                accepted = (receipt["status"] == 1 and receipt["owner"] == os.getpid()
                            and receipt["applied_sequence"] > 0 and receipt["bridge_age_ms"] < 1000)
                if accepted:
                    self.input_receipts += 1
                    self.last_self_ack = time.monotonic()
                # 帧快照与输入回执并非同一次发布，换回合时单次 status=0 不代表持续失联。
                elif time.monotonic() - (self.last_self_ack or self.first_self_send) > 2:
                    raise RuntimeError(f"1P DLL 未接收输入，mode={p.battleMode}/{p.battleSubMode}，回执={receipt}；请检查已加载 DLL 是否包含当前模式修复")
            elif not states[0].in_battle:
                self.first_self_send = None
                self.last_self_ack = None
            if self.opponent is not None and states[0].in_battle and self.first_send is not None:
                receipt = self.opponent.snapshot()
                accepted = (receipt["status"] == 1 and receipt["accepted_sender"] == os.getpid()
                            and receipt["applied_sequence"] > 0 and receipt["bridge_age_ms"] < 1000)
                if accepted:
                    self.opponent_receipts += 1
                elif receipt["status"] == 3 or time.monotonic() - self.first_send > 2:
                    raise RuntimeError("2P 未确认接收输入；不能把静止木偶当作 PPO self-play")
            elif not states[0].in_battle:
                self.first_send = None
            self.history_payloads = tuple(self._history_pending)
            self._history_pending.clear()
            return tuple(states)
        raise TimeoutError("未收到新鲜的双人游戏状态")

    def _wait_for_sync(self):
        self.sync_waits += 1
        now = time.monotonic()
        if self._sync_wait_since is None:
            self._sync_wait_since = now
        elif now - self._sync_wait_since >= .1:
            # 持续失联仍松键保护；正常几毫秒的旁路发布延迟不截断指令。
            self.release()
            self.sync_releases += 1
            self._sync_wait_since = now
        time.sleep(.001)

    def send(self, raws):
        self.base.send(raws[0])
        if (self.payload is not None and self.payload.inBattle and self.payload.matchState == 2
                and self.first_self_send is None):
            self.first_self_send = time.monotonic()
        # CPU 与神 AI 自行控制 2P，连中立键也不能写入其输入通道。
        if self.opponent is None:
            return
        h, v, a, b, c, d = raws[1].signature
        self.opponent.send(horizontal=h, vertical=v, buttons=a | b << 1 | c << 2 | d << 3)
        if self.payload is not None and self.payload.matchState == 2 and self.first_send is None:
            self.first_send = time.monotonic()

    def release(self):
        self.send((RawKeyState(), RawKeyState()))

    def menu_tick(self):
        p = self.payload
        if p.sceneId == 5 and p.matchState in (6, 7):
            self.match_finished = True
        if p.inBattle and p.matchState == 2:
            self.match_finished = False
        self.restart.tick(p, self.base.control, self.match_finished)

    def menu_status(self):
        menu = self.base.control.menu_restart
        return {**self.restart.diagnostics, "input_phase": menu.phase,
                "owns_foreground": menu.owned, "focus_activations": menu.activations,
                "confirm_key": self.base.control.confirm_key, "keys_sent": menu.sent,
                "scene": int(self.payload.sceneId) if self.payload else None,
                "match_state": int(self.payload.matchState) if self.payload else None}

    def close(self):
        if self.opponent:
            self.opponent.send(enabled=False)
            self.opponent.close()
            self.opponent = None
        if self.other_patterns:
            self.other_patterns.close()
        self.base.close()
