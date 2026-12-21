import time
from dataclasses import replace
from .actions import RawKeyState
from .input_debug import InputDebugClient
from .state import from_payload
from .patterns import PatternLockReader


class LiveSession:
    def __init__(self, pid, control_opponent=True):
        from soku_ppo.frame_stream import FrameStream
        from soku_ppo.bridge_control import BridgeControl
        from soku_ppo.opponent_bridge import OpponentBridge
        self.stream = FrameStream(pid)
        self.debug = InputDebugClient(pid)
        self.patterns = PatternLockReader(pid)
        self.control = self.opponent = None
        self.opponent_owned = False
        self.state = None
        self.dropped = 0
        self.guard_opponent = False
        self.practice = False
        try:
            self.control = BridgeControl({"restart": {"hold_seconds": 0.1, "confirm_key": "A", "rules": []},
                                          "environment": {"opponent": "dummy"}}, pid)
            if control_opponent:
                frames, _ = self.stream.read(require_resources=True)
                if not frames:
                    raise RuntimeError("未读到模式快照，拒绝盲目接管 2P")
                self.practice = int(frames[-1][1].battleMode) == 8
                if not self.practice:
                    self.opponent = OpponentBridge(pid)
                    snapshot = self.opponent.snapshot()
                    if snapshot["enabled"] and snapshot["heartbeat_age_ms"] < 2000:
                        raise RuntimeError("2P 通道已有活跃控制器，不能覆盖其输入")
                    self.opponent_owned = True
            self.control.resume(pid)
        except BaseException:
            self.close()
            raise

    def next_state(self, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.control.heartbeat = time.monotonic()
            if not self.control.ready():
                raise RuntimeError("控制已暂停（可能按下 F10）")
            frames, dropped = self.stream.read(require_resources=True)
            self.dropped += dropped
            if self.opponent:
                away = (1 if self.state.opponent_x >= self.state.x else -1) if self.state else 0
                # 测试夹具采用下后防御，防止站防时持续后走让近 A 挥空。
                self.opponent.send(horizontal=away if self.guard_opponent else 0,
                                   vertical=1 if self.guard_opponent else 0)
            if frames:
                # 历史帧可诊断，但不能在同一墙钟时刻补发几帧按键。
                self.dropped += max(0, len(frames) - 1)
                payload = frames[-1][1]
                state = from_payload(payload, self.debug.read_matching(payload))
                if state.in_battle and state.character == 0 and not state.debug.native.observer_available:
                    raise RuntimeError("灵梦动作控制需要新版原生观测 DLL；请更新并重启游戏。若 DLL 已更新，请检查原生入口是否被其他模组改写。")
                if state.in_battle and state.combat_valid:
                    locks = self.patterns.read(int(payload.combat.players[0].address), state.round)
                    state = replace(state, pattern_locks=locks)
                    sequences, height, gravity, pose_frame = self.patterns.input_phase_data(int(payload.combat.players[0].address), state.action, state.action_block, state.x, state.pose, state.action_frame, snapshot_pose_frame=state.pose_frame)
                    state = replace(state, loaded_sequences=sequences, ground_height=height, gravity_y=gravity, pose_frame=pose_frame)
                if self.state is None or state.token != self.state.token:
                    self.state = state
                    return state
            time.sleep(0.001)
        raise TimeoutError("没有收到新的同帧游戏/技能快照")

    def send(self, raw):
        self.control.apply(raw.joint144, True)

    def close(self):
        if self.opponent:
            if self.opponent_owned:
                self.opponent.send(enabled=False)
            self.opponent.close()
            self.opponent = None
        if self.control:
            self.control.close()
            self.control = None
        self.stream.close()
        self.debug.close()
        self.patterns.close()
