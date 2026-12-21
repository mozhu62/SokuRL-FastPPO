"""启动时先处理遗留结算；只发送菜单确认，不输出策略动作、不产生训练样本。"""
from __future__ import annotations

import time

from .bridge_control import BridgeControl
from .control import MenuRestart
from .frame_stream import FrameStream


class StartupRestart:
    def __init__(self, config, pids):
        self.config = config
        self.streams = {pid: FrameStream(pid) for pid in pids}
        self.states = {}
        self.pid = None
        self.control = None
        self.restart = None

    def _fresh(self, pid):
        state = self.states.get(pid)
        if state is None or not state.initialized:
            return None
        if self.streams[pid].tick_ms() - int(state.publisherTickMs) > 2000:
            return None
        return state

    def _release(self):
        if self.control is not None:
            self.control.close()
        self.control = self.restart = self.pid = None

    def tick(self):
        if self.control is not None:
            self.control.heartbeat = time.monotonic()
            if not self.control.active.is_set():
                raise KeyboardInterrupt("启动续局已被 F10 停止")
        for pid, stream in self.streams.items():
            try:
                # 菜单判断不依赖训练专用的同帧技能资源，否则可能在结算界面一直读不到状态。
                frames, _ = stream.read(require_resources=False)
                if frames:
                    self.states[pid] = frames[-1][1]
            except (RuntimeError, OSError):
                self.states.pop(pid, None)
                stream.close()
        cfg = self.config["environment"]
        expected_mode = (int(cfg["battle_mode"]), int(cfg["battle_submode"]))
        if self.pid is None and self.config["restart"]["enabled"]:
            for pid in self.streams:
                state = self._fresh(pid)
                if (state is not None and
                        int(state.battleMode) == expected_mode[0] and
                        int(state.sceneId) == 5 and int(state.matchState) in (6, 7)):
                    # 启动阶段各窗口在同一线程，必须串行续局，避免前台互斥锁重入后串键。
                    control = BridgeControl(self.config, pid)
                    self.pid, self.control = pid, control
                    self.restart = MenuRestart(self.config["restart"])
                    control.resume(pid)
                    print(f"启动检测：游戏 {pid} 已在结算界面，先自动续局；不等待模型训练。", flush=True)
                    break
        if self.pid is None:
            return None
        state = self._fresh(self.pid)
        if state is None:
            self.control.finish_menu_restart()
            return f"游戏 {self.pid} 续局暂停按键，等待新鲜游戏状态"
        if int(state.battleMode) != expected_mode[0]:
            self._release()
            return "启动续局已松键：模式改变，请手动进入配置的本地对战"
        if int(state.sceneId) == 5 and int(state.inBattle) and int(state.matchState) == 2:
            pid = self.pid
            self._release()
            print(f"启动续局：游戏 {pid} 已进入实际对战，停止菜单确认并释放控制通道。", flush=True)
            return "续局完成，检查其他窗口"
        if int(state.sceneId) not in (3, 5, 6):
            self._release()
            return "启动续局已松键：当前不是结算/选人/加载界面，等待手动进入对战"
        return f"游戏 {self.pid}：{self.restart.tick(state, self.control, True) or '等待续局'}"

    def close(self):
        try:
            self._release()
        finally:
            for stream in self.streams.values():
                stream.close()
