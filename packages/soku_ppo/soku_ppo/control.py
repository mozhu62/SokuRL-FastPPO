from __future__ import annotations

import threading
import time
import ctypes
from ctypes import wintypes

from soku_ai.data.action_space import DecodedAction, HorizontalAction, VerticalAction
from .joint_actions import controller_input
from soku_ai.live.windows_control import WindowsApi, KeyboardController, KeyBindings, EmergencyPauseKey, parse_virtual_key


class InstanceGuard:
    def __init__(self) -> None:
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        self.kernel.CreateMutexW.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.kernel.CreateMutexW(None, False, "Local\\SokuPpo.KeyboardController.v1")
        error = ctypes.get_last_error()
        if not self.handle:
            raise OSError(error, "无法建立 PPO 控制器互斥锁")
        if error == 183:
            self.close()
            raise RuntimeError("已有 PPO 控制器运行，请先停止它，不能同时训练和评估同一桌面游戏")

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.kernel.CloseHandle(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


class SafeControl:
    def __init__(self, config: dict) -> None:
        self.instance = InstanceGuard()
        self.api = WindowsApi()
        self.bindings = KeyBindings.from_mapping(config["keyboard"])
        self.keyboard = KeyboardController(self.api, self.bindings)
        self.emergency = EmergencyPauseKey(self.api, parse_virtual_key("F10"))
        self.delay = config["environment"]["focus_delay_seconds"]
        self.active = threading.Event()
        self.closed = threading.Event()
        self.lock = threading.RLock()
        self.pid = 0
        self.ready_at = 0.0
        self.focus_seen = False
        self.heartbeat = time.monotonic()
        self.reason = "等待点击开始/继续"
        self.menu_keys: set[int] = set()
        self.thread = threading.Thread(target=self._watch, name="ppo-key-watchdog", daemon=True)
        self.thread.start()

    def resume(self, pid: int) -> bool:
        with self.lock:
            if not pid:
                self.reason = "尚未获得游戏进程 ID"
                return False
            self.pid = pid
            self.heartbeat = time.monotonic()
            self.focus_seen = False
            self.ready_at = 0.0
            self.active.set()
            if self.api.focus_process_window(pid) or self.api.foreground_process_id() == pid:
                self._mark_focus_locked()
            else:
                # Windows 会限制后台进程抢占前台。自动切换失败不是数据连接失败，等待用户手动切换即可。
                self.reason = "已启用控制，自动切换被 Windows 拒绝；请手动点击游戏窗口或按 Alt+Tab"
            return True

    def pause(self, reason: str = "已暂停控制和采样；游戏本身可能继续运行") -> None:
        with self.lock:
            self.active.clear()
            self.focus_seen = False
            self.ready_at = 0.0
            self.reason = reason
            self.release()

    def release(self) -> None:
        with self.lock:
            try:
                self.keyboard.release_all()
                if self.menu_keys:
                    self.api.send_key_events([(key, False) for key in self.menu_keys])
            except OSError:
                # SendInput 可能部分成功；异常时再次松开全部配置键，避免未登记的按键残留。
                keys = {getattr(self.bindings, name) for name in self.bindings.__dataclass_fields__} | self.menu_keys
                try:
                    self.api.send_key_events([(key, False) for key in keys])
                except OSError:
                    self.reason = "释放按键失败，请手动确认按键状态和进程权限"
            self.menu_keys.clear()

    def ready(self) -> bool:
        with self.lock:
            if not self.active.is_set() or not self.pid:
                return False
            if self.api.foreground_process_id() != self.pid:
                return False
            if not self.focus_seen:
                self._mark_focus_locked()
                return False
            if time.monotonic() < self.ready_at:
                return False
            if self.reason.startswith("已检测到游戏前台"):
                self.reason = ""
            return True

    def _mark_focus_locked(self) -> None:
        if self.focus_seen:
            return
        self.focus_seen = True
        self.ready_at = time.monotonic() + self.delay
        self.reason = f"已检测到游戏前台，等待 {self.delay:.1f} 秒安全延迟"

    def focus_state(self) -> str:
        with self.lock:
            if not self.active.is_set():
                return "paused"
            if not self.focus_seen:
                return "waiting"
            if time.monotonic() < self.ready_at:
                return "delay"
            return "ready"

    def release_battle(self) -> None:
        with self.lock:
            try:
                self.keyboard.release_all()
            except OSError:
                self.pause("战斗按键释放失败")

    def apply(self, raw_id: int, facing_right: bool) -> tuple[int, ...] | None:
        with self.lock:
            if not self.ready():
                return None
            horizontal, vertical, a, b, c, d = controller_input(raw_id)
            relative = HorizontalAction.NONE
            if horizontal:
                relative = HorizontalAction.FORWARD if (horizontal > 0) == facing_right else HorizontalAction.BACKWARD
            vertical_action = VerticalAction.UP if vertical < 0 else VerticalAction.DOWN if vertical > 0 else VerticalAction.NONE
            action = DecodedAction(relative, vertical_action, bool(a), bool(b), bool(c), bool(d))
            try:
                self.keyboard.apply(action, facing_right)
            except OSError:
                self.menu_keys.update(getattr(self.bindings, name) for name in self.bindings.__dataclass_fields__)
                self.pause("按键发送失败，已暂停")
                raise
            return (horizontal, vertical, a, b, c, d)

    def tap_event(self, name: str, pressed: bool) -> None:
        with self.lock:
            if pressed and not self.ready():
                return
            key = parse_virtual_key(name)
            if pressed:
                self.menu_keys.add(key)
            self.api.send_key_events([(key, pressed)])
            if not pressed:
                self.menu_keys.discard(key)

    def _watch(self) -> None:
        while not self.closed.wait(0.02):
            if self.emergency.poll_pressed_edge():
                self.pause("F10 紧急暂停")
            elif self.active.is_set():
                foreground = self.api.foreground_process_id()
                if foreground == self.pid:
                    with self.lock:
                        self._mark_focus_locked()
                elif self.focus_seen:
                    # 只有真正进入过游戏前台后才把窗口切走判定为失焦。
                    self.pause("游戏失焦，已释放按键；继续时切断旧轨迹")
                elif time.monotonic() - self.heartbeat > 2.0:
                    self.pause("采样线程超过 2 秒无响应，安全看门狗已释放按键")

    def close(self) -> None:
        self.closed.set()
        self.pause("已停止")
        self.thread.join(timeout=1)
        self.instance.close()


def input_readback(player, data_config: dict) -> tuple[int, ...]:
    sign = lambda value: (int(value) > 0) - (int(value) < 0)
    # IQL 数据约定固定为水平正值向右；旧 DQN 配置才显式保存这个字段。
    horizontal = sign(player.inputHorizontal) * (1 if data_config.get("horizontal_positive_is_right", True) else -1)
    vertical = sign(player.inputVertical) * (1 if data_config.get("vertical_positive_is_down", True) else -1)
    return (horizontal, vertical, int(player.inputA > 0), int(player.inputB > 0), int(player.inputC > 0), int(player.inputD > 0))


class MenuRestart:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.started = None
        self.last_tap = 0.0
        self.key_down = None
        self.release_at = 0.0
        self.counts: dict[int, int] = {}
        self.confirm_count = 0
        self.stage_key = None
        self.stage_since = 0.0
        self.retry_at = 0.0
        self.select_player = 1
        self.diagnostics = {}

    def reset(self, control: SafeControl) -> None:
        if self.key_down:
            control.tap_event(self.key_down, False)
        finish = getattr(control, "finish_menu_restart", None)
        if finish is not None:
            # reset 只会在运行时确认已经回到有效战斗后调用，此时才能切换下一窗口。
            finish()
        self.key_down = None
        self.started = None
        self.counts.clear()
        self.confirm_count = 0
        self.stage_key = None
        self.last_tap = 0.0
        self.retry_at = 0.0
        self.diagnostics = {"phase": "battle_ready"}

    def _bridge_tick(self, payload, control, match_finished):
        now = time.monotonic()
        control.poll_menu_restart()
        if not self.config["enabled"] or not match_finished or not control.ready():
            if self.started is not None:
                self.reset(control)
            return None
        scene, match = int(payload.sceneId), int(payload.matchState)
        if scene == 5 and match == 2 and int(payload.inBattle):
            self.reset(control)
            return None
        if self.started is None:
            self.started = now
        key = (scene, match)
        if key != self.stage_key:
            self.stage_key, self.stage_since = key, now
            self.confirm_count = 0
            self.select_player = 1
            # 场景跳转后先松键，避免上一菜单的按下延续到新菜单。
            control.menu_restart.release_key()
            control.tap_event(self.config["confirm_key"], False)
            self.retry_at = now + .15
        phase = "settlement" if scene == 5 and match in (6, 7) else (
            "select" if scene == 3 else "loading" if scene == 6 else
            "battle_transition" if scene == 5 else "unexpected_scene")
        if int(payload.battleMode) not in (2, 3):
            phase = "unexpected_scene"
        self.diagnostics = {"phase": phase, "scene_id": scene, "match_state": match,
                            "in_battle": int(payload.inBattle), "mode": int(payload.battleMode),
                            "submode": int(payload.battleSubMode), "presses": self.confirm_count,
                            "stage_seconds": now - self.stage_since,
                            "input_phase": control.menu_restart.phase,
                            "foreground_verified": control.menu_restart.foreground_verified}
        if phase in ("loading", "battle_transition", "unexpected_scene"):
            control.menu_restart.release_key()
            control.tap_event(self.config["confirm_key"], False)
            if phase == "unexpected_scene" or now - self.stage_since > float(self.config["timeout_seconds"]):
                control.finish_menu_restart()
            return f"续局等待 {phase}：scene={scene} match={match} mode={int(payload.battleMode)}"
        if now < self.retry_at:
            return f"续局 {phase}：等待场景稳定"
        if not control.menu_restart.ensure_focus():
            self.diagnostics["input_phase"] = control.menu_restart.phase
            self.diagnostics["foreground_verified"] = control.menu_restart.foreground_verified
            if now - self.stage_since > float(self.config["timeout_seconds"]):
                control.finish_menu_restart()
                self.stage_since = now
                self.retry_at = now + 2
            return f"续局 {phase}：等待游戏 {control.pid} 窗口取得前台（{control.menu_restart.phase}），未发送确认"
        if now - self.stage_since > float(self.config["timeout_seconds"]):
            # 一个卡住的菜单不能永久占有四环境的前台互斥锁；释放后再排队重试。
            control.finish_menu_restart()
            self.retry_at = now + 2
            self.stage_since = now
            self.confirm_count = 0
            return f"续局 {phase} 未发生场景跳转，已让出窗口锁并安排重试：scene={scene} match={match}"
        if now - self.last_tap < float(self.config["interval_seconds"]):
            return f"续局 {phase}：等待短按间隔，scene={scene} match={match}"
        if self.confirm_count >= int(self.config["max_presses"]):
            control.finish_menu_restart()
            # 已确认是结算/选人菜单：让出前台并重试，不因次数耗尽终止整组训练。
            self.confirm_count = 0
            self.retry_at = now + 2
            return f"续局 {phase}：已松键，稍后继续确认，scene={scene} match={match}"
        try:
            sent = control.tap_select_confirm(self.select_player) if phase == "select" else control.tap_event(self.config["confirm_key"], True)
        except (OSError, RuntimeError) as error:
            control.finish_menu_restart()
            self.diagnostics["error"] = str(error)
            raise RuntimeError(f"续局 {phase} 输入失败：{error}") from error
        if sent:
            self.last_tap = now
            self.confirm_count += 1
            if phase == "select":
                self.select_player = 3 - self.select_player
        self.diagnostics["input_phase"] = control.menu_restart.phase
        self.diagnostics["presses"] = self.confirm_count
        return (f"续局 {phase}：scene={scene} match={match} 键盘短按{self.confirm_count}次，"
                f"输入={self.diagnostics['input_phase']}；等待场景确认")

    def tick(self, payload, control: SafeControl, match_finished: bool) -> str | None:
        if hasattr(control, "poll_menu_restart"):
            return self._bridge_tick(payload, control, match_finished)
        now = time.monotonic()
        if self.key_down and now >= self.release_at:
            control.tap_event(self.key_down, False)
            self.key_down = None
        if not self.config["enabled"] or not match_finished or not control.ready():
            return None
        if self.started is None:
            self.started = now
        if now - self.started > self.config["timeout_seconds"]:
            if hasattr(control, "finish_menu_restart"):
                self.started = now
                self.confirm_count = 0
                return "续局仍在等待当前窗口或前序窗口，保持采样心跳"
            control.pause("自动续局超时，已停止按键；请检查结算界面")
            return "自动重开超时"

        if not self.config["rules"]:
            key = self.config["confirm_key"]
            if self.confirm_count >= int(self.config["max_presses"]):
                control.pause("自动续局达到最大确认次数，已停止按键")
                return "自动续局达到最大确认次数"
            if not self.key_down and now - self.last_tap >= float(self.config["interval_seconds"]):
                sent = control.tap_event(key, True)
                if sent is False:
                    return "赛后自动续局：窗口暂未取得前台，保持当前 PID 并重试"
                # BridgeControl 已发送完整短按；SafeControl 仍按原来的按下/松开时序工作。
                if not hasattr(control, "finish_menu_restart"):
                    self.key_down = key
                    self.release_at = now + float(self.config["hold_seconds"])
                self.last_tap = now
                self.confirm_count += 1
            return f"赛后自动续局：正在连续点按 {key}，已发送 {self.confirm_count} 次"

        for index, rule in enumerate(self.config["rules"]):
            if int(payload.sceneId) != int(rule["scene_id"]) or int(payload.matchState) != int(rule["match_state"]):
                continue
            if self.key_down or now - self.last_tap < float(rule.get("interval_seconds", 1.0)):
                continue
            if self.counts.get(index, 0) >= int(rule.get("max_presses", 3)):
                continue
            control.tap_event(rule["key"], True)
            self.key_down = rule["key"]
            self.release_at = now + float(rule.get("hold_seconds", 0.08))
            self.last_tap = now
            self.counts[index] = self.counts.get(index, 0) + 1
        return f"赛后自动续局：精确菜单规则已执行 {sum(self.counts.values())} 次"
