from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes

from soku_iql.live.windows_api import parse_virtual_key
from .menu_keyboard import DirectInputKey, MenuKeyboardApi


class ForegroundMenuRestart:
    """串行接管结算窗口，并通过真实键盘输入完成续局。"""

    MUTEX_NAME = "Local\\SokuPpo.ForegroundMenuRestart.v1"
    # Windows Mutex 按线程拥有且可递归；同线程管理多个窗口时还需非递归进程内锁。
    _process_slot = threading.Lock()

    def __init__(self, pid: int) -> None:
        self.pid = int(pid)
        self.api = MenuKeyboardApi()
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        self.kernel.CreateMutexW.restype = wintypes.HANDLE
        self.kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self.kernel.WaitForSingleObject.restype = wintypes.DWORD
        self.kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
        self.kernel.ReleaseMutex.restype = wintypes.BOOL
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user.GetWindowThreadProcessId.restype = wintypes.DWORD
        self.user.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self.user.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        for name in ("BringWindowToTop", "SetForegroundWindow", "SetActiveWindow", "SetFocus"):
            getattr(self.user, name).argtypes = [wintypes.HWND]
        self.user.SetActiveWindow.restype = wintypes.HWND
        self.user.SetFocus.restype = wintypes.HWND
        self.user.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
        self.mutex = self.kernel.CreateMutexW(None, False, self.MUTEX_NAME)
        if not self.mutex:
            raise ctypes.WinError(ctypes.get_last_error())
        self.owned = False
        self.has_process_slot = False
        self.ready_at = 0.0
        self.held_key = None
        self.release_at = 0.0
        self.phase = "idle"
        self.sent = 0
        self.activations = 0
        self.foreground_verified = False
        self.lock = threading.RLock()

    def _activate(self) -> bool:
        self.activations += 1
        window = self.api.find_window_for_process(self.pid)
        if not window:
            return False
        rect = wintypes.RECT()
        if not self.user.GetWindowRect(window, ctypes.byref(rect)):
            return False
        foreground = self.user.GetForegroundWindow()
        current_thread = self.kernel.GetCurrentThreadId()
        foreground_thread = self.user.GetWindowThreadProcessId(foreground, None) if foreground else 0
        target_thread = self.user.GetWindowThreadProcessId(window, None)
        if foreground_thread and foreground_thread != current_thread:
            self.user.AttachThreadInput(current_thread, foreground_thread, True)
        if target_thread and target_thread != current_thread:
            self.user.AttachThreadInput(current_thread, target_thread, True)
        try:
            self.user.ShowWindow(window, 9)
            self.user.BringWindowToTop(window)
            self.user.SetForegroundWindow(window)
            self.user.SetActiveWindow(window)
            self.user.SetFocus(window)
            # 一次真实点击用于通过 Windows 的前台切换限制，不向游戏菜单发送额外指令。
            x = (rect.left + rect.right) // 2
            y = max(rect.top + 32, min((rect.top + rect.bottom) // 2, rect.bottom - 32))
            self.user.SetCursorPos(x, y)
            self.user.mouse_event(0x0002, 0, 0, 0, 0)
            self.user.mouse_event(0x0004, 0, 0, 0, 0)
            self.ready_at = time.monotonic() + 0.12
        finally:
            if target_thread and target_thread != current_thread:
                self.user.AttachThreadInput(current_thread, target_thread, False)
            if foreground_thread and foreground_thread != current_thread:
                self.user.AttachThreadInput(current_thread, foreground_thread, False)
        return self.api.foreground_process_id() == self.pid

    def _acquire(self) -> None:
        if self.owned:
            return
        if not self._process_slot.acquire(blocking=False):
            return
        self.has_process_slot = True
        try:
            # 跨进程仍使用原有命名锁；先完成当前窗口续局，再让其他窗口取得前台。
            result = self.kernel.WaitForSingleObject(self.mutex, 0)
            if result == 0x102:
                return
            if result not in (0, 0x80):
                raise RuntimeError(f"游戏 {self.pid} 无法取得续局窗口锁：{result}")
            self.owned = True
        finally:
            if not self.owned:
                self.has_process_slot = False
                self._process_slot.release()

    def tap(self, key: str | int | DirectInputKey, hold_seconds: float = 0.06) -> bool:
        with self.lock:
            self.poll()
            if self.held_key is not None:
                return False
            if not self.ensure_focus():
                return False
            code = key if isinstance(key, DirectInputKey) else parse_virtual_key(key)
            self.held_key = code
            self.release_at = time.monotonic() + hold_seconds
            # 先记录所有权，SendInput 部分失败时也可以在退出路径松键。
            self.api.send_menu_key(code, True)
            self.sent += 1
            self.phase = "key_down"
            return True

    def ensure_focus(self) -> bool:
        """结算和选角共用前台锁，当前窗口未确认就绪时不发键。"""
        with self.lock:
            self._acquire()
            if not self.owned:
                self.phase = "waiting_slot"
                self.foreground_verified = False
                return False
            if self.api.foreground_process_id() != self.pid:
                self.phase = "activating"
                self.foreground_verified = self._activate()
                return False
            self.foreground_verified = True
            if time.monotonic() < self.ready_at:
                self.phase = "focus_delay"
                return False
            self.phase = "ready"
            return True

    def poll(self):
        with self.lock:
            if self.held_key is not None and (time.monotonic() >= self.release_at or
                                              self.api.foreground_process_id() != self.pid):
                self.api.send_menu_key(self.held_key, False)
                self.held_key = None
                self.phase = "await_scene"

    def release_key(self):
        with self.lock:
            if self.held_key is not None:
                self.api.send_menu_key(self.held_key, False)
                self.held_key = None

    def player2_confirm(self) -> DirectInputKey:
        """读取现有 2P 键盘 A 绑定，不改游戏配置，不猜测 U/Z。"""
        kernel = self.kernel
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                                            ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        kernel.ReadProcessMemory.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x0010, False, self.pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            scan, read = ctypes.c_uint32(), ctypes.c_size_t()
            # 与 enter_four_games.py 的已支持 th123 版本键位表保持一致，第五项是 A。
            if not kernel.ReadProcessMemory(handle, ctypes.c_void_p(0x0089912C + 4 * 4),
                    ctypes.byref(scan), ctypes.sizeof(scan), ctypes.byref(read)) or read.value != 4:
                raise RuntimeError("无法读取 2P 菜单确认键")
            if not 0 < scan.value < 0x100:
                raise RuntimeError("2P 未配置可用键盘 A；无法自动确认选人")
            return DirectInputKey(int(scan.value))
        finally:
            kernel.CloseHandle(handle)

    def finish(self) -> None:
        """战斗恢复、停止或明确让出重试机会时释放窗口所有权。"""
        with self.lock:
            try:
                self.release_key()
            finally:
                if self.owned:
                    self.kernel.ReleaseMutex(self.mutex)
                    self.owned = False
                if self.has_process_slot:
                    self.has_process_slot = False
                    self._process_slot.release()
                self.phase = "idle"

    def close(self) -> None:
        with self.lock:
            self.finish()
            if self.mutex:
                self.kernel.CloseHandle(self.mutex)
                self.mutex = None
