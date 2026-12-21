"""菜单键盘输入：沿用 IQL 的 Windows 层，并支持游戏保存的 DirectInput 扫描码。"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass

from soku_iql.live.windows_api import (
    WindowsApi, Input, KeyboardInput, INPUT_KEYBOARD,
    KEYEVENTF_SCANCODE, KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP,
)


@dataclass(frozen=True)
class DirectInputKey:
    code: int

    def __post_init__(self):
        if type(self.code) is not int or not 0 < self.code < 0x100:
            raise ValueError(f"无效的 DirectInput 键盘扫描码：{self.code!r}")


class MenuKeyboardApi(WindowsApi):
    def send_menu_key(self, key: int | DirectInputKey, pressed: bool) -> None:
        if not isinstance(key, DirectInputKey):
            self.send_key_events([(key, pressed)])
            return
        # DIK_DIVIDE=0xB5 对应 E0 35；高位是扩展标记，不能整值交给 MapVirtualKey。
        # 按下与松开使用相同扫描码和扩展标记，避免把小键盘除号发成普通斜杠。
        flags = KEYEVENTF_SCANCODE
        if key.code & 0x80:
            flags |= KEYEVENTF_EXTENDEDKEY
        if not pressed:
            flags |= KEYEVENTF_KEYUP
        inputs = (Input * 1)()
        inputs[0].type = INPUT_KEYBOARD
        inputs[0].ki = KeyboardInput(0, key.code & 0x7F, flags, 0, 0)
        sent = int(self.user32.SendInput(1, inputs, ctypes.sizeof(Input)))
        if sent != 1:
            raise OSError(ctypes.get_last_error(),
                          f"菜单扫描码 0x{key.code:02X} SendInput 仅发送 {sent}/1 个事件")
