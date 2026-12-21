from dataclasses import dataclass
from .agent_actions import AgentAction, ACTION_ORDER, ACTION_INDEX, ACTION_DIM, SCHEMA


@dataclass(frozen=True)
class RawKeyState:
    """屏幕绝对方向；按钮位是 Joint144 的 A/D/B/C，不是 DLL 的 A/B/C/D。"""
    direction: int = 5
    buttons: int = 0

    def __post_init__(self):
        if not 1 <= self.direction <= 9 or not 0 <= self.buttons <= 15:
            raise ValueError("RawKeyState 超出 Joint144 范围")

    @property
    def joint144(self):
        return (self.direction - 1) * 16 + self.buttons

    @property
    def signature(self):
        h = -1 if self.direction in (1, 4, 7) else int(self.direction in (3, 6, 9))
        v = -1 if self.direction in (7, 8, 9) else int(self.direction in (1, 2, 3))
        return (h, v, int(bool(self.buttons & 1)), int(bool(self.buttons & 4)),
                int(bool(self.buttons & 8)), int(bool(self.buttons & 2)))

    @classmethod
    def relative(cls, direction, buttons, facing):
        if facing < 0:
            direction = {1: 3, 3: 1, 4: 6, 6: 4, 7: 9, 9: 7}.get(direction, direction)
        return cls(direction, buttons)
