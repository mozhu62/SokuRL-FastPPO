"""采集工作槽与独立游戏目录绑定；不把同一 exe 循环分配给多个并发槽。"""
from __future__ import annotations

import hashlib
import tempfile
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock, Timeout


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class GameSlot:
    number: int
    executable: Path

    @property
    def directory(self) -> Path:
        return self.executable.parent


def resolve_game_slots(settings: dict, workers: int) -> tuple[GameSlot, ...]:
    if not 1 <= workers <= 16:
        raise ValueError("collection.workers 必须在 1～16 之间")
    configured = settings.get("game_executables")
    if configured is None:
        single = settings.get("game_executable")
        configured = [single] if single else []
    if not isinstance(configured, list) or not configured:
        raise ValueError("collection.game_executables 必须列出各独立游戏副本的 exe 路径")
    if workers > len(configured):
        raise ValueError(f"请求 {workers} 个游戏工作槽，但只配置了 {len(configured)} 份游戏；"
                         "不允许多个工作槽复用同一目录，请补充 game_executables 或降低 --workers")
    slots = []
    for number, value in enumerate(configured, 1):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"game_executables 第 {number} 项不是有效路径")
        path = Path(value)
        game = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
        if not game.is_file():
            raise FileNotFoundError(f"第 {number} 份游戏程序不存在：{game}")
        for previous in slots:
            directory = game.parent
            # resolve/samefile 拒绝 junction、符号链接等别名指向同一目录；同目录不同 exe 也不算副本。
            if (str(directory).casefold() == str(previous.directory).casefold()
                    or directory.samefile(previous.directory)
                    or directory.is_relative_to(previous.directory)
                    or previous.directory.is_relative_to(directory)):
                raise ValueError(f"游戏目录重复或嵌套：第 {previous.number} 与第 {number} 项；"
                                 "必须使用相互独立的游戏文件夹")
        slots.append(GameSlot(number, game))
    return tuple(slots[:workers])


class GameSlotPool:
    def __init__(self, slots: tuple[GameSlot, ...]):
        self._free = deque(slots)
        self._busy = set()

    @property
    def available(self) -> bool:
        return bool(self._free)

    def acquire(self) -> GameSlot:
        if not self._free:
            raise RuntimeError("没有空闲的独立游戏工作槽")
        slot = self._free.popleft()
        self._busy.add(slot)
        return slot

    def release(self, slot: GameSlot) -> None:
        if slot not in self._busy:
            raise RuntimeError("游戏工作槽未占用或被重复释放")
        self._busy.remove(slot)
        self._free.append(slot)


@contextmanager
def lock_game_slots(slots: tuple[GameSlot, ...], lock_directory: Path | None = None):
    # 锁放在本用户临时目录，不写游戏安装目录；本用户的其他项目副本也使用同一目录身份键。
    root = lock_directory if lock_directory is not None else Path(tempfile.gettempdir()) / "soku-replay-game-locks"
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for slot in sorted(slots, key=lambda item: str(item.directory).casefold()):
            identity = str(slot.directory).casefold().encode("utf-8")
            key = hashlib.sha256(identity).hexdigest()
            try:
                stack.enter_context(FileLock(str(root / f"{key}.lock"), timeout=0))
            except Timeout as error:
                raise RuntimeError(f"游戏目录已被另一个采集任务占用：{slot.directory}；请先停止旧任务") from error
        yield
