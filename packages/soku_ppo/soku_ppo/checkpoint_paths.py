from __future__ import annotations

from pathlib import Path


def require_checkpoint_file(path: str | Path) -> Path:
    """先核对用户指定的文件，不自动换模型，也不在续训失败时从零初始化。"""
    path = Path(path)
    if path.is_file():
        return path
    if path.is_dir():
        raise IsADirectoryError(f"模型路径指向文件夹，请指定具体的 .pt 文件：{path.as_posix()}")
    message = f"找不到模型文件：{path.as_posix()}。"
    if path.suffix.lower() == ".p":
        candidate = path.with_suffix(".pt")
        message += " 扩展名可能少了 t，应为 .pt，不是 .p。"
        if candidate.is_file():
            message += f" 已找到同目录文件，请改用：{candidate.as_posix()}"
    else:
        message += " 请核对 --resume 路径与文件名；未加载模型，也不会自动从零训练。"
    raise FileNotFoundError(message)
