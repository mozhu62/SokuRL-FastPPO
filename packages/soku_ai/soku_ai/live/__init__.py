__all__ = ["KeyBindings", "LiveAiRuntime", "RuntimeTelemetry"]


def __getattr__(name):
    # 只读取游戏桥接时不加载 torch；保留原有包级导出兼容性。
    if name == "KeyBindings":
        from .windows_control import KeyBindings
        return KeyBindings
    if name in ("LiveAiRuntime", "RuntimeTelemetry"):
        from .runtime import LiveAiRuntime, RuntimeTelemetry
        return {"LiveAiRuntime": LiveAiRuntime, "RuntimeTelemetry": RuntimeTelemetry}[name]
    raise AttributeError(name)
