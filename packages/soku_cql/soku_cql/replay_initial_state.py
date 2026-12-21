"""批量回放初始天气恢复；不改原 REP，也不把元数据混入训练 observation。"""
from __future__ import annotations

import json
from pathlib import Path

from .game_instances import GameSlot


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "replay_initial_weather_v1"
CAPABILITY_EXPORT = b"SokuReplayInitialStateProtocol"
REPEAT_SAFE_CAPABILITY_EXPORT = b"SokuReplayInitialStateRepeatSafeV2"


def load_initial_weathers(settings: dict) -> dict[str, int] | None:
    configured = settings.get("replay_metadata_file")
    if not configured:
        return None
    path = Path(configured)
    path = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"回放元数据必须为列表：{path}")
    values = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"回放元数据条目必须为对象：{path}")
        replay_id = record.get("id")
        mountain = record.get("mountainVaporBug")
        if replay_id is None or mountain is None:
            continue
        # 不把字符串 'false' 当作 True；缺失的状态也不能猜成正常天气。
        if type(mountain) is not bool:
            raise ValueError(f"REP {replay_id} 的 mountainVaporBug 必须为布尔值")
        key, weather = str(replay_id), 11 if mountain else 0
        if key in values and values[key] != weather:
            raise ValueError(f"REP {key} 的初始天气元数据冲突")
        values[key] = weather
    return values


def initial_weather_for(replay: Path, values: dict[str, int] | None) -> int | None:
    if values is None:
        return None
    if replay.stem not in values:
        raise ValueError(f"REP {replay.stem} 缺少明确的 mountainVaporBug 元数据，禁止猜测初始状态")
    return values[replay.stem]


def require_sync_capability(slots: tuple[GameSlot, ...]) -> None:
    for slot in slots:
        dll = slot.directory / "modules" / "SokuDataBridge" / "SokuDataBridge.dll"
        binary = dll.read_bytes() if dll.is_file() else b""
        if CAPABILITY_EXPORT not in binary:
            raise ValueError(f"worker={slot.number} 的采集 DLL 尚不支持 REP 初始状态恢复：{dll}；"
                             "请重新构建并更新所有游戏副本中的 SokuDataBridge.dll。"
                             "本次尚未启动游戏，不能继续用旧 DLL 重试这些回放")
        if REPEAT_SAFE_CAPABILITY_EXPORT not in binary:
            raise ValueError(f"worker={slot.number} 的采集 DLL 缺少重复读头修复 v2：{dll}；"
                             "旧版会在第二次提交恢复凭据时退出。请重新构建并更新四份 DLL，"
                             "本次尚未启动游戏")


def sync_report_path(raw: Path) -> Path:
    return Path(str(raw) + ".sync.json")


def read_sync_report(raw: Path, *, expected_weather: int | None = None,
                     expected_pid: int | None = None, require_repeat_safe: bool = False) -> dict:
    report = json.loads(sync_report_path(raw).read_text(encoding="utf-8"))
    if (not isinstance(report, dict) or report.get("protocol") != PROTOCOL or report.get("applied") is not True
            or type(report.get("requested_weather")) is not int
            or type(report.get("weather_after")) is not int
            or report.get("requested_weather") not in (0, 11)
            or report.get("weather_after") != report["requested_weather"]):
        raise ValueError(f"REP 初始状态恢复凭据无效：{sync_report_path(raw)}")
    if expected_weather is not None and report["requested_weather"] != expected_weather:
        raise ValueError("DLL 应用的初始天气与当前 REP 元数据不一致")
    if expected_pid is not None and report.get("process_id") != expected_pid:
        raise ValueError("初始天气凭据来自其他游戏进程，禁止当作本次恢复成功")
    # 旧完整录制仍可离线转换；新启动的游戏必须给出 v2 凭据，不能只信磁盘上的 DLL 标记。
    if require_repeat_safe or "report_revision" in report:
        if (type(report.get("report_revision")) is not int or report["report_revision"] != 2
                or type(report.get("header_read_count")) is not int or report["header_read_count"] < 1
                or type(report.get("first_weather_before")) is not int):
            raise ValueError("初始天气凭据缺少有效的重复读头修复 v2 信息，请核对游戏实际加载的 DLL")
    return report
