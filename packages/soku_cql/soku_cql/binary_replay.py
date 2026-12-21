"""DLL 二进制录制协议；只读完整文件，不把 .part 的完整前缀冒充完整 REP。"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import OBJECT_COLUMNS, SKILL_COMMANDS

MAGIC = b"SOKUBIN1"
HEADER = struct.Struct("<8s4I")
CHUNK = struct.Struct("<5I")
FOOTER = struct.Struct("<2Q")
BLOCK_TAG, END_TAG = 0x314B4C42, 0x31444E45
FRAMES_PER_BLOCK = 128
MAX_CAPTURE_BYTES = 2 * 1024**3

INPUT_NAMES = ("input_horizontal", "input_vertical", "input_a", "input_b", "input_c",
               "input_d", "input_change_card", "input_spell_card")
CARD_NAMES = ("card_gauge", "card_count", "selected_card_index", "selected_card_id",
              "selected_card_cost", "hand_capacity", "hand_count", "hand_cards_used")
PLAYER_DTYPE = np.dtype([
    ("character_id", "<i4"), ("direction", "<i4"),
    *((name, "<f4") for name in ("position_x", "position_y", "speed_x", "speed_y")),
    *((name, "<i4") for name in ("hp", "current_spirit", "max_spirit")),
    *((name, "<u4") for name in ("action", "action_block_id", "action_frame_count", "hitstop")),
    ("inputs", "<i4", (8,)), ("frame_data_available", "<u4"), ("frame_flags", "<u4"),
    ("cards", "<i4", (8,)), ("skill_valid_mask", "<u4"),
    ("skills", "<i4", (4, 3)), ("hand", "<u4", (16, 2)),
], align=False)
OBJECT_DTYPE = np.dtype([
    *((name, "<f4") for name in ("position_x", "position_y", "speed_x", "speed_y")),
    ("object_index", "<u4"), ("direction", "<i4"),
    *((name, "<u4") for name in ("action", "action_block_id", "action_frame_count", "hitstop")),
    ("hit_count", "<i4"), ("frame_data_available", "<u4"),
    ("hit_valid", "<u4"), ("rotation_valid", "<u4"),
], align=False)
FRAME_DTYPE = np.dtype([
    ("sample_serial", "<u8"), ("battle_frame", "<u4"), ("initialized", "<u4"), ("in_battle", "<u4"),
    *((name, "<i4") for name in ("battle_sub_mode", "match_state", "current_round", "active_weather")),
    ("players", PLAYER_DTYPE, (2,)), ("count", "<u4", (2,)), ("discarded", "<u4", (2,)),
    ("objects", OBJECT_DTYPE, (2, 3)),
], align=False)

CARD_SNAPSHOT_DTYPE = np.dtype([
    ("valid", "<u4"), ("count", "<u4"), ("card_ids", "<u2", (16,)),
], align=False)
CARD_PLAYER_DTYPE = np.dtype([
    ("before", CARD_SNAPSHOT_DTYPE), ("after", CARD_SNAPSHOT_DTYPE),
    ("event_valid", "<u4"), ("event_count", "<u4"), ("used_card_ids", "<u2", (16,)),
], align=False)
CARD_FRAME_DTYPE = np.dtype(FRAME_DTYPE.descr + [("card_capture", CARD_PLAYER_DTYPE, (2,))], align=False)

def read_recording(path: Path, *, materialize: bool = True) -> tuple[np.ndarray | None, dict]:
    """逐块检查 CRC、序号、对象数量和 END1 总数；损坏或截断一律失败。"""
    if path.suffix != ".sokubin" or path.stat().st_size > MAX_CAPTURE_BYTES:
        raise ValueError(f"非完整录制文件或超过单文件限制：{path}")
    blocks, frames, object_count, sequence = [], 0, 0, 0
    with path.open("rb") as stream:
        header = stream.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"二进制 schema 不兼容：{path}；请更新游戏 DLL")
        magic, version, frame_bytes, max_objects, character = HEADER.unpack(header)
        dtype = {1: FRAME_DTYPE, 3: CARD_FRAME_DTYPE}.get(version)
        if (magic != MAGIC or dtype is None or frame_bytes != dtype.itemsize or max_objects != 3
                or not 0 <= character <= 19 or version == 1 and character != 9):
            raise ValueError(f"二进制 schema 不兼容：{path}；请更新游戏 DLL")
        while True:
            raw = stream.read(CHUNK.size)
            if len(raw) != CHUNK.size:
                raise ValueError(f"缺少完整 END1/数据块：{path}")
            tag, ordinal, count, size, crc = CHUNK.unpack(raw)
            if ordinal != sequence:
                raise ValueError(f"数据块顺序不连续：{path} block={sequence}")
            if tag == BLOCK_TAG:
                valid = 1 <= count <= FRAMES_PER_BLOCK and size == count * dtype.itemsize
            else:
                valid = tag == END_TAG and count == 0 and size == FOOTER.size
            if not valid:
                raise ValueError(f"数据块长度/类型异常：{path} block={sequence}")
            payload = stream.read(size)
            if len(payload) != size or zlib.crc32(payload) != crc:
                raise ValueError(f"数据块截断或 CRC 错误：{path} block={sequence}")
            if tag == END_TAG:
                if FOOTER.unpack(payload) != (frames, object_count) or frames < 2 or stream.read(1):
                    raise ValueError(f"END1 总数不一致/存在尾随数据：{path}")
                break
            block = np.frombuffer(payload, dtype=dtype)
            if np.any(block["count"] > 3):
                raise ValueError(f"对象数量超过每侧 3 个：{path}")
            if version == 3:
                validate_card_capture(block["card_capture"], str(path))
            frames += count
            object_count += int(block["count"].sum())
            if materialize:
                blocks.append(block)
            sequence += 1
    records = np.concatenate(blocks) if materialize else None
    return records, {"capture_schema": f"sokubin_v{version}", "target_character_id": character,
                     "captured_frames": frames,
                     "captured_objects": object_count, "blocks": sequence}


def validate_card_capture(cards: np.ndarray, source: str = "") -> None:
    """只校验接口协议，不重新判断地空、天气或取消条件。"""
    if (np.any(cards["event_count"] > 16)
            or not np.isin(cards["event_valid"], [0, 1]).all()
            or np.any((cards["event_valid"] == 0) & (cards["event_count"] != 0))):
        raise ValueError(f"卡牌事件协议非法：{source}")
    for phase in ("before", "after"):
        snapshot = cards[phase]
        if np.any(snapshot["count"] > 16) or not np.isin(snapshot["valid"], [0, 1]).all():
            raise ValueError(f"可用集合协议非法：{source} {phase}")
        if np.any((snapshot["valid"] == 0) & (snapshot["count"] != 0)):
            raise ValueError(f"未知集合不能包含有效卡：{source}")

def recording_tables(path: Path, *, compact_objects=False, allow_cards=False) -> tuple[pd.DataFrame, pd.DataFrame | np.ndarray, dict]:
    """在内存中恢复原转换器需要的列，不生成 CSV，也不另建动作对齐规则。"""
    records, info = read_recording(path)
    assert records is not None
    if info["capture_schema"] != "sokubin_v1" and not allow_cards:
        raise ValueError("卡牌原始采集档案必须显式使用卡牌转换路径，禁止静默丢弃")
    return records_to_tables(records, info, compact_objects=compact_objects)


def records_to_tables(records, info, *, compact_objects=True):
    """原始 NPZ 与二进制共用同一转换，不改变 Combat 字段和对象截断。"""
    structured = {"players", "count", "discarded", "objects"}
    columns = {name: records[name] for name in FRAME_DTYPE.names if name not in structured}
    object_tables = []
    for side_index, side in enumerate(("left", "right")):
        player = records["players"][:, side_index]
        for name in PLAYER_DTYPE.names:
            if name not in ("inputs", "cards", "skills", "hand"):
                columns[f"{side}_{name}"] = player[name]
        for group, names in (("inputs", INPUT_NAMES), ("cards", CARD_NAMES)):
            columns.update({f"{side}_{name}": player[group][:, i] for i, name in enumerate(names)})
        for slot, command in enumerate(SKILL_COMMANDS):
            for j, field in enumerate(("variant", "level", "effective_level")):
                columns[f"{side}_skill_{command}_{field}"] = player["skills"][:, slot, j]
        for slot in range(16):
            for j, field in enumerate(("id", "cost")):
                columns[f"{side}_hand_{slot}_{field}"] = player["hand"][:, slot, j]
        # 截断总数按有效战斗帧累计，保持旧 metadata 的口径。
        columns[f"{side}_capture_discarded"] = records["discarded"][:, side_index]
        if compact_objects:
            continue
        mask = np.arange(3)[None, :] < records["count"][:, side_index, None]
        entity = records["objects"][:, side_index][mask]
        values = {name: entity[name] for name in OBJECT_DTYPE.names
                  if name not in ("hit_valid", "rotation_valid")}
        values["sample_serial"] = np.broadcast_to(records["sample_serial"][:, None], mask.shape)[mask]
        values["battle_frame"] = np.broadcast_to(records["battle_frame"][:, None], mask.shape)[mask]
        values["side"] = np.full(len(entity), side, dtype=object)
        for box in range(5):
            values[f"hit_box_{box}_valid"] = (entity["hit_valid"] >> box) & 1
            values[f"hit_rotation_box_{box}_valid"] = (entity["rotation_valid"] >> box) & 1
        object_tables.append(pd.DataFrame(values, columns=list(OBJECT_COLUMNS)))
    return pd.DataFrame(columns), (records if compact_objects else pd.concat(object_tables, ignore_index=True)), info


def pack_recorded_objects(frame, records, source_side, self_side):
    """DLL 已按距离/序号截取三对象，此处批量运算，避免逐帧 pandas 分组和重新排序。"""
    rows = frame["source_row"].to_numpy(np.int64)
    side_index, self_index = int(source_side == "right"), int(self_side == "right")
    owner = records["objects"][rows, side_index]
    suika = records["players"][rows, self_index]
    counts = records["count"][rows, side_index]
    mask = np.arange(3)[None, :] < counts[:, None]
    numerical = np.stack((
        owner["position_x"] - suika["position_x"][:, None],
        owner["position_y"] - suika["position_y"][:, None],
        owner["speed_x"] - suika["speed_x"][:, None],
        owner["speed_y"] - suika["speed_y"][:, None],
        owner["direction"], owner["action_frame_count"], owner["hitstop"], owner["hit_count"],
    ), axis=-1)[mask].astype(np.float32)
    if not np.isfinite(numerical).all():
        raise ValueError("二进制有效对象数值出现 NaN/Inf")
    categorical = np.stack((owner["action"], owner["action_block_id"]), axis=-1)[mask].astype(np.int64)
    offsets = np.concatenate((np.zeros(1, np.int64), np.cumsum(counts, dtype=np.int64)))
    has_box = (owner["hit_valid"] & ~owner["rotation_valid"] & 31) != 0
    active = np.any(mask & (owner["frame_data_available"] != 0) & has_box, axis=1).astype(np.float32)
    return numerical, categorical, offsets, active, 0
