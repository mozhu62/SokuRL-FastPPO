"""新 REP 卡牌原始档案：压缩保存证据，不生成奖励、监督标签或训练划分。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .binary_replay import CARD_FRAME_DTYPE, read_recording, validate_card_capture
from .replay_preprocess import _save_npz

ARCHIVE_SCHEMA = "bc_card_capture_direct_v1"


def archive_recording(source: Path, destination: Path, config: dict, provenance: dict,
                      playback_info: dict | None) -> dict:
    records, info = read_recording(source)
    if (info["capture_schema"] != "sokubin_v3"
            or info["target_character_id"] != int(config["data"]["suika_character_id"])):
        raise ValueError("新采集需要卡牌直接接口 v3 DLL 和匹配目标角色；旧录制不能冒充新采集")
    if provenance["capture_schema"] != info["capture_schema"]:
        raise ValueError("任务登记与 DLL 实际协议不一致")
    metadata = {"archive_schema": ARCHIVE_SCHEMA, "training_ready": False,
                "capture": {**info, **provenance}, "event_source": "SokuLib.handInfo.usedCards",
                "frame_alignment": "before_logic_step__events_during_step__after_logic_step",
                "availability_semantics": "SokuLib.canActivateCard",
                "selected_hand_slot": 0, "nearest_projectiles_per_side": 3,
                "source_actions_unchanged": True, "initial_state_sync": playback_info}
    # 不经 pandas，不进行 action_shift/镜像/按键清洗；未知事件和原始输入全部保留。
    _save_npz(destination, int(config["data"].get("npz_compression_level", 1)),
              int(config["collection"].get("max_npz_mib", 384)) * 1024**2,
              records=records, metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    return validate_archive(destination, config)


def validate_archive(path: Path, config: dict) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"records", "metadata_json"}:
            raise ValueError(f"卡牌原始档案字段不匹配：{path}")
        records = archive["records"]
        meta = json.loads(str(archive["metadata_json"].item()))
    if (meta.get("archive_schema") != ARCHIVE_SCHEMA or meta.get("training_ready") is not False
            or records.dtype != CARD_FRAME_DTYPE or records.ndim != 1 or len(records) < 2
            or meta.get("capture", {}).get("capture_schema") != "sokubin_v3"
            or meta["capture"].get("captured_frames") != len(records)
            or meta["capture"].get("target_character_id") != int(config["data"]["suika_character_id"])):
        raise ValueError(f"卡牌原始档案 schema/角色/帧数不匹配：{path}")
    if np.any(records["count"] > 3):
        raise ValueError(f"对象数超过每侧三个：{path}")
    validate_card_capture(records["card_capture"], str(path))
    # 原始行数不是训练 transition 数；尚未建立训练有效性 mask，故返回 None。
    return {"frames": len(records), "transitions": None, "metadata": meta}
