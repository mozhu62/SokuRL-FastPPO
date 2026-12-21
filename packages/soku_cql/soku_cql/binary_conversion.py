"""独立转换进程：校验录制 → 复用预处理 → 校验 NPZ → 原子发布。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .action_space import ACTION_SCHEMA, from_raw_axes
from .binary_replay import recording_tables
from .replay_preprocess import convert_tables
from .resources import RESOURCE_SUFFIXES, validate_player_resources
from .schema import OPTIONAL_STATE_FEATURES, manifest
from .storage import atomic_json
from .replay_initial_state import read_sync_report, sync_report_path


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def conversion_signature(config: dict) -> str:
    data = config["data"]
    if data.get("output_kind") == "card_capture_raw":
        from .card_capture_archive import ARCHIVE_SCHEMA
        semantic = {"archive_schema": ARCHIVE_SCHEMA, "capture_schema": "sokubin_v3",
                    "target_character_id": int(data["suika_character_id"]), "objects": 3}
        return hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()
    # 性能参数不改变样本语义；动作偏移、过滤规则和奖励改变则不得复用旧任务凭据。
    semantic = {key: data[key] for key in ("suika_character_id", "nearest_projectiles_per_side",
                                         "valid_match_states", "valid_battle_sub_modes", "action_shift")}
    semantic.update(reward=config["reward"], manifest=manifest(), action_schema=ACTION_SCHEMA)
    if data.get('output_kind') == 'bc_card_training':
        from .card_training import bc_modules
        static_cards, _, _ = bc_modules()
        semantic.update(output_kind='bc_card_training', card_schema='bc_spell_used_cards_v1',
                        cards=static_cards(int(data['suika_character_id'])))
    return hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()


def validate_npz(path: Path, config: dict) -> dict:
    if config["data"].get("output_kind") == "card_capture_raw":
        from .card_capture_archive import validate_archive
        return validate_archive(path, config)
    # 读取全部数组会触发 ZIP 的 CRC 校验，不能仅检查 metadata 或文件是否存在。
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    meta = json.loads(str(arrays.pop("metadata_json").item()))
    if any(meta.get(key) != value for key, value in manifest().items()):
        raise ValueError(f"NPZ 字段清单不兼容：{path}")
    if (meta.get("action_shift") != config["data"]["action_shift"]
            or meta.get("nearest_projectiles_per_side") != 3
            or meta.get("continuous_normalized") is not False
            or meta.get("action_schema", ACTION_SCHEMA) != ACTION_SCHEMA):
        raise ValueError(f"NPZ 动作/输入语义不兼容：{path}")
    count = len(arrays["episode_id"])
    if count < 2:
        raise ValueError(f"NPZ 有效帧不足：{path}")
    shapes = {"state_continuous": (count, 18), "state_categorical": (count, 5),
              "tactical_state": (count, 9), "action_buttons": (count, 6)}
    shapes.update({key: (count,) for key in ("episode_id", "action_horizontal", "action_vertical",
                  "action_duration", "transition_valid", "rewards", "terminated")})
    if "state_optional_continuous" in arrays or "state_optional_mask" in arrays:
        if meta.get("optional_state_continuous") != list(OPTIONAL_STATE_FEATURES):
            raise ValueError(f"NPZ 可选字段顺序不匹配：{path}")
        shapes.update(state_optional_continuous=(count, 4), state_optional_mask=(count, 4))
    for key, shape in shapes.items():
        if key not in arrays or arrays[key].shape != shape:
            raise ValueError(f"NPZ 数组形状异常：{path} {key}")
    for key, value in arrays.items():
        if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
            raise ValueError(f"NPZ 非数值/非有限数组：{path} {key}")
    for key in ("episode_id", "action_duration"):
        if arrays[key].dtype.kind not in "iu":
            raise ValueError(f"NPZ 整数数组类型错误：{path} {key}")
    if (arrays["episode_id"][0] != 0 or not np.isin(np.diff(arrays["episode_id"]), [0, 1]).all()
            or np.any(arrays["action_duration"] < 1)):
        raise ValueError(f"NPZ 片段编号/方向持续时间错误：{path}")
    for key in ("transition_valid", "terminated", "state_optional_mask"):
        if key in arrays and not np.isin(arrays[key], [0, 1]).all():
            raise ValueError(f"NPZ 有效性 mask 不是 0/1：{path} {key}")
    for side in ("self", "opponent"):
        validate_player_resources({key: arrays[f"{side}_{key}"] for key in RESOURCE_SUFFIXES}, (count,), side)
        offsets = arrays[f"{side}_object_offsets"]
        if (offsets.dtype.kind not in "iu" or offsets.shape != (count + 1,) or offsets[0] != 0
                or np.any(np.diff(offsets) < 0) or np.any(np.diff(offsets) > 3)):
            raise ValueError(f"NPZ 对象边界异常：{path} {side}")
        for suffix, width in (("numerical", 8), ("categorical", 2)):
            if arrays[f"{side}_object_{suffix}"].shape != (int(offsets[-1]), width):
                raise ValueError(f"NPZ 对象数组不匹配：{path} {side}")
    valid = arrays["transition_valid"].astype(bool)
    if (valid[-1] or np.any(valid[:-1] & (np.diff(arrays["episode_id"]) != 0))
            or np.any(arrays["terminated"].astype(bool) & ~valid)):
        raise ValueError(f"NPZ transition 跨越片段边界：{path}")
    from_raw_axes(arrays["action_horizontal"], arrays["action_vertical"], arrays["action_buttons"],
                  positive_down=True)
    if config['data'].get('output_kind') == 'bc_card_training':
        from .card_training import validate_card_training
        validate_card_training(arrays, meta, config)
    return {"frames": count, "transitions": int(valid.sum()), "metadata": meta}


def convert_binary_job(raw: str, output: str, replay_id: str, config: dict, provenance: dict) -> dict:
    source, destination = Path(raw), Path(output)
    if destination.exists():
        raise FileExistsError(f"禁止覆盖已有 NPZ：{destination}")
    temporary = Path(str(destination) + ".part")
    # 此路径仅属于当前受流水线锁保护的转换任务；失败保留 raw，重试可重建 NPZ 临时文件。
    # 仅保存诊断来源，不加训练状态维度；旧完整录制没有该凭据时保持兼容、不伪造。
    playback_info = read_sync_report(source) if sync_report_path(source).exists() else None
    if config["data"].get("output_kind") == "card_capture_raw":
        from .card_capture_archive import archive_recording
        checked = archive_recording(source, temporary, config, provenance, playback_info)
        info = checked["metadata"]["capture"]
        result_frames, cleaned = checked["frames"], 0
    elif config['data'].get('output_kind') == 'bc_card_training':
        from .card_training import convert_card_recording
        result, info = convert_card_recording(source, temporary, replay_id, config, provenance, playback_info)
        checked = validate_npz(temporary, config)
        result_frames, cleaned = result.frames, result.card_overlap_cleaned_rows
    else:
        frame, objects, info = recording_tables(source, compact_objects=True)
        info.update(provenance)
        if playback_info is not None:
            info["initial_state_sync"] = playback_info
        result = convert_tables(replay_id, frame, objects, temporary, config, info)
        checked = validate_npz(temporary, config)
        result_frames, cleaned = result.frames, result.card_overlap_cleaned_rows
        if checked["frames"] != result_frames or result_frames > info["captured_frames"]:
            raise ValueError("NPZ 与原始录制的帧数不匹配")
    with temporary.open("r+b") as stream:
        os.fsync(stream.fileno())
    checksum = file_sha256(temporary)
    # 发布前再次检查，任何异常都不能把失败输出标记为完成。
    if destination.exists():
        raise FileExistsError(f"发布时目标已存在：{destination}")
    temporary.rename(destination)
    receipt = {"version": 1, "replay_id": replay_id, **provenance,
               "frames": result_frames, "transitions": checked["transitions"],
               "captured_frames": info["captured_frames"], "captured_objects": info["captured_objects"],
               "npz_bytes": destination.stat().st_size, "npz_sha256": checksum,
               "card_overlap_cleaned_rows": cleaned}
    if playback_info is not None:
        receipt["initial_state_sync"] = playback_info
    atomic_json(Path(str(destination) + ".done.json"), receipt)
    return receipt
