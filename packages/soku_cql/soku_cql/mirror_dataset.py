from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .augmentation import mirror_npz_arrays
from .game_geometry import STAGE_LEFT, STAGE_RIGHT
from .storage import atomic_json


MIRROR_VERSION = "soku_npz_horizontal_mirror_v1"


def _digest(value):
    # 与 dataset.digest 保持相同清单格式；离线脚本不导入训练模块或 PyTorch。
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _mirror_name(name):
    path = Path(name)
    return path.with_name(path.stem + "__mirror.npz").as_posix()


def _load_split(source, split_path):
    split = json.loads(split_path.read_text(encoding="utf-8"))
    payload = {key: value for key, value in split.items() if key != "sha256"}
    if split.get("sha256") != _digest(payload):
        raise ValueError("原划分清单完整性校验失败")
    names = sorted(path.relative_to(source).as_posix() for path in source.rglob("*.npz"))
    entries = split.get("files", {})
    train, validation = split.get("train", []), split.get("validation", [])
    legacy = split.get("version") == 1 and split.get("train_fraction") == 0.8
    settings = split.get("player_split")
    per_player = (split.get("version") == 2 and isinstance(settings, dict)
                  and settings.get("mode") == "per_player"
                  and isinstance(split.get("players"), dict))
    if not (legacy or per_player):
        raise ValueError("只支持旧版 8:2 划分或新版 per_player 玩家划分清单")
    if (not isinstance(entries, dict) or set(names) != set(entries)
            or not train or not validation or set(train) & set(validation)
            or set(train) | set(validation) != set(names)
            or len(train) != len(set(train)) or len(validation) != len(set(validation))):
        raise ValueError("输入 NPZ 文件与原划分清单不匹配，或划分存在重复/遗漏")
    if {entries[name] for name in train} & {entries[name] for name in validation}:
        raise ValueError("原训练集与验证集存在相同分片内容")
    return split, names


def _atomic_copy(source, destination, expected_hash):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if _file_hash(destination) != expected_hash:
            raise ValueError(f"输出目录已有不同内容，拒绝覆盖：{destination}")
        return
    handle, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(handle)
    try:
        shutil.copyfile(source, temporary)
        if _file_hash(Path(temporary)) != expected_hash:
            raise ValueError(f"源 NPZ 与原划分哈希不一致：{source}")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_npz(destination, arrays, compression_level):
    """每次只处理一份回放，临时文件写完后才发布为可读取的 NPZ。"""
    if destination.exists():
        # 续作必须核对全部字段，不能仅凭文件名跳过损坏或来自其它源的镜像。
        with np.load(destination, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays):
                raise ValueError(f"已有镜像字段不一致：{destination}")
            for key, expected in arrays.items():
                actual = saved[key]
                if (actual.dtype != expected.dtype or actual.shape != expected.shape
                        or not np.array_equal(actual, expected, equal_nan=expected.dtype.kind in "fc")):
                    raise ValueError(f"已有镜像内容不一致：{destination} / {key}")
        return
    handle, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(handle)
    try:
        with zipfile.ZipFile(temporary, "w", allowZip64=True,
                             compression=zipfile.ZIP_STORED if compression_level == 0 else zipfile.ZIP_DEFLATED,
                             compresslevel=None if compression_level == 0 else compression_level) as archive:
            for name, value in arrays.items():
                with archive.open(f"{name}.npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, np.asanyarray(value), allow_pickle=False)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def augment_dataset(source, output, split_file, *, scope="train", compression_level=1, resume=False, progress=print):
    """生成原始副本和整份镜像 NPZ，以及保持原回放归属的输出划分清单。"""
    source, output, split_file = Path(source).resolve(), Path(output).resolve(), Path(split_file).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"找不到 NPZ 目录：{source}")
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("输入与输出目录必须独立，不能相同或相互包含")
    if scope not in ("train", "all") or type(compression_level) is not int or not 0 <= compression_level <= 9:
        raise ValueError("scope 必须为 train/all，compression_level 必须为 0..9")
    split, names = _load_split(source, split_file)
    selected = set(split["train"] if scope == "train" else names)
    generated = {_mirror_name(name) for name in selected}
    if generated & set(names):
        raise ValueError("输入文件名与待生成的 __mirror.npz 冲突")
    for name in names:
        path = (source / name).resolve()
        if not path.is_relative_to(source):
            raise ValueError(f"输入文件指向数据目录之外：{name}")
    job = {"version": MIRROR_VERSION, "source": str(source), "source_split_sha256": split["sha256"],
           "scope": scope, "compression_level": compression_level,
           "stage_left": STAGE_LEFT, "stage_right": STAGE_RIGHT}
    marker = output / "mirror_job.json"
    if output.exists() and any(output.iterdir()):
        if not resume or not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != job:
            raise ValueError("输出目录非空；请使用新目录，或用 --resume 继续相同任务")
        actual_names = {path.relative_to(output).as_posix() for path in output.rglob("*.npz")}
        if actual_names - (set(names) | generated):
            raise ValueError("输出目录包含任务之外的 NPZ，请使用独立目录")
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".mirror.lock"
    try:
        lock = lock_path.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise ValueError(f"输出目录已有镜像任务锁：{lock_path}") from error
    try:
        with lock:
            lock.write(str(os.getpid()))
            lock.flush()
            atomic_json(marker, job)
            entries, rows = {}, []
            frames = mirrored_frames = 0
            replay_partitions = {}
            train_names = set(split["train"])
            progress(f"离线 NPZ 镜像：原始 {len(names)} 份，新增镜像 {len(selected)} 份；scope={scope}")
            for index, name in enumerate(names, 1):
                expected_hash = split["files"][name]
                if _file_hash(source / name) != expected_hash:
                    raise ValueError(f"源 NPZ 已变化，与原划分不一致：{name}")
                destination = output / name
                if not destination.resolve().is_relative_to(output):
                    raise ValueError(f"输出路径越界：{destination}")
                _atomic_copy(source / name, destination, expected_hash)
                entries[name] = expected_hash
                # 从已核对的输出副本读取，避免源文件在复制后变化导致原版/镜像版本不一致。
                with np.load(destination, allow_pickle=False) as archive:
                    arrays = {key: archive[key] for key in archive.files}
                metadata = json.loads(str(arrays["metadata_json"].item()))
                partition = "train" if name in train_names else "validation"
                if split.get("player_split") is not None:
                    match = (metadata.get("source_match_metadata")
                             or metadata.get("capture", {}).get("source_match_metadata"))
                    if not match or match.get("id") is None:
                        raise ValueError(f"{name} 缺少 REP 元数据，无法核对玩家划分")
                    # 不能因不同文件名而把同一 REP 的副本扩增到另一集合。
                    replay_id = str(match["id"])
                    if replay_partitions.setdefault(replay_id, partition) != partition:
                        raise ValueError(f"同一 REP 跨训练/验证集合：{replay_id}")
                if "horizontal_mirror" in metadata:
                    raise ValueError(f"源数据已是镜像产物，拒绝再次扩增：{name}")
                count = len(arrays["episode_id"])
                frames += count
                row = {"source": name, "source_sha256": expected_hash, "frames": count,
                       "split": partition}
                if name in selected:
                    mirrored = mirror_npz_arrays(arrays)
                    metadata["horizontal_mirror"] = {"version": MIRROR_VERSION, "source_file": name,
                        "source_sha256": expected_hash, "x_sum": STAGE_LEFT + STAGE_RIGHT}
                    mirrored["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False))
                    mirror_name = _mirror_name(name)
                    mirror_path = output / mirror_name
                    if not mirror_path.resolve().is_relative_to(output):
                        raise ValueError(f"输出镜像路径越界：{mirror_path}")
                    _write_npz(mirror_path, mirrored, compression_level)
                    entries[mirror_name] = _file_hash(mirror_path)
                    row.update(mirror=mirror_name, mirror_sha256=entries[mirror_name])
                    mirrored_frames += count
                    del mirrored
                rows.append(row)
                progress(f"[{index}/{len(names)}] {name}：{count} 帧，{'已生成/核对镜像' if name in selected else '保留原样'}")
                del arrays
            # 只扩展清单，不重新抽签；同一 REP 的原版和镜像始终留在原集合。
            # 保留版本、玩家规则、小号映射与独立 REP 统计；镜像不增加独立对局数。
            result_split = {key: value for key, value in split.items()
                            if key not in ("sha256", "files", "train", "validation")}
            result_split["files"] = dict(sorted(entries.items()))
            for partition in ("train", "validation"):
                result_split[partition] = sorted(split[partition] + [_mirror_name(name)
                                                  for name in split[partition] if name in selected])
            result_split["sha256"] = _digest(result_split)
            atomic_json(output / "train_val_split.json", result_split)
            report = {**job, "original_files": len(names), "mirror_files": len(selected),
                      "original_frames": frames, "mirror_frames": mirrored_frames,
                      "output_frames": frames + mirrored_frames, "files": rows,
                      "output_split_sha256": result_split["sha256"]}
            atomic_json(output / "mirror_report.json", report)
            progress(f"完成：{len(entries)} 份 NPZ，{frames + mirrored_frames} 帧；输出 {output}")
            return report
    finally:
        lock_path.unlink(missing_ok=True)
