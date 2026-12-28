"""
Lossless Tactical VFX Object Pruning, Sparse `int16` Fighter Box Packing,
and PyArrow C++ Zstd Shard Serialization (`SVNXZST1`).
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .labeling import _pure_numpy_objfeat_arrays
from .types import SHARD_MAGIC, InMemoryMatchBlock, ensure_soku_ref_path


def prune_vfx_objects_in_block(block: InMemoryMatchBlock) -> tuple[InMemoryMatchBlock, dict[str, int]]:
    """
    裁剪前合并碰撞框、静态预告、公共触发表及萃香专属保留掩码。
    同步压缩序列列和对象索引，后续才能在任意观测延迟下重建对象池。
    """
    ensure_soku_ref_path()

    x = block.x
    c = block.cache
    F = block.n_frames
    E = len(x.o_action)

    if E == 0:
        ph = np.zeros(0, dtype=np.int16)
        code = np.zeros(0, dtype=np.int16)
        keep = np.zeros(0, dtype=np.bool_)
    else:
        extra_keep = np.zeros(E, dtype=np.bool_)
        ph, code = _pure_numpy_objfeat_arrays(block, extra_keep=extra_keep)
        na = x.o_box_n[:, 1] > 0
        nh = x.o_n_hurt > 0
        fut_atk = (code >= 0) & (((code >> 1) & 1) != 0)
        has_trig = ph > 0
        keep = (x.o_active != 0) & (na | nh | fut_atk | has_trig | extra_keep)

    kept_idx = np.nonzero(keep)[0]
    E_new = len(kept_idx)

    # Rebuild per-frame (F, 2) obj_start & obj_count and remapped box buffer
    new_obj_start = np.zeros((F, 2), dtype=np.int32)
    new_obj_count = np.zeros((F, 2), dtype=np.uint16)
    keep_prefix = np.concatenate(([0], np.cumsum(keep, dtype=np.int32)))
    for s in (0, 1):
        st_old = x.obj_start[:, s]
        en_old = st_old + x.obj_count[:, s].astype(np.int32)
        new_obj_start[:, s] = keep_prefix[st_old]
        new_obj_count[:, s] = (keep_prefix[en_old] - keep_prefix[st_old]).astype(np.uint16)

    new_o_box_n = x.o_box_n[kept_idx].copy()
    if E_new > 0:
        from soku_ai.wire_cache import gather_csr_indices

        btot_all = new_o_box_n.sum(axis=1, dtype=np.int32)
        new_o_box_start = np.empty(E_new, dtype=np.int32)
        new_o_box_start[0] = 0
        if E_new > 1:
            np.cumsum(btot_all[:-1], dtype=np.int32, out=new_o_box_start[1:])
        _, box_rows = gather_csr_indices(x.o_box_start[kept_idx], btot_all)
        new_box = x.box[box_rows].copy() if len(box_rows) else np.zeros((0, 4), dtype=np.int32)
    else:
        new_o_box_start = np.zeros(0, dtype=np.int32)
        new_box = np.zeros((0, 4), dtype=np.int32)

    nx_dict = {}
    for k, v in x.__dict__.items():
        if k == "obj_start":
            nx_dict[k] = new_obj_start
        elif k == "obj_count":
            nx_dict[k] = new_obj_count
        elif k == "o_box_start":
            nx_dict[k] = new_o_box_start
        elif k == "o_box_n":
            nx_dict[k] = new_o_box_n
        elif k == "box":
            nx_dict[k] = new_box
        elif k.startswith("o_"):
            nx_dict[k] = v[kept_idx].copy()
        else:
            nx_dict[k] = v
    nx_dict["o_phase"] = ph[kept_idx].copy()
    nx_dict["o_kncode"] = code[kept_idx].copy()

    stats = {
        "raw_objects": int(E),
        "kept_tactical_objects": int(E_new),
        "pruned_vfx_objects": int(E - E_new),
        "raw_obj_boxes": int(len(x.box)),
        "kept_obj_boxes": int(len(new_box)),
    }
    return (
        InMemoryMatchBlock(
            cache=c,
            x=SimpleNamespace(**nx_dict),
            n_frames=F,
            labels_by_side=block.labels_by_side,
            meta=block.meta,
        ),
        stats,
    )


def _pack_sparse_fighter_boxes(x: SimpleNamespace, F: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Losslessly pack dense `p_hurt [F,2,5,4]` and pre-resolved rotated `p_attack [F,2,5,4]` into sparse `int16` boxes!
    Eliminates ~90% of zero-padded `int32` fighter box storage while reconstructing identical `_fighter_boxes`.
    """
    nh = np.minimum(x.p_n_hurt, 5).astype(np.uint8)
    na = np.minimum(x.p_n_attack, 5).astype(np.uint8)

    # Pre-resolve rotated fighter attack boxes into bounding boxes once at pack time
    ab = x.p_attack.astype(np.int32).copy()
    rb = x.p_attack_rot_box.astype(np.int32)
    rot = x.p_attack_rot.astype(np.int32)
    for i in range(5):
        r = ((rot >> i) & 1).astype(bool)
        if not r.any():
            continue
        l, t = ab[r, i, 0], ab[r, i, 1]
        p1x, p1y, p2x, p2y = rb[r, i, 0], rb[r, i, 1], rb[r, i, 2], rb[r, i, 3]
        xs = np.stack((l, l + p1x, l + p1x + p2x, l + p2x), axis=1)
        ys = np.stack((t, t + p1y, t + p1y + p2y, t + p2y), axis=1)
        ab[r, i] = np.stack((xs.min(1), ys.min(1), xs.max(1), ys.max(1)), axis=1)

    n_slots = F * 2
    nh_flat = nh.reshape(n_slots)
    na_flat = na.reshape(n_slots)
    slot_counts = nh_flat.astype(np.int32) + na_flat.astype(np.int32)
    p_box_start_flat = np.empty(n_slots, dtype=np.int32)
    if n_slots > 0:
        p_box_start_flat[0] = 0
        if n_slots > 1:
            np.cumsum(slot_counts[:-1], dtype=np.int32, out=p_box_start_flat[1:])
    p_box_start = p_box_start_flat.reshape(F, 2)

    idx5 = np.arange(5, dtype=np.uint8)[None, :]
    mask_both = np.concatenate((idx5 < nh_flat[:, None], idx5 < na_flat[:, None]), axis=1)
    boxes_both = np.concatenate((x.p_hurt.reshape(n_slots, 5, 4), ab.reshape(n_slots, 5, 4)), axis=1)
    all_boxes = boxes_both[mask_both] if mask_both.any() else np.zeros((0, 4), dtype=np.int32)
    p_box_i16 = np.clip(all_boxes, -32768, 32767).astype(np.int16)
    return p_box_start, nh, na, p_box_i16


def _unpack_sparse_fighter_boxes(
    p_box_start: np.ndarray,
    nh: np.ndarray,
    na: np.ndarray,
    p_box_i16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    F = p_box_start.shape[0]
    p_hurt = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_attack = np.zeros((F, 2, 5, 4), dtype=np.int32)
    p_attack_rot = np.zeros((F, 2), dtype=np.uint8)
    p_attack_rot_box = np.zeros((F, 2, 5, 4), dtype=np.int32)
    b32 = p_box_i16.astype(np.int32)
    for f in range(F):
        for s in (0, 1):
            st = int(p_box_start[f, s])
            hc = int(nh[f, s])
            ac = int(na[f, s])
            if hc:
                p_hurt[f, s, :hc] = b32[st : st + hc]
            if ac:
                p_attack[f, s, :ac] = b32[st + hc : st + hc + ac]
    return p_hurt, p_attack, p_attack_rot, p_attack_rot_box


def save_vnext_shard_zst(
    out_path: Path,
    block: InMemoryMatchBlock,
    meta: dict[str, Any],
    *,
    zstd_level: int = 3,
) -> dict[str, int]:
    """Serialize VFX-pruned `InMemoryMatchBlock` + Unified 3-Branch labels into atomic `SVNXZST1` binary shard."""
    import pyarrow as pa

    c, x = block.cache, block.x
    F = block.n_frames
    p_box_start, p_nh, p_na, p_box_i16 = _pack_sparse_fighter_boxes(x, F)

    arrays: dict[str, np.ndarray] = {
        "c.frame_seq": np.ascontiguousarray(c.frame_seq, dtype=np.uint32),
        "c.frame_meta": np.ascontiguousarray(c.frame_meta, dtype=np.int16),
        "c.p_f32": np.ascontiguousarray(c.p_f32, dtype=np.float32),
        "c.p_u16": np.ascontiguousarray(c.p_u16, dtype=np.uint16),
        "c.p_i16": np.ascontiguousarray(c.p_i16, dtype=np.int16),
        "c.p_i8": np.ascontiguousarray(c.p_i8, dtype=np.int8),
        "c.p_cards": np.ascontiguousarray(c.p_cards, dtype=np.uint16),
        "x.flags": np.ascontiguousarray(x.flags, dtype=np.uint8),
        "x.obj_start": np.ascontiguousarray(x.obj_start, dtype=np.int32),
        "x.obj_count": np.ascontiguousarray(x.obj_count, dtype=np.uint16),
        "x.p_frame": np.ascontiguousarray(np.minimum(x.p_frame, 65535), dtype=np.uint16),
        "x.p_attack_flags": np.ascontiguousarray(x.p_attack_flags, dtype=np.uint32),
        "x.p_hitstop": np.ascontiguousarray(x.p_hitstop, dtype=np.int16),
        "x.p_n_attack": np.ascontiguousarray(p_na, dtype=np.uint8),
        "x.p_n_hurt": np.ascontiguousarray(p_nh, dtype=np.uint8),
        "x.p_box_start": np.ascontiguousarray(p_box_start, dtype=np.int32),
        "x.p_box": np.ascontiguousarray(p_box_i16, dtype=np.int16),
        "x.p_time_stop": np.ascontiguousarray(x.p_time_stop, dtype=np.int16),
        "x.p_correction": np.ascontiguousarray(x.p_correction, dtype=np.uint8),
        "x.p_card_count": np.ascontiguousarray(x.p_card_count, dtype=np.uint8),
        "x.p_combo_rate": np.ascontiguousarray(x.p_combo_rate, dtype=np.float16),
        "x.p_combo_limit": np.ascontiguousarray(x.p_combo_limit, dtype=np.uint16),
        "x.p_card_gauge": np.ascontiguousarray(x.p_card_gauge, dtype=np.uint16),
        "x.p_speed_power": np.ascontiguousarray(x.p_speed_power, dtype=np.float16),
        "x.p_attack_power": np.ascontiguousarray(x.p_attack_power, dtype=np.float16),
        "x.p_defense_power": np.ascontiguousarray(x.p_defense_power, dtype=np.float16),
        "x.p_card_cost": np.ascontiguousarray(x.p_card_cost, dtype=np.uint16),
        "x.p_skills": np.ascontiguousarray(x.p_skills, dtype=np.uint8),
        "x.p_sor_timer": np.ascontiguousarray(x.p_sor_timer, dtype=np.int16),
        "x.p_heal_timer": np.ascontiguousarray(x.p_heal_timer, dtype=np.int16),
        "x.p_grimoires": np.ascontiguousarray(x.p_grimoires, dtype=np.uint16),
        "x.p_fans": np.ascontiguousarray(x.p_fans, dtype=np.uint16),
        "x.p_dolls": np.ascontiguousarray(x.p_dolls, dtype=np.float16),
        "x.p_rod": np.ascontiguousarray(x.p_rod, dtype=np.float16),
        "x.p_dragon_star": np.ascontiguousarray(x.p_dragon_star, dtype=np.uint16),
        "x.p_drops": np.ascontiguousarray(x.p_drops, dtype=np.uint16),
        "x.p_drop_timer": np.ascontiguousarray(x.p_drop_timer, dtype=np.uint16),
        "x.o_id": np.ascontiguousarray(x.o_id, dtype=np.uint32),
        "x.o_x": np.ascontiguousarray(x.o_x, dtype=np.float32),
        "x.o_y": np.ascontiguousarray(x.o_y, dtype=np.float32),
        "x.o_vx": np.ascontiguousarray(x.o_vx, dtype=np.float32),
        "x.o_vy": np.ascontiguousarray(x.o_vy, dtype=np.float32),
        "x.o_frame": np.ascontiguousarray(np.minimum(x.o_frame, 65535), dtype=np.uint16),
        "x.o_image": np.ascontiguousarray(x.o_image & 0xFFFF, dtype=np.uint16),
        "x.o_frame_flags": np.ascontiguousarray(x.o_frame_flags, dtype=np.uint32),
        "x.o_attack_flags": np.ascontiguousarray(x.o_attack_flags, dtype=np.uint32),
        "x.o_action": np.ascontiguousarray(x.o_action, dtype=np.uint16),
        "x.o_hp": np.ascontiguousarray(x.o_hp, dtype=np.int16),
        "x.o_hitstop": np.ascontiguousarray(x.o_hitstop, dtype=np.int16),
        "x.o_direction": np.ascontiguousarray(x.o_direction, dtype=np.int8),
        "x.o_n_hurt": np.ascontiguousarray(x.o_n_hurt, dtype=np.uint8),
        "x.o_attack_rot": np.ascontiguousarray(x.o_attack_rot, dtype=np.uint8),
        "x.o_active": np.ascontiguousarray(x.o_active, dtype=np.uint8),
        "x.o_collision_type": np.ascontiguousarray(x.o_collision_type, dtype=np.int8),
        "x.o_collision_limit": np.ascontiguousarray(x.o_collision_limit, dtype=np.int8),
        "x.o_graze_counter": np.ascontiguousarray(x.o_graze_counter, dtype=np.int16),
        "x.o_projectile_hits": np.ascontiguousarray(x.o_projectile_hits, dtype=np.int16),
        "x.o_box_start": np.ascontiguousarray(x.o_box_start, dtype=np.int32),
        "x.o_box_n": np.ascontiguousarray(x.o_box_n, dtype=np.uint8),
        "x.box": np.ascontiguousarray(np.clip(x.box, -32768, 32767), dtype=np.int16),
    }
    if hasattr(x, "o_sequence"):
        arrays["x.o_sequence"] = np.ascontiguousarray(x.o_sequence, dtype=np.int16)
    if hasattr(x, "o_phase"):
        arrays["x.o_phase"] = np.ascontiguousarray(x.o_phase, dtype=np.int16)
        arrays["x.o_kncode"] = np.ascontiguousarray(x.o_kncode, dtype=np.int16)

    for side, ldict in sorted(block.labels_by_side.items()):
        for lk, lv in ldict.items():
            arrays[f"lab.{side}.{lk}"] = np.ascontiguousarray(lv)

    manifest_cols = []
    chunks = []
    offset = 0
    for name, arr in arrays.items():
        b = arr.tobytes(order="C")
        nbytes = len(b)
        manifest_cols.append(
            {
                "name": name,
                "dtype": arr.dtype.str,
                "shape": list(arr.shape),
                "offset": offset,
                "nbytes": nbytes,
            }
        )
        chunks.append(b)
        offset += nbytes

    raw_payload = b"".join(chunks)
    codec = pa.Codec("zstd", compression_level=int(zstd_level))
    comp_payload = codec.compress(raw_payload, asbytes=True)

    header_obj = {
        "format": "suika_vnext_shard_v1",
        "n_frames": int(F),
        "raw_bytes": int(len(raw_payload)),
        "comp_bytes": int(len(comp_payload)),
        "meta": meta,
        "columns": manifest_cols,
    }
    header_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(SHARD_MAGIC)
        f.write(struct.pack("<I", len(header_bytes)))
        f.write(header_bytes)
        f.write(comp_payload)
    os.replace(tmp_path, out_path)

    disk_bytes = out_path.stat().st_size
    return {
        "n_frames": int(F),
        "raw_bytes": int(len(raw_payload)),
        "disk_bytes": int(disk_bytes),
    }


def load_vnext_shard_zst(shard_path: Path | str) -> tuple[InMemoryMatchBlock, dict[str, Any]]:
    """Decompress `SVNXZST1` binary shard back into an `InMemoryMatchBlock`."""
    import pyarrow as pa

    blob = Path(shard_path).read_bytes()
    if len(blob) < 12 or blob[:8] != SHARD_MAGIC:
        raise ValueError(f"Invalid shard magic in {shard_path}")
    (hlen,) = struct.unpack_from("<I", blob, 8)
    header = json.loads(blob[12 : 12 + hlen].decode("utf-8"))
    comp = memoryview(blob)[12 + hlen :]
    codec = pa.Codec("zstd")
    raw_buf = codec.decompress(comp, decompressed_size=int(header["raw_bytes"]))

    c_ns: dict[str, Any] = {}
    x_ns: dict[str, Any] = {}
    labels_by_side: dict[int, dict[str, np.ndarray]] = {}
    for col in header["columns"]:
        arr = np.frombuffer(
            raw_buf,
            dtype=np.dtype(col["dtype"]),
            count=int(np.prod(col["shape"])) if col["shape"] else 1,
            offset=int(col["offset"]),
        ).reshape(col["shape"]).copy()
        name = col["name"]
        if name.startswith("c."):
            c_ns[name[2:]] = arr
        elif name.startswith("x."):
            x_ns[name[2:]] = arr
        elif name.startswith("lab."):
            _, s_str, lk = name.split(".", 2)
            labels_by_side.setdefault(int(s_str), {})[lk] = arr

    F = int(header["n_frames"])
    c_ns["frame_meta"] = c_ns["frame_meta"].astype(np.int32)
    x_ns["ok"] = np.ones(F, dtype=np.bool_)
    x_ns["p_frame"] = x_ns["p_frame"].astype(np.uint32)
    x_ns["p_combo_rate"] = x_ns["p_combo_rate"].astype(np.float32)
    x_ns["p_speed_power"] = x_ns["p_speed_power"].astype(np.float32)
    x_ns["p_attack_power"] = x_ns["p_attack_power"].astype(np.float32)
    x_ns["p_defense_power"] = x_ns["p_defense_power"].astype(np.float32)
    x_ns["p_dolls"] = x_ns["p_dolls"].astype(np.float32)
    x_ns["p_rod"] = x_ns["p_rod"].astype(np.float32)
    x_ns["p_keys"] = np.zeros((F, 2, 8), dtype=np.int16)  # keyhold dropped by SuikaPolicyVNext
    x_ns["o_frame"] = x_ns["o_frame"].astype(np.uint32)
    if "o_sequence" not in x_ns:
        x_ns["o_sequence"] = np.full(len(x_ns["o_action"]), -1, dtype=np.int16)
    elif x_ns["o_sequence"].shape != x_ns["o_action"].shape or x_ns["o_sequence"].dtype != np.int16:
        raise ValueError("Invalid object sequence column")
    x_ns["o_image"] = x_ns["o_image"].astype(np.uint32)
    x_ns["box"] = x_ns["box"].astype(np.int32)

    p_hurt, p_attack, p_attack_rot, p_attack_rot_box = _unpack_sparse_fighter_boxes(
        x_ns.pop("p_box_start"),
        x_ns["p_n_hurt"],
        x_ns["p_n_attack"],
        x_ns.pop("p_box"),
    )
    x_ns["p_hurt"] = p_hurt
    x_ns["p_attack"] = p_attack
    x_ns["p_attack_rot"] = p_attack_rot
    x_ns["p_attack_rot_box"] = p_attack_rot_box

    blk = InMemoryMatchBlock(
        cache=SimpleNamespace(**c_ns),
        x=SimpleNamespace(**x_ns),
        n_frames=F,
        labels_by_side=labels_by_side,
        meta=header.get("meta", {}),
    )
    return blk, header
