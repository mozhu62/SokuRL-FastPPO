"""高费符卡事件索引。分片只读，索引只存视角、区间和采样权重。"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import struct
import time

import numpy as np

from .tbptt_loader import PerspectiveEntry, ShardCorpusIndex
from .types import SHARD_MAGIC

CARDS = (203, 205)
WARMUP = 64


def windows(actions, hand, segments):
    """每次真实宣言锚定三个阶段，避免把持有但最终打掉的低费卡误作成功攒卡。"""
    count = (hand != 65535).sum(axis=1)
    for card in CARDS:
        cost = 5 if card == 203 else 4
        action = card + 400
        starts = np.flatnonzero((actions[1:] == action) & (actions[:-1] != action)
                                & (hand[:-1, 0] == card)) + 1
        for k in map(int, starts):
            bounds = next(((s, e) for s, e in segments if s <= k-1 < e), None)
            if bounds is None:
                continue
            s, e = bounds

            def clip(kind, lo, hi):
                lo, hi = max(s, lo), min(e, hi)
                if hi - lo >= 8:
                    yield dict(card=card, kind=kind, cast=k, window=(max(s, lo-WARMUP), lo, hi))

            # 宣言前的切卡和后续操作连续保留。另找最后一次从未攒够到手牌增加的节点，
            # 即使它在出招十几秒之前，也不会被固定前视窗口遗漏。
            yield from clip("cast", k-128, k+600)
            held = (hand[s:k] == card).any(axis=1)
            absent = np.flatnonzero(~held)
            held_from = s + int(absent[-1]) + 1 if absent.size else s
            yield from clip("hold", max(k-720, held_from), k-64)
            growth = np.flatnonzero(held[:-1] & held[1:] & (count[s:k-1] < cost)
                                    & (count[s+1:k] > count[s:k-1]))
            if growth.size:
                g = s + int(growth[-1]) + 1
                if g > held_from:
                    yield from clip("save", max(held_from, g-512), min(g+128, k))


def _rows(path, split, stage):
    import pyarrow as pa

    with path.open("rb") as f:
        if f.read(8) != SHARD_MAGIC:
            raise ValueError(f"无效的分片 {path}")
        header = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
        m = header["meta"]
        if m["split"] != split or path.name != f"{m['match_id']}.vnext.zst":
            raise ValueError(f"分片目录、标识或划分不一致 {path}")
        sides = []
        for i in m["stage1_sides"]:
            if m[f"p{i+1}_char"] != 9:
                continue
            s4 = float(m[f"p{i+1}_elo"] or 0) >= 2250 and float(m[f"p{2-i}_elo"] or 0) >= 2150
            if s4 or (stage == 2 and split == "train" and i in m["stage2_sides"]):
                sides.append((i, 3 if s4 else 2))
        if not sides:
            return
        buf = pa.Codec("zstd").decompress(f.read(), decompressed_size=header["raw_bytes"])
    # 只读取动作和手牌两列，不展开所有弹幕和攻击框。
    cols = {c["name"]: c for c in header["columns"]}
    def column(name):
        c = cols[name]
        return np.ndarray(c["shape"], c["dtype"], buffer=buf, offset=c["offset"])

    for side, level in sides:
        base = dict(match_id=str(m["match_id"]), split=split, side=side, stage=level,
                    group=m.get("group_key"), sha=m.get("sha256"), opp=m[f"p{2-side}_char"])
        if level == 3 and base["opp"] == 9:
            yield dict(base, kind="regular", card=0, window=None)
        for item in windows(column("c.p_u16")[:, side, 0], column("c.p_cards")[:, side], m["segments"]):
            yield dict(base, **item)


def _check_split(row, seen):
    split = row["split"]
    if split not in ("train", "val") or (split == "val" and row["stage"] != 3):
        raise ValueError("验证数据只接受独立 S4 分片")
    for field in ("match_id", "group", "sha"):
        value = row.get(field)
        if value and seen.setdefault((field, value), split) != split:
            raise ValueError(f"训练和验证集交叉：{field}={value}")


def build_index(root, output, stage=3, sleep_ms=0):
    root, output = Path(root).resolve(), Path(output).resolve()
    if stage not in (2, 3) or output.suffix != ".jsonl" or output.is_relative_to(root):
        raise ValueError("请选 Stage 2/3 并在分片目录之外写独立 .jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(f".{os.getpid()}.tmp")
    counts, seen = Counter(), {}
    try:
        with tmp.open("x", encoding="utf-8") as dst:
            for split in ("train", "val"):
                n = 0
                for n, path in enumerate(sorted((root/split).glob("*/*.vnext.zst")), 1):
                    for row in _rows(path, split, stage):
                        _check_split(row, seen)
                        counts[f"{split}/{row['card']}/{row['kind']}"] += 1
                        row["file"] = path.relative_to(root).as_posix()
                        dst.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    if n % 5000 == 0:
                        print(split, n, dict(counts), flush=True)
                    if sleep_ms:
                        time.sleep(sleep_ms / 1000)
                if not n:
                    raise ValueError(f"{split} 分片为空")
        if not counts:
            raise ValueError("没有符合条件的视角")
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return dict(counts)


def read_index(path, root, *, wakeup=False):
    root = Path(root).resolve()
    groups, seen = {}, {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            _check_split(r, seen)
            split, card = r["split"], r["card"]
            rel = Path(r["file"])
            if (len(rel.parts) != 3 or rel.parts[0] != split or ".." in rel.parts
                    or rel.name != r["match_id"] + ".vnext.zst" or rel.is_absolute()):
                raise ValueError("非法分片相对路径")
            if card == 0 and (r["stage"] != 3 or r["opp"] != 9):
                raise ValueError("常规槽位只接收 S4 内战")
            if card not in (0, *CARDS) or r["stage"] not in (2, 3) or r["side"] not in (0, 1):
                raise ValueError("非法事件类型")
            key = (split, card)
            window = tuple(r["window"]) if r["window"] is not None else None
            if card:
                if (window is None or len(window) != 3 or not 0 <= window[0] <= window[1] < window[2]
                        or window[2]-window[1] < 8 or r["kind"] not in ("save", "hold", "cast")):
                    raise ValueError("非法专项时间窗口")
            elif window is not None or r["kind"] != "regular":
                raise ValueError("常规内战须使用完整时序")
            if not (root/rel).is_file():
                raise FileNotFoundError(root/rel)
            if wakeup and card and r["kind"] != "cast":
                continue
            focus = (card, int(r["cast"])) if wakeup and card else None
            entry = PerspectiveEntry(str(root/rel), r["match_id"], r["side"], r["opp"], 1., window, focus)
            groups.setdefault(key, []).append(entry)
    indexes = {}
    for split in ("train", "val"):
        for card in (0, *CARDS):
            entries = groups.get((split, card), [])
            if not entries:
                raise ValueError(f"{split} 缺少 {card or '常规内战'} 片段")
            idx = object.__new__(ShardCorpusIndex)
            idx.split, idx.stage, idx.importance_sample_weights = split, 3, True
            idx.entries = tuple(entries)
            idx.probs = np.full(len(entries), 1. / len(entries), dtype=np.float64)
            indexes[split, card] = idx
    return indexes
