"""
Canonical Touhou Hisoutensoku (SokuLib::CharacterIndex) Control-Layer Character ID Registry & Safe Mapper.

Provides explicit mapping, runtime memory verification, custom remap overrides, and safe UNKNOWN (20) fallback
so a mislabeled character ID can NEVER silently poison model conditioning!
"""

from __future__ import annotations

UNKNOWN_CHAR_ID = 20
NUM_CHAR_SLOTS = 21  # 0..19 canonical SokuLib characters + 20 = UNKNOWN

CANONICAL_CHARS: dict[int, tuple[str, str]] = {
    0:  ("reimu",     "博丽灵梦"),
    1:  ("marisa",    "雾雨魔理沙"),
    2:  ("sakuya",    "十六夜咲夜"),
    3:  ("alice",     "爱丽丝"),
    4:  ("patchouli", "帕秋莉"),
    5:  ("youmu",     "魂魄妖梦"),
    6:  ("remilia",   "蕾米莉亚"),
    7:  ("yuyuko",    "西行寺幽幽子"),
    8:  ("yukari",    "八云紫"),
    9:  ("suika",     "伊吹萃香"),
    10: ("reisen",    "铃仙"),
    11: ("aya",       "射命丸文"),
    12: ("komachi",   "小野冢小町"),
    13: ("iku",       "永江衣玖"),
    14: ("tenshi",    "比那名居天子"),
    15: ("sanae",     "东风谷早苗"),
    16: ("cirno",     "琪露诺"),
    17: ("meiling",   "红美铃"),
    18: ("utsuho",    "灵乌路空"),
    19: ("suwako",    "泄矢诹访子"),
    20: ("unknown",   "未知/通用退化"),
}

NAME_TO_CHAR_ID: dict[str, int] = {}
for _cid, (_en, _zh) in CANONICAL_CHARS.items():
    NAME_TO_CHAR_ID[_en.lower()] = _cid
    NAME_TO_CHAR_ID[_zh] = _cid
NAME_TO_CHAR_ID["udonge"] = 10
NAME_TO_CHAR_ID["meirin"] = 17
NAME_TO_CHAR_ID["chirno"] = 16
NAME_TO_CHAR_ID["suica"] = 9


def char_label(cid: int) -> str:
    if cid in CANONICAL_CHARS:
        en, zh = CANONICAL_CHARS[cid]
        return f"#{cid} {zh}({en})"
    return f"#{cid} INVALID"


def parse_char_spec(spec: str | int | None) -> int | None:
    if spec is None:
        return None
    if isinstance(spec, int):
        return spec if 0 <= spec <= UNKNOWN_CHAR_ID else UNKNOWN_CHAR_ID
    s = str(spec).strip().lower()
    if not s or s == "auto":
        return None
    if s.isdigit():
        v = int(s)
        return v if 0 <= v <= UNKNOWN_CHAR_ID else UNKNOWN_CHAR_ID
    if s in NAME_TO_CHAR_ID:
        return NAME_TO_CHAR_ID[s]
    raise ValueError(f"Unknown character spec: {spec!r}")


def parse_remap_str(remap_str: str | None) -> dict[int, int]:
    """Parse control-layer remap string like '5:5,1:1' or '1:5' (raw_mem_id:model_char_id)."""
    out: dict[int, int] = {}
    if not remap_str:
        return out
    for part in remap_str.split(","):
        part = part.strip()
        if not part:
            continue
        lhs, rhs = part.split(":", 1)
        src = int(lhs.strip())
        dst = parse_char_spec(rhs.strip())
        if dst is None:
            dst = UNKNOWN_CHAR_ID
        out[src] = dst
    return out


class CharIdMapper:
    """Control-layer safe character ID mapper with explicit override, remap table, and strict verification."""

    def __init__(
        self,
        remap: dict[int, int] | None = None,
        force_id: int | None = None,
        expected_raw_id: int | None = None,
        strict_expected: bool = False,
    ):
        self.remap = dict(remap or {})
        self.force_id = force_id
        self.expected_raw_id = expected_raw_id
        self.strict_expected = strict_expected

    def resolve(self, raw_mem_id: int | None) -> int:
        if self.force_id is not None:
            return self.force_id if 0 <= self.force_id <= UNKNOWN_CHAR_ID else UNKNOWN_CHAR_ID
        if raw_mem_id is None:
            return UNKNOWN_CHAR_ID
        raw = int(raw_mem_id)
        if self.strict_expected and self.expected_raw_id is not None and raw != self.expected_raw_id:
            raise RuntimeError(
                f"CONTROL-LAYER CHAR MISMATCH: expected opponent {char_label(self.expected_raw_id)}, "
                f"but game memory reported {char_label(raw)}!"
            )
        mapped = self.remap.get(raw, raw)
        if 0 <= mapped <= 19:
            return mapped
        return UNKNOWN_CHAR_ID
