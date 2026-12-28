"""
Layer 3 (`suika_vnext.rl.decks`): Competitive Suika Ibuki (`char_id = 9`) 20-Card Deck Pool
& Isolated Headless Worker `.pf` Profile Deck Injector.

Adapted from `yidhar_v13/.../env.py` (`set_profile_deck`, `random_skill_deck`, `pro_decks_agg_v1.json`)
with strict host-isolation guarantees:
  - Self-contained 12 competitive ranked Suika decks (`SUIKA_PRO_DECKS`) so zero runtime reads into
    `yidhar_v13/data` are required.
  - Optional alternative skill-card variant mixing (`skill_variant_mix_prob = 0.25`) across Suika's 4
    skill slots (`236 / 623 / 214 / 22`, card IDs `100..111`) so PPO practices both chargeable skills
    (`妖鬼-密`, `地灵-密`, `火鬼`) and alternate skills (`元鬼玉`, `厌雾`, `妖鬼-疏`).
  - Atomic `tmp -> os.replace` `.pf` profile writing strictly validated against the 3,386-byte Soku
    profile binary format (`106B header + 20 chars x 4 slots x 41B`).
"""
from __future__ import annotations

from collections import Counter
from numbers import Integral
import json
import os
import re
import random
import struct
from pathlib import Path
from typing import Sequence

from ..config import SUIKA_CHAR_ID

PF_HEADER_BYTES: int = 106
PF_DECK_BYTES: int = 41  # 1 byte card_count (20) + 20 x uint16 LE
PF_DECK_SLOTS: int = 4
PF_EXPECTED_SIZE: int = PF_HEADER_BYTES + 20 * PF_DECK_SLOTS * PF_DECK_BYTES  # 3,386 bytes
SUIKA_SKILL_SLOTS: int = 4  # 4 motions (236, 623, 214, 22) x 3 variants -> skill cards 100..111

# 12 tournament & high-Elo ladder Suika Ibuki (`char_id = 9`) 20-card decks:
# Covers system cards (`0..20`), default/alt skill cards (`100..111`), and spell cards (`200..212`:
# 200 萃符「户隐山投掷」、202 鬼符「Missing Power」、203 萃鬼「天手力男之投」、
# 204 醉梦「施饿鬼缚之术」、205 鬼神「Missing Purple Power」巨大化、207 鬼火「超高密度磷祸术」、
# 208 鬼符「大江山悉皆杀」、212 四天王奥义「三步坏废」。
SUIKA_PRO_DECKS: tuple[tuple[int, ...], ...] = (
    (14, 14, 109, 109, 109, 109, 200, 200, 202, 202, 202, 202, 203, 203, 203, 203, 205, 205, 205, 205),
    (0, 0, 0, 13, 13, 14, 14, 103, 103, 103, 103, 104, 104, 109, 109, 109, 109, 200, 203, 203),
    (0, 13, 104, 104, 104, 107, 107, 107, 109, 109, 109, 109, 202, 202, 203, 203, 207, 208, 212, 212),
    (104, 104, 104, 104, 107, 107, 107, 107, 109, 109, 109, 109, 200, 200, 200, 200, 202, 202, 203, 203),
    (102, 102, 102, 102, 104, 104, 107, 107, 107, 107, 109, 109, 109, 109, 200, 200, 200, 207, 207, 207),
    (10, 10, 10, 10, 104, 104, 104, 104, 109, 109, 109, 109, 200, 200, 200, 203, 203, 203, 207, 207),
    (0, 13, 104, 104, 104, 107, 107, 107, 109, 109, 109, 109, 202, 202, 202, 203, 203, 207, 208, 212),
    (12, 12, 104, 104, 104, 104, 109, 109, 109, 109, 200, 200, 200, 203, 203, 203, 207, 207, 212, 212),
    (0, 0, 0, 10, 10, 10, 10, 101, 101, 101, 101, 104, 104, 104, 200, 200, 200, 202, 203, 203),
    (3, 3, 3, 3, 203, 203, 203, 203, 205, 205, 205, 205, 207, 207, 207, 207, 212, 212, 212, 212),
    (104, 104, 104, 104, 107, 107, 107, 107, 109, 109, 109, 109, 200, 200, 200, 203, 203, 207, 207, 207),
    (12, 13, 13, 17, 17, 19, 19, 19, 19, 100, 100, 100, 100, 109, 109, 109, 109, 205, 205, 205),
)


DeckPool = tuple[tuple[int, ...], ...]
# 萃香的 spellcard.cv1 在 208 与 212 之间有空号。
LEGAL_SUIKA_CARDS = frozenset((*range(21), *range(100, 112), *range(200, 209), 212))


def validate_deck_20(cards: Sequence[int]) -> tuple[int, ...]:
    if not isinstance(cards, Sequence) or len(cards) != 20:
        raise ValueError("每套萃香卡组必须恰好有 20 张卡")
    if any(isinstance(c, bool) or not isinstance(c, Integral) or c not in LEGAL_SUIKA_CARDS for c in cards):
        raise ValueError(f"萃香卡号不合法：{cards!r}")
    deck = tuple(map(int, cards))
    for card, count in Counter(deck).items():
        if count > 4:
            raise ValueError(f"卡号 {card} 超过 4 张")
    return deck


def validate_pool(decks: Sequence[Sequence[int]]) -> DeckPool:
    if not isinstance(decks, (tuple, list)) or not decks:
        raise ValueError("至少需要一套卡组")
    return tuple(validate_deck_20(d) for d in decks)


def load_deck_file(path: str | Path) -> DeckPool:
    """JSON 支持命名对象、二维列表或单套列表，文本每行一套。"""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig").strip()
    if path.suffix.lower() == ".json" or text.startswith(("{", "[")):
        raw = json.loads(text)
        if isinstance(raw, dict):
            raw = list(raw.values())
        elif isinstance(raw, list) and raw and isinstance(raw[0], int):
            raw = [raw]
    else:
        lines = (line.partition("#")[0].strip() for line in text.splitlines())
        raw = [[int(c) for c in re.split(r"[\s,，]+", line)] for line in lines if line]
    return validate_pool(raw)


def draw_suika_deck(
    rng: random.Random,
    *,
    skill_variant_mix_prob: float = 0.20,
    deck_pool: Sequence[Sequence[int]] = SUIKA_PRO_DECKS,
) -> tuple[int, ...]:
    """
    Sample a 20-card Suika deck from `deck_pool`.
    With probability `skill_variant_mix_prob`, replaces the deck's skill cards (`100..199`) with a valid
    <=4-copy-per-card skill loadout across Suika's 4 skill slots (`100 + variant*4 + slot`, `variant in 0..2`)
    so the policy stays sharp against rare alternate skill cards too.
    """
    base = list(validate_deck_20(rng.choice(tuple(deck_pool))))
    if skill_variant_mix_prob <= 0.0 or rng.random() >= float(skill_variant_mix_prob):
        return tuple(base)

    non_skill = [c for c in base if not (100 <= c < 200)]
    n_skill = max(20 - len(non_skill), SUIKA_SKILL_SLOTS)
    while len(non_skill) > 20 - n_skill:
        non_skill.pop(rng.randrange(len(non_skill)))

    slot_picks = [100 + rng.randrange(3) * SUIKA_SKILL_SLOTS + slot for slot in range(SUIKA_SKILL_SLOTS)]
    skills = list(slot_picks)
    while len(skills) < n_skill:
        cand = rng.choice(slot_picks)
        if skills.count(cand) < 4:
            skills.append(cand)
    return tuple(sorted(non_skill + skills))


def write_profile_char_deck(profile_path: Path | str, char_id: int, cards: Sequence[int]) -> None:
    """Atomically write 20-card `cards` into deck slot 1 of `char_id` inside a Soku `.pf` profile."""
    pf = Path(profile_path)
    c_id = int(char_id)
    if not (0 <= c_id < 20):
        raise ValueError(f"char_id must be in 0..19, got {c_id}")
    deck = validate_deck_20(cards)
    data = bytearray(pf.read_bytes())
    off = PF_HEADER_BYTES + c_id * PF_DECK_SLOTS * PF_DECK_BYTES
    if len(data) != PF_EXPECTED_SIZE or data[off] != 20:
        raise ValueError(f"Unexpected Soku .pf layout in {pf} (size={len(data)}, expected={PF_EXPECTED_SIZE})")
    payload = bytes([20]) + struct.pack("<20H", *deck)
    if bytes(data[off : off + PF_DECK_BYTES]) != payload:
        data[off : off + PF_DECK_BYTES] = payload
        tmp = pf.with_name(f"{pf.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, pf)


def set_worker_match_decks(
    profile_dir: Path | str,
    p1_cards: Sequence[int],
    p2_cards: Sequence[int],
    *,
    p1_char: int = SUIKA_CHAR_ID,
    p2_char: int = SUIKA_CHAR_ID,
) -> None:
    """
    Configure both P1 and P2 decks inside an isolated headless worker's `profile/` directory:
    Soku's headless character-select reads `profile2p.pf` for 2P and every non-`profile2p.pf` profile
    (e.g. `profile1p.pf`, `player.pf`) for 1P.
    """
    p_dir = Path(profile_dir)
    pfs = sorted(p_dir.glob("*.pf"))
    if not pfs:
        raise FileNotFoundError(f"No .pf files found in worker profile directory: {p_dir}")
    d1 = validate_deck_20(p1_cards)
    d2 = validate_deck_20(p2_cards)
    for pf in pfs:
        if pf.name.lower() == "profile2p.pf":
            write_profile_char_deck(pf, p2_char, d2)
        else:
            write_profile_char_deck(pf, p1_char, d1)
