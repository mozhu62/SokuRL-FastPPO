"""Idempotently unlock 100% Super-Reaction Mode across all isolated God AI scripts.
ONLY modifies fast_engine\\godai_pack\\script and live_godai_pack\\script.
NEVER touches your original th123_ai folder!
"""
import os
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TARGET_DIRS = [
    Path(os.environ.get("SOKU_GODAI_PACK_DIR", str(Path(__file__).resolve().parent / "godai_pack"))) / "script",
    Path(__file__).resolve().parent / "live_godai_pack" / "script",
]


def read_cp932_bytes(p: Path) -> str:
    return p.read_bytes().decode("cp932", errors="surrogateescape")


def write_cp932_bytes(p: Path, text: str) -> None:
    p.write_bytes(text.encode("cp932", errors="surrogateescape"))


def patch_dir(d: Path) -> dict:
    assert d.name == "script", f"Target must be a script dir: {d}"
    if not d.exists():
        print(f"[SKIP] Missing dir: {d}")
        return {}

    summary = {"patched_files": [], "already_patched": [], "unchanged": []}

    # First check all occurrences of after_guard_count in 00_reimuEX1_main.ai
    ex1 = d / "00_reimuEX1_main.ai"
    if ex1.exists():
        ex1_txt = read_cp932_bytes(ex1)
        ge2 = [i for i, l in enumerate(ex1_txt.splitlines(), 1) if "after_guard_count" in l and (">=" in l or ">" in l) and "elseif after_guard_count>=2" not in l]
        print(f"[CHECK] {d.parent.name}/00_reimuEX1_main.ai after_guard_count > / >= lines (excl decrement): {ge2}")

    for p in sorted(d.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".ai", ".lua"):
            continue

        orig = read_cp932_bytes(p)
        txt = orig
        notes = []

        # 1. def_clc.lua: disable react_wait sleep & force after_guard_count = 1
        if p.name == "def_clc.lua":
            if "if false and not(stage_number==10 or" not in txt:
                new_txt, n1 = re.subn(
                    r"if\s+not\(stage_number==10\s+or",
                    "if false and not(stage_number==10 or",
                    txt,
                )
                if n1:
                    txt = new_txt
                    notes.append(f"react_wait_off({n1})")
            if "if  (true or stage_number==10 or" not in txt:
                new_txt, n2 = re.subn(
                    r"if(\s+)\(stage_number==10\s+or",
                    r"if\1(true or stage_number==10 or",
                    txt,
                )
                if n2:
                    txt = new_txt
                    notes.append(f"after_guard_count=1({n2})")

        # 2. 00_reimuEX1_main.ai: disable react_wait, force guard_rank/graze_rank=0, force after_guard_count=1
        elif p.name == "00_reimuEX1_main.ai":
            if "if false and not(stage_number==10 or" not in txt:
                new_txt, n1 = re.subn(
                    r"if\s+not\(stage_number==10\s+or",
                    "if false and not(stage_number==10 or",
                    txt,
                )
                if n1:
                    txt = new_txt
                    notes.append(f"react_wait_off({n1})")
            if "if true or stage_number==0 or stage_number==10 then" not in txt:
                new_txt, n2 = re.subn(
                    r"if\s+stage_number==0\s+or\s+stage_number==10\s+then",
                    "if true or stage_number==0 or stage_number==10 then",
                    txt,
                )
                if n2:
                    txt = new_txt
                    notes.append(f"guard_graze_rank=0({n2})")
            if "after_guard_count = 1; -- unlocked from 60" not in txt:
                new_txt, n3 = re.subn(
                    r"after_guard_count\s*=\s*60;",
                    "after_guard_count = 1; -- unlocked from 60",
                    txt,
                )
                if n3:
                    txt = new_txt
                    notes.append(f"after_guard_count=1({n3})")

        # 3. 00_reimuEX2_main.ai: disable react_wait, force guard/graze_rank=0, remove HP-lead sleep handicap
        elif p.name == "00_reimuEX2_main.ai":
            if "if false and not(stage_number==10 or" not in txt:
                new_txt, n1 = re.subn(
                    r"if\s+not\(stage_number==10\s+or",
                    "if false and not(stage_number==10 or",
                    txt,
                )
                if n1:
                    txt = new_txt
                    notes.append(f"react_wait_off({n1})")
            if "if true or stage_number==0 or stage_number==10 then" not in txt:
                new_txt, n2 = re.subn(
                    r"if\s+stage_number==0\s+or\s+stage_number==10\s+then",
                    "if true or stage_number==0 or stage_number==10 then",
                    txt,
                )
                if n2:
                    txt = new_txt
                    notes.append(f"guard_graze_rank=0({n2})")
            if "if false and my_hp>enemy_hp+1000" not in txt:
                new_txt, n3 = re.subn(
                    r"if\s+my_hp>enemy_hp\+1000\s+and\s+\(stage_number~=10\s+or\s+bgm_number~=40\)",
                    "if false and my_hp>enemy_hp+1000 and (stage_number~=10 or bgm_number~=40)",
                    txt,
                )
                if n3:
                    txt = new_txt
                    notes.append(f"hp_lead_sleep_off({n3})")

        # 4. Any script with `if stage_number==0 or stage_number==10 then` (e.g. 初期設定.ai)
        elif "if stage_number==0 or stage_number==10 then" in txt:
            txt = txt.replace(
                "if stage_number==0 or stage_number==10 then",
                "if true or stage_number==0 or stage_number==10 then",
            )
            notes.append("guard_graze_rank=0")

        # 5. All *_main*.ai startup banner checks (`if stage_number==10 or bgm_number==XX then`)
        if "_main" in p.name and p.name not in ("00_reimuEX1_main.ai", "00_reimuEX2_main.ai"):
            if "if true or stage_number==10 or bgm_number==" not in txt:
                new_txt, n_ban = re.subn(
                    r"if\s+stage_number==10\s+or\s+bgm_number==(\d+)\s+then",
                    r"if true or stage_number==10 or bgm_number==\1 then",
                    txt,
                )
                if n_ban:
                    txt = new_txt
                    notes.append(f"banner_super_mode({n_ban})")
            # Also disable 13_iku_main.ai stage 4 / bgm 4 opening 3-sec sit-down emote easter egg
            if p.name == "13_iku_main.ai" and "elseif false and (stage_number==4 or bgm_number==4)" not in txt:
                new_txt, n_iku = re.subn(
                    r"elseif\s+\(stage_number==4\s+or\s+bgm_number==4\)",
                    "elseif false and (stage_number==4 or bgm_number==4)",
                    txt,
                )
                if n_iku:
                    txt = new_txt
                    notes.append(f"iku_emote_off({n_iku})")

        if txt != orig:
            write_cp932_bytes(p, txt)
            summary["patched_files"].append((p.name, notes))
        else:
            if any(m in txt for m in ("if true or stage_number==", "if false and not(stage_number==10")):
                summary["already_patched"].append(p.name)
            else:
                summary["unchanged"].append(p.name)

    print(f"\n=== PATCH RESULT: {d} ===")
    print(f"  Patched ({len(summary['patched_files'])}):")
    for fn, ns in summary["patched_files"]:
        print(f"    + {fn}: {', '.join(ns)}")
    if summary["already_patched"]:
        print(f"  Already patched ({len(summary['already_patched'])}): {summary['already_patched']}")
    return summary


if __name__ == "__main__":
    for td in TARGET_DIRS:
        patch_dir(td)
    print("\nDONE! Original your original th123_ai folder was NOT touched.")
