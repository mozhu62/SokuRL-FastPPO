"""
Phase 1A: Suika V-Next Dataset Hygiene, Perspective Filtering, and Anti-Leakage Group Split.

Reads `manifest_all.jsonl` from `suika_80k`, enforces strict deduplication, banned-character
exclusion, unified per-perspective Elo thresholds, and group-bundled Train/Val splitting:
  - Stage 1 (Broad Foundation):   rated matches, admit each Suika perspective iff `suika_elo >= 1700`
                                  (in asymmetric mirrors e.g. 2100 vs 1450, ONLY the 2100 side is extracted).
  - Stage 2 (Apex Fine-Tuning):   admit each Suika perspective iff `p1_elo >= 1900 and p2_elo >= 1900`
                                  (eliminates one-sided stomp bad habits).
  - Anti-Leakage Group Split:     bundles by `set` ID (or normalized player-pair + date when `set` is null;
                                  or match `sha256` when anonymized) so rematches and 1P/2P mirror perspectives
                                  NEVER split across Train (95%) and Val (5%).
  - Named-Player Dominance Cap:   computes `min(1.0, player_cap / count)` sampling weights on named players
                                  (anonymized empty-name `delthas` rows keep weight 1.0).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

SUIKA_CHAR_ID = 9
BANNED_CHAR_IDS = {8, 12, 15, 16, 18, 19}  # yukari, komachi, sanae, cirno, utsuho, suwako


def normalize_player_name(name: str | None) -> str:
    """NFKC-normalize, lowercase, collapse whitespace; returns '' for anonymous/missing names."""
    if not name:
        return ""
    s = unicodedata.normalize("NFKC", str(name)).strip().lower()
    s = re.sub(r"\s+", " ", s)
    if s in ("", "unknown", "anonymous", "none", "null"):
        return ""
    return s


def compute_group_key(row: dict[str, Any], n1: str, n2: str) -> str:
    """Group key ensuring all games of a session/set and both sides of a mirror stay in the same split."""
    set_id = row.get("set")
    if set_id is not None and str(set_id).strip() != "":
        return f"set:{row.get('source', 'unk')}:{str(set_id).strip()}"
    if n1 and n2:
        pair = "::".join(sorted((n1, n2)))
        day = str(row.get("startedAt") or "")[:10] or "nodate"
        return f"pair:{pair}:{day}"
    return f"sha:{row['sha256']}"


def split_from_group_key(group_key: str, val_fraction: float, seed_tag: str = "suika_vnext_split_v1") -> str:
    digest = hashlib.sha256(f"{seed_tag}:{group_key}".encode("utf-8")).digest()
    frac = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return "val" if frac < val_fraction else "train"


def build_manifest(
    src_manifest: Path,
    dataset_root: Path,
    out_manifest: Path,
    out_summary: Path,
    *,
    stage1_min_elo: float = 1700.0,
    stage2_both_min_elo: float = 1900.0,
    val_fraction: float = 0.05,
    player_cap: int = 1500,
    verify_files: bool = True,
) -> dict[str, Any]:
    seen_sha: set[str] = set()
    counts = collections.Counter()
    qualified_matches: list[dict[str, Any]] = []

    with src_manifest.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            counts["raw_rows"] += 1
            r = json.loads(line)
            if r.get("is_global_dup") or r.get("is_dup_content"):
                counts["dropped_flagged_dup"] += 1
                continue
            sha = str(r.get("sha256") or "").strip().lower()
            if not sha or sha in seen_sha:
                counts["dropped_sha_dup"] += 1
                continue
            seen_sha.add(sha)

            p1 = int(r["p1_id"])
            p2 = int(r["p2_id"])
            if p1 in BANNED_CHAR_IDS or p2 in BANNED_CHAR_IDS:
                counts["dropped_banned_char"] += 1
                continue
            if p1 != SUIKA_CHAR_ID and p2 != SUIKA_CHAR_ID:
                counts["dropped_no_suika"] += 1
                continue

            ratings = r.get("ratings")
            if not ratings or len(ratings) < 2 or ratings[0] is None or ratings[1] is None:
                counts["dropped_unrated"] += 1
                continue
            e1, e2 = float(ratings[0]), float(ratings[1])

            names_raw = r.get("names") or ["", ""]
            n1 = normalize_player_name(names_raw[0] if len(names_raw) > 0 else "")
            n2 = normalize_player_name(names_raw[1] if len(names_raw) > 1 else "")

            s1_sides: list[int] = []
            s2_sides: list[int] = []
            both_s2 = (e1 >= stage2_both_min_elo) and (e2 >= stage2_both_min_elo)

            if p1 == SUIKA_CHAR_ID:
                if e1 >= stage1_min_elo:
                    s1_sides.append(0)
                    if both_s2:
                        s2_sides.append(0)
                else:
                    counts["rejected_low_elo_suika_perspectives"] += 1

            if p2 == SUIKA_CHAR_ID:
                if e2 >= stage1_min_elo:
                    s1_sides.append(1)
                    if both_s2:
                        s2_sides.append(1)
                else:
                    counts["rejected_low_elo_suika_perspectives"] += 1

            if not s1_sides:
                counts["dropped_all_suika_below_stage1"] += 1
                continue

            relpath = str(r["relpath"]).replace("/", os.sep).replace("\\", os.sep)
            rep_full = dataset_root / relpath
            if verify_files and not rep_full.is_file():
                counts["dropped_missing_file"] += 1
                continue

            if p1 == SUIKA_CHAR_ID and p2 == SUIKA_CHAR_ID:
                if len(s1_sides) == 2:
                    counts["mirror_both_kept_s1"] += 1
                else:
                    counts["mirror_high_side_only_s1"] += 1

            gkey = compute_group_key(r, n1, n2)
            split = split_from_group_key(gkey, val_fraction=val_fraction)

            qualified_matches.append(
                {
                    "match_id": str(r["id"]),
                    "source": str(r.get("source", "unknown")),
                    "sha256": sha,
                    "relpath": str(r["relpath"]).replace("\\", "/"),
                    "bytes": int(r.get("bytes", 0)),
                    "split": split,
                    "group_key": gkey,
                    "p1_char": p1,
                    "p2_char": p2,
                    "p1_elo": e1,
                    "p2_elo": e2,
                    "p1_name_norm": n1,
                    "p2_name_norm": n2,
                    "stage1_sides": s1_sides,
                    "stage2_sides": s2_sides,
                    "started_at": r.get("startedAt"),
                }
            )

    # Compute named-player perspective counts in Train (Stage 1 & Stage 2) for player_cap weighting
    train_p_counts_s1: collections.Counter[str] = collections.Counter()
    train_p_counts_s2: collections.Counter[str] = collections.Counter()
    for m in qualified_matches:
        if m["split"] != "train":
            continue
        names = (m["p1_name_norm"], m["p2_name_norm"])
        for s in m["stage1_sides"]:
            if names[s]:
                train_p_counts_s1[names[s]] += 1
        for s in m["stage2_sides"]:
            if names[s]:
                train_p_counts_s2[names[s]] += 1

    opp_s1_train = collections.Counter()
    opp_s1_val = collections.Counter()
    opp_s2_train = collections.Counter()
    opp_s2_val = collections.Counter()

    split_stats = {
        "train": {"matches": 0, "s1_persp": 0, "s2_persp": 0, "s2_matches": 0, "eff_s1_weight": 0.0},
        "val": {"matches": 0, "s1_persp": 0, "s2_persp": 0, "s2_matches": 0, "eff_s1_weight": 0.0},
    }
    train_groups: set[str] = set()
    val_groups: set[str] = set()

    for m in qualified_matches:
        sp = m["split"]
        if sp == "train":
            train_groups.add(m["group_key"])
        else:
            val_groups.add(m["group_key"])

        names = (m["p1_name_norm"], m["p2_name_norm"])
        chars = (m["p1_char"], m["p2_char"])
        w_s1 = {}
        w_s2 = {}
        for s in m["stage1_sides"]:
            nm = names[s]
            if sp == "train" and nm and train_p_counts_s1[nm] > player_cap:
                w = round(float(player_cap) / float(train_p_counts_s1[nm]), 6)
            else:
                w = 1.0
            w_s1[str(s)] = w
            opp_c = chars[1 - s]
            (opp_s1_train if sp == "train" else opp_s1_val)[opp_c] += 1
            split_stats[sp]["eff_s1_weight"] += w

        for s in m["stage2_sides"]:
            nm = names[s]
            if sp == "train" and nm and train_p_counts_s2[nm] > player_cap:
                w = round(float(player_cap) / float(train_p_counts_s2[nm]), 6)
            else:
                w = 1.0
            w_s2[str(s)] = w
            opp_c = chars[1 - s]
            (opp_s2_train if sp == "train" else opp_s2_val)[opp_c] += 1

        m["s1_player_weights"] = w_s1
        m["s2_player_weights"] = w_s2

        split_stats[sp]["matches"] += 1
        split_stats[sp]["s1_persp"] += len(m["stage1_sides"])
        split_stats[sp]["s2_persp"] += len(m["stage2_sides"])
        if m["stage2_sides"]:
            split_stats[sp]["s2_matches"] += 1

    # Strict anti-leakage assertion: ZERO group_key overlap and ZERO sha256 overlap between train & val
    assert train_groups.isdisjoint(val_groups), "FATAL: group_key leaked across train and val!"
    train_shas = {m["sha256"] for m in qualified_matches if m["split"] == "train"}
    val_shas = {m["sha256"] for m in qualified_matches if m["split"] == "val"}
    assert train_shas.isdisjoint(val_shas), "FATAL: sha256 leaked across train and val!"

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = out_manifest.with_suffix(".jsonl.tmp")
    with tmp_manifest.open("w", encoding="utf-8") as out_f:
        for m in qualified_matches:
            out_f.write(json.dumps(m, ensure_ascii=False) + "\n")
    os.replace(tmp_manifest, out_manifest)

    capped_s1 = {k: v for k, v in train_p_counts_s1.items() if v > player_cap}
    capped_s2 = {k: v for k, v in train_p_counts_s2.items() if v > player_cap}

    summary = {
        "schema": "suika_vnext_manifest_v1",
        "source_manifest": str(src_manifest),
        "dataset_root": str(dataset_root),
        "thresholds": {
            "stage1_suika_min_elo": stage1_min_elo,
            "stage2_both_min_elo": stage2_both_min_elo,
            "val_fraction": val_fraction,
            "named_player_cap": player_cap,
            "include_unrated": False,
            "banned_char_ids": sorted(BANNED_CHAR_IDS),
        },
        "hygiene_counts": dict(counts),
        "total_qualified_matches": len(qualified_matches),
        "unique_train_groups": len(train_groups),
        "unique_val_groups": len(val_groups),
        "group_leakage_overlap": len(train_groups & val_groups),
        "sha_leakage_overlap": len(train_shas & val_shas),
        "splits": {
            k: {**v, "eff_s1_weight": round(v["eff_s1_weight"], 2)} for k, v in split_stats.items()
        },
        "capped_named_players_s1": capped_s1,
        "capped_named_players_s2": capped_s2,
        "opp_char_distribution": {
            "stage1_train": {str(k): opp_s1_train[k] for k in sorted(opp_s1_train)},
            "stage1_val": {str(k): opp_s1_val[k] for k in sorted(opp_s1_val)},
            "stage2_train": {str(k): opp_s2_train[k] for k in sorted(opp_s2_train)},
            "stage2_val": {str(k): opp_s2_val[k] for k in sorted(opp_s2_val)},
        },
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Build Suika V-Next filtered & group-split replay manifest.")
    p.add_argument(
        "--src-manifest",
        type=Path,
        default=Path(r"data/replays/manifest_all.jsonl"),
    )
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"data/replays"),
    )
    p.add_argument(
        "--out-manifest",
        type=Path,
        default=Path(r"data/vnext_manifest.jsonl"),
    )
    p.add_argument(
        "--out-summary",
        type=Path,
        default=Path(r"data/vnext_manifest_summary.json"),
    )
    p.add_argument("--stage1-min-elo", type=float, default=1700.0)
    p.add_argument("--stage2-both-min-elo", type=float, default=1900.0)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--player-cap", type=int, default=1500)
    p.add_argument("--no-verify-files", action="store_true")
    args = p.parse_args()

    summary = build_manifest(
        src_manifest=args.src_manifest,
        dataset_root=args.dataset_root,
        out_manifest=args.out_manifest,
        out_summary=args.out_summary,
        stage1_min_elo=args.stage1_min_elo,
        stage2_both_min_elo=args.stage2_both_min_elo,
        val_fraction=args.val_fraction,
        player_cap=args.player_cap,
        verify_files=not args.no_verify_files,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
