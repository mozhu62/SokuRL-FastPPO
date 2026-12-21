"""服务器 BC 数据准备：记录射击分支标签覆盖及旧转换丢弃情况，不启动游戏。"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import numpy as np
import yaml
from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_level.shot_charge import SHOT_ACTIONS
from .json_io import write_json
from .offline_labels import extract_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    if os.name == "nt":
        raise RuntimeError("标签数据准备只在服务器执行")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["label_mode"] != "shot_control_v4":
        raise ValueError("射击修复重训必须明确采用 v4 标签")
    split = json.loads(Path(config["split_file"]).read_text(encoding="utf-8"))
    root, output = Path(config["data"]).resolve(), Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    report = dict(label_mode=config["label_mode"], scope="32_sampled_replays_not_full_corpus",
        branch_proof="native_branch_ids; release_clears_flag_with_contiguous_block_0_animation_advance",
        fixed_wiki_frame_threshold_used=False, future_used_only_for_targets=True,
        runtime_execution_certified=False, splits={})
    focus = [a.value for pair in SHOT_ACTIONS.values() for a in pair] + ["KEEP_CHARGE", "RELEASE_CHARGE"]
    for side in ("train", "validation"):
        names = sorted(np.random.default_rng(37117).choice(split[side], 16, replace=False).tolist())
        counts, old_counts, diagnostics = Counter(), Counter(), Counter()
        for filename in names:
            path = (root / filename).resolve()
            if not path.is_relative_to(root):
                raise ValueError("分片路径越界")
            with np.load(path, allow_pickle=False) as archive:
                meta = json.loads(str(archive["metadata_json"].item()))
                match = meta["source_match_metadata"]
                if {match["serverCharacter"], match["clientCharacter"]} != {0, 5}:
                    raise ValueError("需要灵梦对妖梦数据")
                keys = ("state_categorical", "state_continuous", "action_buttons", "action_horizontal",
                        "action_vertical", "episode_id", "transition_valid", "terminated", "tactical_state",
                        "self_skill_variants")
                shard = {key: archive[key] for key in keys}
            labels, omissions = extract_labels(shard, meta, compatibility="shot_control_v4")
            old, _ = extract_labels(shard, meta, compatibility="flight_control_v3")
            diagnostics.update(omissions)
            counts.update(ACTION_ORDER[index].value for _, index in labels)
            old_counts.update(ACTION_ORDER[index].value for _, index in old)
        report["splits"][side] = dict(replays=names, total_labels=sum(counts.values()),
            action_counts=dict(counts), shot_counts={name: counts[name] for name in focus},
            previous_shot_counts={name: old_counts[name] for name in focus}, diagnostics=dict(diagnostics),
            zero_supervision_actions=[a.value for a in ACTION_ORDER if not counts[a.value]])
    write_json(output / "shot_label_audit.json", report)
    # 在创建随机网络前拒绝明显缺失的关键监督；不声称这些回放已通过实机验收。
    train = report["splits"]["train"]["action_counts"]
    required = ("JB", "J2B", "JC", "J2C", "KEEP_CHARGE", "RELEASE_CHARGE", "KEEP_FLY", "STOP_FLY")
    missing = [name for name in required if not train.get(name)]
    if missing or not any(train.get(name, 0) for name in focus if name.startswith("CHARGE_")):
        raise ValueError("修复后训练标签仍缺失关键类别：" + str(missing))
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
