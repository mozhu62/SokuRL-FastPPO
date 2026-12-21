"""服务器训练前只读统计新标签，不运行游戏或创建训练模型。"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import numpy as np
import yaml
from soku_ppo.action_level.actions import ACTION_ORDER
from .json_io import write_json
from .offline_labels import extract_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    if os.name == "nt":
        raise RuntimeError("本次数据核对在服务器执行")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    split = json.loads(Path(config["split_file"]).read_text(encoding="utf-8"))
    root = Path(config["data"]).resolve()
    report = dict(label_mode=config["label_mode"], scope="sampled_replays_not_full_corpus", splits={})
    for name in ("train", "validation"):
        names = sorted(np.random.default_rng(37117).choice(split[name], 16, replace=False).tolist())
        counts, skipped, control = Counter(), Counter(), Counter()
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
            labels, omissions = extract_labels(shard, meta, compatibility=config["label_mode"])
            skipped.update(omissions)
            for q, index in labels:
                action = ACTION_ORDER[index].value
                counts[action] += 1
                if shard["state_categorical"][q, 0] == 214:
                    if action in ("KEEP_FLY", "STOP_FLY") or action.startswith("FLY_"):
                        control[action] += 1
        if not control["STOP_FLY"] or not control["KEEP_FLY"] or not any(
                count for key, count in control.items() if key.startswith("FLY_")):
            raise ValueError(f"{name} 采样缺少飞翔停止/保持/转向监督，不能盲目启动重训")
        report["splits"][name] = dict(replays=names, labels=sum(counts.values()),
            action_counts=dict(counts), flight_control_counts=dict(control), skipped=dict(skipped))
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "flight_label_audit.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
