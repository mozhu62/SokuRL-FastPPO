"""为专项陪练生成独立的训练/验证事件索引，不启动游戏或 GPU。"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from suika_vnext.data.highcost import build_index
from suika_vnext.data.tbptt_loader import set_current_process_below_normal_priority


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-root", type=Path, default=Path(os.environ.get("SOKU_SHARDS_DIR", "data/shards")))
    parser.add_argument("--output", type=Path, default=ROOT/"runs/sparring_highcost_v1/events.jsonl")
    parser.add_argument("--stage", type=int, choices=(2, 3), default=3,
                        help="3 仅 S4；2 加入 Stage-2 训练事件，常规槽位与验证仍为 S4")
    parser.add_argument("--sleep-ms", type=float, default=1., help="每个分片后的让步毫秒数")
    args = parser.parse_args()
    if os.name == "nt":
        set_current_process_below_normal_priority()
    print(json.dumps(build_index(args.shards_root, args.output, args.stage, args.sleep_ms)))


if __name__ == "__main__":
    main()
