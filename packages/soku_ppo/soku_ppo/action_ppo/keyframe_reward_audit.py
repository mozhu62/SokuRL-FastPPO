"""只读核对冻结训练集的动作频率与奖励归属，不改变标签、奖励或策略。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from soku_iql.dataset import wrong_block_events, pressure_events, ko_outcomes
from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_level.catalog import SPECS
from soku_ppo.action_ppo.keyframe_iql_data import transition_arrays
from soku_ppo.action_ppo.keyframe_label_cache import AuditedLabelCache
from soku_ppo.action_ppo.keyframe_labels import IGNORE


_CACHE = _DATA = _OPTIONS = None


def _initialize(root, options):
    global _CACHE, _DATA, _OPTIONS
    root = Path(root)
    _OPTIONS = options
    _DATA = Path(options["data"])
    audit = Path(options["graph_audit"])
    audit = audit if audit.is_absolute() else root / audit
    report = json.loads(audit.read_text(encoding="utf-8"))
    _CACHE = AuditedLabelCache(audit, report["graph_sha256"])


def _components(raw, options):
    state, cats = raw["state_continuous"], raw["state_categorical"]
    valid = raw["transition_valid"].astype(bool).copy()
    terminal = raw["terminated"].astype(bool)
    valid[-1] = False
    valid[:-1] &= raw["episode_id"][:-1] == raw["episode_id"][1:]
    valid[1:] &= ~terminal[:-1]
    cfg = options["reward"]
    dealt, received = np.zeros(len(state)), np.zeros(len(state))
    dealt[:-1] = np.maximum(state[:-1, 17] - state[1:, 17], 0) * cfg["damage_dealt"]
    received[:-1] = -np.maximum(state[:-1, 16] - state[1:, 16], 0) * cfg["damage_taken"]
    wrong = -wrong_block_events(cats[:, 0], state[:, 6], valid).astype(np.float64) * cfg["wrong_block"]
    pressure = pressure_events(raw["tactical_state"][:, 1].astype(bool), state[:, 12], valid)[0] * cfg["pressure"]
    outcome = ko_outcomes(state[:, 16], state[:, 17], valid, terminal)
    ko = np.where(outcome > 0, cfg["win"], np.where(outcome < 0, -cfg["loss"], 0))
    components = dict(damage_dealt=dealt, damage_taken=received, wrong_block=wrong, pressure=pressure, ko=ko)
    for values in components.values():
        values[~valid] = 0
    return valid, components


def _inspect(name):
    keys = ("state_continuous", "state_categorical", "tactical_state", "episode_id",
            "transition_valid", "terminated", "action_buttons", "self_skill_variants")
    with np.load(_DATA / name, allow_pickle=False) as file:
        raw = {key: file[key] for key in keys}
    labels = _CACHE.get(name)
    td, report = transition_arrays(raw, labels, _OPTIONS)
    valid, components = _components(raw, _OPTIONS)
    target = labels["targets"]
    requests = np.flatnonzero(target != IGNORE)
    stats = {}
    for index, action in enumerate(ACTION_ORDER):
        positions = np.flatnonzero(target == index)
        if not len(positions):
            continue
        eligible = positions[td["valid"][positions]]
        reward = td["returns"][eligible]
        row = Counter(requests=len(positions), keyframes=int(labels["keyframes"][positions].sum()),
                      td_requests=len(eligible), positive_returns=int((reward > 1e-7).sum()),
                      negative_returns=int((reward < -1e-7).sum()),
                      return_sum=float(reward.sum(dtype=np.float64)),
                      duration_sum=int(td["duration"][eligible].sum()),
                      duration_le_2=int((td["duration"][eligible] <= 2).sum()))
        end = td["end"][eligible]
        # 用生产代码的相同请求边界累计各奖励项；不把动作结束后的所有伤害强归给出招。
        for key, values in components.items():
            prefix = np.r_[0., np.cumsum(values, dtype=np.float64)]
            totals = prefix[end] - prefix[eligible]
            row[key + "_sum"] = float(totals.sum())
            row[key + "_requests"] = int((np.abs(totals) > 1e-7).sum())
        stats[action.value] = dict(row)

    cats, state = raw["state_categorical"], raw["state_continuous"]
    da = np.flatnonzero(target == next(i for i, a in enumerate(ACTION_ORDER) if a.value == "DA"))
    da_context = Counter(requests=len(da), distance_over_150=int((np.abs(state[da, 14]) > 150).sum()),
                         distance_over_250=int((np.abs(state[da, 14]) > 250).sum()))
    # 对照 DA 原生动作期间的收益实际落在哪类监督请求，区分直接奖励与 TD 传播。
    owners = np.searchsorted(requests, np.arange(len(target)), side="right") - 1
    owners = np.maximum(owners, 0)
    owner_targets = target[requests[owners]] if len(requests) else np.full(len(target), IGNORE)
    ownership = {}
    for key, values in components.items():
        active = (cats[:, 0] == 305) & valid & (np.abs(values) > 1e-7)
        ownership[key] = {ACTION_ORDER[int(i)].value: float(values[active & (owner_targets == i)].sum())
                          for i in np.unique(owner_targets[active]) if i >= 0}
    # 只报告可观测 KO 边界，不凭文件结束或血量比例推断胜负。
    same_episode = raw["episode_id"][:-1] == raw["episode_id"][1:]
    crosses_zero = (state[:-1, 16:18] > 0).all(axis=1) & (state[1:, 16:18] <= 0).any(axis=1)
    boundaries = Counter(raw_terminal=int(raw["terminated"].sum()),
                         valid_terminal=int((raw["terminated"] & valid).sum()),
                         adjacent_ko=int(crosses_zero.sum()),
                         same_episode_ko=int((crosses_zero & same_episode).sum()),
                         valid_ko=int((crosses_zero & valid[:-1]).sum()))
    return dict(actions=stats, da_context=dict(da_context), da_native_reward_owners=ownership,
                boundaries=dict(boundaries), transitions=report)


def audit(root, output, workers=4, limit=0):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_file = root / "outputs/action_level/reimu_keyframe_iql_from_bc_v7/run_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    options = config.get("config", config)
    split = json.loads(Path(options["split_file"]).read_text(encoding="utf-8"))
    names = sorted(set(split["train"]) | set(split["validation"]))
    if limit:
        names = list(np.random.default_rng(42).choice(names, min(limit, len(names)), replace=False))
    totals, contexts, boundaries, transitions = {}, Counter(), Counter(), Counter()
    ownership = {}
    started = time.time()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_initialize,
                             initargs=(str(root), options)) as pool:
        for count, result in enumerate(pool.map(_inspect, names, chunksize=4), 1):
            for action, values in result["actions"].items():
                totals.setdefault(action, Counter()).update(values)
            contexts.update(result["da_context"])
            boundaries.update(result["boundaries"])
            transitions.update(result["transitions"])
            for key, values in result["da_native_reward_owners"].items():
                ownership.setdefault(key, Counter()).update(values)
            if count % 100 == 0 or count == len(names):
                progress = dict(state="analyzing", processed=count, total=len(names), seconds=time.time()-started)
                (output / "progress.json").write_text(json.dumps(progress), encoding="utf-8")
                print(json.dumps(progress), flush=True)
    attack_names = {a.value for a in ACTION_ORDER if SPECS[a].kind in
                    ("attack", "dash_attack", "charge", "skill", "followup")}
    attack_requests = sum(row["requests"] for a, row in totals.items() if a in attack_names)
    for action, row in totals.items():
        td_count = max(1, row["td_requests"])
        row["mean_td_return"] = row["return_sum"] / td_count
        row["mean_td_duration"] = row["duration_sum"] / td_count
        if action in attack_names:
            row["attack_request_fraction"] = row["requests"] / max(1, attack_requests)
    result = dict(state="completed", replays=len(names), seconds=time.time()-started,
                  config_sha256=hashlib.sha256(config_file.read_bytes()).hexdigest(),
                  config=dict(reward=options["reward"], iql=options["iql"]),
                  attack_requests=attack_requests, actions={a: dict(r) for a, r in totals.items()},
                  da_context=dict(contexts), da_native_reward_owners={k: dict(v) for k, v in ownership.items()},
                  boundaries=dict(boundaries), transitions=dict(transitions),
                  training_started=False, runtime_changed=False,
                  limitations=["分项奖励总和未折扣；mean_td_return 使用生产代码的折扣收益。",
                               "DA 动画期间伤害也可能来自既有弹幕；此处只核对时间归属。",
                               "实际 IQL 优势权重需要另行只读加载 Q/V 检查，奖励均值不能代替优势。"])
    (output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "progress.json").write_text(json.dumps(dict(state="completed", replays=len(names))), encoding="utf-8")
    print(json.dumps(dict(state="completed", replays=len(names), attack_requests=attack_requests)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    audit(args.root, args.output, args.workers, args.limit)
