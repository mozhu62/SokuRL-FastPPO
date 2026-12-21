"""相同离线状态对照 BC/IQL 输出与 IQL 权重；只前向，不创建优化器。"""
import argparse
import copy
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from soku_iql.learner import advantage_weights
from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_ppo.frame_history import FRAME_HISTORY
from soku_ppo.action_ppo.keyframe_iql_data import KeyframeIQLPipeline
from soku_ppo.action_ppo.keyframe_iql_model import selected_forward
from soku_ppo.action_ppo.keyframe_model import KeyframeActorCritic
from soku_ppo.action_ppo.keyframe_labels import IGNORE


def batches_from_store(store, config, batches, focused_replays):
    if not focused_replays:
        for step in range(batches):
            rng = np.random.default_rng(np.random.SeedSequence([42, 20261018, step]))
            shadow = np.random.default_rng()
            shadow.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
            raw, _, payload = store.sample(rng, 16, 32, "train", config["keyframe_weight"])
            near = {span: np.zeros((16, 32), bool) for span in (8, 16)}
            names = store.selected_names(store.split["train"], shadow, 16)
            da_index = next(i for i, a in enumerate(ACTION_ORDER) if a.value == "DA")
            for row in range(16):
                data = store.get(str(names[row % len(names)]))
                target = data["labels"]["targets"]
                q = int(shadow.integers(len(data["starts"])))
                if not np.any(target[q:q+32] != IGNORE):
                    q = int(shadow.choice(data["usable"]))
                events = np.flatnonzero(target == da_index)
                for j in range(32):
                    t = q+j
                    if t >= len(target):
                        continue
                    for span in near:
                        candidates = events[(events >= t-span) & (events <= t+span)]
                        near[span][row, j] = bool(np.any(data["starts"][candidates] == data["starts"][t]))
            payload.update(da_near_8=near[8], da_near_16=near[16])
            yield raw, payload
        return
    rng = np.random.default_rng(20261018)
    names = rng.choice(store.split["train"], min(focused_replays, len(store.split["train"])), replace=False)
    focus = {i for i, a in enumerate(ACTION_ORDER) if a.value in ("DA", "DB", "DC")}
    observations, payloads = [], []

    def packed():
        raw = {k: np.stack([row[k] for row in observations]) for k in observations[0]}
        payload = {k: np.stack([row[k] for row in payloads]) for k in payloads[0]}
        return raw, payload

    for name in names:
        data = store.get(str(name))
        positions = np.flatnonzero(np.isin(data["labels"]["targets"], list(focus)))
        for q in positions:
            indices = q + np.arange(-(FRAME_HISTORY-1), 1)
            safe = np.clip(indices, 0, len(data["starts"])-1)
            valid = (indices >= data["starts"][q]) & (data["starts"][safe] == data["starts"][q])
            raw = {}
            for key, values in data["frames"].items():
                if key.startswith("_iql_"):
                    continue
                slots, active = (safe[-1:], valid[-1:]) if "_object_" in key else (safe, valid)
                value = values[slots].copy()
                value[~active] = 0
                raw[key] = value
            raw["frame_valid"] = valid
            observations.append(raw)
            payloads.append(dict(source_indices=np.asarray([FRAME_HISTORY-1]),
                targets=data["labels"]["targets"][q:q+1],
                td_valid=data["frames"]["_iql_valid"][q:q+1],
                returns=data["frames"]["_iql_returns"][q:q+1]))
            if len(observations) == 16:
                yield packed()
                observations, payloads = [], []
    if observations:
        yield packed()


@torch.inference_mode()
def audit(root, output, batches=100, device="cuda:1", focused_replays=0):
    root, output = Path(root).resolve(), Path(output).resolve()
    os.chdir(root)
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    experiment = root / "outputs/action_level/reimu_keyframe_iql_from_bc_v7"
    checkpoint = torch.load(experiment / "last_offline.pt", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    packages = {"BC": torch.load(root / config["initialize_bc"], map_location="cpu", weights_only=True),
                "IQL20000": torch.load(experiment / "actor_20000.pt", map_location="cpu", weights_only=True),
                "IQL40000": checkpoint}
    models = {}
    for name, package in packages.items():
        model = KeyframeActorCritic(package["normalization"])
        model.load_state_dict(package["weights"], strict=True)
        models[name] = model.to(device).eval().requires_grad_(False)
    for name in ("target_q1", "target_q2", "value"):
        model = KeyframeActorCritic(checkpoint["normalization"])
        model.load_state_dict(checkpoint["networks"][name], strict=True)
        models[name] = model.to(device).eval().requires_grad_(False)
    # 沿用冻结标签、原抽样与完整历史窗口观察；不调用训练入口或 update。
    normalization = json.loads((root / config["normalization"]).read_text(encoding="utf-8"))
    store = KeyframeIQLPipeline(config["data"], config["split_file"], normalization, 4,
                               root / config["graph_audit"], config, workers=2)
    summaries, histograms, dash_histograms, timing = {}, {}, {}, {}
    started = time.time()
    try:
        for step, (raw, p) in enumerate(batches_from_store(store, config, batches, focused_replays)):
            obs = {k: torch.as_tensor(v, device=device) for k, v in raw.items()}
            indices = torch.as_tensor(p["source_indices"], device=device).long()
            targets = torch.as_tensor(p["targets"], device=device).long()
            safe_targets = targets.clamp_min(0)
            valid = targets != IGNORE
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config["amp"]):
                logits = {name: selected_forward(model, obs, indices).float()
                          for name, model in models.items() if name in packages}
                q = torch.minimum(*(selected_forward(models[name], obs, indices).float()
                                    .gather(-1, safe_targets[..., None]).squeeze(-1)
                                    for name in ("target_q1", "target_q2")))
                value = selected_forward(models["value"], obs, indices, value=True).float()
            advantage = q - value
            weight = advantage_weights(advantage, config["iql"]["advantage_beta"], config["iql"]["max_weight"])
            td_valid = torch.as_tensor(p["td_valid"], device=device)
            weight = torch.where(td_valid, weight, torch.ones_like(weight))
            source_actions = obs["state_categorical"][:, FRAME_HISTORY-1:, 0]
            for name, prediction in logits.items():
                chosen = prediction.argmax(-1)
                histograms.setdefault(name, Counter()).update(ACTION_ORDER[i].value for i in chosen[valid].cpu().tolist())
                dash_histograms.setdefault(name, Counter()).update(
                    ACTION_ORDER[i].value for i in chosen[valid & (source_actions == 200)].cpu().tolist())
                if not focused_replays:
                    da_index = next(i for i, a in enumerate(ACTION_ORDER) if a.value == "DA")
                    selected_da = valid & (chosen == da_index)
                    item = timing.setdefault(name, Counter())
                    item.update(predicted_da=int(selected_da.sum()),
                                exact_da=int((selected_da & (targets == da_index)).sum()))
                    item.update({"human_label:"+ACTION_ORDER[index].value: count
                                 for index, count in Counter(targets[selected_da].cpu().tolist()).items()})
                    for span in (8, 16):
                        nearby = torch.as_tensor(p[f"da_near_{span}"], device=device)
                        item[f"human_da_within_{span}_frames"] += int((selected_da & nearby).sum())
            for index, action in enumerate(ACTION_ORDER):
                selected = valid & (targets == index)
                count = int(selected.sum())
                if not count:
                    continue
                item = summaries.setdefault(action.value, Counter())
                item.update(count=count, td_count=int((selected & td_valid).sum()),
                            advantage_sum=float(advantage[selected].sum()), weight_sum=float(weight[selected].sum()),
                            weight_above_one=int((selected & (weight > 1)).sum()),
                            return_sum=float(np.asarray(p["returns"])[selected.cpu().numpy()].sum()))
                for name, prediction in logits.items():
                    correct = prediction.argmax(-1) == targets
                    logp = prediction.log_softmax(-1).gather(-1, safe_targets[..., None]).squeeze(-1)
                    item[name + "_correct"] += int((selected & correct).sum())
                    item[name + "_nll_sum"] += float(-logp[selected].sum())
            if (step+1) % 10 == 0:
                progress = dict(batches=step+1, total=batches, seconds=time.time()-started)
                (output / "policy_progress.json").write_text(json.dumps(progress), encoding="utf-8")
                print(json.dumps(progress), flush=True)
    finally:
        store.close()
    for item in summaries.values():
        count = max(1, item["count"])
        item["mean_advantage"] = item["advantage_sum"] / count
        item["mean_weight"] = item["weight_sum"] / count
        for name in packages:
            item[name + "_accuracy"] = item[name + "_correct"] / count
            item[name + "_nll"] = item[name + "_nll_sum"] / count
    result = dict(state="completed", checkpoint_steps=checkpoint["steps"], batches=step+1,
                  focused_replays=focused_replays,
                  seconds=time.time()-started, optimizer_created=False, training_updates=0,
                  actions={k: dict(v) for k, v in summaries.items()},
                  predictions={k: dict(v) for k, v in histograms.items()},
                  da_timing_alignment={k: dict(v) for k, v in timing.items()},
                  forward_dash_predictions={k: dict(v) for k, v in dash_histograms.items()},
                  limitations=["抽样对照，不能代替全部离线状态统计或胜率。",
                               "对照未使用运行时 mask；用于隔离模型本身的变化。",
                               "优势用最终 target Q 和 V 重算，不能还原历次优化时的权重。"])
    filename = "policy_focused_report.json" if focused_replays else "policy_report.json"
    (output / filename).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(state="completed", batches=batches)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--focused-replays", type=int, default=0)
    args = parser.parse_args()
    audit(args.root, args.output, args.batches, args.device, args.focused_replays)
