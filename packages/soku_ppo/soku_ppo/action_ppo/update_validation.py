"""同批候选更新的留出小局诊断；不把训练损失或更大的KL当成实战变强。"""
from collections import defaultdict
import numpy as np
import torch
from .learner import frame_gae
from .model import observation_batch


def split_rounds(rows, config):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        stream = tuple(map(int, row["obs"]["history_stream"]))
        groups[stream].append(index)
    if len(groups) < 2:
        raise ValueError("不足两个完整历史流，不能伪造独立留出小局")
    per_player = defaultdict(list)
    for stream in groups:
        per_player[(stream[0], stream[2])].append(stream)
    selected = {max(streams, key=lambda s: s[1]) for streams in per_player.values() if len(streams) > 1}
    if not selected:
        selected = {sorted(groups)[-1]}
    heldout_indices = {i for stream in selected for i in groups[stream]}
    train, previous = [], None
    for index, row in enumerate(rows):
        if index in heldout_indices:
            continue
        if train and previous != index-1:
            train[-1]["boundary"] = True
        train.append(dict(row))
        previous = index
    if train:
        train[-1]["boundary"] = True
    heldout = [rows[i] for i in sorted(heldout_indices)]
    if min(len(train), len(heldout)) < 128:
        raise ValueError("训练或留出小局不足128个决策，拒绝给出不可靠的候选比较")
    all_adv, all_returns = frame_gae(rows, config["gamma"], config["gae_lambda"])
    train_adv, _ = frame_gae(train, config["gamma"], config["gae_lambda"])
    indices = sorted(heldout_indices)
    advantages = (all_adv[indices]-train_adv.mean())/max(float(train_adv.std()), 1e-6)
    return train, heldout, advantages, all_returns[indices], dict(
        train_rows=len(train), heldout_rows=len(heldout), heldout_streams=sorted(selected),
        scope="held_out_observed_rounds_not_live_strength")


@torch.inference_mode()
def evaluate_weights(weights, normalization, config, rows, advantages, returns, device, reference=None):
    from .keyframe_model import KeyframeActorCritic
    model = KeyframeActorCritic(normalization).eval().requires_grad_(False).to(device)
    model.policy_temperature = float(config.get("policy_temperature", 1.))
    model.load_state_dict(weights, strict=True)
    probabilities, predictions = [], []
    batch = int(config.get("microbatch_size", 16))
    for start in range(0, len(rows), batch):
        dist, value = model.distribution(observation_batch([r["obs"] for r in rows[start:start+batch]], device))
        probabilities.append(dist.probs.cpu().numpy())
        predictions.append(value.cpu().numpy())
    probabilities = np.concatenate(probabilities)
    predictions = np.concatenate(predictions).reshape(-1)
    actions = np.asarray([r["action"] for r in rows])
    log_prob = np.log(np.maximum(probabilities[np.arange(len(rows)), actions], 1e-30))
    old_log_prob = np.asarray([r["log_prob"] for r in rows])
    ratio = np.exp(log_prob-old_log_prob)
    clip = float(config["clip"])
    score = np.minimum(ratio*advantages, np.clip(ratio, 1-clip, 1+clip)*advantages).mean()
    result = dict(rows=len(rows), clipped_surrogate=float(score),
        clip_fraction=float((np.abs(ratio-1)>clip).mean()),
        value_mse=float(np.mean((predictions-returns)**2)),
        value_explained_variance=1-float(np.var(predictions-returns)/max(float(np.var(returns)), 1e-12)),
        mean_sample_kl=float(np.mean((ratio-1)-(log_prob-old_log_prob))))
    if reference is not None:
        old = reference.astype(np.float64)
        divergence = np.where(old>0, old*(np.log(np.maximum(old, 1e-30))-
                              np.log(np.maximum(probabilities, 1e-30))), 0.).sum(-1)
        result.update(exact_kl=float(divergence.mean()),
                      greedy_changed=int((old.argmax(-1)!=probabilities.argmax(-1)).sum()))
    del model
    return result, probabilities
