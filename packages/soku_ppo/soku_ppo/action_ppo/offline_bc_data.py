"""BC 的回放采样与隔离验证，不构造奖励或 IQL 转移。"""
import numpy as np
import torch
from soku_ppo.action_level.actions import ACTION_ORDER
from .offline_data import OfflineReplayStore
from .model import observation_batch


class BehavioralReplayStore(OfflineReplayStore):
    def __init__(self, *args, flight_fraction=0., shot_fraction=0., charge_control_fraction=0.,
                 compact_cache=False, cache_gb=12., loader_workers=0, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 <= flight_fraction <= .5:
            raise ValueError("飞翔专项采样比例必须在 0 到 0.5 之间")
        self.flight_fraction = flight_fraction
        self.shot_fraction, self.charge_control_fraction = shot_fraction, charge_control_fraction
        if min(shot_fraction, charge_control_fraction) < 0 or flight_fraction + shot_fraction + charge_control_fraction > .8:
            raise ValueError("专项采样比例无效；至少保留两成其他决策样本")
        self.compact_cache = compact_cache
        from .offline_bc_cache import PackedReplayCache
        self.packed_cache = PackedReplayCache(self, cache_gb, loader_workers) if compact_cache else None

    def get(self, name):
        return self.packed_cache.get(name) if self.packed_cache else super().get(name)

    def observation(self, data, q):
        if self.compact_cache:
            from .offline_bc_cache import PackedObservation
            return PackedObservation(data, q)
        return super().observation(data, q)

    def report(self):
        if self.packed_cache:
            with self.packed_cache.lock:
                return dict(super().report(), cache=self.packed_cache.report())
        return super().report()

    def prime(self, names):
        if self.packed_cache:
            self.packed_cache.prime(names)

    def close(self):
        if self.packed_cache:
            self.packed_cache.close()

    def _convert(self, shard, meta, labels):
        match = meta.get("source_match_metadata", {})
        if {match.get("serverCharacter"), match.get("clientCharacter")} != {0, 5}:
            raise ValueError("本实验只接受灵梦对妖梦的人类回放")
        data = super()._convert(shard, meta, labels)
        if self.compact_cache:
            from .offline_bc_cache import pack_replay
            return pack_replay(data)
        return data

    @staticmethod
    def control_groups(data):
        if "flight_groups" not in data:
            groups = {key: [] for key in ("stop", "keep", "turn", "other")}
            for q, index in data["labels"]:
                name = ACTION_ORDER[index].value
                source = data["packed_frames"]["current_action"][q, 0] if "packed_frames" in data else data["frames"][q]["current_action"][0]
                group = "stop" if name == "STOP_FLY" else "keep" if name == "KEEP_FLY" else (
                    "turn" if name.startswith("FLY_") and source == 214 else "other")
                groups[group].append((q, index))
            data["flight_groups"] = groups
        return data["flight_groups"]

    def sample(self, rng, size, names, *, natural=False):
        observations, labels = [], []
        if (self.shot_fraction or self.charge_control_fraction) and not natural:
            pool = [self.get(name) for name in names]
            buckets = {}
            for data in pool:
                if "semantic_groups" not in data:
                    from soku_ppo.action_level.shot_charge import SHOT_ACTIONS
                    shots = {a.value for pair in SHOT_ACTIONS.values() for a in pair}
                    groups = {}
                    for q, index in data["labels"]:
                        name = ACTION_ORDER[index].value
                        source = data["packed_frames"]["current_action"][q, 0] if "packed_frames" in data else data["frames"][q]["current_action"][0]
                        group = ("shot:" + name if name in shots else "charge:" + name
                            if name in ("KEEP_CHARGE", "RELEASE_CHARGE") else "flight:stop"
                            if name == "STOP_FLY" else "flight:keep" if name == "KEEP_FLY" else "flight:turn"
                            if name.startswith("FLY_") and source == 214 else "other")
                        groups.setdefault(group, []).append((q, index))
                    data["semantic_groups"] = groups
                for group, rows in data["semantic_groups"].items():
                    buckets.setdefault(group, []).append((data, rows))
            available = {prefix: sorted(key for key in buckets if key.startswith(prefix))
                         for prefix in ("flight:", "shot:", "charge:")}
            wanted = []
            for prefix, fraction in (("flight:", self.flight_fraction), ("shot:", self.shot_fraction),
                                     ("charge:", self.charge_control_fraction)):
                groups = available[prefix]
                # 专项内部轮换已存在的类别；不凭空造出某类标签，也不让大量 KEEP 淹没 RELEASE。
                offset = int(rng.integers(len(groups))) if groups else 0
                wanted.extend(groups[(i+offset) % len(groups)] for i in range(round(size*fraction)) if groups)
            if "other" not in buckets:
                raise ValueError("专项采样池缺少其他决策，停止并检查标签")
            wanted.extend(["other"] * (size-len(wanted)))
            for group in wanted:
                choices = buckets[group]
                data, rows = choices[int(rng.integers(len(choices)))]
                q, action = rows[int(rng.integers(len(rows)))]
                observations.append(self.observation(data, q)); labels.append(action)
            order = rng.permutation(size)
            return [observations[i] for i in order], np.asarray(labels, np.int64)[order]
        if self.flight_fraction and not natural:
            pool = [(name, self.get(name)) for name in names]
            available = {group: [(name, data) for name, data in pool if self.control_groups(data)[group]]
                         for group in ("stop", "keep", "turn", "other")}
            flight = [group for group in ("stop", "keep", "turn") if available[group]]
            special = round(size * self.flight_fraction) if flight else 0
            for i in range(size):
                group = flight[i % len(flight)] if i < special else "other"
                if not available[group]:
                    raise ValueError("飞翔专项采样池缺少普通动作，拒绝只训练保持飞翔")
                _, data = available[group][int(rng.integers(len(available[group])))]
                choices = self.control_groups(data)[group]
                frame, action = choices[int(rng.integers(len(choices)))]
                observations.append(self.observation(data, frame)); labels.append(action)
            order = rng.permutation(size)
            return [observations[i] for i in order], np.asarray(labels, np.int64)[order]
        # 同一批从多个回放取样，短期复用完整回放缓存减少重复解压。
        for group in np.array_split(np.arange(size), min(4, size)):
            for _ in range(100):
                data = self.get(names[int(rng.integers(len(names)))])
                if data["labels"]:
                    break
            else:
                raise ValueError("回放池中没有可用的语义标签")
            for index in rng.integers(len(data["labels"]), size=len(group)):
                frame, action = data["labels"][index]
                observations.append(self.observation(data, frame))
                labels.append(action)
        return observations, np.asarray(labels, np.int64)


@torch.inference_mode()
def validate(model, store, config, names, device):
    model.eval()
    counts = np.zeros(len(ACTION_ORDER), np.int64)
    hits, predictions = counts.copy(), counts.copy()
    total = correct = top5 = 0
    nll = 0.
    for batch in range(config["validation_batches"]):
        rng = np.random.default_rng(np.random.SeedSequence([config["seed"], 0, 1, batch]))
        observations, labels = store.sample(rng, config["batch_size"], names, natural=True)
        target = torch.as_tensor(labels, device=device)
        logits, _ = model(observation_batch(observations, device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("BC 验证输出非有限")
        prediction = logits.argmax(-1)
        matches = (prediction == target).cpu().numpy()
        total += len(labels)
        correct += int(matches.sum())
        top5 += int((logits.topk(5, -1).indices == target[:, None]).any(-1).sum())
        nll += float(torch.nn.functional.cross_entropy(logits, target, reduction="sum"))
        counts += np.bincount(labels, minlength=len(counts))
        hits += np.bincount(labels[matches], minlength=len(counts))
        predictions += np.bincount(prediction.cpu().numpy(), minlength=len(counts))
    flight_mask = np.asarray([a.value in ("KEEP_FLY", "STOP_FLY") or a.value.startswith("FLY_") for a in ACTION_ORDER])
    ordinary = ~flight_mask
    result = dict(samples=total, nll=nll / total, accuracy=correct / total,
        top5=top5 / total, macro_accuracy=float((hits[counts > 0] / counts[counts > 0]).mean()),
        majority_baseline=float(counts.max() / total), covered_actions=int((counts > 0).sum()),
        nonflight_samples=int(counts[ordinary].sum()),
        nonflight_accuracy=float(hits[ordinary].sum() / counts[ordinary].sum()) if counts[ordinary].sum() else None,
        per_action={action.value: dict(samples=int(counts[i]), accuracy=float(hits[i] / counts[i]),
                                      predicted=int(predictions[i]),
                                      precision=float(hits[i] / predictions[i]) if predictions[i] else None)
                    for i, action in enumerate(ACTION_ORDER) if counts[i]},
        predictions={action.value: int(predictions[i]) for i, action in enumerate(ACTION_ORDER) if predictions[i]},
        label_mode=store.label_mode, runtime_execution_certified=False,
        scope="held_out_semantic_labels_not_game_win_rate")
    if store.label_mode in ("flight_control_v3", "shot_control_v4"):
        result["flight_control"] = validate_flight(model, store, config, names, device)
    if store.label_mode == "shot_control_v4":
        result["shot_control"] = validate_shots(model, store, config, names, device)
    return result


@torch.inference_mode()
def validate_flight(model, store, config, names, device):
    # 单独覆盖停止/继续/转向；报告唯一样本数，不用大量 KEEP 正确率掩盖 STOP 完全不会。
    rng = np.random.default_rng(37117)
    selected = {group: [] for group in ("stop", "keep", "turn")}
    for name in names:
        data = store.get(name)
        for group in selected:
            selected[group].extend((name, q, a) for q, a in store.control_groups(data)[group])
    metrics = {}
    for group, rows in selected.items():
        picks = rng.choice(len(rows), min(64, len(rows)), replace=False) if rows else []
        correct = top5 = total = 0
        loss = 0.
        for start in range(0, len(picks), config["batch_size"]):
            chosen = [rows[i] for i in picks[start:start+config["batch_size"]]]
            observations = [store.observation(store.get(name), q) for name, q, _ in chosen]
            target = torch.tensor([a for _, _, a in chosen], device=device)
            logits, _ = model(observation_batch(observations, device))
            if not torch.isfinite(logits).all():
                raise FloatingPointError("飞翔专项验证输出非有限")
            total += len(chosen)
            correct += int((logits.argmax(-1) == target).sum())
            top5 += int((logits.topk(5, -1).indices == target[:, None]).any(-1).sum())
            loss += float(torch.nn.functional.cross_entropy(logits, target, reduction="sum"))
        metrics[group] = dict(available=len(rows), samples=total, recall=correct / total if total else None,
                              top5=top5 / total if total else None, nll=loss / total if total else None)
    return metrics


@torch.inference_mode()
def validate_shots(model, store, config, names, device):
    from soku_ppo.action_level.shot_charge import SHOT_ACTIONS
    targets = [a for pair in SHOT_ACTIONS.values() for a in pair]
    targets += [a for a in ACTION_ORDER if a.value in ("KEEP_CHARGE", "RELEASE_CHARGE")]
    selected = {a.stable_id: [] for a in targets}
    for name in names:
        for q, index in store.get(name)["labels"]:
            if index in selected:
                selected[index].append((name, q, index))
    rng, metrics = np.random.default_rng(37118), {}
    for action in targets:
        rows = selected[action.stable_id]
        picks = rng.choice(len(rows), min(64, len(rows)), replace=False) if rows else []
        correct = top5 = total = 0
        loss = 0.
        for start in range(0, len(picks), config["batch_size"]):
            chosen = [rows[i] for i in picks[start:start+config["batch_size"]]]
            observations = [store.observation(store.get(name), q) for name, q, _ in chosen]
            target = torch.tensor([a for _, _, a in chosen], device=device)
            logits, _ = model(observation_batch(observations, device))
            if not torch.isfinite(logits).all():
                raise FloatingPointError("射击专项验证输出非有限")
            total += len(chosen)
            correct += int((logits.argmax(-1) == target).sum())
            top5 += int((logits.topk(5, -1).indices == target[:, None]).any(-1).sum())
            loss += float(torch.nn.functional.cross_entropy(logits, target, reduction="sum"))
        # 零覆盖类别也显示，不能在总准确率里隐藏“根本没有监督样本”。
        metrics[action.value] = dict(available=len(rows), unique_samples=total,
            recall=correct/total if total else None, top5=top5/total if total else None,
            nll=loss/total if total else None)
    return metrics
