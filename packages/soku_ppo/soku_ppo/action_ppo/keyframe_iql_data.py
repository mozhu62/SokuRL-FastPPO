"""复用 BC 冻结标签与缓存；只额外建立语义请求之间的真实帧奖励。"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
import torch
from soku_iql.dataset import wrong_block_events, pressure_events, far_distance_events, ko_outcomes
from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_level.catalog import SPECS
from .frame_history import FRAME_HISTORY
from .keyframe_data import KeyframeReplayStore, GraphAlignmentError
from .keyframe_labels import IGNORE
from .keyframe_sampling import KeyframeReplayPipeline, OBJECT_KEYS, _loaded

_STORE = None
_OPTIONS = None
_NAMES = None
PREFIX = "_iql_"
BURN_IN = FRAME_HISTORY - 1


def transition_arrays(raw, labels, options):
    state, cats = raw["state_continuous"], raw["state_categorical"]
    n = len(state)
    terminal = raw["terminated"].astype(bool)
    valid = raw["transition_valid"].astype(bool).copy()
    valid[-1] = False
    valid[:-1] &= raw["episode_id"][:-1] == raw["episode_id"][1:]
    valid[1:] &= ~terminal[:-1]
    cfg, gamma = options["reward"], options["iql"]["gamma"]
    reward = np.zeros(n, np.float32)
    reward[:-1] = (np.maximum(state[:-1, 17]-state[1:, 17], 0)*cfg["damage_dealt"]
                   - np.maximum(state[:-1, 16]-state[1:, 16], 0)*cfg["damage_taken"])
    reward -= wrong_block_events(cats[:, 0], state[:, 6], valid).astype(np.float32)*cfg["wrong_block"]
    pressure, _ = pressure_events(raw["tactical_state"][:, 1].astype(bool), state[:, 12], valid)
    reward += pressure*cfg["pressure"]
    far, _ = far_distance_events(state[:, 14], valid, cfg["far_distance_threshold"])
    reward -= far*cfg["far_distance_penalty"]
    outcome = ko_outcomes(state[:, 16], state[:, 17], valid, terminal)
    reward += np.where(outcome > 0, cfg["win"], np.where(outcome < 0, -cfg["loss"], 0))
    reward[~valid] = 0
    if not np.isfinite(reward).all():
        raise ValueError("IQL 帧奖励出现非有限值")

    requests = np.flatnonzero(labels["targets"] != IGNORE)
    position = np.arange(n, dtype=np.int32)
    end = position.copy()
    returns, discounts = np.zeros(n, np.float32), np.zeros(n, np.float32)
    duration, eligible = np.zeros(n, np.int16), np.zeros(n, bool)
    report = Counter(labeled_requests=len(requests), raw_valid_transitions=int(valid.sum()),
                     wins=int((outcome > 0).sum()), losses=int((outcome < 0).sum()))
    # 不跨漏帧、回合或卡牌归因；无法建立 TD 的标签仍保留为 BC 约束，不删除 Graph 标签。
    forbidden = np.any(raw["action_buttons"][:, 4:] != 0, axis=1) | (cats[:, 0] >= 600)
    restart = np.r_[False, (cats[1:, 0] == cats[:-1, 0]) & (cats[1:, 1] == 0)
                    & (state[1:, 6] == 0) & (state[:-1, 6] > 0)]
    active_change = (np.r_[False, cats[1:, 0] != cats[:-1, 0]] | restart) & (cats[:, 0] >= 300) & (cats[:, 0] < 600)
    bad_prefix = np.r_[0, np.cumsum(~valid)]
    card_prefix = np.r_[0, np.cumsum(forbidden)]
    attack_prefix = np.r_[0, np.cumsum(active_change)]
    terminals = np.flatnonzero(terminal & valid)
    # 有限跨度的向量累计避免按回放绝对帧数计算 gamma**t 引起数值下溢。
    maximum = options["max_transition_frames"]
    if not len(requests):
        report.update(td_requests=0, bc_only_requests=0)
        return dict(position=position, end=end, returns=returns, discount=discounts,
                    duration=duration, valid=eligible), dict(report)
    attack_kinds = {"attack", "charge", "skill", "dash_attack", "followup"}
    successor = np.r_[requests[1:], n]
    terminal_positions = np.r_[terminals+1, n+1]
    done_at = terminal_positions[np.searchsorted(terminals, requests)]
    stop = np.minimum(successor, done_at)
    done = done_at <= successor
    safe_stop = np.minimum(stop, n-1)
    length = stop-requests
    accepted = np.ones(len(requests), bool)

    def reject(reason, condition):
        report[reason] = int((accepted & condition).sum())
        accepted[condition] = False

    reject("no_real_successor", (stop >= n) | (length <= 0))
    reject("duration_limit", length > maximum)
    reject("missing_frame_or_round_boundary", bad_prefix[safe_stop] != bad_prefix[requests])
    reject("card_or_system_interval", card_prefix[safe_stop+1] != card_prefix[requests])
    changes = attack_prefix[safe_stop+1]-attack_prefix[requests+1]
    may_attack = np.asarray([SPECS[a].kind in attack_kinds for a in ACTION_ORDER])
    reject("unowned_native_attack", (changes > 1) | ((changes > 0) & ~may_attack[labels["targets"][requests]]))
    # 同 ID 重新发动也算新招式；首个主动转移还必须与本次标签的实际装备/招式编号一致。
    next_attack = np.minimum.accumulate(np.where(active_change, position, n)[::-1])[::-1]
    first = np.minimum(next_attack[np.minimum(requests+1, n-1)], n-1)
    actual = cats[first, 0]
    expected = np.zeros(len(requests), bool)
    targets = labels["targets"][requests]
    for action_index, action in enumerate(ACTION_ORDER):
        mask = targets == action_index
        if not mask.any():
            continue
        spec = SPECS[action]
        if spec.slot >= 0 and spec.kind != "followup":
            variant = raw["self_skill_variants"][requests[mask], spec.slot].astype(np.int32)
            airborne = raw["tactical_state"][requests[mask], 6].astype(bool)
            game = 500+spec.slot*20+variant*5+(2*airborne if spec.slot != 2 else 0)+int(spec.button == 8)
            expected[mask] = ((variant >= 0) & (variant <= 2) & (actual[mask] == game))
        else:
            expected[mask] = np.isin(actual[mask], spec.game_actions)
    reject("native_action_does_not_match_request", (changes > 0) & ~expected)
    q, last = requests[accepted], stop[accepted]
    end[q], duration[q], eligible[q] = last, length[accepted], True
    discounts[q] = np.where(done[accepted], 0, gamma**length[accepted])
    # 分块折扣前缀和同时计算全部请求，避免为数千万个 WAIT 各执行一次 Python/np.dot。
    block = max(1, min(1024, int(8/max(1e-8, -np.log(gamma)))))
    for begin in range(0, n, block):
        chosen = (q >= begin) & (q < begin+block)
        if not chosen.any():
            continue
        limit = min(n, begin+block+maximum)
        factors = gamma**np.arange(limit-begin)
        prefix = np.r_[0., np.cumsum(reward[begin:limit].astype(np.float64)*factors)]
        left, right = q[chosen]-begin, last[chosen]-begin
        returns[q[chosen]] = (prefix[right]-prefix[left])/factors[left]
    report.update(td_requests=int(accepted.sum()), terminal_requests=int((done & accepted).sum()),
                  duration_frames=int(length[accepted].sum()))
    report["bc_only_requests"] = len(requests)-int(eligible.sum())
    return dict(position=position, end=end, returns=returns, discount=discounts,
                duration=duration, valid=eligible), dict(report)


def _initialize(directory, split_file, normalization, audit, options):
    global _STORE, _OPTIONS, _NAMES
    torch.set_num_threads(1)
    _STORE = KeyframeReplayStore(directory, split_file, normalization, 0, audit)
    _OPTIONS = options
    _NAMES = {name: index for index, name in enumerate(sorted(set(
        _STORE.split["train"]) | set(_STORE.split["validation"])))}


def _load(name):
    try:
        data = _STORE.get(name)
        with np.load(_STORE.root / name, allow_pickle=False) as source:
            raw = {k: source[k] for k in ("state_continuous", "state_categorical", "tactical_state",
                                          "episode_id", "transition_valid", "terminated", "action_buttons", "self_skill_variants")}
        arrays, report = transition_arrays(raw, data["labels"], _OPTIONS)
        data["frames"].update({PREFIX+k: v for k, v in arrays.items()})
        data["frames"][PREFIX+"shard"] = np.full(len(data["starts"]), _NAMES[name], np.int32)
        data["labels"]["stats"] = dict(data["labels"]["stats"], iql=report)
        return _loaded(data)
    except GraphAlignmentError as error:
        return dict(alignment_error=error.report)


class KeyframeIQLPipeline(KeyframeReplayPipeline):
    def __init__(self, directory, split_file, normalization, cache_gb, audit_report,
                 options, workers=4, max_pending=24):
        if workers < 1:
            raise ValueError("IQL 使用并行回放加载器，loader_workers 必须至少为 1")
        super().__init__(directory, split_file, normalization, cache_gb, audit_report, 0, max_pending)
        self.names = sorted(set(self.split["train"]) | set(self.split["validation"]))
        self._pool = ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"), initializer=_initialize,
            initargs=(*self._arguments, options))

    def prime(self, names):
        if self._pool is None:
            return
        names = tuple(names)
        with self._lock:
            for name in map(str, names):
                if name not in self.cache and name not in self._pending:
                    # 单个同步请求优先入队，避免预取队列满时退回父类的 BC-only 读取器。
                    if len(self._pending) >= self._max_pending and len(names) != 1:
                        break
                    self._pending[name] = self._pool.submit(_load, name)

    def sample(self, rng, batch_size, sequence_length=32, split="train", keyframe_weight=32):
        observation, targets, weights, keyframes = super().sample(
            rng, batch_size, sequence_length, split, keyframe_weight)
        td = {key.removeprefix(PREFIX): observation.pop(key)[:, BURN_IN:] for key in
              tuple(observation) if key.startswith(PREFIX)}
        start = td["position"][:, 0]
        source_indices = np.broadcast_to(np.arange(BURN_IN, BURN_IN+sequence_length), targets[:, BURN_IN:].shape).copy()
        next_indices = (BURN_IN+td["end"]-start[:, None]).astype(np.int64)
        keep = (targets[:, BURN_IN:] != IGNORE) & observation["frame_valid"][:, BURN_IN:]
        td["valid"] &= keep
        next_indices[~td["valid"]] = BURN_IN
        total = max(FRAME_HISTORY, int(next_indices.max())+1)
        successor = {key: np.zeros((batch_size, sequence_length if key in OBJECT_KEYS else total,
                                  *value.shape[2:]), value.dtype) for key, value in observation.items()}
        for shard in np.unique(td["shard"][:, 0]):
            rows = np.flatnonzero(td["shard"][:, 0] == shard)
            data = self.get(self.names[int(shard)])
            indices = start[rows, None]+np.arange(-BURN_IN, total-BURN_IN)
            safe = np.clip(indices, 0, len(data["starts"])-1)
            active = ((indices >= data["starts"][start[rows], None]) & (indices < len(data["starts"]))
                      & (data["starts"][safe] == data["starts"][start[rows], None]))
            successor["frame_valid"][rows] = active
            for key in observation:
                if key == "frame_valid":
                    continue
                if key in OBJECT_KEYS:
                    slots = np.clip(td["end"][rows], 0, len(data["starts"])-1)
                    values = data["frames"][key][slots].copy()
                    values[~td["valid"][rows]] = 0
                else:
                    values = data["frames"][key][safe].copy()
                    values[~active] = 0
                successor[key][rows] = values
        payload = dict(targets=targets[:, BURN_IN:], weights=weights[:, BURN_IN:], keyframes=keyframes[:, BURN_IN:],
            td_valid=td["valid"], returns=td["returns"], discount=td["discount"], duration=td["duration"],
            source_indices=source_indices, next_indices=next_indices)
        return observation, successor, payload
