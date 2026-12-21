"""将已验证的语义命令接到原 IQL 奖励，按实际间隔构造离线转移。"""
from collections import OrderedDict
import threading
import numpy as np
from soku_iql.dataset import IQLReplayStore
from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_level.catalog import SPECS
from .offline_data import OfflineReplayStore


class LazyRewardStore(IQLReplayStore):
    def __init__(self, config):
        # 直接调用原 get 的奖励实现；不初始化旧 Joint144 的归一化与采样器。
        self.config = config
        from pathlib import Path
        self.root = Path(config["data"]["directory"])
        self.budget = int(config["data"]["cache_gb"] * 1024 ** 3)
        self.cache, self.bytes, self.hits, self.misses = OrderedDict(), 0, 0, 0
        self.lock = threading.RLock()


class SemanticIQLStore(OfflineReplayStore):
    def __init__(self, config, cache_shards=12):
        self.config = config
        self.reward_store = LazyRewardStore(config)
        self.current_name = None
        # 旧检查点配置未声明 label_mode，历史评估继续使用 v1，避免静默改换验证集。
        mode = config["data"].get("label_mode", "observed_v1")
        if mode in ("graph_candidate_v2", "flight_control_v3") and config["data"].get("label_graph_sha256"):
            from soku_ppo.action_level.graph import default_graph
            if config["data"]["label_graph_sha256"] != default_graph().digest:
                raise ValueError("离线标签冻结的 Graph 与当前文件不一致，禁止静默改换训练集")
        super().__init__(config["data"]["directory"], config["data"]["split_file"], cache_shards, mode)

    def get(self, name):
        self.current_name = name
        return super().get(name)

    def _convert(self, shard, meta, labels):
        match = meta.get("source_match_metadata", {})
        if {match.get("serverCharacter"), match.get("clientCharacter")} != {0, 5}:
            raise ValueError("本实验只接受灵梦对战妖梦")
        data = super()._convert(shard, meta, labels)
        legacy = self.reward_store.get(self.current_name)
        reward, terminal = legacy["iql_reward"], legacy["iql_terminal"]
        valid = np.zeros(len(reward), bool)
        for start, end in legacy["segments"]:
            valid[start:end] = True
        ends = np.arange(len(reward), dtype=np.int64)
        for q in range(len(reward)-2, -1, -1):
            if valid[q]:
                ends[q] = q+1 if terminal[q] else ends[q+1]
        buttons = shard["action_buttons"]
        direction = 5 + shard["action_horizontal"] * np.r_[shard["state_continuous"][1:,4], shard["state_continuous"][-1:,4]] - 3*shard["action_vertical"]
        pressed = np.zeros_like(buttons, dtype=bool)
        pressed[1:] = (buttons[1:] != 0) & (buttons[:-1] == 0)
        transitions = []
        for index, (q, action_id) in enumerate(labels):
            if not valid[q]:
                continue
            action, spec = ACTION_ORDER[action_id], SPECS[ACTION_ORDER[action_id]]
            end = int(ends[q])
            next_label = labels[index+1][0] if index+1 < len(labels) else len(reward)
            end = min(end, next_label)
            if end <= q:
                continue
            # 原数据没有决策 Gate。只归因到下一次输入选择；不跨未标注命令或卡牌。
            owned = q
            if spec.button:
                column = {1: 0, 2: 1, 4: 2, 8: 3}[spec.button]
                edges = np.flatnonzero(pressed[q:min(end, q+24), column])
                if not len(edges):
                    continue
                owned = q + int(edges[0])
            for t in range(owned+1, end):
                changed_direction = direction[t] != direction[t-1]
                # 攻击的松键属于 Executor；移动持续操作的松方向是下一次选择。
                direction_choice = changed_direction and (direction[t] != 5 or spec.kind in ("hold", "flight", "guard"))
                if pressed[t].any() or direction_choice:
                    end = t
                    break
            if np.any(buttons[q:end, 4:]) or not valid[q:end].all() or end <= owned:
                continue
            duration = end-q
            discounts = self.config["iql"]["gamma"] ** np.arange(duration)
            total = float(np.dot(reward[q:end], discounts))
            done = bool(terminal[q:end].any())
            previous = labels[index-1][1] if index and data["starts"][labels[index-1][0]] == data["starts"][q] else -1
            transitions.append((q, action_id, end, total, 0.0 if done else float(self.config["iql"]["gamma"] ** duration), duration, previous, done))
        data["transitions"] = transitions
        return data

    def iql_batch(self, rng, batch_size, split="train", names=None):
        pool = self.split[split] if names is None else names
        observations, successors, rows = [], [], []
        # 一个批次从多个完整回放取样，避免同一局的相邻帧充满整个批次。
        for size in np.array_split(np.arange(batch_size), min(4, batch_size)):
            for _ in range(100):
                name = pool[int(rng.integers(len(pool)))]
                data = self.get(name)
                if data["transitions"]:
                    break
            else:
                raise ValueError("找不到可归因的语义转移")
            chosen = rng.integers(len(data["transitions"]), size=len(size))
            for i in chosen:
                row = data["transitions"][i]
                observations.append(self.observation(data, row[0]))
                successors.append(self.observation(data, row[2]))
                rows.append(row)
        columns = list(zip(*rows))
        return observations, successors, dict(action=np.asarray(columns[1], np.int64),
            reward=np.asarray(columns[3], np.float32), discount=np.asarray(columns[4], np.float32),
            duration=np.asarray(columns[5], np.int64), previous=np.asarray(columns[6], np.int64),
            terminal=np.asarray(columns[7], bool))

    def report(self):
        result = super().report()
        result.update(algorithm="semantic_iql", reward_source="unchanged_soku_iql.dataset.IQLReplayStore.get",
            discount_unit="game_frame", transition_end="next_observed_choice_or_real_segment_boundary",
            missing_decision_gate=True, legal_mask_reconstructed=False, opponent="youmu")
        return result
