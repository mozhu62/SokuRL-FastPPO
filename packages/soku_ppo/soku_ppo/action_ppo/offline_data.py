"""只读复用 IQL 原始分片，转换成当前 PPO 的逐帧输入合同。"""
from collections import Counter, OrderedDict
import json
from pathlib import Path
import numpy as np
from soku_iql.bc_core.schema import manifest
from soku_ppo.action_level.state import GameState
from .observation import current_frame, PAD_ACTION, HISTORY, NUMERIC_FEATURES
from .projectiles import empty_objects
from .offline_labels import extract_labels, LABEL_SCHEMAS
from .offline_flight import flight_contexts


MISSING = ["cancellable", "highJumpCancellable", "moveLock", "actionLock", "input_debug",
           "opponent_keys_and_direction_duration", "combo", "attack_flags", "animation_pose",
           "contact_and_collision", "charged_attack_flag", "air_dash_count", "guard_succeed_and_graze_timer",
           "skill_cancel_counters", "agent_control_intent_and_age", "object_frame_data_and_boxes",
           "total_object_count", "original_dll_published_object_count"]


class OfflineReplayStore:
    def __init__(self, directory, split_file, cache_shards=3, label_mode="flight_control_v3"):
        self.label_mode = label_mode
        self.root = Path(directory).resolve()
        self.split_path = Path(split_file).resolve()
        self.split = json.loads(self.split_path.read_text(encoding="utf-8"))
        train, validation = set(self.split["train"]), set(self.split["validation"])
        if not train or not validation or train & validation:
            raise ValueError("必须使用隔离的固定回放训练/验证划分")
        # 同一回放的镜像不能跨集合；按完整回放 ID 核对，不随机切帧。
        identity = lambda n: Path(n).stem.removesuffix("__mirror")
        if {identity(n) for n in train} & {identity(n) for n in validation}:
            raise ValueError("回放原版/镜像跨训练验证集合，存在数据泄漏")
        self.cache, self.cache_shards = OrderedDict(), cache_shards
        self.seen, self.counts, self.skipped = set(), Counter(), Counter()

    def get(self, name):
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        converted = self._read_shard(name)
        self._remember_labels(name, converted)
        self.cache[name] = converted
        while len(self.cache) > self.cache_shards:
            self.cache.popitem(last=False)
        return converted

    def _read_shard(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("分片路径越出数据目录")
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata_json"].item()))
            for key, expected in manifest().items():
                if meta.get(key) != expected:
                    raise ValueError(f"原始 IQL schema 不匹配：{name}: {key}")
            if meta.get("continuous_normalized") is not False or meta.get("capture", {}).get("target_character_id") != 0:
                raise ValueError(f"需要未经归一化且明确标注受控灵梦的分片：{name}")
            keys = ["episode_id", "transition_valid", "terminated", "state_continuous", "state_categorical",
                    "tactical_state", "action_horizontal", "action_vertical", "action_buttons", "action_duration"]
            keys += [f"{side}_{suffix}" for side in ("self", "opponent") for suffix in
                     ("skill_variants", "skill_effective_levels", "object_numerical", "object_categorical", "object_offsets")]
            keys += [k for k in ("state_optional_continuous", "state_optional_mask") if k in z]
            shard = {key: z[key] for key in keys}
        labels, skipped = extract_labels(shard, meta, compatibility=self.label_mode)
        converted = self._convert(shard, meta, labels)
        converted["label_skipped"] = dict(skipped)
        return converted

    def _remember_labels(self, name, converted):
        if name not in self.seen:
            from soku_ppo.action_level.actions import ACTION_ORDER
            self.counts.update(ACTION_ORDER[a].value for _, a in converted["labels"])
            self.skipped.update(converted["label_skipped"])
            self.seen.add(name)

    def _convert(self, shard, meta, labels):
        n = len(shard["episode_id"])
        flight = flight_contexts(shard) if self.label_mode in ("flight_control_v3", "shot_control_v4") else [("", 5, 0, 0)] * n
        if self.label_mode == "shot_control_v4":
            from .offline_shots import charge_contexts
            charge = charge_contexts(shard)
            flight = [held if held[0] else flying for held, flying in zip(charge, flight)]
        starts = np.zeros(n, np.int64)
        frames, events = [], [[], []]
        histories, last = [], [None, None]
        match = meta.get("source_match_metadata", {})
        other = match.get("clientCharacter" if meta["suika_side"] == "left" else "serverCharacter", -1)
        for t in range(n):
            boundary = t == 0 or shard["episode_id"][t] != shard["episode_id"][t-1] or not shard["transition_valid"][t-1] or shard["terminated"][t-1]
            starts[t] = t if boundary else starts[t-1]
            if boundary:
                events, last = [[], []], [None, None]
            states = []
            c, cat, tac = shard["state_continuous"][t], shard["state_categorical"][t], shard["tactical_state"][t]
            for side in (0, 1):
                owner = "self" if side == 0 else "opponent"
                offset = 0 if side == 0 else 7
                action, block = map(int, cat[side*2:side*2+2])
                airborne = bool(tac[6 if side == 0 else 8])
                keys = (0,)*6
                # action[t] 是下一帧输入；只能用上一条标签恢复当前实际输入，不能泄漏目标。
                if side == 0 and t > starts[t]:
                    p = t-1
                    keys = (int(shard["action_horizontal"][p]), int(shard["action_vertical"][p]),
                            *(int(shard["action_buttons"][p, j]) for j in (0, 2, 3, 1)))
                optional = shard.get("state_optional_continuous")
                optional_mask = shard.get("state_optional_mask")
                max_spirit = int(optional[t,side*2]) if optional is not None and optional_mask[t,side*2] else 0
                hitstop = int(optional[t,side*2+1]) if optional is not None and optional_mask[t,side*2+1] else 0
                states.append(GameState(frame=t, round=int(shard["episode_id"][t]), in_battle=True,
                    character=0 if side == 0 else other, action=action, action_block=block,
                    action_frame=int(c[offset+6]), x=float(c[offset]), y=float(c[offset+1]),
                    speed_x=float(c[offset+2]), speed_y=float(c[offset+3]), facing=int(c[offset+4]),
                    spirit=int(c[offset+5]), max_spirit=max_spirit, hitstop=hitstop,
                    hp=int(c[16+side]), opponent_hp=int(c[17-side]),
                    skills=tuple(map(int,shard[f"{owner}_skill_variants"][t])),
                    skill_levels=tuple(map(int,shard[f"{owner}_skill_effective_levels"][t])),
                    flags=(1 << 2) if airborne else 0, flags_valid=False, combat_valid=False,
                    weather=int(cat[4]), keys=keys,
                    control_action=flight[t][0] if side == 0 else "",
                    control_direction=flight[t][1] if side == 0 else 5,
                    control_button=flight[t][2] if side == 0 else 0,
                    control_started_frame=flight[t][3] if side == 0 else 0))
                identity = (action, block)
                if last[side] is None or identity != last[side][:2] or c[offset+6] < last[side][2]:
                    events[side].append((*identity,t))
                    events[side] = events[side][-HISTORY:]
                last[side] = (*identity,c[offset+6])
            objects = empty_objects()
            for side, owner in enumerate(("self", "opponent")):
                offsets = shard[f"{owner}_object_offsets"]
                a,b = map(int,offsets[t:t+2]);count=b-a
                if count > 3:
                    raise ValueError("对象槽位超过当前合同")
                objects["object_available"][side] = True
                objects["object_numeric"][side,:count,:8] = np.clip(
                    shard[f"{owner}_object_numerical"][a:b] / (1280,800,30,30,1,120,30,10), -10,10)
                objects["object_category"][side,:count] = shard[f"{owner}_object_categorical"][a:b]
                objects["object_mask"][side,:count] = True
                # 原分片仅保存最近三个对象，不能将 selected_count 冒充总对象数。
                objects["object_summary"][side,1:3] = count
            duration = int(shard["action_duration"][t-1]) if t > starts[t] else 0
            frame = current_frame(tuple(states), 0, objects, (duration,0))
            for side, owner in enumerate(("self", "opponent")):
                frame["numeric"][NUMERIC_FEATURES.index(f"{owner}_guarding")] = tac[side]
                frame["numeric"][NUMERIC_FEATURES.index(f"{owner}_graze_active")] = tac[2+side]
            for v in frame.values():
                v.setflags(write=False)
            frames.append(frame)
            histories.append(tuple(tuple(e) for e in events))
        return dict(frames=frames, events=histories, starts=starts, labels=labels)

    def observation(self, data, q):
        from soku_ppo.action_level.agent_actions import ACTION_DIM
        start = int(data["starts"][q])
        current = data["frames"][q]
        ids = np.full((2,HISTORY),PAD_ACTION,np.int64)
        blocks = np.full((2,HISTORY),255,np.int64)
        ages = np.zeros((2,HISTORY),np.float32)
        for side, events in enumerate(data["events"][q]):
            for j,(a,b,t) in enumerate(events,HISTORY-len(events)):
                ids[side,j],blocks[side,j] = a if 0<=a<PAD_ACTION else PAD_ACTION,min(254,max(0,b))
                ages[side,j] = min(600,q-t)/600
        return dict(current, history=ids, history_block=blocks, history_age=ages,
                    frame_history=tuple(data["frames"][max(start,q-255):q+1]),
                    mask=np.ones(ACTION_DIM,bool))

    def batch(self, rng, batch_size, split="train"):
        names = self.split[split]
        for _ in range(100):
            name = names[int(rng.integers(len(names)))]
            data = self.get(name)
            if not data["labels"]:
                continue
            picks = rng.integers(len(data["labels"]),size=batch_size)
            chosen = [data["labels"][i] for i in picks]
            return [self.observation(data,q) for q,_ in chosen], np.asarray([a for _,a in chosen],np.int64)
        raise ValueError("连续 100 个分片都没有可靠语义标签，停止训练并检查转换报告")

    def report(self):
        from soku_ppo.action_level.graph import default_graph
        from soku_ppo.action_level.actions import ACTION_ORDER
        reviewed = self.label_mode != "observed_v1"
        flight = self.label_mode in ("flight_control_v3", "shot_control_v4")
        return dict(label_schema=LABEL_SCHEMAS[self.label_mode], label_mode=self.label_mode,
                    graph_sha256=default_graph().digest if reviewed else None,
                    static_source_routes_checked=reviewed, runtime_execution_certified=False,
                    examined_shards=len(self.seen), action_counts=dict(self.counts),
                    skipped=dict(self.skipped), missing_runtime_features=MISSING,
                    reconstructed_missing_feature=("flight_and_pending_shot_input_context_from_past_raw_inputs"
                        if self.label_mode == "shot_control_v4" else "only_flight_control_intent_and_age_from_past_raw_inputs" if flight else None),
                    flight_context="past_input_reconstruction_not_agent_request_log" if flight else "missing",
                    flight_supervision=flight, flight_keep_label_stride=4 if flight else None,
                    shot_supervision=self.label_mode == "shot_control_v4",
                    shot_label_basis="native_sequence_branch_or_release_clears_charge_before_branch" if self.label_mode == "shot_control_v4" else None,
                    zero_supervision_actions=[a.value for a in ACTION_ORDER if not self.counts[a.value]],
                    offline_mask="all_85_classes_for_supervised_classification_not_runtime_legality",
                    validation_split="existing_fixed_replay_split", cards="excluded")
