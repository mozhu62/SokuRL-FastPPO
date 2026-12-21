"""连续帧序列采样，GameAction 切换关键帧加权；不按动作类别重排人类行为频率。"""
from collections import OrderedDict
import json
from pathlib import Path
import numpy as np
from soku_iql.bc_core.dataset import read_shard
from soku_iql.bc_core.schema import manifest
from .frame_history import FRAME_HISTORY
from .keyframe_labels import extract_keyframes, IGNORE
from .keyframe_observation import offline_observation


class GraphAlignmentError(ValueError):
    def __init__(self, replay, issues, graph_hash):
        self.report = dict(replay=replay, graph_sha256=graph_hash, unresolved_requests=issues,
            labels_deleted=False, runtime_execution_certified=False)
        super().__init__(f"{replay} 有 {len(issues)} 条请求尚未对齐 Graph；先处理待查记录，禁止带着合同差异继续训练")


def load_replay(path, normalization=None, prepared_labels=None):
    path = Path(path)
    with np.load(path, allow_pickle=False) as source:
        meta = json.loads(str(source["metadata_json"].item()))
        raw = {key: source[key] for key in source.files if key not in ("metadata_json", "rewards")}
    for key, expected in manifest().items():
        if meta.get(key) != expected:
            raise ValueError("原始回放 schema 不匹配：" + key)
    if meta.get("continuous_normalized") is not False:
        raise ValueError("需要原始数值分片，禁止重复归一化")
    if meta.get("capture", {}).get("target_character_id") != 0:
        raise ValueError("只接受明确控制灵梦的真实回放")
    labels = extract_keyframes(raw, meta) if prepared_labels is None else prepared_labels
    if len(labels["targets"]) != len(raw["episode_id"]) or len(labels["keyframes"]) != len(raw["episode_id"]):
        raise ValueError("冻结标签长度与回放不一致")
    data = dict(raw=raw, meta=meta, labels=labels)
    if normalization is not None:
        processed = read_shard(path, True, keep_terminal=True)
        # read_shard 原来的 Joint144 字段仅供旧观察转换器兼容，绝不作为本版监督目标。
        processed.update(episode_id=raw["episode_id"], transition_valid=raw["transition_valid"],
                         terminated=raw["terminated"])
        data["frames"] = offline_observation(processed, normalization)
        n = len(raw["episode_id"])
        starts = np.zeros(n, np.int64)
        for t in range(1, n):
            boundary = (raw["episode_id"][t] != raw["episode_id"][t-1]
                        or not raw["transition_valid"][t-1] or raw["terminated"][t-1])
            starts[t] = t if boundary else starts[t-1]
        data["starts"] = starts
    return data


class KeyframeReplayStore:
    def __init__(self, directory, split_file, normalization, cache_gb=12, audit_report=None):
        self.root = Path(directory).resolve()
        self.split = json.loads(Path(split_file).read_text(encoding="utf-8"))
        train, validation = set(self.split["train"]), set(self.split["validation"])
        identity = lambda name: Path(name).stem.removesuffix("__mirror")
        if not train or not validation or train & validation or ({identity(n) for n in train} & {identity(n) for n in validation}):
            raise ValueError("训练/验证为空，或原回放与镜像跨集合")
        self.normalization = normalization
        from soku_ppo.action_level.graph import ActionGraph
        self.graph = ActionGraph()
        from .keyframe_label_cache import AuditedLabelCache
        self.label_cache = AuditedLabelCache(audit_report, self.graph.digest) if audit_report else None
        self.cache, self.bytes, self.budget = OrderedDict(), 0, int(cache_gb * 1024**3)
        self.seen = {}

    def get(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("回放路径超出数据目录")
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name][0]
        data = load_replay(path, self.normalization, self.label_cache.get(name) if self.label_cache else None)
        from .keyframe_audit import inspect_graph
        from .keyframe_flight_coverage import coverage_issues
        issues = []
        if not self.label_cache:
            issues, _ = coverage_issues(data)
        for event in data["labels"].get("events", ()):
            if event.get("alignment") == "EXECUTOR_SERIALIZATION_UNREPRESENTABLE":
                issues.append(dict(event, graph=dict(relation="EXECUTOR_TIMING_CONTRACT_UNREPRESENTABLE")))
                continue
            if event["status"] not in ("LABELED_NATIVE_TRANSITION", "LABELED_CONTINUOUS_CONTROL"):
                continue
            relation = inspect_graph(event, data["raw"], self.graph)
            if relation["relation"] != "STATIC_CANDIDATE_RUNTIME_UNKNOWN":
                issues.append(dict(event, graph=relation))
        if issues:
            # 不能一边声称模仿完整人类轨迹，一边静默丢掉与当前控制合同不一致的请求。
            raise GraphAlignmentError(name, issues, self.graph.digest)
        arrays = [*data["frames"].values(), data["starts"], data["labels"]["targets"], data["labels"]["keyframes"]]
        size = sum(a.nbytes for a in arrays)
        # 原始分片仅用于标注和审计，训练缓存保留紧凑帧数组，不展开重叠窗口。
        data.pop("raw")
        self.seen[name] = data["labels"]["stats"]
        while self.cache and self.bytes + size > self.budget:
            _, (_, used) = self.cache.popitem(last=False)
            self.bytes -= used
        if size <= self.budget:
            self.cache[name] = data, size
            self.bytes += size
        return data

    def sample(self, rng, batch_size, sequence_length=32, split="train", keyframe_weight=32):
        if batch_size < 1 or sequence_length < 1 or keyframe_weight < 1:
            raise ValueError("批大小、监督长度、关键帧权重必须为正")
        names = self.split[split]
        result, targets, weights, keyframes, masks = {}, [], [], [], []
        total = FRAME_HISTORY - 1 + sequence_length
        selected = rng.choice(names, size=min(4, batch_size), replace=True)
        for row in range(batch_size):
            data = self.get(str(selected[row % len(selected)]))
            label = data["labels"]
            usable = np.flatnonzero(label["targets"] != IGNORE)
            if not len(usable):
                raise ValueError("回放没有可用动作监督：" + str(selected[row % len(selected)]))
            # 监督段从自然帧位置抽样，不按类别人为提高射击或 KEEP 的比例。
            q = int(rng.integers(len(data["starts"])))
            if not np.any(label["targets"][q:q+sequence_length] != IGNORE):
                q = int(rng.choice(usable))
            indices = q + np.arange(-(FRAME_HISTORY-1), sequence_length)
            safe = np.clip(indices, 0, len(data["starts"])-1)
            valid = (indices >= data["starts"][q]) & (indices < len(data["starts"])) & (data["starts"][safe] == data["starts"][q])
            masks.append(valid)
            for key, values in data["frames"].items():
                values = values[safe].copy()
                values[~valid] = 0
                result.setdefault(key, []).append(values)
            target = label["targets"][safe].copy()
            active = valid.copy()
            active[:FRAME_HISTORY-1] = False
            target[~active] = IGNORE
            changed = label["keyframes"][safe] & active & (target != IGNORE)
            targets.append(target)
            keyframes.append(changed)
            weights.append(np.where(target == IGNORE, 0., np.where(changed, keyframe_weight, 1.)).astype(np.float32))
        return (dict({key: np.stack(value) for key, value in result.items()}, frame_valid=np.stack(masks)),
                np.stack(targets), np.stack(weights), np.stack(keyframes))
