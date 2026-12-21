"""静态关系、运行时可用性与实测先行窗口分别管理。"""
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from .agent_actions import AgentAction, SCHEMA, MANIFEST_HASH


class AvailabilityStatus(str, Enum):
    ILLEGAL = "ILLEGAL"
    BUFFERABLE = "BUFFERABLE"
    EXECUTABLE = "EXECUTABLE"


@dataclass(frozen=True)
class ActionAvailability:
    action: AgentAction
    status: AvailabilityStatus
    reason: str
    edge_id: str | None = None
    verification: str = "UNKNOWN"
    evidence: str | None = None
    unknown_conditions: tuple[str, ...] = ()

    @property
    def selectable(self):
        return self.status != AvailabilityStatus.ILLEGAL


class ActionGraph:
    def __init__(self, path=None):
        self.path = Path(path) if path else Path(__file__).resolve().parents[2] / "configs/reimu_noncard_graph.json"
        raw = self.path.read_bytes()
        # YAML 1.2 的 JSON 子集让仅安装标准库的诊断环境也能读取。
        self.data = json.loads(raw)
        if self.data["schema"] != "reimu_transition_graph_v1":
            raise ValueError("未知 Action Graph 版本")
        if self.data.get("agent_action_schema") != SCHEMA or self.data.get("manifest_hash") != MANIFEST_HASH:
            raise ValueError("Graph 与稳定 AgentAction ID 合同不匹配；请生成 noncard 图")
        self.digest = hashlib.sha256(raw).hexdigest()
        self.by_source = {}
        self.by_pair = {}
        seen = set()
        for edge in self.data["edges"]:
            if edge["id"] in seen:
                raise ValueError("重复图边：" + edge["id"])
            seen.add(edge["id"])
            AgentAction(edge["target"])
            for reference in edge["source_reference"]:
                if reference not in self.data["sources"]:
                    raise ValueError("图边缺少来源定义：" + reference)
            for source in edge["source_game_actions"]:
                self.by_source.setdefault(source, []).append(edge)
                self.by_pair.setdefault((source, edge["target"]), []).append(edge)

    def candidates(self, state, action):
        return tuple(e for e in (*self.by_pair.get((state.action, action.value), ()), *self.by_pair.get((-1, action.value), ()))
                     if (e["conditions"]["source_charged"] == "ANY"
                          or e["conditions"]["source_charged"] == state.charged))

    def buffer_profile(self, state, edge):
        return self._matching_profile(state, edge, "buffer_profiles")

    def execution_profile(self, state, edge):
        return self._matching_profile(state, edge, "execution_profiles")

    def _matching_profile(self, state, edge, collection):
        for profile in self.data.get(collection, ()):
            if profile["edge_id"] != edge["id"] or profile["status"] != "VERIFIED":
                continue
            if len(profile.get("evidence", ())) < 3 or not state.debug.available:
                continue
            if any((list(current) if isinstance(current, tuple) else current) != value
                   for key, value in profile.get("input_scope", {}).items()
                   for current in (getattr(state.debug, key, None),)):
                continue
            if profile.get("executor_sha256") and profile["executor_sha256"] != executor_fingerprint():
                continue
            matched = True
            for key, value in profile["scope"].items():
                current = getattr(state, key, None)
                if isinstance(current, tuple):
                    current = list(current)
                if current != value:
                    matched = False
                    break
            if matched:
                return profile
        return None


@lru_cache(maxsize=1)
def executor_fingerprint():
    return hashlib.sha256(Path(__file__).with_name("executor.py").read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def default_graph():
    return ActionGraph()
