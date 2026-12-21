"""按游戏比分持久化胜负；训练中途接入的对局不混入完整对局胜率。"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import uuid
from soku_ppo.action_level.mask_constraints import MASK_RULE_VERSION


def revision_manifest(output, config, graph_hash):
    root = Path(__file__).resolve().parents[1]
    workspace = root.parent.parent
    sources = {}
    for label,directory in (("soku_ppo",root),("soku_iql",workspace/"soku_iql/soku_iql"),
                            ("soku_ai",workspace/"soku_ai/soku_ai")):
        for path in sorted(directory.rglob("*.py")):
            sources[label+"/"+str(path.relative_to(directory))] = hashlib.sha256(path.read_bytes()).hexdigest()
    # 原生控制/回读和嵌套规则也会改变采样语义，不能只追踪顶层Python后复用旧批次。
    bridge = root.parent/"bridge"
    for suffix in ("*.cpp","*.hpp","*.inc"):
        for path in sorted(bridge.glob(suffix)):
            sources[str(path.relative_to(root.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
    for directory in (workspace/"tools/soku-data-monitor/dll",workspace/"tools/soku-data-monitor/common",
                      workspace/"tools/SokuLib-dev/src"):
        for suffix in ("*.cpp","*.hpp","*.h"):
            for path in sorted(directory.rglob(suffix)):
                sources[str(path.relative_to(workspace))] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (bridge/"CMakeLists.txt",workspace/"tools/soku-data-monitor/CMakeLists.txt"):
        if path.exists():
            sources[str(path.relative_to(workspace))] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(sources=sources, config=config, graph_hash=graph_hash,
                    reward_semantics="native_terminal_v2", mask_rules=MASK_RULE_VERSION,
                    producer_source_semantics="runtime_packages_bridge_monitor_sdk_v3")
    revision = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(output) / "versions"
    path.mkdir(exist_ok=True)
    (path / f"{revision}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return revision


class OutcomeRecorder:
    def __init__(self, output, env, revision, opponent_mode):
        self.file = (Path(output) / "match_history.jsonl").open("a", encoding="utf-8", buffering=1)
        self.context = dict(env=env, revision=revision, session=uuid.uuid4().hex,
                            opponent_mode=opponent_mode, cpu_difficulty=None)
        self.update = 0
        self.match = None
        self.round = None
        self.index = 0

    def emit(self, kind, data):
        row = dict(self.context, **data, type=kind, time=time.time(), schema=1,
                   model_update_end=self.update, source="native_game_state")
        self.file.write(json.dumps(row, ensure_ascii=False) + "\n")

    def begin(self, states):
        s, other = states
        if self.match is None:
            self.index += 1
            complete = s.hp == other.hp == 10000 and s.score == other.score == 0 and s.round == 0 and s.frame <= 10
            self.match = dict(match_id=f"{self.context['session']}:{self.index}",
                started_at=time.time(), model_update_start=self.update, complete=complete,
                opponent_character=other.character, character=s.character, battle_mode=s.battle_mode,
                damage_dealt=0, damage_received=0, observed_frames=0, reward=0.,
                terminal_samples=0, gaps=0, rounds=0, start_score=[s.score, other.score])
        if self.round is None:
            self.round = dict(model_update_start=self.update, source_round=s.round,
                              start_hp=[s.hp, other.hp], start_score=[s.score, other.score])

    def gap(self):
        if self.match is not None:
            self.match["gaps"] += 1

    def observe(self, previous, states, adjacent, reward):
        if self.match is None:
            return
        if adjacent:
            self.match["observed_frames"] += 1
            self.match["damage_dealt"] += max(0, previous[0].opponent_hp - states[0].opponent_hp)
            self.match["damage_received"] += max(0, previous[0].hp - states[0].hp)
        self.match["reward"] += reward

    def end_round(self, states, winner, terminal_sample):
        if self.match is None:
            return
        self.match["rounds"] += 1
        self.match["terminal_samples"] += int(terminal_sample)
        self.emit("round_end", dict(self.round or {}, match_id=self.match["match_id"],
            outcome="win" if winner > 0 else "loss" if winner < 0 else "unknown",
            final_hp=[s.hp for s in states], final_score=[s.score for s in states],
            terminal_sample=terminal_sample))
        self.round = None

    def end_match(self, states):
        if self.match is None:
            return
        a, b = states
        # 血量只能确定一小局；整场胜负必须以游戏最终比分为准。
        outcome = "win" if a.score >= 2 and a.score > b.score else "loss" if b.score >= 2 and b.score > a.score else "unknown"
        self.emit("match_end", dict(self.match, outcome=outcome, final_score=[a.score, b.score],
                                    final_hp=[a.hp, b.hp], duration_seconds=time.time()-self.match["started_at"]))
        self.match = self.round = None

    def interrupt(self):
        if self.match is not None:
            self.emit("match_interrupted", dict(self.match, outcome="unknown", complete=False))
        self.match = self.round = None

    def close(self):
        self.interrupt()
        self.file.close()


class OutcomeHistory:
    """前端增量读完整行，避免每两秒扫描全部历史。"""
    def __init__(self, output):
        self.path = Path(output) / "match_history.jsonl"
        self.offset = 0
        self.rows = []

    def snapshot(self, window="all"):
        if self.path.exists():
            if self.path.stat().st_size < self.offset:
                self.offset, self.rows = 0, []
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                while True:
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break
                    self.offset = stream.tell()
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("type") in ("match_end", "match_interrupted"):
                        self.rows.append(row)
        rows = [r for r in self.rows if window == "all" or f"env{r['env']}" == window]
        valid = [r for r in rows if r.get("complete") and r.get("outcome") in ("win", "loss")]
        groups = defaultdict(list)
        for row in valid:
            key = (row["revision"], row["model_update_start"], row["model_update_end"],
                   row["env"], row["opponent_mode"], row["opponent_character"])
            groups[key].append(row)
        versions = [dict(revision=k[0], update_start=k[1], update_end=k[2], env=k[3],
            opponent_mode=k[4], opponent_character=k[5], matches=len(v),
            wins=sum(r["outcome"] == "win" for r in v),
            damage_dealt=sum(r["damage_dealt"] for r in v),
            damage_received=sum(r["damage_received"] for r in v)) for k, v in groups.items()]
        curve = []
        for i, row in enumerate(valid):
            recent = valid[max(0, i-19):i+1]
            curve.append(dict(index=i+1, time=row["time"], update=row["model_update_start"],
                              rate=sum(r["outcome"] == "win" for r in recent)/len(recent), count=len(recent)))
        return dict(matches=len(valid), wins=sum(r["outcome"] == "win" for r in valid),
                    excluded=len(rows)-len(valid), recent=rows[-30:][::-1],
                    versions=versions[-100:][::-1], curve=curve[-500:],
                    note="训练探索胜率；CPU 难度未回读。旧日志没有正式胜负记录，不补造历史胜率。")
