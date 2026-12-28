"""训练评估、独立盲测共用的对称 BO3 统计。子进程可直接导入。"""
from __future__ import annotations

from collections import Counter, defaultdict
from .combat_diagnostics import CombatDiagnostics, merge_counts, summary


class Behavior:
    """统计物理帧实际发出的输入，长按计入持续帧数，不把输入帧当成独立决策。"""

    def __init__(self):
        self.frames = self.quiet = self.longest = self.streak = 0
        self.sides = [Counter(), Counter()]
        self.combat = CombatDiagnostics()

    def step(self, obs, commands, out):
        self.combat.step(obs, out)
        if not obs[0].active_battle:
            self.streak = 0
            return
        self.frames += 1
        if any(e.dealt for e in out.events):
            self.streak = 0
        else:
            self.quiet += 1
            self.streak += 1
            self.longest = max(self.longest, self.streak)
        for side, (dx, dy, buttons) in enumerate(commands):
            ob = obs[side]
            counts = self.sides[side]
            x = getattr(ob, "world_x", None)
            if x is not None:
                counts["position_frames"] += 1
                counts["corner_frames"] += int(x <= 80 or x >= 1200)
            counts[f"dir_{int(dx) * (1 if ob.face >= 0 else -1)}_{int(dy)}"] += 1
            counts[f"buttons_{int(buttons)}"] += 1
            counts["ko"] += int(ob.hp > 0 >= out.obs[side].hp)

    def export(self):
        return dict(active_frames=self.frames, no_damage_frames=self.quiet,
                    longest_no_damage=self.longest, sides=list(map(dict, self.sides)), combat=self.combat.export())


class PairedResults:
    def __init__(self, scheduled, retries):
        self.scheduled = scheduled
        self.retries = retries
        self.attempts = []
        self.valid = defaultdict(dict)

    def finish(self, job, reply=None, error=None):
        """返回是否需要原卡组、原座位重赛。调用者负责串行提交。"""
        rep = reply or {}
        side = int(job["cand_side"])
        a, b = int(rep.get("p1_wins", 0)), int(rep.get("p2_wins", 0))
        truncated = bool(rep.get("truncated", False))
        legal = max(a, b) == 2 and 0 <= min(a, b) < 2
        voided = bool(error or rep.get("voided") or (not truncated and not legal))
        hp = rep.get("hp_dealt", (0, 0))
        row = dict(pair=job["pair"], cand_side=side, attempt=job["retries"] + 1,
                   truncated=truncated, voided=voided, terminated=legal and not (truncated or voided),
                   rounds=[a, b], frames=int(rep.get("frames", 0)), behavior=rep.get("behavior", {}),
                   hp_diff=int(hp[side] - hp[1-side]))
        if error:
            row["error"] = str(error)[:300]
        self.attempts.append(row)
        if not row["terminated"]:
            job["retries"] += 1
            return job["retries"] <= self.retries
        row["won"] = row["rounds"][side] == 2
        self.valid[job["pair"]][side] = row
        return False

    def summary(self):
        # 单边完赛只保留在审计记录中，分母和矩阵只接受完整的换边配对。
        valid = [pair[i] for pair in self.valid.values() if len(pair) == 2 for i in (0, 1)]
        n = len(valid)
        wins = sum(r["won"] for r in valid)
        cr = sum(r["rounds"][r["cand_side"]] for r in valid)
        op = sum(r["rounds"][1-r["cand_side"]] for r in valid)
        trunc = sum(r["truncated"] for r in self.attempts)
        sides = [Counter(), Counter()]
        combat = [{}, {}]
        stats = Counter()
        for row in self.attempts:
            b = row["behavior"]
            if not b:
                continue
            for name in ("active_frames", "no_damage_frames"):
                stats[name] += b[name]
            stats["longest_no_damage"] = max(stats["longest_no_damage"], b["longest_no_damage"])
            for i in range(2):
                sides[i].update(b["sides"][i ^ row["cand_side"]])
                if "combat" in b:
                    merge_counts(combat[i], b["combat"][i ^ row["cand_side"]])
        return dict(matches=n, scheduled=self.scheduled, attempts=len(self.attempts),
                    truncated=trunc, trunc_rate=round(trunc / max(1, len(self.attempts)), 5),
                    voided=sum(r["voided"] for r in self.attempts),
                    incomplete_pairs=(self.scheduled-n)//2, wins=wins, losses=n-wins,
                    sym_win_rate=round(wins/max(1, n), 4),
                    p1_win_rate=sum(r["won"] for r in valid[::2])/max(1, n//2),
                    p2_win_rate=sum(r["won"] for r in valid[1::2])/max(1, n//2),
                    round_score=f"{cr}:{op}",
                    mean_hp_diff=round(sum(r["hp_diff"] for r in valid)/max(1, n), 1),
                    total_frames=sum(r["frames"] for r in valid),
                    attempted_frames=sum(r["frames"] for r in self.attempts),
                    behavior={**stats, "candidate": dict(sides[0]), "opponent": dict(sides[1]),
                              "combat": {"candidate": summary(combat[0]), "opponent": summary(combat[1])}},
                    outcomes=[{k:v for k,v in r.items() if k != "behavior"} for r in self.attempts])
