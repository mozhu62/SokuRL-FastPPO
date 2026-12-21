from __future__ import annotations

from collections import Counter, deque

from .suika_rules import observed_skill, RULE_VERSION
from .move_catalog import move_label


COLLISIONS = {1: "hit", 2: "blocked", 7: "armored"}


class DamageSources:
    """事件来源只作证据和可视化，不把HP奖励挪时刻或重复加到出招决策。"""

    def __init__(self) -> None:
        self.key = None
        self.attacks = {}
        self.last_attack = [0, 0]
        self.last_spawns = set()
        self.counts = Counter()
        self.recent = deque(maxlen=30)

    def reset(self) -> None:
        self.attacks.clear()
        self.last_attack = [0, 0]
        self.last_spawns.clear()

    @staticmethod
    def decision_id(payload, pending) -> str | None:
        return f"{int(payload.gameProcessId)}:{pending.start_serial}" if pending is not None else None

    def observe(self, previous, payload, pending=None) -> tuple[list[dict], list[dict]]:
        key = (int(payload.gameProcessId), int(payload.currentRound))
        if (previous is not None and payload.inBattle and previous.inBattle and
                (int(previous.gameProcessId), int(previous.currentRound)) == key and
                int(previous.battleFrame) == int(payload.battleFrame)):
            return [], []
        consecutive = (previous is not None and previous.inBattle and payload.inBattle and
                       int(previous.gameProcessId) == key[0] and int(previous.currentRound) == key[1] and
                       int(payload.battleFrame) == int(previous.battleFrame) + 1)
        if self.key != key or not consecutive:
            self.reset()
        self.key = key
        evidence = getattr(payload, "combat", None)
        available = evidence is not None and bool(evidence.available)
        previous_evidence = getattr(previous, "combat", None)
        evidence_continuous = consecutive and available and previous_evidence is not None and previous_evidence.available
        events, damage = [], []
        frame = int(payload.battleFrame)
        sides = (payload.left, payload.right)
        if available:
            for side, player in enumerate(evidence.players):
                token = int(player.attackInstance)
                if token and token != self.last_attack[side]:
                    action = int(player.action)
                    skill = observed_skill(action) if side == 0 else None
                    execution = pending.execution if side == 0 and pending is not None else None
                    bound = bool(evidence_continuous and execution is not None and
                                 execution.index >= len(execution.phases) - 2 and
                                 action in execution.expected_actions and
                                 frame >= int(pending.start_frame) and
                                 int(player.attackStartedFrame) == frame)
                    record = {"attack_instance": token, "side": side, "frame": frame,
                              "action_id": action, "move": skill.name if skill else
                              f"灵梦招式 {action}" if side == 1 and action >= 500 else move_label(action),
                              "decision_id": self.decision_id(payload, pending) if bound else None,
                              "command_id": pending.raw_action if bound else None,
                              "decision_link": "command_action_match" if bound else "unknown"}
                    self.attacks[token] = record
                    events.append(dict(record, event="attack_started", rule_version=RULE_VERSION))
                self.last_attack[side] = token
            spawns = set()
            for side in range(2):
                for obj in evidence.objects[side][:int(evidence.objectCounts[side])]:
                    spawn = int(obj.spawnId)
                    spawns.add(spawn)
                    if spawn not in self.last_spawns:
                        events.append({"event": "object_observed", "frame": frame, "side": side,
                                       "spawn_id": spawn, "address": int(obj.address),
                                       "parent_spawn_id": int(obj.parentSpawnId),
                                       "attack_instance": int(obj.rootAttackId),
                                       "lineage": {0: "unknown", 1: "spawn_during_attack_inferred",
                                                   2: "parent_object_inherited"}.get(int(obj.lineage), "unknown")})
            self.last_spawns = spawns
            # 仅保留仍可能命中的对象所引用的招式及最近招式，避免长时间训练无限增长。
            alive = set(self.last_attack)
            alive.update(int(obj.rootAttackId) for side in range(2)
                         for obj in evidence.objects[side][:int(evidence.objectCounts[side])])
            self.attacks = {token: value for token, value in self.attacks.items()
                            if token in alive or frame - value["frame"] <= 600}
        if not consecutive:
            return events, damage
        for target in range(2):
            old_player = (previous.left, previous.right)[target]
            hp_loss = max(0, int(old_player.hp) - max(0, int(sides[target].hp)))
            if not hp_loss:
                continue
            candidates = []
            attacker = 1 - target
            if available:
                player = evidence.players[attacker]
                self._candidate(candidates, player, int(player.attackInstance), "player", None)
                for side in range(2):
                    for obj in evidence.objects[side][:int(evidence.objectCounts[side])]:
                        if int(obj.ownerAddress) != int(player.address):
                            continue
                        token = int(obj.rootAttackId) if obj.rootPlayer == obj.ownerAddress else 0
                        self._candidate(candidates, obj, token, "object", int(obj.spawnId))
            linked = [candidate for candidate in candidates if candidate.get("decision_id") is not None]
            # 唯一碰撞候选仍不是逐次结算确认；多个来源同帧命中时不按名义伤害分摊HP。
            truncated = any(int(player.totalObjectCount) > int(player.objectCount) for player in sides)
            complete = evidence_continuous and not truncated
            confidence = ("collision_snapshot_inferred" if len(candidates) == 1 else
                          "ambiguous" if candidates else "unknown") if complete else "unknown"
            record = {"event": "damage_source", "frame": frame, "target_side": target,
                      "hp_before": int(old_player.hp), "hp_after": int(sides[target].hp), "hp_loss": hp_loss,
                      "confidence": confidence, "evidence": "frame_collision_snapshot" if available else "hp_only",
                      "source_decision_id": linked[0]["decision_id"] if complete and len(candidates) == 1 and len(linked) == 1 else None,
                      "reward_decision_id": self.decision_id(payload, pending),
                      "candidates": candidates,
                      "reason": "对象列表截断或前后帧证据不连续，不能排除未观察来源" if not complete else
                                "唯一碰撞候选，未经过伤害结算Hook确认" if len(candidates) == 1 else
                                "同帧多个候选，无法准确分摊伤害" if candidates else "未捕获可关联的碰撞来源"}
            self.counts[confidence] += 1
            self.recent.append(record)
            damage.append(record)
            events.append(record)
        return events, damage

    def _candidate(self, result: list, entity, token: int, kind: str, spawn: int | None) -> None:
        collision = int(entity.collisionType)
        fresh = (collision != int(entity.previousCollisionType) or
                 int(entity.collisionLimit) != int(entity.previousCollisionLimit))
        if collision not in COLLISIONS or not fresh:
            return
        attack = self.attacks.get(token, {})
        result.append({"kind": kind, "address": int(entity.address), "spawn_id": spawn,
                       "attack_instance": token, "action_id": int(entity.action),
                       "collision": COLLISIONS[collision],
                       "parent_spawn_id": int(getattr(entity, "parentSpawnId", 0)),
                       "lineage": int(getattr(entity, "lineage", 0)),
                       "decision_link": attack.get("decision_link", "unknown"),
                       "decision_id": attack.get("decision_id"), "move": attack.get("move"),
                       "command_id": attack.get("command_id"), "attack_start_frame": attack.get("frame")})

    def snapshot(self) -> dict:
        return {"counts": dict(self.counts), "recent": list(self.recent),
                "coverage": "逐帧碰撞候选；未声称覆盖逐次伤害结算"}
