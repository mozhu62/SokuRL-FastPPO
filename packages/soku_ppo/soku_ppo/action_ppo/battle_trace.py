"""轻量事件流：游戏转换、策略决策和执行结果分别记录，不把请求冒充连段。"""
from collections import Counter, deque
import json
import time
import uuid

from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_level.catalog import SPECS
from .chain_evidence import execution_evidence
from .keyframe_events import restarted


ATTACK_KINDS = frozenset(("attack", "skill", "charge", "dash_attack", "followup"))


def decision_context(state, mask, probabilities=None):
    attacks = [a.value for a, legal in zip(ACTION_ORDER, mask)
               if legal and SPECS[a].kind in ATTACK_KINDS]
    cancel = 300 <= state.action < 600 and bool(attacks)
    context = ("ATTACK_CANCEL_AVAILABLE" if cancel else "ATTACK_NO_OFFENSIVE_OPTION"
               if 300 <= state.action < 600 else "DISABLED" if state.disabled else
               "CONTINUOUS_CONTROL" if state.control_action else "NEUTRAL_OR_MOVEMENT")
    return {"wait_context": context, "attack_options": attacks,
            "attack_cancel_available": cancel,
            "collision": state.collision, "opponent_action": state.opponent_action,
            "distance_x": abs(state.opponent_x - state.x),
            "wait_probability": float(probabilities[0]) if probabilities is not None else None}


class BattleTrace:
    def __init__(self, directory):
        self.file = (directory / "live_events.jsonl").open("a", encoding="utf-8", buffering=1)
        self.run_id = uuid.uuid4().hex
        self.sequence = 0
        self.previous = {}
        self.paths = {}
        self.chain_damage = Counter()
        self.last_publish = {}
        self.counts = Counter()
        self.decisions = deque(maxlen=200)
        # 累计链路计数：环境在建样本/闭合样本时各拍一次快照，相减得到决策窗口增量。
        self.ledger = {}
        self.emit("session", schema="battle_trace_v1")

    def emit(self, event_type, **fields):
        self.sequence += 1
        self.file.write(json.dumps({"type": event_type, "time": time.time(), "run_id": self.run_id,
                                   "sequence": self.sequence, **fields}, ensure_ascii=False) + "\n")

    def _bump(self, side, key, amount=1):
        self.ledger.setdefault(side, Counter())[key] += amount

    def counters(self, side):
        """当前累计链路计数；只读快照，调用方自己相减。"""
        return dict(self.ledger.get(side) or {})

    def observe(self, state, executor, side=0):
        executor.shot_outcomes.observe(state)
        for observation in executor.shot_outcomes.drain():
            self.emit(observation.pop("type"), side=side, **observation)
        executor.flight_releases.observe(state)
        for observation in executor.flight_releases.drain():
            self.emit("flight_release_outcome", side=side, **observation)
        old = self.previous.get(side)
        self.previous[side] = state
        if old is not None and (old.pid, old.round, old.frame, old.in_battle) == (
                state.pid, state.round, state.frame, state.in_battle):
            return
        contiguous = (old is not None and (old.pid, old.round) == (state.pid, state.round)
                      and old.in_battle and state.in_battle and state.frame == old.frame + 1)
        # 动画换段会使 actionFrameCount 回零并改变桥接 attackInstance；
        # 同一个 GameAction 内的换段不是收招或重出一招，不能因此断链。
        changed = old is None or old.action != state.action or restarted(
            state.action, state.action_block, state.action_frame, old.action, old.action_frame)
        if not contiguous:
            if old is not None and (old.in_battle or self.paths.get(side)):
                event = "chain_break" if len(self.paths.get(side, [])) > 1 else "control_gap"
                self.emit(event, side=side, token=state.token, reason="控制帧不连续或回合切换",
                          previous_frame=old.frame, path=self.paths.get(side, []))
                if event == "chain_break":
                    self._bump(side, "chain_breaks")
            self.paths[side] = [state.action] if 300 <= state.action < 600 else []
            self.chain_damage[side] = 0
        else:
            dealt = max(0, old.opponent_hp - state.opponent_hp)
            received = max(0, old.hp - state.hp)
            self.chain_damage[side] += dealt
            if dealt or received:
                self.emit("damage", side=side, token=state.token, dealt=dealt, received=received)
                self._bump(side, "damage_dealt", dealt)
                self._bump(side, "damage_received", received)
            if changed:
                # 只连接控制帧连续、由当前请求命中预期目标的攻击转换；自然收招、
                # 落地、受击和漏帧都会断开，避免把连续乱按或对手连段算成我方链。
                expected = executor.record.expected_game_actions if executor.busy and executor.record else ()
                matched = (state.action in expected and executor.trigger_frame is not None
                           and state.frame > executor.trigger_frame and state.action != old.action
                           and executor.record.source_game_action == old.action)
                attack_source = 300 <= old.action < 600
                attack_target = 300 <= state.action < 600
                movement_target = 200 <= state.action <= 214
                if matched and attack_source and (attack_target or movement_target):
                    path = self.paths.get(side) or [old.action]
                    if path[-1] != old.action:
                        path = [old.action]
                    path = [*path, state.action]
                    self.paths[side] = path
                    kind = "ATTACK_CANCEL" if attack_target else "MOVEMENT_CANCEL"
                    self.counts[kind] += 1
                    self._bump(side, "attack_cancels" if attack_target else "movement_cancels")
                    # 路径长度即这次决策多接了几段；按增量累计，便于窗口相减。
                    self._bump(side, "cancel_edges", len(path)-1)
                    self.counts["max_chain_edges"] = max(self.counts["max_chain_edges"], len(path) - 1)
                    self.emit("cancel", side=side, token=state.token, kind=kind, path=path,
                              source=old.action, source_action_frame=old.action_frame,
                              target=state.action, requested=executor.action.value,
                              request_token=executor.record.source_token, contact=old.collision,
                              damage_during_chain=self.chain_damage[side],
                              evidence="CONTIGUOUS_EXPECTED_GAME_TRANSITION")
                else:
                    if len(self.paths.get(side, [])) > 1:
                        self._bump(side, "chain_breaks")
                        reason = ("进入受击或倒地" if state.hitstun else "进入防御硬直"
                                  if state.blockstun else "源动作结束回到地面中立"
                                  if state.action in range(6) else "落地" if state.action == 10
                                  else "离开连续取消路径")
                        self.emit("chain_break", side=side, token=state.token,
                                  reason=reason, source=old.action, target=state.action, path=self.paths[side])
                    self.paths[side] = [state.action] if attack_target else []
                    self.chain_damage[side] = 0
        now = time.monotonic()
        keys_changed = old is None or old.keys != state.keys
        if changed or keys_changed or now - self.last_publish.get(side, 0) >= .1:
            self.last_publish[side] = now
            self.emit("state", side=side, token=state.token, game_action=state.action,
                      action_frame=state.action_frame, action_block=state.action_block,
                      opponent_action=state.opponent_action,
                      hp=state.hp, opponent_hp=state.opponent_hp,
                      executor_status=executor.status.value,
                      requested=executor.action.value if executor.busy else None,
                      keys=state.keys, cancellable=state.cancellable,
                      high_jump_cancellable=state.high_jump_cancellable,
                      path=self.paths.get(side, []))

    def decision(self, row):
        compact = {k: v for k, v in row.items() if k not in ("probabilities", "mask", "time")}
        self.decisions.append(compact)
        self.emit("decision", **compact, legal_count=sum(row["mask"]))

    def result(self, row):
        self.emit("result", side=row["side"], token=row["source_token"],
                  requested=row["requested_agent_action"], source=row["source_game_action"],
                  expected=row["expected_game_actions"], actual=row["actual_game_action"],
                  result=row["result"], reason=row["failure_reason"],
                  command_recognized=row["command_recognized"],
                  frames_to_transition=row["frames_to_transition"],
                  input_facing=row.get("input_facing"),
                  input_orientation_basis=row.get("input_orientation_basis"),
                  evidence=execution_evidence(row), verification_basis=row["verification_basis"])

    def snapshot(self):
        rows = list(self.decisions)
        opportunities = [r for r in rows if r.get("attack_cancel_available")]
        return {"counts": dict(self.counts), "recent_decisions": len(rows),
                "recent_wait": sum(r["action"] == "WAIT" for r in rows),
                "recent_attack_cancel_opportunities": len(opportunities),
                "recent_wait_with_attack_cancel": sum(r["action"] == "WAIT" for r in opportunities)}

    def close(self):
        self.emit("session_end")
        self.file.close()
