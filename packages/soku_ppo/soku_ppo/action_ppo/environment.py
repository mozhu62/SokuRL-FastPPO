from dataclasses import asdict, replace
import time
from soku_ppo.action_level.actions import ACTION_ORDER, RawKeyState
from soku_ppo.action_level.gate import DecisionGate, FreeActionMask, free_availability
from soku_ppo.action_level.resolver import LegalActionResolver
from .observation import ActionHistory
from .buffered_executor import BufferedActionExecutor
from .timeline import observed_frames
from .chain import window as chain_window


class DecisionEnvironment:
    """逐帧观测双方；只有本地策略控制的角色才执行 Gate、Mask 和 Executor。"""
    def __init__(self, session, actor, opponent, graph, audit, diagnostics, config, outcomes=None,
                 decision_mode="free"):
        self.outcomes = outcomes
        self.session, self.actor, self.opponent = session, actor, opponent
        # free：模型自由输出任意动作，执行器尽力执行；graph：沿用图/运行期规则裁剪动作。
        self.decision_mode = "graph" if str(decision_mode).strip().lower() == "graph" else "free"
        self.resolver = LegalActionResolver(graph)
        self.gate = DecisionGate(self.resolver, free_selection=self.decision_mode == "free")
        self.audit, self.metrics, self.config = audit, diagnostics, config
        self.executors = [BufferedActionExecutor(), BufferedActionExecutor()]
        self.record_written = [True, True]
        self.availability = [None, None]
        self.history = actor.new_history() if hasattr(actor, "new_history") else ActionHistory()
        self.previous = None
        self.pending = None
        self.closed_for_audit = None
        self.round_active = False
        self.started_from_round_start = False
        self.completed_rounds = self.completed_matches = 0
        self.full_matches = 0
        self.full_match_active = False
        self.match_end_seen = False
        self.last_states = None
        self.current_raws = [RawKeyState(), RawKeyState()]

    def _audit(self, side):
        if not self.record_written[side] and not self.executors[side].busy:
            if side == 0:
                row = self.pending if self.pending is not None else self.closed_for_audit
                if row is not None:
                    self._record_execution(row)
            self.audit.write(self.executors[side], side, self.availability[side])
            self.record_written[side] = True

    def _record_execution(self, row):
        record = self.executors[0].record
        if record is None or row.get("request_token") != record.source_token:
            return
        # 执行证据随训练样本保存，但不修改策略、奖励或训练权重。
        row["execution"] = dict(result=record.result, actual_game_action=record.actual_game_action,
            expected_game_actions=record.expected_game_actions, game_action_matched=record.game_action_matched,
            game_action_transitioned=record.game_action_transitioned,
            accepted_action_serial=record.accepted_action_serial, verification_basis=record.verification_basis,
            native_evidence_complete=record.native_evidence_complete, failure_reason=record.failure_reason,
            buffer_phase=record.native_buffer_phase, buffer_basis=record.native_buffer_basis,
            native_dispatch_calls=record.native_dispatch.get("completed_calls", 0),
            native_dispatch_basis=record.native_dispatch.get("basis", "NO_COMPLETE_NATIVE_INPUT_CALL"))

    def _flush_raws(self):
        started = time.perf_counter()
        self.session.send(self.current_raws)
        self.metrics.performance.timing("raw_phase_flush", time.perf_counter()-started)

    def abandon(self, states, reason, clear_history=True):
        if self.pending is not None:
            self.metrics.dropped_transitions += 1
        self.pending = None
        for i, executor in enumerate(self.executors):
            if executor.busy:
                executor._complete(type(executor.status).INTERRUPTED, reason, states[i])
            self._audit(i)
            executor.flight_releases.cancel(states[i], reason)
            for observation in executor.flight_releases.drain():
                self.audit.trace.emit("flight_release_outcome", side=i, **observation)
            executor.shot_outcomes.cancel(states[i], reason)
            for observation in executor.shot_outcomes.drain():
                self.audit.trace.emit(observation.pop("type"), side=i, **observation)
        self.executors = [BufferedActionExecutor(), BufferedActionExecutor()]
        self.current_raws = [RawKeyState(), RawKeyState()]
        if clear_history:
            self.history = self.actor.new_history() if hasattr(self.actor, "new_history") else ActionHistory()

    def _close(self, state, next_observation, terminal, next_value=None):
        if self.pending is None:
            return None
        row = self.pending
        self._record_execution(row)
        row["delta_frames"] = state.frame - row.pop("start_frame")
        # 决策链：本窗口内被 native 回读确认的取消/断链/伤害，随样本一起进 PPO。
        chain_start = row.pop("chain_start", None)
        if chain_start is not None:
            row["chain"] = chain_window(chain_start, self.audit.trace.counters(0))
            row["reward"] += self.config.get("cancel_reward", 0.)*(
                row["chain"]["attack_cancels"]+row["chain"]["movement_cancels"])
            row["reward"] -= self.config.get("chain_break_penalty", 0.)*row["chain"]["chain_breaks"]
        if terminal:
            row["next_value"] = 0.
        else:
            if next_value is None:
                raise ValueError("非终局轨迹必须使用本次策略推理同时返回的 value")
            row["next_value"] = next_value
        row["next_obs"] = next_observation
        row["mask"] = row["obs"]["mask"]
        row.update(terminated=terminal, boundary=terminal)
        self.pending = None
        if row["delta_frames"] <= 0:
            self.metrics.dropped_transitions += 1
            return None
        self.metrics.elapsed_frames += row["delta_frames"]
        self.metrics.intervals += 1
        # 终局先闭合奖励再结束执行事务，保留这一条引用以补上同帧最终执行结果。
        self.closed_for_audit = row
        return row

    def tick(self, timeout=5):
        started = time.perf_counter()
        try:
            return self._tick(timeout)
        finally:
            self.metrics.performance.timing("sample_cycle", time.perf_counter() - started)

    def _tick(self, timeout):
        started = time.perf_counter()
        states = self.session.next_states(timeout=timeout)
        self.metrics.performance.timing("state_wait", time.perf_counter() - started)
        self.metrics.performance.observe(states[0])
        self.last_states = states
        result, ended, cut = None, False, False
        for observed, payload, control in observed_frames(self.session, states, self.previous):
            row, terminal, boundary = self._advance_frame(observed, payload, control)
            if row is not None:
                # 历史帧只会闭合已有请求的终局；新请求只在末帧创建。
                if result is not None:
                    raise RuntimeError("一次帧回补意外产生多个决策样本")
                result = row
            ended |= terminal
            cut |= boundary
        self.metrics.frame_delivery["side_channel_waits"] = self.session.sync_waits
        self.metrics.frame_delivery["side_channel_releases"] = self.session.sync_releases
        return result, ended, cut

    def _advance_frame(self, states, payload, control):
        s = states[0]
        previous = self.previous
        if (previous and s.in_battle and previous[0].in_battle and
                (s.pid, s.round, s.frame) == (previous[0].pid, previous[0].round, previous[0].frame)):
            # DLL 重发快照或游戏暂停不构成新决策步，不能用 serial 的变化伪造游戏帧。
            if control:
                self.session.send(self.current_raws)
            self.previous = states
            return None, False, False
        if not control and s.in_battle:
            self.metrics.frame_delivery["replayed_frames"] += 1
        if s.in_battle:
            self.metrics.frame_delivery["observed_frames"] += 1
        for side, executor in enumerate(self.executors):
            if side == 0 or self.opponent is not None:
                self.audit.trace.observe(states[side], executor, side)
        contiguous = previous is not None and (s.pid, s.round) == (previous[0].pid, previous[0].round) and s.frame == previous[0].frame + 1
        # KO 当帧可能同时重置 round/frame；先识别真实终局，再处理时间轴中断。
        terminal = bool(self.round_active and previous and s.pid == previous[0].pid and s.scene == 5
                        and (s.hp <= 0 or s.opponent_hp <= 0 or
                             s.score > previous[0].score or states[1].score > previous[1].score))
        reset_terminal = bool(terminal and previous[0].in_battle
                              and s.serial == previous[0].serial + 1
                              and (s.round != previous[0].round or s.frame <= previous[0].frame))
        reward_adjacent = contiguous or reset_terminal
        reward_state = replace(s, frame=previous[0].frame + 1) if reset_terminal else s
        cut = False
        if previous and not reward_adjacent and self.round_active:
            same_timeline = (s.pid, s.round) == (previous[0].pid, previous[0].round) and s.frame > previous[0].frame
            if same_timeline:
                missing = s.frame - previous[0].frame - 1
                self.metrics.frame_delivery["missing_frames"] += missing
                self.metrics.frame_delivery["unrecoverable_gaps"] += 1
                reason = f"帧队列无法补齐：缺少 {missing} 帧（{previous[0].frame}→{s.frame}）；本段训练样本丢弃"
            else:
                self.metrics.frame_delivery["timeline_changes"] += 1
                reason = "进程/回合/时间轴改变；未完成的训练样本丢弃"
            if self.outcomes:
                self.outcomes.gap()
            self.abandon(states, reason, clear_history=not same_timeline)
            cut = True
        row = None
        reward = 0.
        winner = 0
        if terminal:
            winner = int(s.opponent_hp <= 0) - int(s.hp <= 0)
            if not winner:
                winner = int(s.score > previous[0].score) - int(states[1].score > previous[1].score)
        if self.round_active and reward_adjacent:
            reward = (max(0, previous[0].opponent_hp - s.opponent_hp) * self.config["damage_reward"]
                      - max(0, previous[0].hp - s.hp) * self.config["damage_penalty"])
            if terminal:
                reward += winner * self.config["round_reward"]
            if self.pending is not None:
                offset = max(0, reward_state.frame - self.pending["start_frame"] - 1)
                self.pending["reward"] += self.config["gamma"] ** offset * reward
                self.pending["damage_dealt"] += max(0, previous[0].opponent_hp-s.opponent_hp)
                self.pending["damage_received"] += max(0, previous[0].hp-s.hp)
                self.pending["round_outcome"] = winner if terminal else self.pending["round_outcome"]
        if self.outcomes and self.round_active:
            self.outcomes.observe(previous, states, reward_adjacent, reward)
        if terminal:
            row = self._close(reward_state, None, True)
            self.completed_rounds += 1
            self.metrics.frame_delivery["terminal_events"] += 1
            self.metrics.frame_delivery["terminal_samples"] += int(row is not None)
            if self.outcomes:
                self.outcomes.end_round(states, winner, row is not None)
            self.round_active = False
            self.abandon(states, "本回合结束")
        if s.scene == 5 and s.match_state in (6, 7) and not self.match_end_seen:
            if self.outcomes:
                self.outcomes.end_match(states)
            self.completed_matches += 1
            self.full_matches += int(self.full_match_active)
            self.full_match_active = False
            self.match_end_seen = True
        if not s.in_battle or s.hp <= 0 or s.opponent_hp <= 0:
            if s.scene != 5:
                if self.outcomes:
                    self.outcomes.interrupt()
                self.round_active = False
            if self.pending is not None:
                self.abandon(states, "非正常战斗场景变化")
                cut = True
            if control:
                self.session.release()
                self.session.menu_tick()
            self.previous = states
            return row, terminal, cut
        if not self.round_active:
            self.abandon(states, "新回合重置")
            self.round_active = True
            if self.outcomes:
                self.outcomes.begin(states)
            self.started_from_round_start = s.hp == 10000 and s.opponent_hp == 10000
            if self.match_end_seen or (s.score == 0 and states[1].score == 0 and self.started_from_round_start):
                self.full_match_active = self.started_from_round_start
            self.match_end_seen = False
        if control:
            self.session.menu_tick()
        states = tuple(executor.decorate_state(state) for executor, state in zip(self.executors, states))
        started = time.perf_counter()
        self.history.push(states, payload)
        self.metrics.performance.timing("observation_capture", time.perf_counter() - started)
        self.metrics.observation = self.history.summary()
        for side, state in enumerate(states):
            self.metrics.graze_frames[side] += int(bool(state.flags_valid and state.flags & (1 << 10)))
        # combo 字段来自游戏回读，仅作诊断，不参与奖励。
        combo = max(states[0].combo_hits, states[1].combo_hits)
        if combo > 1 and self.metrics.previous_combo <= 1:
            self.metrics.combo_count += 1
        if previous and combo > 1:
            self.metrics.combo_damage += sum(max(0, a.combo_damage - b.combo_damage) for a, b in zip(states, previous))
        self.metrics.previous_combo = combo
        for side, executor in enumerate(self.executors):
            if ((side == 0 or self.opponent is not None) and executor.busy
                    and executor.awaiting_activation and executor._pending is None):
                reason = self.resolver.update_executor_permission(executor, states[side])
                if reason:
                    executor.interrupt(reason)
        if not control:
            for side, executor in enumerate(self.executors):
                if side == 0 or self.opponent is not None:
                    executor.observe_buffered(states[side])
                    self.current_raws[side] = executor.output
                    self._audit(side)
            self.previous = states
            return row, terminal, cut
        # 先投递本帧的输入/松键，再做审计、Mask和推理，避免日志或TCN延长真实按住时间。
        # 历史帧仍只回读；同一真实快照的重复发送不会推进DLL里的游戏帧计数。
        for side, executor in enumerate(self.executors):
            if side == 0 or self.opponent is not None:
                self.current_raws[side] = executor.tick(states[side])
        self._flush_raws()
        for side, state in enumerate(states):
            if side == 1 and self.opponent is None:
                continue
            executor = self.executors[side]
            state = executor.decorate_state(state)
            states = tuple(state if i == side else st for i, st in enumerate(states))
            self._audit(side)
            started = time.perf_counter()
            gate_open = self.gate.should_request_action(state, executor)
            if side == 0:
                self.metrics.gate_checks[self.gate.code] += 1
                gate_snapshot = self.gate.snapshot(state)
                previous_gate = self.metrics.last_gate
                if previous_gate is None or previous_gate["code"] != gate_snapshot["code"]:
                    self.audit.trace.emit("decision_gate", allowed=gate_open, **gate_snapshot)
                self.metrics.last_gate = gate_snapshot
            self.metrics.performance.timing("gate_mask", time.perf_counter() - started)
            if not gate_open:
                if side == 0:
                    self.metrics.gated_frames += 1
                    self.metrics.command_frames += int(executor.command_busy)
                continue
            mask = self.gate.mask
            observation = self.history.observation(states, side, mask.values)
            if executor.busy:
                executor.finish_verification(state)
                self.current_raws[side] = executor.output
                self._flush_raws()
                self._audit(side)
                if executor.input_recovery_active(state):
                    self.current_raws[side] = RawKeyState()
                    continue
            policy = self.actor if side == 0 else self.opponent
            started = time.perf_counter()
            index, log_prob, value, entropy = policy.act(observation)
            self.metrics.performance.timing("policy_inference", time.perf_counter() - started)
            for name, elapsed in getattr(policy, "last_inference_timings", {}).items():
                self.metrics.performance.timing(name, elapsed)
            if side == 0:
                cache = getattr(policy, "last_inference_cache", {})
                self.metrics.inference_cache.update(cache)
                self.metrics.inference_cache["calls"] += 1
            if side == 0 and self.pending is not None:
                # Actor/Critic 共享同一次 256 帧编码，避免为 bootstrap 再算一遍完整历史。
                row = self._close(state, observation, False, next_value=value)
            action = ACTION_ORDER[index]
            if not mask.allows(action):
                raise RuntimeError("策略输出越过 ActionMask")
            if isinstance(mask, FreeActionMask):
                self.availability[side] = asdict(free_availability(action))
                # 只复核被选中的那个动作：量化旧图会在多大比例上否掉模型的自主选择。
                audit_started = time.perf_counter()
                audited = self.resolver.resolve_action(action, state)
                self.metrics.performance.timing("free_choice_audit", time.perf_counter() - audit_started)
                self.metrics.note_free_choice(audited.selectable, audited.reason)
            else:
                self.availability[side] = asdict(mask.availability[index])
            executor.start(action, state, self.resolver.execution_context(action, state))
            reason = self.resolver.update_executor_permission(executor, state)
            if reason:
                executor.interrupt(reason)
            executor.record.source_state.pop("pattern_locks", None)
            self.record_written[side] = False
            self.current_raws[side] = executor.tick(state)
            self._flush_raws()
            if side == 0:
                self.pending = dict(obs=observation, action=index, log_prob=log_prob, value=value,
                    reward=0., start_frame=state.frame, source_action=state.action, source_frame=state.action_frame,
                    damage_dealt=0, damage_received=0, round_outcome=0, request_token=state.token,
                    chain_start=self.audit.trace.counters(0))
                self.metrics.decision(state, action, mask.values, entropy, mask.availability)
            self.audit.decision(state, side, action, mask.values, log_prob, entropy, value,
                                getattr(policy, "last_action_probabilities", None))
        self._flush_raws()
        self.previous = states
        return row, terminal, cut
