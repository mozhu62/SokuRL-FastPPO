"""以原 REP 同步采集的完整实时字段核验正式 Resolver，并保留每个未通过请求。"""
from collections import Counter
from dataclasses import replace
import gzip
import json
import hashlib
from pathlib import Path

import numpy as np

from soku_ppo.action_level.actions import ACTION_ORDER, AgentAction
from soku_ppo.action_level.catalog import expected_actions, SPECS
from soku_ppo.action_level.graph import ActionGraph
from soku_ppo.action_level.resolver import LegalActionResolver
from soku_ppo.action_level.gate import DecisionGate
from .json_io import write_json
from .keyframe_data import load_replay
from .offline_flight import flight_contexts
from .offline_shots import charge_contexts
from .runtime_mask_evidence import RuntimeEvidence


def snapshot(state):
    return dict(frame=state.frame, round=state.round, action=state.action, block=state.action_block,
        action_frame=state.action_frame, pose=state.pose, pose_frame=state.pose_frame,
        flags=state.flags, cancellable=state.cancellable, high_jump_cancellable=state.high_jump_cancellable,
        move_lock=state.move_lock, action_lock=state.action_lock, collision=state.collision,
        contact=state.contact, spirit=state.spirit, hitstop=state.hitstop, keys=state.debug.keys,
        weather=state.weather, effective_weather=state.effective_weather,
        max_spirit=state.max_spirit, skill_cancel_count=state.skill_cancel_count,
        opponent_action=state.opponent_action, opponent_flags_valid=state.opponent_flags_valid,
        buffered_keys=state.debug.buffered_keys, buffer_timer=state.debug.buffer_timer,
        command=state.debug.command_combination, movement=state.debug.movement_combination,
        command_buffer=state.debug.command_buffer, untech=state.debug.untech,
        real_limit=state.debug.real_limit, kd_finished=state.debug.kd_finished,
        be_locked=state.debug.be_locked, airborne_mechanics=state.debug.airborne_mechanics,
        skill_cancels_used=state.skill_cancels_used, air_dash_count=state.air_dash_count,
        skills=state.skills, skill_levels=state.skill_levels, charged=state.charged,
        x=state.x, y=state.y, speed_x=state.speed_x, speed_y=state.speed_y,
        ground_height=state.ground_height, gravity_y=state.gravity_y,
        control_action=state.control_action, control_started_frame=state.control_started_frame)


def rule_identity():
    folder = Path(__file__).parent
    sources = [*folder.parent.joinpath('action_level').glob('*.py'),
        *(folder/name for name in ('runtime_mask_evidence.py', 'runtime_mask_audit.py', 'keyframe_labels.py',
          'keyframe_alignment.py', 'keyframe_events.py', 'offline_flight.py', 'offline_shots.py'))]
    sources += [folder/name for name in ('session.py', 'keyframe_phase.py')]
    sources += [folder.parents[1]/'research'/name for name in (
        'native_replay_mask_cases_20261018.asm', 'native_input_boundaries_20261017.asm',
        'native_execution_failures_20261018.asm', 'native_reimu_flight.asm', 'native_mask_relaxation_300.asm',
        'native_buffer_dispatch_20261018.asm', 'native_pending_cancel_branches_20261018.asm')]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def audit_replay(npz, prefix, output, *, mirrored=False, prepared_labels=None):
    data = load_replay(npz, prepared_labels=prepared_labels)
    receipt_path = Path(prefix).parent/'capture.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else {}
    expected_source = data['meta'].get('capture', {}).get('source_sha256')
    if receipt.get('rep_sha256') and expected_source != receipt['rep_sha256']:
        raise ValueError('训练 NPZ 与本次原 REP 的源文件 SHA256 不一致')
    raw, labels = data['raw'], data['labels']
    evidence = RuntimeEvidence(prefix, mirrored=mirrored)
    indices = evidence.align(raw)
    flight, charge = flight_contexts(raw), charge_contexts(raw)
    contexts = [a if a[0] else b for a, b in zip(flight, charge)]
    resolver = LegalActionResolver(ActionGraph())
    cache = {}

    def state_at(q):
        if q not in cache:
            context = contexts[q]
            if context[0]:
                started = context[3]
                context = (*context[:3], int(evidence.rows['fields'][indices[started], 0]))
            cache[q] = evidence.state(int(indices[q]), context)
        return cache[q]

    # 事件和持续控制都检查，不能只检查有利于通过的关键帧子集。
    requests = {(int(q), ACTION_ORDER[int(labels['targets'][q])]): None
                for q in np.flatnonzero(labels['targets'] >= 0)
                if ACTION_ORDER[int(labels['targets'][q])] != AgentAction.WAIT}
    events = Counter()
    unresolved = []
    for event in labels['events']:
        events[event['status']] += 1
        if event['status'] in ('LABELED_NATIVE_TRANSITION', 'LABELED_CONTINUOUS_CONTROL'):
            requests[(int(event['request_row']), AgentAction(event['agent_action']))] = event
        elif not event['status'].startswith('OBSERVATION_ONLY_') and event['status'] not in ('PASSIVE_GAME_STATE', 'OUT_OF_SCOPE_CARD_OR_SYSTEM',
                'OUT_OF_SCOPE_SOURCE_CARD_OR_SYSTEM', 'OUT_OF_SCOPE_CARD_INPUT', 'TERMINAL_BOUNDARY'):
            unresolved.append(dict(event, audit='UNRESOLVED_SEMANTIC_OR_NATURAL_TRANSITION'))
    counts, reasons, outcomes, origins, details = Counter(), Counter(), Counter(), Counter(), []
    target_checks = Counter()
    for (q, action), event in sorted(requests.items(), key=lambda x: (x[0][0], x[0][1].value)):
        state = state_at(q)
        result = resolver.resolve_action(action, state)
        status = 'MASK_ALLOWED_RUNTIME' if result.selectable else 'MASK_BLOCKED_RUNTIME'
        counts[status] += 1
        origin = event['status'] if event else 'DERIVED_HELD_CONTROL_LABEL'
        origins[origin+'|'+status] += 1
        outcomes[action.value+'|'+status] += 1
        if result.selectable:
            if event and event['status'] == 'LABELED_NATIVE_TRANSITION':
                context = resolver.execution_context(action, state)
                initial = expected_actions(action, context.state if context else state)
                trigger_state = state_at(int(event['transition_row'])-1)
                binding = resolver.trigger_context(action, trigger_state) if SPECS[action].slot >= 0 and SPECS[action].motion else None
                expected = expected_actions(action, binding.state) if binding else initial
                actual = int(raw['state_categorical'][int(event['transition_row']), 0])
                matches = actual in expected
                target_checks['MATCH' if matches else 'MISMATCH'] += 1
                if expected != initial:
                    target_checks['REBOUND_BEFORE_TRIGGER'] += 1
                    details.append(dict(audit='EXPECTED_TARGET_REBOUND_BEFORE_TRIGGER',
                        request_row=q, agent_action=action.value, initial_expected=initial,
                        expected=expected, actual=actual, source=snapshot(state), event=event,
                        trigger_source=snapshot(trigger_state), binding_basis=binding.basis,
                        binding_uses_actual_target=False))
                if not matches:
                    details.append(dict(audit='EXECUTOR_EXPECTED_NATIVE_TARGET_MISMATCH',
                        request_row=q, agent_action=action.value, expected=expected, actual=actual,
                        source=snapshot(state), event=event, initial_expected=initial,
                        execution_context=context.basis if context else 'CURRENT_GAME_STATE'))
            continue
        reasons[result.reason] += 1
        item = dict(audit=status, request_row=q, agent_action=action.value,
            reason=result.reason, source=snapshot(state), event=event)
        gate = DecisionGate(resolver)
        item['decision_gate_without_executor'] = gate.should_request_action(state)
        item['gate_reason'] = gate.reason
        if event:
            t = int(event['transition_row'])
            before = state_at(t-1)
            native = resolver.resolve_action(action, before)
            item.update(activation_source=snapshot(before), activation_selectable=native.selectable,
                activation_reason=native.reason,
                expected_before=expected_actions(action, before),
                actual_game_action=int(raw['state_categorical'][t, 0]),
                timeline=[dict(row=k, **snapshot(state_at(k))) for k in range(max(0, q-2), min(len(indices), t+2))])
            # 两个时刻都保存：人类先行输入和当前 Executor 请求对齐不是同一个合同。
            h = event.get('human_input_start')
            if h is not None:
                human = resolver.resolve_action(action, state_at(h))
                item.update(human_source=snapshot(state_at(h)), human_selectable=human.selectable,
                            human_reason=human.reason)
        details.append(item)
    output = Path(output)
    with gzip.open(output.with_suffix('.jsonl.gz'), 'wt', encoding='utf-8') as stream:
        for item in [*details, *unresolved]:
            stream.write(json.dumps(item, ensure_ascii=False)+'\n')
    result = dict(replay=Path(npz).name, state='checked_with_conflicts' if details or unresolved else 'passed',
        graph_sha256=resolver.graph.digest, rule_sources_sha256=rule_identity(),
        frames=len(indices), captured_frames=len(evidence.rows),
        original_trajectory_matched=True, runtime_fields_complete=True,
        mechanics_context_coverage=dict(global_weather=True, player_effective_weather=True,
            skill_equipment_and_levels=True, input_buffers=True,
            active_card_effect_timers=False, spell_stop_and_time_stop_counters=False),
        evidence_type='HORIZONTAL_REFLECTION_OF_RECORDED_RUNTIME' if mirrored else 'SYNCHRONOUS_NATIVE_REPLAY',
        replay_source_sha256=receipt.get('rep_sha256'), source_rep_hash_verified=bool(receipt.get('rep_sha256')),
        masks=dict(counts), reasons=dict(reasons), action_results=dict(outcomes), events=dict(events),
        request_origins=dict(origins),
        executor_expected_target_checks=dict(target_checks),
        unresolved_events=len(unresolved), derived_wait_labels=int(np.count_nonzero(labels['targets'] == 0)),
        labels_deleted=False, executor_execution_certified=False,
        note='原 REP 正例核验真实 Mask；不是重新用当前 Executor 执行全部动作的成功率认证')
    write_json(output, result)
    return result
