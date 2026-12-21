"""逐条保留旧问题及本轮处置，不以换标签掩盖原始 Mask 冲突。"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

from .json_io import write_json
from .keyframe_data import load_replay
from soku_ppo.action_level.actions import ACTION_ORDER


def diagnose_one(job):
    replay, old, review_root, data_root = job
    current = {}
    rebindings = {}
    mismatches = {}
    with gzip.open(review_root/replay/'after.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            item = json.loads(line)
            key = item.get('request_row'), item.get('agent_action')
            if item.get('audit') == 'MASK_BLOCKED_RUNTIME':
                current[key] = item
            elif item.get('audit') == 'EXPECTED_TARGET_REBOUND_BEFORE_TRIGGER':
                rebindings[key] = item
            elif item.get('audit') == 'EXECUTOR_EXPECTED_NATIVE_TARGET_MISMATCH':
                mismatches[key] = item
    data = load_replay(data_root/(replay+'.npz'))
    labels = data['labels']
    observation = {(e['request_row'], e['agent_action']): e for e in labels['events']
                   if e['status'].startswith('OBSERVATION_ONLY_')}
    rows = []
    for original in old:
        key = original['request_row'], original['agent_action']
        q, action = key
        item = dict(replay=replay, request_row=q, agent_action=action,
            original_audit=original['audit'], original_origin=original['origin'],
            original_reason=original['reason'], source=original['source'],
            before_transition=original['before_transition'], transition=original['transition'],
            card_action_history=original['card_action_history'],
            card_effect_timers='UNKNOWN_NOT_RECORDED')
        if original['audit'] == 'EXECUTOR_EXPECTED_NATIVE_TARGET_MISMATCH':
            rebound = rebindings.get(key)
            disposition = ('BOUND_FROM_PRE_TRIGGER_STATE' if rebound else
                'INITIAL_CONTEXT_NOW_MATCHES' if key not in current and key not in mismatches else 'TARGET_REQUIRES_REVIEW')
            item.update(disposition=disposition,
                trigger_binding=rebound)
        elif original['origin'] == 'LABELED_NATIVE_TRANSITION':
            conflict = current.get(key)
            if conflict is None:
                reason = original['reason']
                cause = ('NATIVE_FLIGHT_OR_DASH_SHOT_HAS_NO_SPIRIT_ENTRY_GATE' if '当前 0' in reason else
                    'NATIVE_ARMOR_CONTACT_ACCEPTED' if '接触' in reason else
                    'BUFFER_AND_ARMOR_CONTACT' if 'hitstop' in reason and original['source']['collision'] == 7 else
                    'NATIVE_BUTTON_BUFFER' if 'hitstop' in reason else
                    'INPUT_PHASE_VELOCITY_OR_GROUND_DOMAIN' if '高度' in reason or '地面' in reason or '装备' in reason else
                    'NATIVE_RULE_ALIGNMENT')
                item.update(disposition='FORMAL_RESOLVER_NOW_ALLOWS', cause=cause)
            else:
                timing = bool(conflict.get('activation_selectable'))
                reason = conflict['reason']
                cause = ('SPIRIT_RECOVERS_AFTER_REQUEST' if reason.startswith('灵力不足') else
                    'FLIGHT_RELEASE_LANDING_PREPARATION_NOT_FULLY_PROJECTED' if reason == '仅限地面' else
                    'EQUIPPED_SKILL_REQUIRES_LANDING' if '装备' in reason else
                    'OPPONENT_SPELL_END_REFRESHES_BORDER_LOCK' if action.startswith('BORDER_ESCAPE') else
                    'CONTACT_OCCURS_AFTER_REQUEST' if '碰撞' in reason else
                    'NATIVE_PHASE_BOUNDARY_REQUIRES_REVIEW')
                item.update(disposition='REQUEST_TIME_BEFORE_NATIVE_OPENING' if timing else 'NATIVE_BRANCH_REQUIRES_REVIEW',
                    cause=cause, timing_difference_confirmed=timing,
                    current_reason=conflict['reason'], before_transition_reason=conflict.get('activation_reason'),
                    source_runtime=conflict['source'], before_transition_runtime=conflict.get('activation_source'))
        else:
            event = observation.get(key)
            target = int(labels['targets'][q])
            item.update(disposition='OBSERVATION_ONLY_CONTROL' if event else 'CONTROL_LABEL_REQUIRES_REVIEW',
                observation_event=event, new_target=ACTION_ORDER[target].value if target >= 0 else None,
                original_mask_request_preserved_in_frozen_comparison=True)
        rows.append(item)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    baseline_path = args.review/'pre_v13_context_cases.json'
    if not baseline_path.exists():
        baseline_path = args.review/'context_cases.json'
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
    grouped = defaultdict(list)
    for case in baseline:
        grouped[case['replay']].append(case)
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(diagnose_one, ((replay, old, args.review, args.data) for replay, old in grouped.items())):
            rows.extend(batch)
    native = [r for r in rows if r['original_origin'] == 'LABELED_NATIVE_TRANSITION'
              and r['original_audit'] == 'MASK_BLOCKED_RUNTIME']
    remaining = [r for r in native if r['disposition'] != 'FORMAL_RESOLVER_NOW_ALLOWS']
    result = dict(original_native_requests=len(native),
        native_dispositions=dict(Counter(r['disposition'] for r in native)),
        remaining_reasons=dict(Counter(r['current_reason'] for r in remaining)),
        remaining_causes=dict(Counter(r['cause'] for r in remaining)),
        target_dispositions=dict(Counter(r['disposition'] for r in rows if r['original_audit'] == 'EXECUTOR_EXPECTED_NATIVE_TARGET_MISMATCH')),
        control_dispositions=dict(Counter(r['disposition'] for r in rows if r['original_origin'] != 'LABELED_NATIVE_TRANSITION')),
        control_reasons=dict(Counter((r.get('observation_event') or {}).get('reason', (r.get('observation_event') or {}).get('status', 'UNRESOLVED'))
            for r in rows if r['original_origin'] != 'LABELED_NATIVE_TRANSITION')),
        game_started=False, original_requests_deleted=False, rows=rows)
    write_json(args.review/'pending_diagnosis.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
