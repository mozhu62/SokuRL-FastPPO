"""给已保存异常补齐天气、技能和卡片动作历史；不重放 REP、不修改 Mask。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import struct

import numpy as np

from .json_io import write_json
from .runtime_mask_evidence import FRAME


WEATHER_NAMES = (
    "快晴", "雾雨", "昙天", "苍天", "雹", "花昙", "浓雾", "雪", "天气雨", "疏雨",
    "风雨", "晴岚", "川雾", "台风", "凪", "钻石尘", "黄砂", "烈日", "梅雨", "极光",
    "薄暮", "无天气",
)


def weather_name(value):
    return WEATHER_NAMES[value] if 0 <= value < len(WEATHER_NAMES) else f"未知({value})"


def review_one(job):
    folder, evidence_root, data_root = job
    cases = []
    with gzip.open(folder/'after.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            case = json.loads(line)
            if case.get('audit') in ('MASK_BLOCKED_RUNTIME', 'EXECUTOR_EXPECTED_NATIVE_TARGET_MISMATCH'):
                cases.append(case)
    if not cases:
        return []
    prefix = evidence_root/folder.name/(folder.name+'.mask')
    complete = json.loads(Path(str(prefix)+'.done.json').read_text(encoding='utf-8'))
    binary = Path(str(prefix)+'.bin')
    content = binary.read_bytes() if binary.exists() else gzip.decompress(Path(str(binary)+'.gz').read_bytes())
    if (struct.unpack('<8sII', content[:16]) != (b'SOKUMSK1', 1, FRAME.itemsize)
            or complete.get('complete') is not True
            or len(content) != 16+int(complete['frames'])*FRAME.itemsize):
        raise ValueError('原始天气证据不完整：'+folder.name)
    rows = np.frombuffer(content, dtype=FRAME, offset=16)
    rows = rows[rows['fields'][:, 20] == 2]
    fields = rows['fields']
    with np.load(data_root/(folder.name+'.npz'), allow_pickle=False) as data:
        cards = {side: data[side+'_card_state'] for side in ('self', 'opponent')}
        metadata = json.loads(str(data['metadata_json'].item()))
    if any(len(values) != len(rows) for values in cards.values()):
        raise ValueError('卡片轨迹长度与原始证据不一致：'+folder.name)
    names = {int(card['id']): card['name'] for card in metadata.get('card_catalog', [])}

    def state_at(index):
        row = rows[index]
        f, c, d, v = row['fields'], row['combat'], row['debug'], row['values']
        return dict(row=index, frame=int(f[0]), round=int(f[1]), action=int(f[3]),
            block=int(f[4]), opponent_action=int(f[27]), weather=int(f[17]),
            weather_name=weather_name(int(f[17])), effective_weather=int(d['weather']),
            effective_weather_name=weather_name(int(d['weather'])), spirit=int(f[12]),
            max_spirit=int(f[13]), collision=int(c['collision']), hitstop=int(f[11]),
            skill_cancel_count=int(c['skill_cancel_count']),
            skills=list(map(int, row['skills'])), skill_levels=list(map(int, row['levels'])),
            learned_levels=list(map(int, c['learned_levels'])),
            effective_levels=list(map(int, c['effective_levels'])),
            skill_cancels_used=list(map(int, c['skill_cancels_used'])),
            y=float(v[1]), speed_y=float(v[3]), ground_height=float(v[7]),
            buffer_timer=int(d['buffer_timer']), command=int(d['command']))

    result = []
    for case in cases:
        q = int(case['request_row'])
        event = case.get('event') or {}
        t = int(event.get('transition_row', q))
        source = state_at(q)
        # 历史卡片动作只说明曾执行，不能据此假定增益仍有效或推断剩余时间。
        start = int(np.flatnonzero(fields[:q+1, 1] == fields[q, 1])[0])
        history = []
        for side, column in (('self', 3), ('opponent', 27)):
            actions = fields[start:q+1, column]
            changed = np.r_[True, actions[1:] != actions[:-1]]
            for offset in np.flatnonzero(changed & (actions >= 600) & (actions < 700))[-8:]:
                index = start+int(offset)
                before = cards[side][max(start, index-1)]
                current = cards[side][index]
                history.append(dict(side=side, row=index, frame=int(fields[index, 0]),
                    action=int(fields[index, column]), age_frames=int(fields[q, 0]-fields[index, 0]),
                    selected_card_before=int(before[3]),
                    selected_card_name_before=(names.get(int(before[3]), '未收录')
                        if side == 'self' or int(before[3]) < 100 else '须按对手角色解释'),
                    cards_used_delta=int(current[7]-before[7]),
                    selected_card_is_candidate_only=True))
        result.append(dict(replay=folder.name, request_row=q, agent_action=case['agent_action'],
            audit=case['audit'], reason=case.get('reason'),
            origin=event.get('status', 'DERIVED_HELD_CONTROL_LABEL'), source=source,
            before_transition=state_at(max(0, t-1)), transition=state_at(t),
            activation_selectable=case.get('activation_selectable'),
            activation_reason=case.get('activation_reason'), expected=case.get('expected'),
            actual=case.get('actual', case.get('actual_game_action')),
            execution_context=case.get('execution_context'), card_action_history=history,
            active_card_effects='UNKNOWN_NOT_RECORDED',
            timeline=[state_at(k) for k in range(q, min(t+2, len(rows)))]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.review/'manifest.json').read_text(encoding='utf-8'))
    if manifest['originals'] != 300:
        raise ValueError('仅允许复核已冻结的 300 份 REP')
    folders = [args.review/row['replay'] for row in manifest['rows']]
    cases = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(review_one, ((folder, args.evidence, args.data) for folder in folders)):
            cases.extend(rows)
    blocked = [c for c in cases if c['audit'] == 'MASK_BLOCKED_RUNTIME'
               and c['origin'] == 'LABELED_NATIVE_TRANSITION']
    mismatches = [c for c in cases if c['audit'] == 'EXECUTOR_EXPECTED_NATIVE_TARGET_MISMATCH']
    reasons = sorted({c['reason'] for c in blocked})
    summary = dict(originals=300, native_blocked=len(blocked), target_mismatches=len(mismatches),
        game_started=False, mask_changed=False, active_card_effect_timers_available=False,
        native_by_weather=dict(Counter(c['source']['effective_weather_name'] for c in blocked)),
        native_by_reason_weather={reason: dict(Counter(c['source']['effective_weather_name']
            for c in blocked if c['reason'] == reason)) for reason in reasons},
        native_global_effective_weather_differences=sum(c['source']['weather'] != c['source']['effective_weather']
            for c in blocked),
        mismatch_by_weather=dict(Counter(c['source']['effective_weather_name'] for c in mismatches)),
        collision7_native_cases=[dict(replay=c['replay'], row=c['request_row'],
            action=c['agent_action'], reason=c['reason'], weather=c['source']['effective_weather_name'])
            for c in blocked if c['source']['collision'] == 7])
    write_json(args.review/'context_cases.json', cases)
    write_json(args.review/'context_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
