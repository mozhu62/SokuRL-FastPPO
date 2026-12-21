"""仅复核已经保存的 300 份运行时证据，不启动游戏或训练。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .json_io import write_json
from .keyframe_data import load_replay


def freeze_one(job):
    folder, data, output = map(Path, job)
    dest = output/folder.name
    dest.mkdir()
    baseline = json.loads((folder/'audit.json').read_text(encoding='utf-8'))
    replay = load_replay(data/(folder.name+'.npz'))
    labels = replay['labels']
    np.savez_compressed(dest/'labels.npz', targets=labels['targets'], keyframes=labels['keyframes'],
        events=np.array(json.dumps(labels['events'], ensure_ascii=False)),
        stats=np.array(json.dumps(labels['stats'], ensure_ascii=False)))
    shutil.copy2(folder/'audit.json', dest/'before.json')
    shutil.copy2(folder/'audit.jsonl.gz', dest/'before.jsonl.gz')
    return dict(replay=folder.name, evidence=str(folder/(folder.name+'.mask')),
                frames=baseline['frames'], masks=baseline['masks'])


def review_one(job):
    folder, data, output = map(Path, job)
    dest = output/folder.name
    from .runtime_mask_audit import audit_replay
    with np.load(dest/'labels.npz', allow_pickle=False) as saved:
        labels = dict(targets=saved['targets'], keyframes=saved['keyframes'],
            events=json.loads(str(saved['events'].item())), stats=json.loads(str(saved['stats'].item())))
    after = audit_replay(data/(folder.name+'.npz'), folder/(folder.name+'.mask'), dest/'after.json',
                         prepared_labels=labels)
    before = json.loads((dest/'before.json').read_text(encoding='utf-8'))
    def blocked(path):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return {(r['request_row'], r['agent_action']): r
                    for r in map(json.loads, stream) if r.get('audit') == 'MASK_BLOCKED_RUNTIME'}
    old, new = blocked(dest/'before.jsonl.gz'), blocked(dest/'after.jsonl.gz')
    if sum(before['masks'].values()) != sum(after['masks'].values()):
        raise ValueError('冻结请求数发生变化，不能比较前后通过率：'+folder.name)
    fixed, regressed = set(old)-set(new), set(new)-set(old)
    reasons = Counter(old[k]['reason'] for k in fixed)
    origins = Counter((old[k].get('event') or {}).get('status', 'DERIVED_HELD_CONTROL_LABEL') for k in fixed)
    examples = [dict(request_row=k[0], agent_action=k[1], old_reason=old[k]['reason']) for k in sorted(fixed)]
    write_json(dest/'comparison.json', dict(fixed=examples,
        regressions=[new[k] for k in sorted(regressed)], frozen_requests=True))
    return dict(replay=folder.name, before=before['masks'], after=after['masks'],
        fixed=len(fixed), regressions=len(regressed), fixed_reasons=dict(reasons),
        fixed_origins=dict(origins), remaining_reasons=after['reasons'],
        request_origins=after['request_origins'],
        executor_expected_target_checks=after['executor_expected_target_checks'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    folders = sorted(p.parent for p in args.evidence.glob('*/audit.json'))
    if len(folders) != 300:
        raise ValueError('本轮固定为已完成的 300 份原 REP，禁止扩大范围')
    if args.freeze:
        args.output.mkdir(parents=True, exist_ok=False)
    elif not (args.output/'manifest.json').exists():
        raise ValueError('必须先冻结原请求和基线，禁止修改标签后比较')
    rows, started = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(freeze_one if args.freeze else review_one,
                ((str(p), str(args.data), str(args.output)) for p in folders)):
            rows.append(result)
            if len(rows) % 20 == 0:
                write_json(args.output/'progress.json', dict(mode='freeze' if args.freeze else 'review',
                    processed=len(rows), total=300, elapsed=time.time()-started, game_started=False))
    if args.freeze:
        write_json(args.output/'manifest.json', dict(originals=300, rows=rows, labels_frozen=True))
    else:
        summary = dict(originals=300, frozen_requests=True, training_started=False, game_started=False,
            fixed=sum(r['fixed'] for r in rows), regressions=sum(r['regressions'] for r in rows),
            elapsed=time.time()-started, graph_and_mask_certified=False)
        for key in ('before', 'after', 'fixed_reasons', 'fixed_origins', 'remaining_reasons', 'request_origins',
                    'executor_expected_target_checks'):
            counter = Counter()
            for row in rows:
                counter.update(row[key])
            summary[key] = dict(counter)
        write_json(args.output/'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
