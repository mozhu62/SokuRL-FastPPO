"""原 REP → 同步运行时证据 → 正式 Mask 审计；可恢复，不启动参数训练。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import psutil

from .json_io import write_json
from .runtime_mask_audit import audit_replay


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def archive(path):
    destination = Path(str(path)+'.gz')
    temporary = Path(str(destination)+'.part')
    with path.open('rb') as source, temporary.open('wb') as out:
        with gzip.GzipFile(filename='', mode='wb', fileobj=out, compresslevel=1, mtime=0) as compressed:
            shutil.copyfileobj(source, compressed, 1 << 20)
        out.flush()
        os.fsync(out.fileno())
    temporary.replace(destination)
    # 只移除此任务刚采集、已压缩并落盘的原始文件；原 REP/训练 NPZ 不在清理范围内。
    path.unlink()


def capture_one(name, game, args, weather, metadata):
    rep = args.replays/(name+'.rep')
    work = args.output/name
    work.mkdir(exist_ok=True)
    receipt = work/'capture.json'
    prefix = work/(name+'.mask')
    raw = work/(name+'.sokubin')
    source_hash = sha(rep)
    dll_hash = sha(game.parent/'modules/SokuDataBridge/SokuDataBridge.dll')
    shard = name+'.npz'
    if sha(args.data/shard) != args.expected_files[shard]:
        raise ValueError('训练分片 SHA256 与原固定划分清单不一致：'+shard)
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding='utf-8'))
        if previous['rep_sha256'] != source_hash:
            raise ValueError('来源 REP 已改变，必须另建核验目录')
        if previous['dll_sha256'] != dll_hash and not Path(str(prefix)+'.done.json').exists():
            raise ValueError('未完成采集的 DLL 已改变，必须另建核验目录')
    else:
        write_json(receipt, dict(rep=str(rep), rep_sha256=source_hash, dll_sha256=dll_hash,
            initial_weather=weather, source_metadata=metadata, started=time.time()))
    done = Path(str(prefix)+'.done.json')
    if not done.exists():
        if any(work.glob('*.part')):
            raise ValueError('上次采集不完整，保留证据；请定位失败后在新目录重采')
        if shutil.disk_usage(args.output).free < 10*1024**3:
            raise OSError('磁盘剩余不足 10 GiB，停止补采')
        env = os.environ.copy()
        env.update(SOKU_DATA_SOURCE_REPLAY=str(rep), SOKU_DATA_OUTPUT_FILE=str(raw),
            SOKU_DATA_FAST_FORWARD=str(args.speed), SOKU_DATA_TARGET_CHARACTER='0',
            SOKU_DATA_CARD_CAPTURE='1', SOKU_DATA_INITIAL_WEATHER=str(weather),
            SOKU_MASK_EVIDENCE_PATH=str(prefix))
        started = time.time()
        process = subprocess.Popen([str(game), str(rep)], cwd=game.parent, env=env,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        write_json(work/'process.json', dict(pid=process.pid, started=started, executable=str(game)))
        try:
            code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=10)
            raise RuntimeError('回放超时，进程已释放；不能把截断档案当作通过')
        if code != 0 or not done.exists() or not raw.exists():
            raise RuntimeError(f'回放采集失败，退出码 {code}；所有原始证据保留于 {work}')
        from soku_cql.binary_replay import read_recording
        _, info = read_recording(raw, materialize=False)
        from soku_cql.replay_initial_state import read_sync_report
        sync = read_sync_report(raw, expected_weather=weather, expected_pid=process.pid, require_repeat_safe=True)
        info.update(rep_sha256=source_hash, dll_sha256=dll_hash, initial_weather=weather,
                    elapsed=time.time()-started, sync=sync, bin_sha256=sha(raw),
                    evidence_sha256=sha(Path(str(prefix)+'.bin')))
        write_json(receipt, info)
    result = audit_replay(args.data/(name+'.npz'), prefix, work/'audit.json')
    mirror_name = name+'__mirror.npz'
    if (args.reference_audit/(name+'__mirror.jsonl.gz')).exists():
        if sha(args.data/mirror_name) != args.expected_files[mirror_name]:
            raise ValueError('镜像分片 SHA256 与原固定划分清单不一致：'+mirror_name)
        mirrored = audit_replay(args.data/mirror_name, prefix, work/'audit_mirror.json', mirrored=True)
        for key in ('masks', 'reasons', 'action_results', 'events'):
            counter = Counter(result[key]); counter.update(mirrored[key]); result[key] = dict(counter)
        result['unresolved_events'] += mirrored['unresolved_events']
        result['checked_shards'] = 2
    else:
        result['checked_shards'] = 1
    for path in (Path(str(prefix)+'.bin'), raw):
        if path.exists():
            archive(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[3]
    parser.add_argument('--data', type=Path, default=root/'soku_cql/data/replay_cards_reimu_training_big_mirror')
    parser.add_argument('--replays', type=Path, default=root/'tools/sokureplays_get/soku_dataset/replays_reimu_youmu_big')
    parser.add_argument('--metadata', type=Path, default=root/'tools/sokureplays_get/soku_dataset/replays_metadata_reimu_youmu_big.json')
    parser.add_argument('--reference-audit', type=Path,
        default=root/'outputs/action_level/full_mask_graph_audit_20261018/audit_full')
    parser.add_argument('--games', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--speed', type=int, default=64, choices=range(1, 65))
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    import sys
    sys.path.insert(0, str(root/'soku_cql'))
    from soku_cql.game_instances import GameSlot, lock_game_slots
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output).free < 10*1024**3:
        raise OSError('输出盘剩余不足 10 GiB，请选择有空间的输出目录')
    games = [g.resolve() for g in args.games]
    if len({g.parent for g in games}) != len(games):
        raise ValueError('每个采集槽必须使用不同游戏目录')
    for process in psutil.process_iter(['exe', 'name']):
        try:
            if process.info['exe'] and Path(process.info['exe']).resolve() in games:
                raise ValueError(f'采集游戏目录已有进程 {process.pid}，不能复用同一目录')
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    names = sorted(p.name.removesuffix('.jsonl.gz') for p in args.reference_audit.glob('*.jsonl.gz')
                   if not p.name.removesuffix('.jsonl.gz').endswith('__mirror'))
    if not names:
        raise ValueError('缺少原全量审计索引，不能换一个数据范围冒充原训练集核验')
    split_path = args.data/'train_val_split.json'
    split = json.loads(split_path.read_text(encoding='utf-8'))
    reference = json.loads((args.reference_audit/'status.json').read_text(encoding='utf-8'))
    if sha(split_path) != reference['split_sha256']:
        raise ValueError('当前数据划分与上一轮全量审计不同，禁止换范围认证')
    args.expected_files = split['files']
    priority = ['1041358', '1046595', '1046693']
    names = [n for n in priority if n in names]+[n for n in names if n not in priority]
    if args.limit:
        names = names[:args.limit]
    records = {str(item['id']): item for item in json.loads(args.metadata.read_text(encoding='utf-8'))}
    for n in names:
        if not (args.replays/(n+'.rep')).exists() or type(records.get(n, {}).get('mountainVaporBug')) is not bool:
            raise ValueError('原 REP 或初始天气元数据缺失：'+n)
    status = dict(state='capturing_and_auditing', total=len(names), processed=0, failed=0,
        original_replays=len(names), mirrored_shards='checked_by_horizontal_reflection_not_a_second_replay',
        checked_shards=0,
        expected_shards=len(set(split['train']) | set(split['validation'])), split_sha256=sha(split_path),
        frames=0, masks={}, reasons={}, unresolved_events=0, errors=[], started=time.time(),
        pid=os.getpid(), training_started=False, graph_and_mask_certified=False)
    write_json(args.output/'status.json', status)
    counters, reasons = Counter(), Counter()
    def worker(game, assigned):
        for n in assigned:
            if (args.output/'STOP').exists():
                return
            try:
                yield n, capture_one(n, game, args, 11 if records[n]['mountainVaporBug'] else 0, records[n]), None
            except Exception as error:
                yield n, None, str(error)
                if isinstance(error, OSError):
                    raise
    # 每个工作线程固定绑定独立游戏目录；不在同一目录并发启动两个回放。
    def collect(game, assigned, callback):
        for result in worker(game, assigned):
            callback(result)
    import threading
    mutex = threading.Lock()
    def update(item):
        name, result, error = item
        with mutex:
            status['processed'] += 1
            if error:
                status['failed'] += 1
                status['errors'].append(dict(replay=name, reason=error))
            else:
                counters.update(result['masks']); reasons.update(result['reasons'])
                status['frames'] += result['frames']
                status['checked_shards'] += result['checked_shards']
                status['unresolved_events'] += result['unresolved_events']
            status.update(masks=dict(counters), reasons=dict(reasons.most_common()), elapsed=time.time()-status['started'])
            write_json(args.output/'status.json', status)
    slots = tuple(GameSlot(i+1, g) for i, g in enumerate(games))
    with lock_game_slots(slots), ThreadPoolExecutor(max_workers=len(games)) as pool:
        futures = [pool.submit(collect, g, names[i::len(games)], update) for i, g in enumerate(games)]
        for future in as_completed(futures):
            future.result()
    status.update(state='stopped' if (args.output/'STOP').exists() else 'completed_with_review_required',
                  elapsed=time.time()-status['started'])
    write_json(args.output/'status.json', status)


if __name__ == '__main__':
    main()
