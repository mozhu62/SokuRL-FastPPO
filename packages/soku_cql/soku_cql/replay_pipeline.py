"""有界 REP→二进制→NPZ 流水线；旧 CSV 采集器不参与此路径。"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock

from .binary_conversion import conversion_signature, convert_binary_job, file_sha256, validate_npz
from .binary_replay import MAGIC, read_recording
from .game_instances import GameSlot, GameSlotPool, lock_game_slots, resolve_game_slots
from .replay_initial_state import (initial_weather_for, load_initial_weathers, read_sync_report,
                                   require_sync_capability, sync_report_path)
from .replay_preprocess import _resolve
from .storage import atomic_json

MIB = 1024**2
GIB = 1024**3


def contained(root: Path, relative: Path) -> Path:
    result = (root / relative).resolve()
    if result == root or not result.is_relative_to(root):
        raise ValueError(f"任务路径越过登记目录：{result}")
    return result


def _bytes(root: Path, pattern: str = "*") -> int:
    total = 0
    for path in root.rglob(pattern):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            # 转换进程可能正在将 .part 原子改名；该任务仍有完整额度的在途预留。
            continue
    return total


def _partial_prefix(job: Job) -> bytes | None:
    try:
        with job.partial.open("rb") as stream:
            return stream.read(len(MAGIC))
    except FileNotFoundError:
        # DLL 正常完成的瞬间 .part 会消失，下次轮询检查正式文件即可。
        return b""
    except PermissionError:
        # Windows 写入句柄可能禁止并发读取。None 表示暂不可探测，不能当作空文件或错误格式。
        # 正式 .sokubin 的完整性校验不走此容错分支，仍必须成功读取并通过 CRC。
        return None


def _check_partial_recording(job: Job, elapsed: float, startup_timeout: float) -> bool:
    """返回是否因文件占用推迟格式探测；播放总超时由外层始终执行。"""
    prefix = _partial_prefix(job)
    if prefix is None:
        return True
    if len(prefix) == len(MAGIC) and prefix != MAGIC:
        raise ValueError("游戏仍在使用旧 CSV DLL：请构建并替换 SokuDataBridge.dll")
    if prefix != MAGIC and elapsed > startup_timeout and not job.raw.exists():
        raise TimeoutError(f"{job.replay_id} {startup_timeout:g} 秒没有二进制写入，检查 DLL 是否加载")
    return False


@dataclass(frozen=True)
class Job:
    replay_id: str
    replay: Path
    raw: Path
    output: Path

    @property
    def partial(self):
        return Path(str(self.raw) + ".part")

    @property
    def registration(self):
        return Path(str(self.raw) + ".job.json")


@dataclass
class ActiveGame:
    process: subprocess.Popen
    started: float
    provenance: dict
    slot: GameSlot
    initial_weather: int | None = None


class RecordedReplayFailure(RuntimeError):
    """失败已计入单份 REP 记录，停止整批时不能重复计数。"""


def _replay_exit_reason(code: int) -> str:
    if code == 5:
        return "卡牌直接接口初始化失败；检查开关配置及共享内存创建，禁止降级成无事件采集"
    if code == 4:
        return "REP 初始状态恢复或凭据写入失败；检查 DLL 调用点兼容性、残留凭据及目录权限"
    if code == 41:
        return "REP 初始天气写入后读回值不一致，未能应用请求状态"
    if code == 42:
        return "无法打开初始天气凭据临时文件，检查目录权限和文件占用"
    if code == 43:
        return "初始天气凭据写入/刷新/同步/关闭失败，检查磁盘与文件系统"
    if code == 44:
        return "初始天气凭据原子提交失败，检查目标占用和权限；已成功应用的旧凭据不能代表最后一次提交成功"
    if code == 21:
        return "未观察到完整两胜终局，拒绝发布；检查 REP 完整性、初始天气和回放失步"
    if code == 22:
        return "录制收尾写入/刷新/同步失败，检查磁盘空间及文件系统"
    if code == 23:
        return "录制已写完但提交改名失败，检查目标文件占用与目录权限"
    if code == 2:
        return ("采集 DLL 收尾失败：未观察到完整两胜终局，或收尾写盘/改名失败；"
                "不是文件系统 errno=2。REP 提前结束或回放失步需另查，残片不能转为完整 NPZ")
    if code == 3:
        return "采集 DLL 录制失败：检查角色、对象数值、写入错误及单文件空间上限"
    if code == 0:
        return ("游戏正常退出但没有完整录制；检查 REP 终局以及是否加载了"
                "修复 onProcess 返回值收尾的采集 DLL")
    return "游戏异常退出但没有完整录制；检查 REP、游戏/模组日志及回放兼容性"


def _record_failed_game(log: Path, job: Job, running: ActiveGame,
                        slots: GameSlotPool, reason: str, elapsed: float) -> dict:
    # 仅回收本 REP 的进程和固定工作槽；不终止其他游戏，不移动/删除失败证据。
    _stop_game(running.process)
    slots.release(running.slot)
    details = {"worker": running.slot.number, "exit_code": running.process.returncode,
               "elapsed_seconds": round(elapsed, 3), "reason": reason,
               "game": str(running.slot.executable), "partial": str(job.partial),
               "partial_bytes": job.partial.stat().st_size if job.partial.exists() else None,
               "action": "preserve_partial_and_skip", "initial_weather": running.initial_weather}
    if running.initial_weather is not None and sync_report_path(job.raw).exists():
        details["initial_state_sync"] = read_sync_report(job.raw, expected_weather=running.initial_weather,
                                                         expected_pid=running.process.pid, require_repeat_safe=True)
    _event(log, "replay_failed", job, **details)
    return {"replay_id": job.replay_id, **details}


class StorageBudget:
    def __init__(self, raw: Path, output: Path, settings: dict):
        self.raw, self.output = raw, output
        self.temp_limit = int(float(settings.get("temporary_budget_gib", 2)) * GIB)
        self.output_limit = int(float(settings.get("output_budget_gib", 8)) * GIB)
        self.min_free = int(float(settings.get("min_free_gib", 5)) * GIB)
        self.capture_limit = int(settings.get("max_capture_mib", 128)) * MIB
        self.npz_limit = int(settings.get("max_npz_mib", 384)) * MIB
        if (min(self.temp_limit, self.output_limit, self.min_free, self.npz_limit) <= 0
                or not MIB <= self.capture_limit <= 2 * GIB):
            raise ValueError("磁盘预算必须为正数，max_capture_mib 必须在 1～2048")

    def check(self, captures: int, archives: int) -> tuple[bool, str]:
        # 按每任务上限预留，而不是按平均 REP 大小冒险；保守地重复预留部分已写数据。
        raw_used = _bytes(self.raw)
        partial_used = _bytes(self.output, "*.npz.part")
        final_used = _bytes(self.output, "*.npz")
        capture_reserve = captures * self.capture_limit
        archive_reserve = archives * self.npz_limit
        if raw_used + partial_used + capture_reserve + archive_reserve > self.temp_limit:
            return False, "临时数据及在途任务预留超过 temporary_budget_gib"
        if final_used + archive_reserve > self.output_limit:
            return False, "成品 NPZ 及在途任务预留超过 output_budget_gib"
        if self.raw.stat().st_dev == self.output.stat().st_dev:
            enough = shutil.disk_usage(self.raw).free >= self.min_free + capture_reserve + archive_reserve
        else:
            enough = (shutil.disk_usage(self.raw).free >= self.min_free + capture_reserve
                      and shutil.disk_usage(self.output).free >= self.min_free + archive_reserve)
        return (True, "") if enough else (False, "磁盘可用空间不足以保留 min_free_gib 和在途写入预算")


def _event(log: Path, stage: str, job: Job | None = None, **details):
    message = {"time": time.time(), "stage": stage, "replay_id": job.replay_id if job else None, **details}
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(message, ensure_ascii=False) + "\n")
        stream.flush()
    print(f"[{stage}] {job.replay_id if job else ''} "
          + " ".join(f"{key}={value}" for key, value in details.items()), flush=True)


def _provenance(job: Job, signature: str, skip_collection: bool, capture_schema="sokubin_v1",
                source_metadata: dict | None = None) -> dict:
    if skip_collection:
        value = json.loads(job.registration.read_text(encoding="utf-8"))
        if value.get("conversion_signature") != signature or value.get("replay_id") != job.replay_id:
            raise ValueError(f"已有录制的任务登记与当前配置不同：{job.registration}")
        return value
    value = {"capture_schema": capture_schema, "replay_id": job.replay_id,
             "source_sha256": file_sha256(job.replay), "conversion_signature": signature}
    if source_metadata is not None:
        value["source_match_metadata"] = source_metadata
    return value


def _verify_existing(job: Job, provenance: dict, config: dict) -> tuple[bool, bool]:
    if not job.output.exists():
        return False, False
    receipt_path = Path(str(job.output) + ".done.json")
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (any(receipt.get(key) != value for key, value in provenance.items())
                or receipt["npz_sha256"] != file_sha256(job.output)):
            raise ValueError(f"NPZ 完成凭据/源 REP/配置不匹配，禁止覆盖：{job.output}")
        return True, True
    checked = validate_npz(job.output, config)
    capture = checked["metadata"].get("capture")
    if capture is not None:
        if any(capture.get(key) != value for key, value in provenance.items()):
            raise ValueError(f"NPZ 来源不匹配：{job.output}")
        # 处理原子 NPZ 已发布、但写完成凭据前进程中断的窗口。
        atomic_json(receipt_path, {"version": 1, **provenance, "frames": checked["frames"],
                    "transitions": checked["transitions"], "npz_sha256": file_sha256(job.output),
                    "npz_bytes": job.output.stat().st_size})
        return True, True
    # 老 NPZ 没有 REP 哈希，不能伪造来源凭据。保持原文件、原哈希，明确仅按同名和 schema 复用。
    return True, False


def _cleanup(job: Job, provenance: dict):
    if not job.registration.exists():
        return
    if json.loads(job.registration.read_text(encoding="utf-8")) != provenance:
        raise ValueError(f"临时文件登记不匹配，拒绝清理：{job.registration}")
    # 仅清理此任务登记的录制文件。REP、CSV、旧 NPZ 和其他目录均不在删除范围内。
    if job.raw.exists():
        job.raw.unlink()
    # 初始状态恢复凭据已进入 NPZ 元数据/完成凭据，清理范围仍限于本任务登记路径。
    for report_path in (sync_report_path(job.raw), Path(str(sync_report_path(job.raw)) + ".tmp")):
        if report_path.exists():
            report_path.unlink()
    job.registration.unlink()


def _start_game(job: Job, game: Path, speed: int, capture_limit: int, initial_weather: int | None = None,
                *, card_capture=False, target_character=9):
    environment = os.environ.copy()
    environment.pop("SOKU_DATA_INITIAL_WEATHER", None)
    if initial_weather is not None:
        if initial_weather not in (0, 11):
            raise ValueError("回放初始天气仅允许元数据指定的 0/11")
        environment["SOKU_DATA_INITIAL_WEATHER"] = str(initial_weather)
    environment.update(SOKU_DATA_SOURCE_REPLAY=str(job.replay), SOKU_DATA_OUTPUT_FILE=str(job.raw),
                       SOKU_DATA_FAST_FORWARD=str(speed), SOKU_DATA_MAX_CAPTURE_BYTES=str(capture_limit))
    # 显式覆盖父进程环境，防止新采集开关意外污染旧任务。
    environment.update(SOKU_DATA_CARD_CAPTURE="1" if card_capture else "0",
                       SOKU_DATA_TARGET_CHARACTER=str(target_character))
    environment.pop('SOKU_DATA_CARD_CATALOG', None)
    return subprocess.Popen([str(game), str(job.replay)], cwd=game.parent, env=environment)


def _stop_game(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


def run_pipeline(config: dict, *, skip_collection=False, workers=None, conversion_workers=None,
                 limit=None, retry_incomplete=False) -> dict:
    settings, data = config["collection"], config["data"]
    output_kind = data.get("output_kind", "training")
    if output_kind not in ("training", "card_capture_raw", "bc_card_training"):
        raise ValueError("output_kind 仅支持 training/card_capture_raw/bc_card_training")
    card_capture = output_kind in ('card_capture_raw', 'bc_card_training')
    target_character = int(data["suika_character_id"])
    if settings.get("format") != "binary":
        raise ValueError("二进制流水线要求 collection.format: binary")
    if (not 0 <= target_character <= 19 or not card_capture and target_character != 9
            or int(data["nearest_projectiles_per_side"]) != 3):
        raise ValueError("旧协议固定萃香；卡牌原始协议可指定角色 0～19，每侧对象始终最多 3 个")
    if not 1 <= int(data.get("npz_compression_level", 1)) <= 9:
        raise ValueError("二进制流水线必须启用 NPZ 压缩，推荐 npz_compression_level: 1")
    count = int(workers if workers is not None else settings.get("workers", 2))
    converters = int(conversion_workers if conversion_workers is not None else data.get("conversion_workers", 1))
    pending_limit = int(settings.get("max_inflight_replays", 4))
    speed = int(settings.get("speed", 64))
    timeout = float(settings.get("replay_timeout_seconds", 300))
    startup_timeout = float(settings.get("startup_timeout_seconds", 60))
    failure_mode = settings.get("on_replay_failure", "continue")
    failure_limit = int(settings.get("max_consecutive_replay_failures", 5))
    if failure_mode not in ("continue", "stop") or failure_limit < 0:
        raise ValueError("on_replay_failure 必须为 continue/stop，max_consecutive_replay_failures 必须非负（0不熔断）")
    if (not 1 <= count <= 16 or not 1 <= converters <= 16 or pending_limit < max(count, converters)
            or not 1 <= speed <= 64 or min(timeout, startup_timeout) <= 0
            or limit is not None and limit < 1):
        raise ValueError("并发、速度、超时、limit 或 max_inflight_replays 配置无效")
    raw_root, output_root = _resolve(settings["capture_dir"]), _resolve(data["output_dir"])
    raw_root, output_root = raw_root.resolve(), output_root.resolve()
    if raw_root == output_root or raw_root.is_relative_to(output_root) or output_root.is_relative_to(raw_root):
        raise ValueError("录制临时目录和 NPZ 目录必须相互独立")
    for root in (raw_root, output_root):
        root.mkdir(parents=True, exist_ok=True)
    source_root = _resolve(settings["replay_dir"]).resolve()
    if source_root == raw_root or source_root.is_relative_to(raw_root):
        raise ValueError("源 REP 不能放在录制临时目录中")
    if not skip_collection and os.name != "nt":
        raise ValueError("游戏录制必须在 Windows 运行；仅转换使用 --skip-collection")
    slots = () if skip_collection else resolve_game_slots(settings, count)
    if card_capture:
        for slot in slots:
            dll = slot.directory / "modules" / "SokuDataBridge" / "SokuDataBridge.dll"
            if not dll.is_file() or b"SokuCardDirectV1" not in dll.read_bytes():
                raise ValueError(f"worker={slot.number} 尚未安装卡牌原始采集 DLL：{dll}；本次未启动游戏")
    initial_weathers = None if skip_collection else load_initial_weathers(settings)
    match_metadata = {}
    if card_capture and not skip_collection and settings.get("replay_metadata_file"):
        for record in json.loads(_resolve(settings["replay_metadata_file"]).read_text(encoding="utf-8")):
            key = str(record["id"])
            if key in match_metadata and match_metadata[key] != record:
                raise ValueError(f"REP {key} 的玩家元数据冲突")
            match_metadata[key] = record
    if initial_weathers is not None:
        require_sync_capability(slots)
    slot_pool = GameSlotPool(slots)
    if skip_collection:
        relatives = [path.relative_to(raw_root).with_suffix(".rep") for path in sorted(raw_root.rglob("*.sokubin"))]
    else:
        relatives = [path.relative_to(source_root) for path in sorted(source_root.rglob("*"))
                     if path.is_file() and path.suffix.lower() == ".rep"]
    if limit is not None:
        relatives = relatives[:limit]
    if not relatives:
        raise FileNotFoundError("未找到待处理的 REP/完整二进制录制；.part 不属于完整录制")
    if len({path.with_suffix("").as_posix().casefold() for path in relatives}) != len(relatives):
        raise ValueError("存在大小写冲突的 REP 名称，无法安全生成 Windows 分片")
    jobs = deque(Job(path.with_suffix("").as_posix(), contained(source_root, path),
                     contained(raw_root, path.with_suffix(".sokubin")),
                     contained(output_root, path.with_suffix(".npz"))) for path in relatives)
    budget = StorageBudget(raw_root, output_root, settings)
    # 只影响文件写入上限，不改变状态、动作、奖励或转换接口。
    config = {**config, "data": {**data, "max_npz_bytes": budget.npz_limit}}
    signature = conversion_signature(config)
    log = output_root / "capture_pipeline.jsonl"
    report = {"total": len(jobs), "converted": 0, "skipped": 0, "failed": 0}
    failures, consecutive_failures = [], 0
    active, converting, ready = {}, {}, deque()
    deferred_probes = set()
    next_job = None
    last_status = 0.0
    with ExitStack() as stack:
        # 同一输出/临时目录不能由两个脚本同时调度或清理。
        for root in sorted((raw_root, output_root)):
            stack.enter_context(FileLock(str(root / ".capture.lock"), timeout=0))
        if slots:
            stack.enter_context(lock_game_slots(slots))
        pool = ProcessPoolExecutor(max_workers=converters)
        try:
            _event(log, "start", workers=count, converters=converters, max_inflight=pending_limit,
                   on_replay_failure=failure_mode, max_consecutive_failures=failure_limit)
            for slot in slots:
                _event(log, "game_slot", worker=slot.number, game=str(slot.executable), cwd=str(slot.directory))
            while jobs or next_job or active or converting or ready:
                for future, (job, provenance) in list(converting.items()):
                    if not future.done():
                        continue
                    try:
                        receipt = future.result()
                    except Exception as error:
                        # 数据/schema转换失败只跳过本份；系统写盘故障及进程池故障仍上报停止。
                        if failure_mode == 'continue' and isinstance(error, ValueError):
                            details = {'replay_id': job.replay_id, 'reason': str(error),
                                       'action': 'preserve_recording_and_skip_conversion'}
                            failures.append(details)
                            report['failed'] += 1
                            del converting[future]
                            _event(log, 'conversion_failed', job, reason=str(error),
                                   action=details['action'])
                            atomic_json(output_root / 'capture_pipeline_report.json',
                                        {**report, 'failures': failures})
                            continue
                        raise RuntimeError(f"{job.replay_id} 转换失败，原始录制保留：{error}") from error
                    _cleanup(job, provenance)
                    report["converted"] += 1
                    del converting[future]
                    _event(log, "npz_ready", job, frames=receipt["frames"], bytes=receipt["npz_bytes"],
                           temporary_removed=True)
                for job, running in list(active.items()):
                    process, started, provenance = running.process, running.started, running.provenance
                    code = process.poll()
                    elapsed = time.monotonic() - started
                    failure = None
                    if job.raw.exists():
                        read_recording(job.raw, materialize=False)
                        _stop_game(process)
                        if running.initial_weather is not None:
                            synced = read_sync_report(job.raw, expected_weather=running.initial_weather,
                                                      expected_pid=process.pid, require_repeat_safe=True)
                            _event(log, "initial_state_applied", job, worker=running.slot.number, **synced)
                        # 游戏进程退出后才释放槽，后续 REP 始终使用这个槽固定的 exe/cwd。
                        slot_pool.release(running.slot)
                        ready.append((job, provenance))
                        del active[job]
                        deferred_probes.discard(job)
                        consecutive_failures = 0
                        _event(log, "recorded", job, worker=running.slot.number, exit_code=process.returncode)
                    elif code is not None:
                        failure = _replay_exit_reason(code)
                    elif elapsed > timeout:
                        failure = f"播放超过 {timeout:g} 秒，终止本 REP 的游戏进程并保留残片"
                    else:
                        try:
                            deferred = _check_partial_recording(job, elapsed, startup_timeout)
                        except TimeoutError as error:
                            failure = str(error)
                            deferred = False
                        if deferred and job not in deferred_probes:
                            deferred_probes.add(job)
                            _event(log, "probe_deferred", job,
                                   worker=running.slot.number,
                                   note="临时文件由游戏占用，继续录制；完成后校验，总播放超时仍生效")
                    if failure is not None:
                        details = _record_failed_game(log, job, running, slot_pool, failure, elapsed)
                        del active[job]
                        deferred_probes.discard(job)
                        report["failed"] += 1
                        failures.append(details)
                        consecutive_failures += 1
                        atomic_json(output_root / "capture_pipeline_report.json", {**report, "failures": failures})
                        # 上限为0时关闭连续失败熔断，单份坏 REP 留下记录后继续。
                        if (failure_mode == "stop" or (failure_limit > 0 and consecutive_failures >= failure_limit)
                                or code in (4, 5, 22, 23, 41, 42, 43, 44)):
                            raise RecordedReplayFailure(
                                f"{job.replay_id} 已登记失败；on_replay_failure={failure_mode}，"
                                f"连续失败 {consecutive_failures}/{failure_limit}，exit={code}，"
                                "停止整批，请先排查回放环境；初始化/收尾文件系统错误不能跳过")
                while ready and len(converting) < converters:
                    allowed, reason = budget.check(len(active), len(active) + len(ready) + len(converting))
                    if not allowed:
                        if not converting and not active:
                            raise OSError(reason + "；完整录制已保留，可腾出空间后 --skip-collection")
                        break
                    job, provenance = ready.popleft()
                    job.output.parent.mkdir(parents=True, exist_ok=True)
                    future = pool.submit(convert_binary_job, str(job.raw), str(job.output), job.replay_id,
                                         config, provenance)
                    converting[future] = (job, provenance)
                    _event(log, "converting", job)
                inflight = len(active) + len(converting) + len(ready)
                if (jobs or next_job) and inflight < pending_limit:
                    if next_job is None:
                        job = jobs.popleft()
                        provenance = _provenance(job, signature, skip_collection,
                                                 "sokubin_v3" if card_capture else "sokubin_v1",
                                                 match_metadata.get(job.replay.stem))
                        next_job = (job, provenance)
                    job, provenance = next_job
                    exists, verified_source = _verify_existing(job, provenance, config)
                    if exists:
                        if verified_source:
                            _cleanup(job, provenance)
                        report["skipped"] += 1
                        _event(log, "skip", job, source_verified=verified_source)
                        next_job = None
                        continue
                    if job.registration.exists():
                        if json.loads(job.registration.read_text(encoding="utf-8")) != provenance:
                            raise ValueError(f"录制登记与当前 REP/配置不一致：{job.registration}")
                    elif (job.raw.exists() or job.partial.exists() or sync_report_path(job.raw).exists()
                          or Path(str(sync_report_path(job.raw)) + ".tmp").exists()):
                        raise ValueError(f"未登记的录制文件禁止自动使用/清理：{job.raw}")
                    if job.raw.exists():
                        read_recording(job.raw, materialize=False)
                        ready.append((job, provenance))
                        next_job = None
                        _event(log, "resume_recording", job)
                        continue
                    if skip_collection:
                        raise FileNotFoundError(job.raw)
                    if slot_pool.available:
                        allowed, reason = budget.check(len(active) + 1, inflight + 1)
                        if allowed:
                            initial_weather = initial_weather_for(job.replay, initial_weathers)
                            if job.partial.exists():
                                if not retry_incomplete:
                                    raise ValueError(f"发现未完成录制 {job.partial}；修正问题后用 --retry-incomplete "
                                                     "删除本任务残片并重播，或手动保留到其他目录")
                                job.partial.unlink()
                                _event(log, "remove_incomplete", job, recoverable=False)
                            sync_files = (sync_report_path(job.raw), Path(str(sync_report_path(job.raw)) + ".tmp"))
                            for sync_file in sync_files:
                                if sync_file.exists():
                                    if not retry_incomplete:
                                        raise ValueError(f"发现旧初始状态凭据 {sync_file}，用 --retry-incomplete 核对登记后重试")
                                    sync_file.unlink()
                            job.raw.parent.mkdir(parents=True, exist_ok=True)
                            atomic_json(job.registration, provenance)
                            slot = slot_pool.acquire()
                            try:
                                process = _start_game(job, slot.executable, speed, budget.capture_limit, initial_weather,
                                                      card_capture=card_capture, target_character=target_character)
                            except BaseException:
                                slot_pool.release(slot)
                                raise
                            active[job] = ActiveGame(process, time.monotonic(), provenance, slot, initial_weather)
                            next_job = None
                            _event(log, "playing", job, worker=slot.number, pid=process.pid, speed=speed,
                                   initial_weather=initial_weather)
                        elif not inflight:
                            raise OSError(reason + "；未启动下一份 REP，现有文件保持不变")
                if time.monotonic() - last_status >= 5:
                    _event(log, "progress", playing=len(active), converting=len(converting), queued=len(ready),
                           remaining=len(jobs) + int(next_job is not None), **report)
                    last_status = time.monotonic()
                time.sleep(0.1)
        except BaseException as error:
            if not isinstance(error, (RecordedReplayFailure, KeyboardInterrupt)):
                report["failed"] += 1
            _event(log, "stopped", error=str(error) or type(error).__name__,
                   note="停止自有游戏进程；已提交转换收尾后退出，未成功录制不发布")
            raise
        finally:
            for running in active.values():
                _stop_game(running.process)
            pool.shutdown(wait=True, cancel_futures=True)
            atomic_json(output_root / "capture_pipeline_report.json", {**report, "failures": failures})
    _event(log, "complete_with_failures" if report["failed"] else "complete", **report)
    return {**report, "failures": failures}
