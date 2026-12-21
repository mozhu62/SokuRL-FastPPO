from __future__ import annotations

import copy
import json
import multiprocessing as mp
import queue
import threading
import time
from concurrent.futures import Future
from datetime import datetime
from pathlib import Path

import torch

from . import checkpoint
from .bridge_control import BridgeControl
from .config import resolve_path, validate
from .control import InstanceGuard
from .decision_rules import DECISION_DEFAULTS
from .exploration import apply_distribution_settings
from .frame_stream import FrameStream
from .parallel_rollout import merge_rollouts, pack, unpack
from .parallel_worker import run_worker
from .remote import remote_update
from .trainer import update
from .learner_progress import LearnerProgress
from .startup_restart import StartupRestart
from .training_controls import CONTROL_VERSION
from . import ppo_debug
from .batched_inference import run_inference_server
from .inference_slots import create_slots
from .parallel_status import publish_parallel_status, publish_waiting_status


def initialize_package(config: dict, resume: str | None, init_from: str | None) -> dict:
    output = resolve_path(config["paths"]["output"])
    last = output / "last.pt"
    if last.exists() and (not resume or resolve_path(resume) != last):
        raise ValueError("输出目录已有模型，请显式续训该目录的 last.pt，或更换 --output")
    if init_from and resolve_path(init_from).is_relative_to(output):
        raise ValueError("模型迁移必须使用新的输出目录")
    torch.manual_seed(int(config["seed"]))
    if resume:
        package = checkpoint.load(resolve_path(resume), config)
        rules_changed = any(package["config"]["ppo"].get(key, value) != config["ppo"][key]
                            for key, value in DECISION_DEFAULTS.items())
        if not config["ppo"].get("no_warmup", False) and (
                rules_changed or package["config"]["rewards"] != config["rewards"]):
            package["critic_warmup_until"] = max(package.get("critic_warmup_until", 0), package["updates"] + 1)
    else:
        package = checkpoint.initialize_from(resolve_path(init_from or config["paths"]["source_checkpoint"]),
                                             config, trusted_dqn=init_from is None)
    change = apply_distribution_settings(package, config)
    if change and resume:
        checkpoint.backup_exploration_change(resolve_path(resume), output)
    if package.pop("action_migrated_now", False) and resume:
        checkpoint.backup_action_migration(resolve_path(resume), output)
    package["config"] = copy.deepcopy(config)
    return package


def preflight(config: dict, pids: list[int]) -> None:
    if len(pids) not in (2, 4) or len(set(pids)) != len(pids) or any(pid <= 0 for pid in pids):
        raise ValueError("必须提供两个或四个不同的有效游戏 PID")
    for pid in pids:
        stream = FrameStream(pid)
        control = None
        try:
            frames, dropped = stream.read(require_resources=False)
            if not frames:
                raise RuntimeError(f"游戏 {pid} 尚未发布 PPO 帧，请启动游戏并加载新版 DLL")
            state = frames[-1][1]
            if not state.initialized or stream.tick_ms() - state.publisherTickMs > 2000:
                raise RuntimeError(f"游戏 {pid} 的帧数据已过期，请确认游戏在后台仍正常运行")
            cfg = config["environment"]
            if not state.inBattle or (int(state.battleMode), int(state.battleSubMode)) != (cfg["battle_mode"], cfg["battle_submode"]):
                raise RuntimeError(
                    f"游戏 {pid} 对战模式不匹配：实际 mode={int(state.battleMode)}, "
                    f"submode={int(state.battleSubMode)}, inBattle={bool(state.inBattle)}；需要 "
                    f"mode={cfg['battle_mode']}, submode={cfg['battle_submode']}"
                )
            if (int(state.left.characterId), int(state.right.characterId)) != (cfg["self_character"], cfg["opponent_character"]):
                raise RuntimeError(
                    f"游戏 {pid} 的角色不匹配：实际为 "
                    f"{int(state.left.characterId)}/{int(state.right.characterId)}，需要 "
                    f"{cfg['self_character']}/{cfg['opponent_character']}"
                )
            if int(state.sceneId) != 5 or int(state.matchState) != 2 or min(state.left.hp, state.right.hp) <= 0:
                raise RuntimeError(f"游戏 {pid} 尚未进入实际对战：scene={int(state.sceneId)}，matchState={int(state.matchState)}")
            control = BridgeControl(config, pid)
        finally:
            if control is not None:
                control.close()
            stream.close()


def wait_preflight(config: dict, pids: list[int], status_path: Path | None = None) -> None:
    """启动即检测状态；遗留结算先续局，其他场景等待人工操作。"""
    if len(pids) not in (2, 4) or len(set(pids)) != len(pids) or any(pid <= 0 for pid in pids):
        raise ValueError("必须提供两个或四个不同的有效游戏 PID")
    last_error = ""
    started_at = time.time()
    published_at = 0.0
    checked_at = 0.0
    startup = StartupRestart(config, pids)
    try:
        while True:
            try:
                message = startup.tick()
                if message is None and time.monotonic() - checked_at >= 0.5:
                    checked_at = time.monotonic()
                    preflight(config, pids)
                    if status_path is not None:
                        publish_waiting_status(status_path, pids, started_at, "游戏就绪，正在加载模型")
                    print(f"{len(pids)} 个游戏均已进入正确战斗，开始初始化训练控制器。", flush=True)
                    return
            except (RuntimeError, OSError) as error:
                message = str(error)
            now = time.monotonic()
            if message is not None:
                # 菜单确认次数不断变化，只低频打印，不逐次按键刷屏。
                if now - published_at >= 5 or (startup.pid is None and message != last_error):
                    print(f"等待战斗就绪：{message}", flush=True)
                    if status_path is not None:
                        publish_waiting_status(status_path, pids, started_at, message)
                    last_error, published_at = message, now
            time.sleep(0.05)
    finally:
        startup.close()


def run_parallel(config: dict, pids: list[int], *, resume: str | None = None,
                 init_from: str | None = None, timeout: float = 180.0,
                 ai_exe: str | None = None, ai_source: str | None = None,
                 ai_script: str = "script/00_reimu_main.ai") -> None:
    # 与旧单环境入口共用桌面级运行锁，禁止两套控制器同时接管游戏或覆盖模型。
    guard = InstanceGuard()
    try:
        validate(config)
        wait_preflight(config, pids, resolve_path(config["paths"]["output"]) / "parallel_status.json")
        # 模型必须在双方控制进程之前完成加载，避免开战后仍在初始化权重。
        package = initialize_package(config, resume, init_from)
        if config["environment"].get("opponent", "cpu") == "external_ai":
            from .external_ai import ExternalAIGroup, prepare
            if not ai_exe or not ai_source:
                raise ValueError("神 AI 模式必须提供 ai_exe / ai_source")
            directory = resolve_path(config["paths"]["output"]) / "opponents" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            manifest = prepare(Path(ai_source), directory, pids, ai_script, Path(ai_exe))
            with ExternalAIGroup(manifest) as opponents:
                _run_parallel(config, pids, timeout=timeout, opponents=opponents, initial_package=package)
        else:
            _run_parallel(config, pids, timeout=timeout, initial_package=package)
    finally:
        guard.close()


def _run_parallel(config: dict, pids: list[int], *, resume: str | None = None,
                  init_from: str | None = None, timeout: float = 180.0, opponents=None,
                  initial_package: dict | None = None) -> None:
    validate(config)
    try:
        preflight(config, pids)
    except (RuntimeError, OSError):
        # 加载模型期间游戏也可能结束；再次检测到结算时仍先续局，不直接退出启动。
        wait_preflight(config, pids, resolve_path(config["paths"]["output"]) / "parallel_status.json")
    package = initial_package if initial_package is not None else initialize_package(config, resume, init_from)
    package.setdefault("bc_warmup_matches_completed", 0)
    opponent_info = copy.deepcopy(opponents.manifest["opponent"] if opponents else {"kind": "cpu"})
    previous_opponent = package.get("opponent", {"kind": "cpu"})
    if previous_opponent != opponent_info and not config["ppo"].get("no_warmup", False):
        # 只改预热计数，不重建模型/优化器；所有 Worker 从全新轨迹起步。
        package["critic_warmup_until"] = max(package.get("critic_warmup_until", 0), package["updates"] + 1)
    package["opponent"] = opponent_info
    if opponents:
        opponents.check(handshake=True, muted=True)
    output = resolve_path(config["paths"]["output"])
    session = output / "parallel" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    session.mkdir(parents=True)
    started_at = time.time()
    status_path = output / "parallel_status.json"
    context = mp.get_context("spawn")
    stop = context.Event()
    start_gate = context.Event()
    outgoing = context.Queue()
    incoming = [context.Queue(maxsize=2) for _ in pids]
    independent = config["actor"]["inference_mode"] == "independent"
    inference_requests = inference_commands = inference_acknowledgements = inference_ready = None
    inference_responses = [None for _ in pids]
    inference_slots = [None for _ in pids]
    inference_process = None
    channels = [outgoing, *incoming]
    actors = copy.deepcopy(package)
    # Worker 不需要优化器、参考模型等学习器专属状态。
    actors.update(optimizer=None, reference_weights=None, actor_rng=None)
    package_bytes = pack(actors)
    worker_config = copy.deepcopy(config)
    worker_config["actor"].pop("inference_service_device", None)
    if not independent:
        # 独立模式不创建中央服务或共享推理槽；每个 Worker 直接使用配置中的设备。
        inference_requests = context.Queue()
        inference_responses = [context.Queue(maxsize=2) for _ in pids]
        inference_commands = context.Queue(maxsize=1)
        inference_acknowledgements = context.Queue(maxsize=1)
        inference_ready = context.Event()
        inference_slots = create_slots(context, package["spec"], len(pids))
        channels.extend([inference_requests, *inference_responses,
                         inference_commands, inference_acknowledgements])
        worker_config["actor"]["inference_service_device"] = config["actor"]["device"]
        worker_config["actor"]["device"] = "cpu"
        inference_process = context.Process(
            target=run_inference_server,
            args=(config, actors, inference_requests, inference_responses, inference_commands,
                  inference_acknowledgements, inference_ready, stop, inference_slots),
            name="ppo-gpu-inference",
        )
    processes = [context.Process(target=run_worker,
                                 args=(worker_config, package_bytes, index, pid, outgoing, incoming[index], stop, start_gate,
                                       inference_requests, inference_responses[index], inference_slots[index]),
                                 name=f"ppo-env-{index}") for index, pid in enumerate(pids)]
    batches: dict[int, dict] = {}
    counters = [(0, 0) for _ in pids]
    progress = [time.monotonic()] * len(pids)
    heartbeat = progress.copy()
    observed_steps = [0] * len(pids)
    restart_states = [None] * len(pids)
    restart_warnings = [0.0] * len(pids)
    statuses = {}
    ready_workers: set[int] = set()
    controls_released = False
    committed: set[int] = set(range(len(pids)))
    learning = None
    learning_thread = None
    cancel_learning = threading.Event()
    printed_at = 0.0
    next_snapshot = package["env_steps"] + config["recording"]["save_every_steps"]
    package["parallel"] = {"num_envs": len(pids), "steps_per_env": config["ppo"]["rollout_steps"],
                           "pids": pids, "inference_mode": config["actor"]["inference_mode"]}
    checkpoint.save(package, output / "last.pt")
    started = []
    terminal_error = ""
    learner_progress = LearnerProgress()

    def publish_status(stage: str) -> None:
        publish_parallel_status(status_path, stage=stage, package=package, pids=pids,
                                statuses=statuses, batches=batches, session=session,
                                started_at=started_at, error=terminal_error,
                                training_progress=learner_progress.snapshot() if learning is not None else None)

    publish_status("starting")

    def learn(snapshot: dict, payloads: list, future: Future):
        try:
            decoded = []
            for index in range(len(payloads)):
                learner_progress.update({"phase": f"解包环境 {index} 的轨迹"})
                raw, payloads[index] = payloads[index], None
                decoded.append(unpack(raw))
                del raw
            learner_progress.update({"phase": "合并两侧独立轨迹"})
            batch = merge_rollouts(decoded, pids, snapshot["policy_version"])
            del decoded
            print(f"{len(pids)} 环境合并：{len(batch['data']['action'])} 条决策，"
                  f"开始更新策略 {snapshot['policy_version']}", flush=True)
            if config["recording"]["save_rollouts"]:
                learner_progress.update({"phase": "保存本场轨迹"})
                checkpoint.save(batch, session / "rollouts" / f"policy_{snapshot['policy_version']:06d}.pt")
            learner_progress.update({"phase": "远程学习器处理中" if config["learner"]["mode"] == "remote"
                                     else "校验轨迹并初始化学习器"})
            future.set_result(remote_update(snapshot, batch) if config["learner"]["mode"] == "remote" else
                              update(snapshot, batch, config["learner"]["device"], cancel_event=cancel_learning,
                                     progress_callback=learner_progress.update))
        except BaseException as error:
            future.set_exception(error)

    try:
        if inference_process is not None:
            inference_process.start()
            print("中央推理正在加载模型并预捕获 CUDA Graph；完成前保持双方输出关闭。", flush=True)
            while not inference_ready.wait(timeout=0.2):
                try:
                    startup = inference_acknowledgements.get_nowait()
                except queue.Empty:
                    startup = {}
                if "error" in startup:
                    raise RuntimeError(f"中央推理初始化失败：{startup['error']}")
                if stop.is_set() or not inference_process.is_alive():
                    raise RuntimeError(f"中央推理初始化中止，退出码 {inference_process.exitcode}")
        else:
            print(f"独立推理：{len(pids)} 个 Worker 各持一份模型，设备={config['actor']['device']}；"
                  "不启动中央推理服务、不跨环境组 batch；真实历史预热完成后统一放行。", flush=True)
        for process in processes:
            process.start()
            started.append(process)
        while True:
            now = time.monotonic()
            if inference_process is not None and not inference_process.is_alive():
                raise RuntimeError(f"中央推理进程退出，退出码 {inference_process.exitcode}")
            if opponents:
                opponents.check()
            if stop.is_set():
                raise RuntimeError("某个环境已停止；停止所有采样器，保留最后已提交模型。详情见 workers/env_*/train_ 日志")
            for index, process in enumerate(processes):
                if not process.is_alive():
                    raise RuntimeError(f"环境 {index} 进程已退出，退出码 {process.exitcode}")
            try:
                message = outgoing.get(timeout=0.2)
            except queue.Empty:
                message = None
            if message is not None:
                index = message["env_id"]
                heartbeat[index] = now
                if message["kind"] == "error":
                    raise RuntimeError(f"环境 {index}：{message['message']}")
                if message["kind"] == "ready":
                    if message["version"] != package["policy_version"] or message["pid"] != pids[index]:
                        raise ValueError("环境就绪消息的 PID 或策略版本错误")
                    ready_workers.add(index)
                if message["kind"] == "status":
                    statuses[index] = message
                    restart = message.get("restart", {})
                    stage = (restart.get("scene_id"), restart.get("match_state"), restart.get("phase"))
                    if stage != restart_states[index]:
                        restart_states[index] = stage
                        # 只把实际场景/状态迁移视为进展，重复发送确认不刷新停滞计时。
                        progress[index] = now
                    if message["steps"] > observed_steps[index]:
                        observed_steps[index] = message["steps"]
                        progress[index] = now
                elif message["kind"] == "committed":
                    if message["version"] != package["policy_version"] or index in committed:
                        raise ValueError("环境确认了错误的策略版本")
                    committed.add(index)
                elif message["kind"] == "batch":
                    if learning is not None or index not in committed or index in batches or message["version"] != package["policy_version"] or message["pid"] != pids[index]:
                        raise ValueError("环境重复提交、PID 或策略版本错误")
                    batches[index] = message
            if not controls_released and len(ready_workers) == len(pids):
                # 2P 与 1P 都已静默初始化；先发出两个门控信号，再验证实际启用握手。
                if opponents:
                    opponents.release()
                start_gate.set()
                if opponents:
                    opponents.wait_active()
                controls_released = True
                print(f"{len(pids)} 个 PPO Worker 与对手均已就绪，控制输出已统一放行。", flush=True)
            if learning is None and len(batches) == len(pids):
                # 解包、合并和轨迹写盘也放入学习线程，主循环继续维护心跳并报告具体阶段。
                payloads = [batches[i].pop("batch") for i in range(len(pids))]
                snapshot = copy.deepcopy(package)
                snapshot["env_steps"] += sum(batches[i]["steps"] - counters[i][0] for i in range(len(pids)))
                snapshot["game_frames"] += sum(batches[i]["frames"] - counters[i][1] for i in range(len(pids)))
                learning = Future()
                learner_progress.reset()
                learning_thread = threading.Thread(target=learn, args=(snapshot, payloads, learning), daemon=True)
                learning_thread.start()
                print("所有环境已提交：准备训练；训练完成并同步新模型后自动按 Z 续局。", flush=True)
                del payloads, snapshot
            if learning is not None and learning.done():
                result, metrics = learning.result()
                # 更新计算期间也持续监测；故障后未提交更新绝不能覆盖 last.pt。
                if opponents:
                    opponents.check()
                if stop.is_set():
                    raise RuntimeError("环境停止，丢弃未提交更新")
                if (result["policy_version"] != package["policy_version"] + 1 or
                        result["updates"] != package["updates"] + 1 or result["spec"] != package["spec"] or
                        result["config"] != config or metrics.get("training_control_version") != CONTROL_VERSION):
                    raise ValueError("学习器返回了不兼容的策略、配置或训练协议")
                if any(not torch.isfinite(value).all() for value in result["weights"].values()):
                    raise ValueError("更新产生非有限权重，保留旧模型")
                if package["updates"] < package.get("critic_warmup_until", 0):
                    if not metrics.get("critic_only") or not metrics.get("policy_fixed"):
                        raise ValueError("学习器未执行要求的 Critic 预热，请同步服务器训练代码")
                    if any(not torch.equal(value, result["weights"][name]) for name, value in package["weights"].items()
                           if not name.startswith("value_head.")):
                        raise ValueError("Critic 预热修改了策略权重，拒绝提交")
                result["opponent"] = copy.deepcopy(opponent_info)
                result["parallel"] = copy.deepcopy(package["parallel"])
                # 学习器按实际完成的小局计数；一份整场轨迹可能包含 2～3 个小局。
                if "completed_rounds" not in metrics:
                    raise ValueError("学习器缺少小局计数，请同步服务器审计版本代码")
                print(f"策略 {result['policy_version']} 更新完成，正在保存并下发新模型。", flush=True)
                checkpoint.save(result, output / "last.pt")
                package = result
                ppo_debug.report_update(package, metrics)
                trace = metrics.pop("decision_trace", None)
                if trace is not None:
                    checkpoint.save(trace, session / "reward_traces" / f"policy_{package['policy_version']:06d}.pt")
                with (session / "updates.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps({"version": package["policy_version"], "metrics": metrics}, ensure_ascii=False) + "\n")
                if package["env_steps"] >= next_snapshot:
                    checkpoint.save(package, output / "snapshots" / f"step_{package['env_steps']:09d}.pt")
                    next_snapshot = package["env_steps"] + config["recording"]["save_every_steps"]
                publication = pack({name: package[name] for name in (
                    "weights", "spec", "policy_version", "updates", "bc_warmup_matches_completed"
                )})
                counters = [(batches[i]["steps"], batches[i]["frames"]) for i in range(len(pids))]
                batches.clear()
                committed.clear()
                learning = None
                progress = [time.monotonic()] * len(pids)
                if inference_process is not None:
                    inference_commands.put({"kind": "weights", "payload": pack({"weights": package["weights"]}),
                                            "version": package["policy_version"]}, timeout=5)
                    acknowledgement = inference_acknowledgements.get(timeout=30)
                    if acknowledgement.get("version") != package["policy_version"]:
                        raise RuntimeError("中央GPU推理服务未确认新策略")
                for channel in incoming:
                    channel.put(publication, timeout=5)
                print(f"策略 {package['policy_version']} 已下发；各环境加载完成后自动续局。", flush=True)
                publish_status("running")
            for index in range(len(pids)):
                if now - heartbeat[index] > timeout:
                    raise RuntimeError(f"环境 {index} 长时间无响应，已停止整组训练")
                if learning is None and index not in batches and now - progress[index] > timeout:
                    restart = statuses.get(index, {}).get("restart", {})
                    if restart.get("phase") in ("settlement", "select", "loading", "battle_transition"):
                        # 菜单等待不等于 Worker 失联；保留上面的心跳检查，继续当前 PID 的续局。
                        if now - restart_warnings[index] >= 30:
                            restart_warnings[index] = now
                            print(f"环境 {index} 仍在自动续局：{restart.get('phase')}，"
                                  f"scene={restart.get('scene_id')} match={restart.get('match_state')}；继续等待", flush=True)
                        continue
                    raise RuntimeError(f"环境 {index} 超过 {timeout:g} 秒没有样本或场景进展：{statuses.get(index)}")
            if now - printed_at > 5:
                printed_at = now
                if learning is not None:
                    print(learner_progress.describe(), flush=True)
                publish_status("updating" if learning is not None else "running" if controls_released else "starting")
                rows = " | ".join(
                    f"env{i}/PID{pid}: {statuses.get(i, {}).get('state', 'starting')} "
                    f"steps={observed_steps[i]} device={statuses.get(i, {}).get('device', '?')} "
                    f"backend={statuses.get(i, {}).get('inference_backend', '?')} "
                    f"batch={statuses.get(i, {}).get('inference_batch_size', '?')}"
                    for i, pid in enumerate(pids)
                )
                print(f"policy={package['policy_version']} update={package['updates']} | {rows}", flush=True)
    except KeyboardInterrupt:
        print(f"正在停止 {len(pids)} 个环境；仅保存最后已提交策略。", flush=True)
    except Exception as error:
        terminal_error = f"{type(error).__name__}: {error}"
        raise
    finally:
        stop.set()
        cancel_learning.set()
        if opponents:
            opponents.stop()
        if learning_thread is not None:
            learning_thread.join(timeout=1)
        for process in started:
            process.join(timeout=3)
        for process in started:
            if process.is_alive():
                # 只终止本程序创建的采样进程，不关闭用户的游戏；DLL 心跳超时会松键。
                process.terminate()
                process.join(timeout=2)
        if inference_process is not None and inference_process.pid is not None:
            inference_process.join(timeout=3)
            if inference_process.is_alive():
                inference_process.terminate()
                inference_process.join(timeout=2)
        checkpoint.save(package, output / "last.pt")
        publish_status("error" if terminal_error else "stopped")
        for channel in channels:
            channel.cancel_join_thread()
            channel.close()
        print(f"共享模型已保存：{output / 'last.pt'}", flush=True)
