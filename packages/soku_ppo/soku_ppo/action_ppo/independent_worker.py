"""单个游戏的独立采样进程；只在整场结束时向协调器传输轨迹。"""
import os
import gc
from pathlib import Path
import time
import traceback

import torch

from soku_ppo.action_level.graph import ActionGraph
from soku_ppo.replay_precision import configure_policy_precision
from .audit import Diagnostics, TransitionAudit
from .environment import DecisionEnvironment
from .inference_service import InferenceProxy
from .keyframe_model import KeyframeActorCritic
from .keyframe_cuda import KeyframeCudaInference
from .keyframe_cpu import KeyframeCpuInference
from .learner import Rollout
from .model import contract
from .opponents import OpponentSpec
from .outcomes import OutcomeRecorder
from .remote_learner import encode, decode
from .rollout_codec import pack_rows
from .session import DualSession


def sample_worker(connection, gpu_connection, setup):
    session = audit = outcome = env = None
    config, output = setup["config"], Path(setup["output"])
    version, paused, active = setup["version"], True, False
    gc_was_enabled = gc.isenabled()
    try:
        # 子进程不使用服务器令牌，也不创建 Learner 或优化器。
        os.environ.pop(config.get("learner", {}).get("token_env", "SOKU_ACTION_PPO_TOKEN"), None)
        torch.set_num_threads(config["torch_threads"])
        torch.set_num_interop_threads(1)
        configure_policy_precision()
        torch.manual_seed(config["seed"]+setup["index"])
        if gpu_connection is None:
            rng = torch.get_rng_state()
            model = KeyframeActorCritic(setup["normalization"]).eval().requires_grad_(False)
            model.policy_temperature = float(config["ppo"].get("policy_temperature", 1.0))
            model.load_state_dict(decode(setup["weights"]), strict=True)
            model.to(config["sampling"]["device"])
            model._live_accelerator = (KeyframeCpuInference(model) if config["sampling"]["device"] == "cpu"
                else KeyframeCudaInference(model, config["sampling"]["device"]))
            torch.set_rng_state(rng)
        else:
            model = InferenceProxy(gpu_connection, setup["normalization"], setup["contract"], version,
                                   temperature=config["ppo"].get("policy_temperature", 1.0))
        if contract(model) != setup["contract"]:
            raise ValueError("独立采样器模型合同与协调器不一致")
        if setup.get("rng") is not None:
            torch.set_rng_state(torch.tensor(setup["rng"], dtype=torch.uint8))
        rng = torch.get_rng_state()
        for _ in range(3):
            distribution = torch.distributions.Categorical(logits=torch.zeros(1, setup["contract"]["action_dim"]))
            distribution.log_prob(distribution.sample())
            distribution.entropy()
        torch.set_rng_state(rng)
        spec = OpponentSpec(config["opponent"])
        graph = ActionGraph(Path(config["graph"]))
        if graph.digest != setup["graph_hash"]:
            raise ValueError("独立采样器 Graph 与协调器不一致")
        session = DualSession(setup["pid"], config["restart"], spec)
        audit, metrics = TransitionAudit(output/f"env{setup['index']}"), Diagnostics()
        outcome = OutcomeRecorder(output, setup["index"], setup["revision"], spec.mode)
        env = DecisionEnvironment(session, model, None, graph, audit, metrics,
                                  config["ppo"] | config["reward"], outcome,
                                  decision_mode=config.get("decision_mode", "free"))
        rollout, last_report, last_fresh = Rollout(), 0., time.monotonic()

        def snapshot():
            return dict(pid=setup["pid"], worker_pid=os.getpid(), dropped_frames=session.dropped,
                input_receipts=session.input_receipts, menu=session.menu_status(),
                diagnostics=metrics.snapshot(audit), matches=env.completed_matches,
                full_matches=env.full_matches, rollout_samples=len(rollout.rows),
                audit_records=dict(audit.sides), policy_version=version,
                sampling_backend=setup["sampling_backend"], sampling_device=config["sampling"]["device"],
                inference_pid=setup["inference_pid"])

        connection.send(dict(type="ready", snapshot=snapshot()))
        # 周期垃圾回收放在赛后，避免一次全堆扫描阻塞正在执行的按键序列。
        gc.collect()
        gc.disable()
        while not (output/"STOP").exists():
            if paused or connection.poll():
                if not connection.poll(.1 if paused else 0.):
                    continue
                message = connection.recv()
                if message["type"] == "stop":
                    break
                if message["type"] != "continue":
                    raise ValueError("未知独立采样指令")
                version = message["version"]
                if gpu_connection is None:
                    if "weights" in message:
                        model.load_state_dict(decode(message["weights"]), strict=True)
                        if isinstance(model._live_accelerator, KeyframeCpuInference):
                            model._live_accelerator.refresh_weights()
                    model.clear_inference_cache()
                else:
                    model.set_version(version)
                paused, active, last_fresh = False, True, time.monotonic()
            if not active:
                continue
            outcome.update = version
            before = env.completed_matches
            try:
                row, _, cut = env.tick(timeout=.02)
            except TimeoutError:
                metrics.performance.poll_timeouts += 1
                if time.monotonic()-last_fresh > 30:
                    raise TimeoutError(f"游戏 {setup['pid']} 30 秒没有新鲜状态")
                continue
            last_fresh = time.monotonic()
            if cut:
                rollout.cut()
            if row:
                rollout.append(row)
            if env.completed_matches > before:
                session.release()
                session.base.control.finish_menu_restart()
                rollout.cut()
                connection.send(dict(type="batch", version=version,
                    rows=encode(pack_rows(rollout.rows)), snapshot=snapshot(), rng=torch.get_rng_state().tolist()))
                rollout, paused, active = Rollout(), True, False
                began = time.perf_counter()
                gc.collect()
                metrics.performance.timing("paused_gc", time.perf_counter()-began)
            # 赛后 batch 已包含快照；暂停时不再写进度，避免父进程下发大权重时双向管道互堵。
            if not paused and time.monotonic()-last_report >= 3:
                connection.send(dict(type="progress", snapshot=snapshot()))
                audit.flush_summary()
                last_report = time.monotonic()
    except KeyboardInterrupt:
        connection.send(dict(type="interrupted"))
    except BaseException:
        connection.send(dict(type="error", error=traceback.format_exc()))
    finally:
        if env and env.last_states:
            env.abandon(env.last_states, "独立采样器停止")
        if session:
            session.close()
        if audit:
            audit.close()
        if outcome:
            outcome.close()
        try:
            connection.send(dict(type="stopped", rng=torch.get_rng_state().tolist()))
        except (BrokenPipeError, EOFError, OSError):
            pass
        connection.close()
        if gpu_connection is not None:
            gpu_connection.close()
        if gc_was_enabled:
            gc.enable()
