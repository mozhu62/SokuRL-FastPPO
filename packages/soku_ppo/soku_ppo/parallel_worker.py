from __future__ import annotations

import copy
import json
import os
import queue
import time
from concurrent.futures import Future

import torch

from .bridge_control import BridgeControl
from .config import config_hash
from .models import ActorCritic
from .macro_actions import BUTTON_SCHEMA
from .parallel_rollout import pack, unpack
from .rollout import Rollout
from .runtime import Runtime
from .batched_inference import BatchedInferenceProxy
from .continuous_inference import ContinuousInferenceProxy
from .independent_inference import IndependentInference
from .worker_status import compact_status
from . import ppo_debug


class ParallelWorker(Runtime):
    detailed_status = False
    def __init__(self, config: dict, package: dict, env_id: int, pid: int, outgoing, incoming,
                 inference_requests=None, inference_response=None, inference_slot=None):
        self.env_id, self.target_pid = env_id, pid
        self.outgoing, self.incoming = outgoing, incoming
        self.transfer_future = None
        local_config = copy.deepcopy(config)
        local_config["paths"]["output"] += f"/workers/env_{env_id}"
        super().__init__(local_config, initial_package=package)
        # 单环境 GUI 仍保留完整快照；并行入口没有消费者读取这些嵌套展示数据。
        self.status = compact_status(self.status)
        # 只降低并行 Worker 的动作展示频率；动作计数与轨迹仍逐次记录。
        self.action_display_interval = 0.2
        self.last_action_display_at = 0.0
        if inference_requests is not None:
            proxy_type = (ContinuousInferenceProxy if config["actor"].get("inference_schedule", "fixed") == "fixed"
                          else BatchedInferenceProxy)
            self.inference = proxy_type(
                env_id, self.actor.context_frames, inference_requests, inference_response,
                self.package["policy_version"],
                inference_slot,
                asynchronous=True,
            )
        if isinstance(self.inference, IndependentInference):
            # 分布仍是同一个 masked temperature/uniform 策略；CPU RNG 序列与旧 CUDA 序列不同。
            self.generator = torch.Generator(device="cpu")
        # 每个进程拥有独立 RNG；不能继承相同 actor_rng 导致四局完全同采样。
        self.generator.manual_seed(int(config["seed"]) + env_id * 100003)
        self.env_steps = self.game_frames = 0
        self.next_save = config["recording"]["save_every_steps"]

    def _create_control(self):
        return BridgeControl(self.config, self.target_pid)

    def _create_stream(self):
        from .frame_capture import CapturedFrameStream
        return CapturedFrameStream(self.target_pid, self.live_diagnostics)

    def _create_inference(self, model):
        if self.config["actor"].get("inference_mode") == "independent":
            return IndependentInference(
                model, self.device,
                cuda_graph=bool(self.config["actor"].get("tcn_cuda_graph", True)),
                amp=bool(self.config["actor"].get("amp", False)),
                fused_single_frame=self.config["actor"].get("fused_single_frame", True),
            )
        return super()._create_inference(model)

    def _save(self, snapshot: bool = False) -> None:
        # 模型和优化器只有中央学习器有权保存，Worker 只写自己的对局日志。
        pass

    def _publish(self, **values) -> None:
        published = compact_status(values)
        # 控制状态、异常和配置反馈即时发布，不与动作展示的限频绑定。
        for name in ("env_steps", "game_frames", "accepted_samples", "rejected_samples"):
            if hasattr(self, name):
                published[name] = getattr(self, name)
        if hasattr(self, "package"):
            published.update(updates=self.package["updates"], policy_version=self.package["policy_version"])
        with self.lock:
            self.status = {**self.status, **published}

    def _decide(self, serial: int, payload) -> None:
        # 已提交批次后禁止旧策略继续请求中央推理，否则会与新权重提交发生竞态。
        if self.future is not None:
            self.live_diagnostics.count("wait_update")
            self.control.release_battle()
            return
        super()._decide(serial, payload)

    def _begin_update(self) -> None:
        if self.future is not None or len(self.rollout) == 0:
            return
        match_update = self.config["ppo"].get("update_on_match_end", False)
        if match_update and not self.match_finished:
            return
        if match_update and len(self.rollout) < 2:
            self.recorder.event("match_skipped", reason="整场有效样本不足两条", samples=len(self.rollout))
            self.rollout = Rollout()
            return
        if (not match_update and not self.config["ppo"].get("update_on_round_end", False) and
                len(self.rollout) < self.config["ppo"]["rollout_steps"]):
            return
        if not match_update and self.config["ppo"].get("update_on_round_end", False) and self.round_open:
            return
        if isinstance(self.inference, ContinuousInferenceProxy):
            # 先停止发布并切换代次；尚在 GPU 上的旧结果只能被丢弃，不能进入新模型轨迹。
            self.inference.suspend()
        if isinstance(self.inference, BatchedInferenceProxy) and self.inference.inflight is not None:
            # 提交轨迹前排空旧版本请求，中央学习器随后才允许替换权重。
            self.inference.invalidate()
            self.inference._receive()
            if self.inference.inflight is not None:
                return
        collected, self.rollout = self.rollout, Rollout()
        collected.cut()
        if self.pending is not None:
            self.pending.collecting = False
        self.future = Future()
        version = self.package["policy_version"]
        steps, frames = self.env_steps, self.game_frames
        spec = copy.deepcopy(self.package["spec"])

        def submit():
            batch = collected.export(policy_version=version, reward_hash=self.reward_hash,
                                     action_schema=spec.get("action_schema", BUTTON_SCHEMA), action_ids=spec["action_ids"],
                                     execution_hash=config_hash(self.config["actions"]),
                                     policy_distribution=spec["policy_distribution"])
            memory = batch["policy_memories"]
            stored_bytes = sum(memory[key].numel() * memory[key].element_size() for key in ("frames", "starts"))
            if "raw_frames" in memory:
                raw = memory["raw_frames"]
                stored_bytes += sum(value.numel() * value.element_size() for value in raw["observations"].values())
                stored_bytes += sum(raw[key].numel() * raw[key].element_size() for key in ("starts", "segments"))
            dense_bytes = len(collected) * self.actor.memory_dim * memory["frames"].element_size()
            self.recorder.event("match_submitted", samples=len(collected), policy_version=version,
                                history_bytes=stored_bytes, original_history_bytes=dense_bytes)
            print(f"轨迹提交 env{self.env_id}：{len(collected)} 条决策，历史占用 "
                  f"{stored_bytes / 1048576:.1f} MiB（原展开 {dense_bytes / 1048576:.1f} MiB）；等待统一更新", flush=True)
            self.outgoing.put({"kind": "batch", "env_id": self.env_id, "pid": self.target_pid,
                               "version": version, "steps": steps, "frames": frames, "batch": pack(batch)})

        self.transfer_future = self._submit(submit)
        self._publish(state="waiting_peers", message="本环境采样完成，等待全部环境统一更新")

    def _poll_update(self) -> None:
        if self.transfer_future is not None and self.transfer_future.done():
            self.transfer_future.result()
            self.transfer_future = None
        try:
            message = self.incoming.get_nowait()
        except queue.Empty:
            return
        result = unpack(message)
        if self.future is None or result["policy_version"] != self.package["policy_version"] + 1:
            raise ValueError("中央策略版本与环境等待版本不匹配")
        if result["spec"] != self.package["spec"] or result["updates"] != self.package["updates"] + 1:
            raise ValueError("中央模型结构或更新计数不匹配")
        if any(not torch.isfinite(value).all() for value in result["weights"].values()):
            raise ValueError("中央模型包含非有限权重")
        independent = isinstance(self.inference, IndependentInference)
        candidate = self.actor if independent else ActorCritic(result["spec"]).to(self.device).eval()
        if not independent:
            candidate.load_state_dict(result["weights"], strict=True)
        self._cut("并行策略同步", reset_history=True)
        self._mark_round_dirty("并行策略同步，当前小局含未采样过渡段")
        self._discard_staged_round("并行策略同步")
        self.rollout = Rollout()
        self.actor = candidate
        if independent:
            self.inference.load_weights(result["weights"])
        elif isinstance(self.inference, BatchedInferenceProxy):
            self.inference.version = result["policy_version"]
            if isinstance(self.inference, ContinuousInferenceProxy):
                self.inference.resume_version()
            else:
                self.inference.reset()
        else:
            self.inference = self._create_inference(candidate)
        self.package.update(
            weights=result["weights"], policy_version=result["policy_version"], updates=result["updates"],
            bc_warmup_matches_completed=result.get("bc_warmup_matches_completed", 0),
        )
        self.policy_memory = candidate.initial_memory(1, self.device)
        self.memory_reset_pending = True
        self.future = None
        self.workbench.batch_started_at = time.monotonic()
        self.recorder.event("parallel_policy_committed", env_id=self.env_id, version=result["policy_version"])
        print(f"env{self.env_id} 已加载策略 {result['policy_version']}，允许自动按 Z 进入下一场。", flush=True)
        self.outgoing.put({"kind": "committed", "env_id": self.env_id, "version": result["policy_version"]})


def run_worker(config: dict, package_bytes: bytes, env_id: int, pid: int, outgoing, incoming, stop, start_gate,
               inference_requests=None, inference_response=None, inference_slot=None) -> None:
    runtime = None
    try:
        torch.set_num_interop_threads(1)
        runtime = ParallelWorker(config, unpack(package_bytes), env_id, pid, outgoing, incoming,
                                 inference_requests, inference_response, inference_slot)
        print(f"Worker env{env_id}/游戏PID{pid}: worker_pid={os.getpid()} "
              f"inference_mode={config['actor'].get('inference_mode', 'central')} "
              f"device={config['actor'].get('inference_service_device', str(runtime.device))} "
              "optimization=E "
              f"fused_single_frame={getattr(runtime.inference, 'single', None) is not None} "
              "detailed_status=False 回读分类已启用", flush=True)
        runtime.start()
        armed = False
        ready_reported = False
        diagnostic_at = 0.0
        previous_diagnostic_counts = {}
        while runtime.thread.is_alive() and not stop.wait(0.5):
            ready = runtime.stream is not None and runtime.stream.address is not None and runtime.control is not None
            if isinstance(runtime.inference, BatchedInferenceProxy):
                ready = ready and runtime.inference.last_batch_size > 0
            elif isinstance(runtime.inference, IndependentInference):
                ready = ready and runtime.inference.startup_ready
            if ready and not ready_reported:
                outgoing.put({"kind": "ready", "env_id": env_id, "pid": pid,
                              "version": runtime.package["policy_version"]})
                ready_reported = True
            if ready and start_gate.is_set() and not armed:
                armed = runtime.resume()
            state = runtime.snapshot()
            if time.monotonic() - diagnostic_at >= 5:
                interval = time.monotonic() - diagnostic_at if diagnostic_at else None
                diagnostic_at = time.monotonic()
                report = {
                    "time": time.time(), "env_id": env_id, "pid": pid, "worker_pid": os.getpid(),
                    "timing_schema": 3, "worker_optimization_stage": "E",
                    "inference_mode": config["actor"].get("inference_mode", "central"),
                    "policy_version": runtime.package["policy_version"], "state": state.get("state"),
                    "backend": runtime.inference.last_backend, "interval_s": interval,
                    "runtime": runtime.live_diagnostics.snapshot(),
                    "inference": runtime.inference.diagnostics.snapshot()
                    if hasattr(runtime.inference, "diagnostics") else {},
                }
                counts = report["runtime"]["counts"]
                delta = {key: value - previous_diagnostic_counts.get(key, 0) for key, value in counts.items()}
                previous_diagnostic_counts = counts.copy()
                report["interval_counts"] = delta
                report["sent_per_second"] = delta.get("sent", 0) / interval if interval else None
                if ppo_debug.enabled(config, "ppo_stats") and interval:
                    ppo_debug.emit(None, "FREQUENCY", dict(env_id=env_id, pid=pid,
                        game_capture_hz=delta.get("captured_frames", 0) / interval,
                        policy_send_hz=report["sent_per_second"],
                        action_repeat_min_frames=config["environment"]["action_repeat_frames"],
                        actual_duration_frames_p95=runtime.timing.snapshot().get("action_duration_frames_p95"),
                        state=state.get("state")))
                with (runtime.session / "live_diagnostics.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(report, ensure_ascii=False) + "\n")
                infer = report["inference"].get("metrics", {})
                timings = report["runtime"]["metrics"]
                def p95(metrics, name):
                    row = metrics.get(name)
                    return f"{row['p95']:.2f}" if row else "-"
                forward = "steady_forward_ms" if isinstance(runtime.inference, IndependentInference) else "roundtrip_ms"
                hz = f"{report['sent_per_second']:.1f}" if interval else "-"
                if runtime.future is None or delta.get("sent", 0):
                    print(f"关键耗时 env{env_id} 最近5秒 P95(ms): "
                          f"推理={p95(infer, forward)} 采样={p95(timings, 'policy_sampling_ms')} "
                          f"决策={p95(timings, 'decide_total_ms')} "
                          f"观测到发送={p95(timings, 'observation_to_send_ms')} "
                          f"回读领取={p95(timings, 'readback_observed_ms')} "
                          f"send_hz={hz} ack+={delta.get('readback_confirmed', 0)} "
                          f"无后帧+={delta.get('unconfirmed:no_post_send_frame', 0)} "
                          f"不匹配+={delta.get('unconfirmed:input_mismatch', 0)}", flush=True)
            outgoing.put({"kind": "status", "env_id": env_id, "pid": pid,
                          "worker_pid": os.getpid(),
                          "state": state.get("state"), "steps": runtime.env_steps,
                          "version": runtime.package["policy_version"],
                          "device": runtime.config["actor"].get("inference_service_device", str(runtime.device)),
                          "inference_backend": runtime.inference.last_backend,
                          "inference_batch_size": getattr(runtime.inference, "last_batch_size", 1),
                          "inference_schedule": getattr(runtime.inference, "last_schedule", {}),
                          "restart": dict(runtime.restart.diagnostics),
                          "control_detail": state.get("control_detail"),
                          "message": state.get("error") or state.get("message", "")})
            if armed and runtime.control is not None and not runtime.control.active.is_set():
                state = runtime.snapshot()
                raise RuntimeError(state.get("error") or runtime.control.reason or "环境已暂停")
        if not stop.is_set():
            raise RuntimeError(runtime.snapshot().get("message", "环境采样线程退出"))
    except BaseException as error:
        print(f"环境 {env_id}/PID {pid} 停止：{type(error).__name__}: {error}", flush=True)
        outgoing.put({"kind": "error", "env_id": env_id, "message": f"{type(error).__name__}: {error}"})
        stop.set()
    finally:
        if runtime is not None:
            runtime.command("stop")
            runtime.thread.join(timeout=10)
        # 停止时不等待无人消费的大批轨迹刷入管道，避免 Worker 挂在进程退出阶段。
        outgoing.cancel_join_thread()
