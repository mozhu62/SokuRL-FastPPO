from __future__ import annotations

import copy
import json
import queue
import threading
import time
import traceback
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from soku_ai.live.observation import LiveStateUnavailable

from . import checkpoint
from .action_roles import grouped_action_counts, role_probabilities, validate_required_actions
from .config import config_hash, parse_epoch_count, resolve_path, validate
from .control import SafeControl, MenuRestart, input_readback
from .frame_stream import FrameStream
from .live_diagnostics import LiveDiagnostics, timed_method
from .models import ActorCritic, device_for
from .metrics import MetricsTracker
from .goal_metrics import ApproachMetrics
from .model_transfer import print_report
from .diagnostic_logging import write_update_diagnostics
from .compact_observation import CompactObservationBuilder
from .input_schema import observation_shapes
from .macro_actions import MACRO_SCHEMA, BUTTON_SCHEMA, COMMAND_BY_ID, decision_window_open
from .macro_execution import MacroExecution
from .remote import remote_update
from .rewards import RewardEngine, outcome_between
from .rollout import Rollout
from .telemetry import Recorder, summarize
from .trainer import update
from .timing_quality import TimingQuality
from .decision_rules import DECISION_DEFAULTS, DECISION_RULE_VERSION, DecisionRules, deep_hitstop, input_signature, same_frozen_pose
from .reward_trace import battle_summary, build_trace, trace_context, write_trace
from .damage_sources import DamageSources
from .exploration import apply_distribution_settings, distribution_settings
from .policy_masking import exploration_statistics
from .workbench_runtime import Workbench
from .workbench_experiments import cache_batch
from .training_controls import CONTROL_VERSION
from .streaming_inference import StreamingActorCritic
from .policy_masking import masked_distribution
from . import ppo_debug
from .sample_acceptance import classify_sample
from .terminal_transition import close_terminal_tail


@dataclass
class Pending:
    observation: dict
    action: int
    raw_action: int
    log_prob: float
    value: float
    start_serial: int
    sent_after_serial: int
    start_frame: int
    expected: tuple
    collecting: bool
    policy_memory: torch.Tensor | None
    episode_start: bool = False
    frames: int = 0
    reward: float = 0.0
    ack: bool = False
    ack_frames: int = -1
    parts: dict = field(default_factory=dict)
    observation_tick_ms: int = 0
    send_tick_ms: int = 0
    send_lag_frames: int = 0
    ack_serial: int = -1
    post_send_observations: int = 0
    last_readback: tuple = ()
    observed_action_id: int = -1
    policy_trainable: bool = True
    frozen_input: tuple = ()
    idle_limited: bool = False
    idle_frames: int = 0
    action_changes: list = field(default_factory=list)
    execution: MacroExecution | None = None
    reward_events: list = field(default_factory=list)
    start_state: dict = field(default_factory=dict)
    exploration: dict = field(default_factory=dict)
    raw_policy_window: tuple | None = None


class Runtime:
    def __init__(self, config: dict, resume: str | None = None, evaluation: bool = False, init_from: str | None = None,
                 *, initial_package: dict | None = None) -> None:
        validate(config)
        self.config = copy.deepcopy(config)
        self.evaluation = evaluation
        self.output = resolve_path(config["paths"]["output"])
        self.output.mkdir(parents=True, exist_ok=True)
        try:
            self.best_report = json.loads((self.output / "best.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            self.best_report = {}
        if not resume and not evaluation and (self.output / "last.pt").exists():
            raise ValueError("输出目录已有 last.pt。请指定 --resume，或更改 paths.output 开新实验，避免覆盖旧训练。")
        if resume and not evaluation and (self.output / "last.pt").exists() and not resolve_path(resume).is_relative_to(self.output):
            raise ValueError("输出目录已有另一实验的 last.pt；请改用该目录模型续训，或更换 paths.output，禁止跨实验覆盖。")
        torch.set_num_threads(int(config["actor"]["torch_threads"]))
        torch.manual_seed(int(config["seed"]))
        self.device = device_for(config["actor"]["device"])
        if resume and init_from:
            raise ValueError("--resume 与 --init-from 不能同时使用")
        if init_from and resolve_path(init_from).is_relative_to(self.output):
            raise ValueError("partial-load 必须使用新的 paths.output，不能覆盖源模型目录")
        if initial_package is not None:
            if resume or init_from:
                raise ValueError("共享策略初始化不能同时指定模型文件")
            self.package = copy.deepcopy(initial_package)
        elif resume:
            self.package = checkpoint.load(resolve_path(resume), config)
            rules_changed = any(self.package["config"]["ppo"].get(name, default) != config["ppo"][name]
                                for name, default in DECISION_DEFAULTS.items())
            if self.package["config"]["rewards"] != config["rewards"] or rules_changed:
                self.package["critic_warmup_until"] = max(
                    int(self.package.get("critic_warmup_until", 0)), self.package["updates"] + 1)
        else:
            source = resolve_path(init_from or config["paths"]["source_checkpoint"])
            self.package = checkpoint.initialize_from(source, config, trusted_dqn=init_from is None)
        if resume and evaluation:
            # 评估沿用checkpoint中的采样语义；不能因新版默认YAML而悄悄改写被评估策略。
            saved_distribution = distribution_settings(self.package["spec"].get("policy_distribution"))
            config = copy.deepcopy(config)
            config["ppo"]["exploration_temperature"] = saved_distribution["temperature"]
            config["ppo"]["exploration_uniform_mix"] = saved_distribution["uniform_mix"]
            self.config = copy.deepcopy(config)
        exploration_change = apply_distribution_settings(self.package, config)
        migrated_schema = self.package.pop("architecture_migrated_from", None)
        self.macro_mode = self.package["spec"].get("action_schema", BUTTON_SCHEMA) == MACRO_SCHEMA
        self.command_counts = {key: 0 for key in ("completed", "interrupted", "input_failed", "move_confirmed", "skill_unbound")}
        self.package["config"] = copy.deepcopy(config)
        self.actor = ActorCritic(self.package["spec"]).to(self.device).eval()
        self.actor.load_state_dict(self.package["weights"], strict=True)
        self.inference = self._create_inference(self.actor)
        if exploration_change and resume and not evaluation:
            backup = checkpoint.backup_exploration_change(resolve_path(resume), self.output)
            exploration_change["backup"] = str(backup.relative_to(self.output))
            self.package["exploration_change"] = copy.deepcopy(exploration_change)
        if self.package.pop("action_migrated_now", False) and resume and not evaluation:
            backup = checkpoint.backup_action_migration(resolve_path(resume), self.output)
            self.package["action_migration"]["backup"] = str(backup.relative_to(self.output))
        print_report({"network_version": self.actor.spec["network_version"],
                      "parameter_counts": self.actor.parameter_counts(), "initialization": self.actor.initialization})
        if not resume:
            print_report(self.package["initialization_report"])
        if self.package.get("action_migration"):
            print_report({"action_migration": self.package["action_migration"]})
        print_report({"policy_distribution": self.package["spec"]["policy_distribution"],
                      "entropy_coef": config["ppo"]["entropy_coef"], "exploration_change": exploration_change})
        validate_required_actions(self.package["spec"]["action_ids"])
        self.decision_rules = DecisionRules(config["ppo"], self.package["spec"]["action_ids"])
        self.last_sent_raw = None
        self.idle_limited_decisions = 0
        self.filtered_policy_samples = 0
        self.last_policy_filter = None
        self.policy_memory = self.actor.initial_memory(1, self.device)
        self.memory_reset_pending = True
        self.generator = torch.Generator(device=self.device).manual_seed(int(config["seed"]))
        if self.package.get("actor_rng") is not None and self.package.get("actor_rng_device") == str(self.device):
            self.generator.set_state(self.package["actor_rng"].cpu())
        self.builder = CompactObservationBuilder(self.package["spec"]["source_config"], self.package["spec"]["normalization"])
        if self.builder.inner.side != "left":
            raise ValueError("当前 PPO 控制与奖励固定为 1P，拒绝加载以右侧为己方的观测配置")
        self.builder.valid_match_states = set(config["environment"]["active_match_states"])
        self.rewards = RewardEngine(
            config["rewards"],
            self.package["spec"]["source_config"]["data"],
        )
        self.damage_sources = DamageSources()
        self.reward_hash = config_hash(config["rewards"])
        self.control = None
        self.stream = None
        self.restart = MenuRestart(config["restart"])
        self.commands = queue.Queue()
        self.stop_requested = threading.Event()
        self.lock = threading.RLock()
        self.status = {"state": "initializing", "message": "正在连接游戏", "evaluation": evaluation}
        self.session = self.output / ("eval_" if evaluation else "train_") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.session.mkdir(parents=True)
        self.live_diagnostics = LiveDiagnostics()
        self.recorder = Recorder(self.session, config["recording"])
        if exploration_change:
            self.recorder.event("exploration_changed", **exploration_change, old_rollouts_reused=False)
        self.status.update(reward_trace_error="", reward_trace_file="", session=str(self.session))
        if migrated_schema:
            self.recorder.event("input_schema_migrated", previous=migrated_schema,
                                current=self.package["spec"]["input_schema"], optimizer_reset=True)
        self.writer = SummaryWriter(str(self.session / "tensorboard"), flush_secs=5)
        self.metrics_tracker = MetricsTracker(
            self.output / "metrics_history.json",
            self.package["spec"]["action_ids"],
        )
        self.dashboard_metrics = self.metrics_tracker.dashboard()
        self.status.update(
            dashboard=copy.deepcopy(self.dashboard_metrics),
            best_evaluation=copy.deepcopy(self.best_report),
            combat_timeline=[],
        )
        self._write_config()
        self.rollout = Rollout()
        self.round_rollout = Rollout()
        self.pending = None
        self.future = None
        self.pending_ppo_epochs = None
        self.epoch_setting_message = ""
        self.env_steps = int(self.package["env_steps"])
        self.game_frames = int(self.package["game_frames"])
        self.next_save = (self.env_steps // config["recording"]["save_every_steps"] + 1) * config["recording"]["save_every_steps"]
        self.previous = None
        self.last_live = None
        self.round_key = None
        self.round_open = False
        self.ended_round_key = None
        self.round_clean = False
        self.round_invalid_reason = "尚未开始完整小局"
        self.round_stats = {}
        self.approach_metrics = ApproachMetrics()
        self.match_finished = False
        self.last_packet_at = time.monotonic()
        self.last_visual_at = 0.0
        self.last_action_at = time.monotonic()
        self.decision_times = deque()
        self.combat_timeline = deque(maxlen=160)
        self.rounds = 0
        self.eval_results = []
        self.eval_protocols = set()
        self.action_counts = [0] * len(self.package["spec"]["action_ids"])
        self.action_available_counts = [0] * len(self.action_counts)
        self.action_move_confirmed_counts = [0] * len(self.action_counts)
        self.round_action_counts = [0] * len(self.package["spec"]["action_ids"])
        self.round_confirmed_actions = 0
        self.round_accepted_samples = 0
        self.round_rejected_samples = 0
        self.issued_actions = 0
        self.unconfirmed_actions = 0
        self.accepted_samples = 0
        self.rejected_samples = 0
        self.skipped_update_samples = 0
        self.incomplete_segments = 0
        self.stale_observations = 0
        self.stale_before_inference = 0
        self.stale_after_inference = 0
        self.max_snapshot_age_seen = 0
        self.timing = TimingQuality()
        self.gaps = 0
        self.thread = threading.Thread(target=self._run, name="ppo-game-collector", daemon=True)
        self.workbench = Workbench(self)

    def start(self) -> None:
        self.thread.start()

    def command(self, name: str, value=None) -> None:
        if name == "resume":
            # 与已验证的 DQN 界面保持相同：在按钮回调线程中立即请求聚焦。
            # 若排队给采样线程，Windows 可能认为请求已不再由前台交互触发。
            self.resume()
            return
        if name == "pause" and self.control:
            self.control.pause()
        if name == "stop":
            self.stop_requested.set()
            if self.control:
                self.control.pause("正在停止并保存")
        self.commands.put((name, value))

    def resume(self) -> bool:
        if hasattr(self, "workbench") and self.workbench.future is not None:
            self._publish(message="独立实验进行中，不能恢复采样")
            return False
        if self.control is None or self.stream is None:
            self._publish(message="PPO 控制器仍在初始化，请稍后再点继续")
            return False
        process_id = int(self.stream.pid)
        if not process_id:
            self._publish(message="尚未发现游戏，请先确认新版 DLL 已加载")
            return False
        focused = self.control.resume(process_id)
        self._publish(
            error="",
            config_message="",
            state="resuming" if focused else "waiting_focus",
            message=self.control.reason or "正在切回游戏，稍后恢复控制",
            game_pid=process_id,
        )
        return focused

    def snapshot(self) -> dict:
        with self.lock:
            published = self.status
        # 已发布版本不会原地修改，复制时无需阻塞采样线程发布下一版。
        return copy.deepcopy(published)

    def _publish(self, **values) -> None:
        # 采样统计只由采样线程读取；GUI 和学习器回调只发布各自传入的字段。
        if threading.current_thread() is self.thread:
            values.update(
                env_steps=self.env_steps, game_frames=self.game_frames,
                updates=self.package["updates"], policy_version=self.package["policy_version"],
                reward_config=self.config["rewards"], ppo_config=self.config["ppo"],
                reward_hash=self.reward_hash,
                critic_warmup_until=self.package.get("critic_warmup_until", 0),
                update_in_progress=self.future is not None,
                pending_ppo_epochs=self.pending_ppo_epochs,
                epoch_setting_message=self.epoch_setting_message,
                rollout_size=len(self.rollout), output=str(self.output),
                staged_rollout_size=len(self.round_rollout),
                accepted_samples=self.accepted_samples,
                rejected_samples=self.rejected_samples,
                skipped_update_samples=self.skipped_update_samples,
                incomplete_segments=self.incomplete_segments,
                stale_observations=self.stale_observations,
                stale_before_inference=self.stale_before_inference,
                stale_after_inference=self.stale_after_inference,
                max_snapshot_age_seen=self.max_snapshot_age_seen,
                metrics_error=self.metrics_tracker.error,
                round_open=self.round_open,
                round_clean=self.round_clean,
                round_invalid_reason=self.round_invalid_reason,
                require_clean_rounds=self.config["ppo"].get("require_clean_rounds", False),
                queue_gaps=self.gaps, raw_dropped=self.recorder.dropped,
                raw_error=self.recorder.error, rounds=self.rounds,
                event_log=self.recorder.event_status(),
                issued_actions=self.issued_actions,
                unconfirmed_actions=self.unconfirmed_actions,
                round_action_counts=list(self.round_action_counts),
                round_action_groups=grouped_action_counts(
                    self.package["spec"]["action_ids"], self.round_action_counts,
                ),
                round_actions_issued=sum(self.round_action_counts),
                round_actions_confirmed=self.round_confirmed_actions,
                round_accepted_samples=self.round_accepted_samples,
                round_rejected_samples=self.round_rejected_samples,
                active=bool(self.control and self.control.active.is_set()),
                pressed=list(self.control.keyboard.pressed_names) if self.control else [],
                action_counts=list(self.action_counts),
                decision_quality={**self.decision_rules.snapshot(),
                                  "limited_decisions": self.idle_limited_decisions,
                                  "filtered_policy_samples": self.filtered_policy_samples,
                                  "last_filter": self.last_policy_filter,
                                  "round_limited_decisions": self.round_stats.get("events", {}).get("idle_limited_decisions", 0),
                                  "round_filtered_samples": self.round_stats.get("events", {}).get("filtered_policy_samples", 0)},
            )
        # 在数据所属线程中断开所有嵌套引用，避免本局 moves/parts 等更新污染界面快照。
        published = copy.deepcopy(values)
        with self.lock:
            self.status = {**self.status, **published}

    def _write_config(self) -> None:
        with (self.session / "config_used.yaml").open("w", encoding="utf-8") as file:
            yaml.safe_dump(self.config, file, allow_unicode=True, sort_keys=False)
        spec = self.package["spec"]
        # 每次启动记录实际字段和张量尺寸，避免只凭 YAML 或旧文档推测网络输入。
        manifest = {
            "network_version": spec["network_version"],
            "model_config": spec["model_config"],
            "policy_distribution": spec["policy_distribution"],
            "parameter_counts": self.actor.parameter_counts(),
            "initialization": self.actor.initialization,
            "input_schema": spec["input_schema"],
            "ppo_observation_schema": spec["ppo_observation_schema"],
            "features": {**spec["input_features"], "tactical_state": spec["tactical_features"]},
            "shapes": observation_shapes(spec),
            "hp_scale": spec["hp_scale"],
            "memory_dim": spec.get("memory_dim", 0),
            "action_schema": spec.get("action_schema", BUTTON_SCHEMA),
            "command_actions": spec.get("command_actions", []),
            "action_execution": spec.get("action_execution", {}),
        }
        with (self.session / "model_inputs.json").open("w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)
        with (self.session / "initialization_report.json").open("w", encoding="utf-8") as file:
            json.dump(self.package.get("initialization_report", {}), file, ensure_ascii=False, indent=2)

    def _capture_package(self) -> dict:
        result = dict(self.package)
        result.update(config=copy.deepcopy(self.config), env_steps=self.env_steps, game_frames=self.game_frames,
                      actor_rng=self.generator.get_state().cpu(), actor_rng_device=str(self.device))
        return result

    def _save(self, snapshot: bool = False) -> None:
        if self.evaluation:
            return
        package = self._capture_package()
        checkpoint.save(package, self.output / "last.pt")
        if snapshot:
            checkpoint.save(package, self.output / "snapshots" / f"step_{self.env_steps:09d}_update_{package['updates']:06d}.pt")
        self._publish(saved_model=str(self.output / "last.pt"))

    def _cut(self, reason: str, *, reset_history: bool = False) -> None:
        if getattr(self.inference, "continuous", False):
            self.inference.discard_results()
        inflight = getattr(self.inference, "inflight", None)
        if inflight is not None and inflight[4] is not None:
            self.inference.invalidate()
        self.live_diagnostics.count("cut:" + reason)
        if self.pending is not None:
            self.live_diagnostics.count("cut_pending_ack" if self.pending.ack else "cut_pending_unconfirmed")
            ppo_debug.buffer_event(self, self.pending, False, reason=reason)
        self.approach_metrics.break_segment()
        if self.pending is not None:
            if self.pending.execution is not None and self.control is not None:
                self.control.release_battle()
                report = self.pending.execution.report()
                report["abort_reason"] = reason
                if not self.pending.execution.failed:
                    self.command_counts["interrupted"] += 1
                self.recorder.event("command_aborted", action=self.pending.raw_action, report=report)
                self._publish(last_command=report, command_counts=dict(self.command_counts), macro_execution={})
            self.recorder.event("discard_pending", reason=reason, start_serial=self.pending.start_serial,
                                decision_id=f"{self.round_key[0]}:{self.pending.start_serial}" if self.round_key else None,
                                round=self.round_key, policy_version=self.package["policy_version"],
                                action=self.pending.raw_action, reward_events=self.pending.reward_events,
                                accepted_for_training=False)
            if self.pending.collecting:
                self.rejected_samples += 1
                self.round_rejected_samples += 1
        self.pending = None
        self.rollout.cut()
        self.round_rollout.cut()
        self.policy_memory = self.actor.initial_memory(1, self.device)
        self.memory_reset_pending = True
        self.rewards.interrupt()
        self.decision_rules.reset()
        self.last_sent_raw = None
        if reset_history:
            self.builder.reset()
            self.inference.reset()
            self.last_live = None

    def _skip_stale_observation(self, stage: str, age_ms: int, inference_ms: float = 0.0) -> None:
        self.live_diagnostics.count("stale:" + stage)
        self.stale_observations += 1
        self.max_snapshot_age_seen = max(self.max_snapshot_age_seen, int(age_ms))
        if stage == "推理前":
            self.stale_before_inference += 1
        else:
            self.stale_after_inference += 1
        self.control.release_battle()
        self._cut(f"{stage}观测过期")
        self.recorder.event(
            "stale_observation",
            stage=stage,
            age_ms=int(age_ms),
            inference_ms=float(inference_ms),
            threshold_ms=int(self.config["environment"]["max_snapshot_age_ms"]),
            auto_recovered=True,
        )
        self._publish(
            snapshot_age_ms=int(age_ms),
            inference_ms=float(inference_ms),
            control_detail=f"{stage}观测已过期 {int(age_ms)} ms，本次决策已跳过，正在自动追到最新帧",
        )

    def _discard_staged_round(self, reason: str) -> None:
        if not self.config["ppo"].get("require_clean_rounds", False):
            return
        samples = len(self.round_rollout)
        if samples:
            self.rejected_samples += samples
            self.recorder.event(
                "discard_round_trajectory",
                reason=reason,
                samples=samples,
                round_key=self.round_key,
            )
            self.metrics_tracker.add_rejection(
                reason,
                samples,
                f"{self.session.parent.name}/{self.session.name}",
            )
            self.dashboard_metrics = self.metrics_tracker.dashboard()
        self.round_rollout = Rollout()

    def _mark_round_dirty(self, reason: str) -> None:
        if self.round_open and self.round_clean:
            self.round_invalid_reason = reason
            self.incomplete_segments += 1
        self.round_clean = False

    def _commands(self) -> None:
        while not self.commands.empty():
            name, value = self.commands.get_nowait()
            if name == "workbench":
                self.workbench.dispatch(*value)
            elif name == "pause":
                self.control.pause()
                self._mark_round_dirty("人工暂停")
                self._cut("人工暂停")
            elif name == "save":
                self._save(snapshot=True)
            elif name == "set_ppo_epochs":
                try:
                    if self.workbench.busy or self.workbench.pending_evaluation:
                        raise ValueError("实验或评估期间不能修改训练轮数")
                    if "ppo.epochs" in self.workbench.locks:
                        raise ValueError("ppo.epochs 已锁定，请先解锁")
                    if self.evaluation:
                        raise ValueError("评估模式不进行 PPO 更新")
                    count = parse_epoch_count(value)
                    if self.future is not None:
                        # 学习器已经持有配置快照；必须等其提交后再改，避免返回配置校验失败。
                        self.pending_ppo_epochs = count
                        self.epoch_setting_message = f"已排队：当前批次结束后，每批改为 {count} 轮。"
                        self._publish()
                    else:
                        self._apply_epoch_count(count)
                except ValueError as error:
                    self.epoch_setting_message = f"轮数未应用：{error}"
                    self._publish()
            elif name == "apply_config":
                try:
                    validate(value)
                    if self.workbench.busy or self.workbench.pending_evaluation:
                        raise ValueError("实验或评估期间不能修改训练配置")
                    self.workbench.validate_change(value)
                    if self.control.active.is_set() or self.future is not None:
                        raise ValueError("请先暂停，并等待当前更新结束")
                    for key in self.config:
                        if key not in ("ppo", "rewards") and value[key] != self.config[key]:
                            raise ValueError(f"{key} 必须停止程序后修改，热应用只支持 ppo/rewards")
                    self._cut("应用新参数")
                    self.rollout = Rollout()
                    self._discard_staged_round("应用新参数")
                    exploration_change = apply_distribution_settings(self.package, value)
                    self.actor.distribution_settings = distribution_settings(self.package["spec"]["policy_distribution"])
                    self.actor.spec = copy.deepcopy(self.package["spec"])
                    self.policy_memory = self.actor.initial_memory(1, self.device)
                    self.memory_reset_pending = True
                    rules_changed = any(self.config["ppo"][name] != value["ppo"][name] for name in DECISION_DEFAULTS)
                    if self.config["rewards"] != value["rewards"] or rules_changed:
                        self.package["critic_warmup_until"] = self.package["updates"] + 1
                    previous_config = self.config
                    self.config = copy.deepcopy(value)
                    self.package["config"] = copy.deepcopy(value)
                    self.pending_ppo_epochs = None
                    self.epoch_setting_message = "轮数已随完整配置应用。"
                    self.reward_hash = config_hash(value["rewards"])
                    self.decision_rules = DecisionRules(value["ppo"], self.package["spec"]["action_ids"])
                    self.rewards = RewardEngine(
                        value["rewards"],
                        self.package["spec"]["source_config"]["data"],
                    )
                    self.workbench.config_applied(previous_config)
                    self._write_config()
                    self._save()
                    self.recorder.event("config_change", config=value, discarded_rollout=True)
                    if exploration_change:
                        self.recorder.event("exploration_changed", **exploration_change, old_rollouts_reused=False)
                    self._publish(config_message="参数已应用，未提交批次已丢弃；探索分布变更会递增策略版本。配置已保存。",
                                  action_probabilities=[], exploration={}, top_actions=[])
                except Exception as error:
                    self._publish(config_message=f"参数未应用：{error}")

    def _apply_epoch_count(self, count: int) -> None:
        if self.future is not None:
            raise ValueError("正在更新，轮数只能排队应用到下一批")
        updated = copy.deepcopy(self.config)
        updated["ppo"]["epochs"] = parse_epoch_count(count)
        validate(updated)
        old = int(self.config["ppo"]["epochs"])
        # epochs 不改变策略采样、奖励或 GAE；保留已闭合轨迹，不触发价值预热。
        self.config = updated
        self.package["config"] = copy.deepcopy(updated)
        self.pending_ppo_epochs = None
        self.epoch_setting_message = f"已应用：本轮尚未开始的更新及后续批次最多训练 {count} 轮。"
        try:
            self._write_config()
            self.recorder.event("ppo_epochs_changed", previous=old, epochs=count,
                                retained_samples=len(self.rollout) + len(self.round_rollout))
        except Exception as error:
            self.epoch_setting_message += f" 会话配置记录失败：{error}；请检查磁盘。"
        self._publish()

    def _finish_pending(self, next_value: float, terminal: bool, serial: int, next_observation: dict | None = None) -> None:
        pending = self.pending
        if pending is None:
            return
        execution = pending.execution
        command_report = None
        if execution is not None:
            # 终局或被打断允许闭合已真实执行的部分命令，不能只训练成功完成的动作。
            pending.ack = execution.any_ack and not execution.failed and (execution.done or terminal)
            command_report = execution.report()
            command_report["terminal_interruption"] = terminal and not execution.done
            key = "input_failed" if execution.failed else "completed" if command_report["input_complete"] else "interrupted"
            self.command_counts[key] += 1
            self.command_counts["move_confirmed"] += int(command_report["move_confirmed"])
            self.command_counts["skill_unbound"] += int(command_report["skill_start_observed_unbound"])
            self.recorder.event("command_finished", action=pending.raw_action, report=command_report,
                                frames=pending.frames, reward=pending.reward,
                                decision_id=f"{self.round_key[0]}:{pending.start_serial}" if self.round_key else None,
                                policy_version=self.package["policy_version"], round=self.round_key)
            self._publish(last_command=command_report, command_counts=dict(self.command_counts))
        self._publish(input_ack_frames=pending.ack_frames, action_duration_frames=pending.frames,
                      input_confirmed=pending.ack)
        self.live_diagnostics.count("finished_ack" if pending.ack else "finished_unconfirmed")
        if not pending.ack:
            self.unconfirmed_actions += 1
            if pending.execution is None:
                reason = "input_mismatch" if pending.post_send_observations else "no_post_send_frame"
                self.live_diagnostics.count("unconfirmed:" + reason)
                self.live_diagnostics.state(last_unconfirmed={
                    "reason": reason, "expected": pending.expected, "actual": pending.last_readback,
                    "observations": pending.post_send_observations,
                    "sent_after_serial": pending.sent_after_serial, "end_serial": serial,
                    "frames": pending.frames,
                })
        else:
            self.round_confirmed_actions += 1
        cfg = self.config["environment"]
        ack_delay = max(0, pending.ack_frames - pending.send_lag_frames)
        timing_valid = (pending.frames <= cfg["max_action_frames"] and
                        pending.send_lag_frames <= cfg["max_inference_lag_frames"] and
                        ack_delay <= cfg["max_input_ack_frames"])
        if execution is not None:
            ack_delay = max(execution.ack_delays, default=0)
            timing_valid = ((execution.done or pending.frames <= self.config["actions"]["max_macro_frames"]) and
                            pending.send_lag_frames <= cfg["max_inference_lag_frames"] and
                            ack_delay <= cfg["max_input_ack_frames"] and not execution.failed)
        self.timing.action_duration_frames.append(pending.frames)
        if pending.ack:
            self.timing.ack_delay_frames.append(ack_delay)
            self.timing.last_ack_frames = ack_delay
        if pending.collecting and not timing_valid:
            self.timing.rejected_timing_samples += 1
        accepted, pending.policy_trainable = classify_sample(pending, timing_valid, self.control.active.is_set())
        terminal_recovery = None
        if execution is not None and command_report.get("move_confirmed", False):
            self.action_move_confirmed_counts[pending.action] += 1
        if accepted:
            target = (
                self.round_rollout
                if self.config["ppo"].get("require_clean_rounds", False)
                else self.rollout
            )
            target.append(pending.observation, action=pending.action, log_prob=pending.log_prob,
                          value=pending.value, reward=pending.reward, next_value=next_value,
                          frames=pending.frames, terminated=terminal,
                          metadata={"raw_action": pending.raw_action, "start_serial": pending.start_serial,
                                    "decision_id": f"{self.round_key[0]}:{pending.start_serial}" if self.round_key else None,
                                    "start_frame": pending.start_frame, "end_frame": pending.start_frame + pending.frames,
                                    "start_state": pending.start_state, "reward_events": pending.reward_events,
                                    "exploration": pending.exploration,
                                    "end_serial": serial, "sent_after_serial": pending.sent_after_serial,
                                    "input_ack_frames": pending.ack_frames, "expected_input": pending.expected,
                                    "observation_tick_ms": pending.observation_tick_ms,
                                    "send_tick_ms": pending.send_tick_ms,
                                    "send_lag_frames": pending.send_lag_frames,
                                    "ack_serial": pending.ack_serial,
                                    "observed_action_id": pending.observed_action_id,
                                    "observed_action_changes": pending.action_changes,
                                    "reward_parts": pending.parts, "round": self.round_key,
                                    "policy_trainable": pending.policy_trainable,
                                    "policy_filter_reason": "" if pending.policy_trainable else (
                                        "输入未确认，仅用于价值和GAE" if not pending.ack else "BC预热或冗余动作过滤"),
                                    "idle_limited": pending.idle_limited, "idle_frames": pending.idle_frames,
                                    "command_execution": command_report},
                          next_observation=next_observation,
                          policy_memory=pending.policy_memory, policy_trainable=pending.policy_trainable,
                          raw_policy_window=pending.raw_policy_window,
                          episode_start=pending.episode_start)
            ppo_debug.buffer_event(self, pending, True, target.rows[-1]["reward"])
            if not pending.policy_trainable:
                self.filtered_policy_samples += 1
                self.last_policy_filter = {"battle_frame": pending.start_frame, "raw_action": pending.raw_action,
                                           "frames": pending.frames, "reason": "输入未确认，仅用于价值和GAE" if not pending.ack else "BC预热或冗余动作过滤"}
                events = self.round_stats.setdefault("events", {})
                events["filtered_policy_samples"] = events.get("filtered_policy_samples", 0) + 1
            if target is self.rollout:
                self.accepted_samples += 1
                self.round_accepted_samples += 1
            self.env_steps += 1
        else:
            if terminal and pending.collecting and self.control.active.is_set():
                target = self.round_rollout if self.config["ppo"].get("require_clean_rounds", False) else self.rollout
                report = close_terminal_tail(
                    target, round_key=self.round_key, start_frame=pending.start_frame,
                    end_frame=pending.start_frame + pending.frames, reward=pending.reward,
                    parts=pending.parts, gamma=self.config["ppo"]["gamma_per_frame"],
                    decision_id=f"{self.round_key[0]}:{pending.start_serial}")
                self.recorder.event("terminal_recovered", **report, round=self.round_key,
                                    policy_version=self.package["policy_version"])
                terminal_recovery = report
            if pending.collecting:
                self.rejected_samples += 1
                self.round_rejected_samples += 1
            ppo_debug.buffer_event(self, pending, False,
                                   reason=f"collecting={pending.collecting}, ack={pending.ack}, timing={timing_valid}",
                                   recovered_to=terminal_recovery)
            self.rollout.cut()
            self.round_rollout.cut()
        self.recorder.event("decision_finished", start_serial=pending.start_serial,
                            decision_id=f"{self.round_key[0]}:{pending.start_serial}" if self.round_key else None,
                            round=self.round_key, policy_version=self.package["policy_version"],
                            action=pending.raw_action, frames=pending.frames, input_confirmed=pending.ack,
                            timing_valid=timing_valid, accepted_for_training=accepted,
                            policy_trainable=pending.policy_trainable, terminated=terminal,
                            post_send_observations=pending.post_send_observations,
                            last_readback=pending.last_readback, sent_after_serial=pending.sent_after_serial,
                            staged=bool(accepted and self.config["ppo"].get("require_clean_rounds", False)),
                            reward=pending.reward, reward_parts=pending.parts, exploration=pending.exploration,
                            terminal_recovery=terminal_recovery)
        self.pending = None

    def _submit(self, function, *args) -> Future:
        future = Future()

        def work() -> None:
            if not future.set_running_or_notify_cancel():
                return
            try:
                future.set_result(function(*args))
            except Exception as error:
                future.set_exception(error)

        # 网络超时不能让关闭 GUI 卡住；副本更新可被进程退出丢弃，已提交模型独立保存。
        threading.Thread(target=work, name="ppo-learner", daemon=True).start()
        return future

    def _begin_update(self) -> None:
        if self.workbench.busy or self.workbench.pending_evaluation:
            return
        if self.evaluation or self.future is not None or len(self.rollout) == 0:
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
        collected = self.rollout
        collected.cut()
        self.rollout = Rollout()
        if self.pending is not None:
            # 已发出的命令照常执行，但不能把提交后的旧策略尾段留给下一策略版本。
            self.pending.collecting = False
        # 完整保留这一策略收集的有效样本；显存限制交给学习器的小批次传输。
        self.recorder.event("update_batch", collected_samples=len(collected), retained_samples=len(collected), skipped_samples=0)
        package = self._capture_package()
        reward_hash = self.reward_hash
        self.update_started_at = time.monotonic()
        collection_seconds = self.update_started_at - self.workbench.batch_started_at
        self.workbench.batch_started_at = self.update_started_at
        warmup = package["updates"] < max(
            self.config["ppo"]["critic_only_updates"],
            package.get("critic_warmup_until", 0),
        )
        phase = "价值网络预热" if warmup else (
            "策略训练（编码器冻结）"
            if package["updates"] < self.config["ppo"]["freeze_encoder_updates"]
            else "完整联合训练"
        )
        self._publish(update_progress={
            "active": True,
            "phase": phase,
            "samples": len(collected),
            "epoch": 0,
            "epochs": int(self.config["ppo"]["epochs"]),
            "minibatch": 0,
            "minibatches": 0,
            "percent": 0.0,
            "elapsed_seconds": 0.0,
            "eta_seconds": 0.0,
        })

        def learn() -> tuple[dict, dict]:
            save_started = time.monotonic()
            # 大批量堆叠、轨迹写盘和网络传输不占用实时按键线程。
            batch = collected.export(policy_version=package["policy_version"], reward_hash=reward_hash,
                                     action_schema=package["spec"].get("action_schema", BUTTON_SCHEMA),
                                     action_ids=list(package["spec"]["action_ids"]),
                                     execution_hash=config_hash(package["config"]["actions"]),
                                     policy_distribution=package["spec"]["policy_distribution"])
            cfg = package["config"]
            batch["trace_context"] = trace_context(cfg)
            try:
                cache_batch(self.output, package, batch)
            except Exception as error:
                self._publish(experiment_cache_error=str(error))
            if cfg["recording"]["save_rollouts"]:
                checkpoint.save(batch, self.session / "rollouts" / f"policy_{package['policy_version']:06d}.pt")
            if cfg["recording"].get("reward_traces", True):
                try:
                    path = self.session / "reward_traces" / f"policy_{package['policy_version']:06d}.json"
                    write_trace(path, build_trace(batch, batch["trace_context"], state="pending"))
                    self._publish(reward_trace_file=str(path), reward_trace_error="")
                except Exception as error:
                    self._publish(reward_trace_error=f"更新前轨迹记录失败：{error}")
            initial_save_seconds = time.monotonic() - save_started
            def report_progress(progress: dict) -> None:
                self._publish(update_progress=dict(progress, samples=len(collected)))

            result, metrics = (remote_update(package, batch) if cfg["learner"]["mode"] == "remote" else
                               update(package, batch, cfg["learner"]["device"], report_progress))
            metrics.update(collection_seconds=collection_seconds, initial_save_seconds=initial_save_seconds,
                           experiment_phase=package.get("workbench", {}).get("phase", "initial"), reward_hash=reward_hash)
            return result, metrics

        self.future = self._submit(learn)
        self.recorder.event("update_started", version=self.package["policy_version"], samples=len(collected))

    def _poll_update(self) -> None:
        if self.future is None or not self.future.done():
            return
        future, self.future = self.future, None
        committed = False
        try:
            result, metrics = future.result()
            if metrics.get("training_control_version") != CONTROL_VERSION:
                raise ValueError("学习器未确认冻结/诊断版本，请同步两端代码")
            commit_started = time.monotonic()
            # 大体积逐步诊断单独落盘，不能混进每次 GUI 快照和跨会话汇总。
            decision_trace = metrics.pop("decision_trace", None)
            trace_error = metrics.pop("decision_trace_error", "")
            if (result["spec"] != self.package["spec"] or result["config"] != self.config or
                    result["policy_version"] != self.package["policy_version"] + 1 or
                    result["updates"] != self.package["updates"] + 1):
                raise ValueError("学习器返回的网络、配置或更新版本不匹配")
            expected_distribution = self.package["spec"]["policy_distribution"]
            if (metrics.get("policy_distribution_version") != expected_distribution["version"] or
                    metrics.get("exploration_temperature") != expected_distribution["temperature"] or
                    metrics.get("exploration_uniform_mix") != expected_distribution["uniform_mix"]):
                raise ValueError("学习器未确认同一探索分布，拒绝提交；请同步远程学习器的高熵/保底代码")
            candidate = ActorCritic(result["spec"]).to(self.device).eval()
            candidate.load_state_dict(result["weights"], strict=True)
            if any(not torch.isfinite(value).all() for value in candidate.state_dict().values()):
                raise ValueError("新策略含非有限权重，未替换旧策略")
            result = dict(result)
            result.update(env_steps=self.env_steps, game_frames=self.game_frames,
                          actor_rng=self.generator.get_state().cpu(), actor_rng_device=str(self.device))
            # 先验证并原子保存完整更新，再提交到实时 Actor；日志故障不能伪装成优化失败。
            checkpoint.save(result, self.output / "last.pt")
            self._cut("切换策略版本")
            self.rollout = Rollout()
            self._discard_staged_round("切换策略版本")
            self.actor = candidate
            self.inference = self._create_inference(candidate)
            self.package = result
            ppo_debug.report_update(self.package, metrics)
            self.workbench.batch_started_at = time.monotonic()
            committed = True
            self.actor.eval()
            self.policy_memory = self.actor.initial_memory(1, self.device)
            self.memory_reset_pending = True
            if self.config["recording"].get("reward_traces", True):
                if decision_trace is not None:
                    try:
                        decision_trace["state"] = "committed"
                        path = self.session / "reward_traces" / f"policy_{decision_trace['policy_version']:06d}.json"
                        write_trace(path, decision_trace)
                        self._publish(reward_trace_file=str(path), reward_trace_error="")
                    except Exception as error:
                        self._publish(reward_trace_error=f"模型已更新，但逐步诊断保存失败：{error}")
                else:
                    self._publish(reward_trace_error=trace_error or "学习器未返回逐步诊断，请同步远程学习器代码；训练结果不受影响。")
            metrics["commit_save_seconds"] = time.monotonic() - commit_started
            self._publish(saved_model=str(self.output / "last.pt"), training=metrics,
                          action_probabilities=[], exploration={}, top_actions=[])
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar("ppo/" + key, value, self.package["updates"])
            for row in metrics.get("action_effects", []):
                if row.get("policy_samples", row["samples"]):
                    self.writer.add_scalar(f"policy_actions/{row['raw_action']}/probability_delta", row["probability_delta"], self.package["updates"])
            write_update_diagnostics(self.writer, self.session, self.package["updates"], metrics)
            self.recorder.event("update_finished", version=self.package["policy_version"], metrics=metrics)
            self.metrics_tracker.add_update(
                metrics,
                self.package["policy_version"],
                f"{self.session.parent.name}/{self.session.name}",
            )
            self.dashboard_metrics = self.metrics_tracker.dashboard()
            self._publish(
                training=metrics,
                dashboard=self.dashboard_metrics,
                update_progress={
                    "active": False,
                    "phase": "KL提前停止，已提交有效优化结果" if metrics.get("early_stop") else "更新完成",
                    "samples": int(metrics.get("samples", 0)),
                    "epoch": int(metrics.get("completed_epochs", 0)),
                    "epochs": int(metrics.get("requested_epochs", self.config["ppo"]["epochs"])),
                    "minibatch": int(metrics.get("minibatches", 0)),
                    "minibatches": int(metrics.get("minibatches", 0)),
                    "percent": 100.0,
                    "elapsed_seconds": float(metrics.get("update_seconds", 0.0)),
                    "eta_seconds": 0.0,
                },
            )
        except Exception as error:
            reason = "新策略已保存并载入，后续统计记录失败" if committed else "学习器更新失败，旧策略保留"
            self.control.pause(f"{reason}：{error}")
            self._publish(
                error=f"{type(error).__name__}: {error}",
                update_progress={
                    "active": False,
                    "phase": "更新已提交，日志失败" if committed else "更新失败",
                    "percent": 0.0,
                    "elapsed_seconds": time.monotonic() - getattr(self, "update_started_at", time.monotonic()),
                    "eta_seconds": 0.0,
                },
            )
            self.recorder.event("update_logging_failed" if committed else "update_failed", error=str(error))
        if self.pending_ppo_epochs is not None:
            self._apply_epoch_count(self.pending_ppo_epochs)

    def _roles_valid(self, payload) -> bool:
        cfg = self.config["environment"]
        return bool(payload.initialized and payload.inBattle and
                    int(payload.battleMode) == cfg["battle_mode"] and
                    int(payload.battleSubMode) == cfg["battle_submode"] and
                    payload.left.characterId == cfg["self_character"] and
                    payload.right.characterId == cfg["opponent_character"])

    def _battle_wait_reason(self, payload) -> str:
        """给出阻止观测构建的准确字段，避免把协议问题误报成没有游戏数据。"""
        cfg = self.config["environment"]
        if not int(payload.initialized):
            return "DLL 状态尚未初始化"
        if not int(payload.inBattle):
            return (
                "等待进入战斗："
                f"inBattle={int(payload.inBattle)}，sceneId={int(payload.sceneId)}，"
                f"battleMode={int(payload.battleMode)}，battleSubMode={int(payload.battleSubMode)}"
            )
        if int(payload.matchState) not in self.builder.valid_match_states:
            return (
                "等待实际战斗状态："
                f"matchState={int(payload.matchState)}，"
                f"允许值={sorted(self.builder.valid_match_states)}"
            )
        if int(payload.left.characterId) != int(cfg["self_character"]) or int(payload.right.characterId) != int(cfg["opponent_character"]):
            return (
                "角色/位置不匹配："
                f"1P characterId={int(payload.left.characterId)}，"
                f"2P characterId={int(payload.right.characterId)}；"
                f"需要 1P={int(cfg['self_character'])}、2P={int(cfg['opponent_character'])}"
            )
        if int(payload.left.hp) <= 0 or int(payload.right.hp) <= 0:
            return f"等待下一小局：1P HP={int(payload.left.hp)}，2P HP={int(payload.right.hp)}"
        combat = getattr(payload, "combat", None)
        if combat is None or not combat.available:
            return ("PPO战斗扩展无效：无法确认资源与取消条件，请检查PPO v3 DLL及SokuLib布局；"
                    f"状态码={int(combat.capabilities) if combat is not None else 0:#x}")
        return ""

    def _start_round(self, payload, clean: bool) -> None:
        self._discard_staged_round("上一小局未捕获可信终局")
        self.round_open = True
        self.round_key = (int(payload.gameProcessId), int(payload.currentRound))
        self.round_clean = clean and self.control.ready()
        self.round_invalid_reason = "" if self.round_clean else "程序在小局开始后才接入，缺少完整历史"
        if not self.round_clean:
            self.incomplete_segments += 1
        self.round_stats = {
            "reward": 0.0,
            "damage_dealt": 0,
            "damage_taken": 0,
            "frames": 0,
            "max_combo_hits": 0,
            "max_combo_damage": 0,
            "parts": {},
            "events": {},
            "moves": {},
            "reward_hashes": [self.reward_hash],
        }
        self.approach_metrics.reset()
        self.round_action_counts = [0] * len(self.package["spec"]["action_ids"])
        self.round_confirmed_actions = 0
        self.round_accepted_samples = 0
        self.round_rejected_samples = 0
        self.combat_timeline.clear()
        self.last_policy_filter = None
        self.rewards.reset()
        self._cut("新回合", reset_history=True)
        if max(payload.left.score, payload.right.score) < 2:
            self.match_finished = False
            self.restart.reset(self.control)
        self.eval_protocols.add(config_hash({
            "difficulty_label": self.config["environment"]["cpu_difficulty_label"],
            "stage": int(payload.stageId), "left_character": int(payload.left.characterId),
            "right_character": int(payload.right.characterId),
            "left_deck": list(payload.left.originalDeck[:min(payload.left.originalDeckCount, len(payload.left.originalDeck))]),
            "right_deck": list(payload.right.originalDeck[:min(payload.right.originalDeckCount, len(payload.right.originalDeck))]),
            "decision_rules": self.decision_rules.config,
            "decision_rule_version": DECISION_RULE_VERSION,
            "action_schema": self.package["spec"].get("action_schema", BUTTON_SCHEMA),
            "action_execution": self.config["actions"],
            "input_schema": self.package["spec"]["ppo_observation_schema"],
        }))

    def _end_round(self, outcome: str, serial: int, *, terminal_parts=None,
                   terminal_start_frame=None, terminal_end_frame=None) -> None:
        if (self.pending is None and not self.evaluation and self.future is None and
                self.control.active.is_set()):
            if terminal_parts is None or terminal_start_frame is None:
                raise RuntimeError("终局缺少真实状态区间，拒绝提交不完整训练轨迹")
            target = self.round_rollout if self.config["ppo"].get("require_clean_rounds", False) else self.rollout
            report = close_terminal_tail(
                target, round_key=self.round_key, start_frame=terminal_start_frame,
                end_frame=terminal_end_frame, reward=sum(terminal_parts.values()),
                parts=terminal_parts, gamma=self.config["ppo"]["gamma_per_frame"])
            self.recorder.event("terminal_recovered", **report, round=self.round_key,
                                policy_version=self.package["policy_version"])
        self._finish_pending(0.0, True, serial)
        self.control.release()
        self.rounds += 1
        strict_rounds = self.config["ppo"].get("require_clean_rounds", False)
        staged_samples = len(self.round_rollout)
        accepted_this_round = self.round_accepted_samples
        rejected_this_round = self.round_rejected_samples
        if strict_rounds:
            if self.round_clean:
                self.rollout.extend(self.round_rollout)
                self.accepted_samples += staged_samples
                accepted_this_round += staged_samples
            else:
                self.rejected_samples += staged_samples
                rejected_this_round += staged_samples
            self.round_rollout = Rollout()
        action_groups = grouped_action_counts(
            self.package["spec"]["action_ids"],
            self.round_action_counts,
        )
        issued = sum(self.round_action_counts)
        result = dict(self.round_stats, outcome=outcome, complete=self.round_clean,
                      experiment_phase=self.workbench.phase,
                      approach_metrics=self.approach_metrics.summary(),
                      invalid_reason=self.round_invalid_reason,
                      reward_hash=self.reward_hash,
                      policy_version=self.package["policy_version"], round_number=self.rounds,
                      evaluation=self.evaluation,
                      training_samples=accepted_this_round,
                      training_samples_accepted=accepted_this_round,
                      training_samples_rejected=rejected_this_round,
                      action_counts=self.round_action_counts,
                      action_groups=action_groups, actions_issued=issued,
                      actions_confirmed=self.round_confirmed_actions,
                      input_ack_rate=self.round_confirmed_actions / max(1, issued))
        self.recorder.event("round", **result)
        self.rollout.round_summaries.append({key: result[key] for key in (
            "round_number", "outcome", "complete", "reward", "damage_dealt", "damage_taken", "frames",
            "training_samples_accepted", "training_samples_rejected")})
        self.writer.add_scalar("battle/round_reward", result["reward"], self.rounds)
        self.writer.add_scalar("battle/damage_dealt", result["damage_dealt"], self.rounds)
        self.writer.add_scalar("battle/damage_taken", result["damage_taken"], self.rounds)
        self.writer.add_scalar("battle/max_combo_hits", result["max_combo_hits"], self.rounds)
        self.writer.add_scalar("battle/max_combo_damage", result["max_combo_damage"], self.rounds)
        self.writer.add_scalar(
            "battle/damage_dealt_per_1000_frames",
            result["damage_dealt"] * 1000.0 / max(1, result["frames"]),
            self.rounds,
        )
        self.writer.add_scalar(
            "battle/damage_taken_per_1000_frames",
            result["damage_taken"] * 1000.0 / max(1, result["frames"]),
            self.rounds,
        )
        for key, value in result["parts"].items():
            self.writer.add_scalar("reward/" + key, value, self.rounds)
        for key, value in result["events"].items():
            self.writer.add_scalar("events/" + key, value, self.rounds)
        for key, value in result["approach_metrics"].items():
            if value is not None and key != "schema_version":
                self.writer.add_scalar("goal/" + key, value, self.rounds)
        for move, values in result.get("moves", {}).items():
            move_tag = move.replace("/", "／")
            for key in ("starts", "hits", "blocks", "whiffs", "damage"):
                self.writer.add_scalar(f"moves/{move_tag}/{key}", values.get(key, 0.0), self.rounds)
        for key, value in action_groups.items():
            self.writer.add_scalar("actions/" + key, value / max(1, issued), self.rounds)
        self.writer.add_scalar("quality/round_complete", float(self.round_clean), self.rounds)
        self.writer.add_scalar("quality/input_ack_rate", result["input_ack_rate"], self.rounds)
        self.writer.add_scalar("quality/accepted_samples", self.accepted_samples, self.rounds)
        self.writer.add_scalar("quality/rejected_samples", self.rejected_samples, self.rounds)
        for key, value in self.timing.snapshot().items():
            # 尚未推理时分位数为空，不能写成零，也不能传给 TensorBoard。
            if isinstance(value, (int, float)):
                self.writer.add_scalar("timing/" + key, value, self.rounds)
        self.metrics_tracker.add_round(result, f"{self.session.parent.name}/{self.session.name}")
        self.dashboard_metrics = self.metrics_tracker.dashboard()
        summary = self.dashboard_metrics["summary"]
        self.writer.add_scalar("rolling20/win_rate", summary["win_rate_20"], self.rounds)
        self.writer.add_scalar("rolling20/reward_mean", summary["reward_mean_20"], self.rounds)
        self.writer.add_scalar("rolling20/damage_balance_mean", summary["damage_balance_mean_20"], self.rounds)
        self._publish(last_round=result, dashboard=self.dashboard_metrics)
        if self.evaluation and self.round_clean:
            self.eval_results.append(result)
            if len(self.eval_results) >= self.config["recording"]["evaluation_rounds"]:
                if self.workbench.eval_context is not None:
                    self.workbench.evaluation_done = True
                    self.control.pause("评估完成，准备恢复训练状态")
                else:
                    self.stop_requested.set()
        self.round_open = False
        if self.workbench.pending_evaluation:
            self.control.pause("已到局间边界，准备固定模型评估")
        self.ended_round_key = self.round_key
        self._cut("回合结束", reset_history=True)
        self._begin_update()

    def _ingest(self, serial: int, payload) -> None:
        old = self.previous
        if not self.control.active.is_set():
            self._cut("控制中断")
        valid = self._roles_valid(payload)
        active = not self._battle_wait_reason(payload)
        changed = old is not None and (payload.gameProcessId != old.gameProcessId or payload.currentRound != old.currentRound or payload.battleFrame < old.battleFrame)
        delta = max(0, int(payload.battleFrame) - int(old.battleFrame)) if old is not None and not changed else 0
        if delta > 1 and self.pending is not None:
            self._cut("奖励区间跨越缺失帧")
        # 先累计终局帧时长和输入回读，再结算最后一条 transition，避免少算终局帧。
        reward_offset = self.pending.frames if self.pending is not None else 0
        if self.pending is not None and not changed:
            bc_warmup = (
                not self.evaluation and
                self.package.get("bc_warmup_matches_completed", 0) < self.config["ppo"].get("bc_warmup_matches", 0)
            )
            if not self.pending.policy_trainable and not bc_warmup:
                guard = int(self.decision_rules.config["hitstop_buffer_guard_frames"])
                # 一旦出现换键、可取消、停顿末段、移动或缺帧，整条决策恢复策略训练。
                redundant = bool(old is not None and delta == 1 and
                                 deep_hitstop(old.left, guard) and deep_hitstop(payload.left, guard) and
                                 input_signature(old.left) == input_signature(payload.left) == self.pending.frozen_input and
                                 same_frozen_pose(old.left, payload.left))
                if not redundant:
                    self.pending.policy_trainable = True
            self.pending.frames += delta
            if self.pending.execution is not None:
                execution = self.pending.execution
                execution.observe(serial, int(payload.battleFrame),
                                  input_readback(payload.left, self.package["spec"]["source_config"]["data"]),
                                  old.left if old is not None else None, payload.left,
                                  payload.combat.players[0] if getattr(payload, "combat", None) is not None and payload.combat.available else None)
                if execution.any_ack and self.pending.ack_frames < 0:
                    self.pending.ack_frames, self.pending.ack_serial = self.pending.frames, serial
                self.pending.ack = execution.done and execution.any_ack and not execution.failed
                if execution.interrupted:
                    self.control.release_battle()
            elif serial > self.pending.sent_after_serial:
                self.pending.post_send_observations += 1
                self.pending.last_readback = input_readback(payload.left, self.package["spec"]["source_config"]["data"])
                if self.pending.last_readback == self.pending.expected:
                    if not self.pending.ack:
                        self.live_diagnostics.count("readback_confirmed")
                        self.live_diagnostics.observe(readback_observed_ms=max(
                            0, self.stream.tick_ms() - self.pending.send_tick_ms))
                        self.pending.ack_frames = self.pending.frames
                        self.pending.ack_serial = serial
                    self.pending.ack = True
            if old is not None and int(payload.left.action) != int(old.left.action):
                self.pending.action_changes.append({"frame": int(payload.battleFrame), "action": int(payload.left.action)})
        outcome = outcome_between(old, payload) if valid and self.round_open else None
        source_events, source_damage = self.damage_sources.observe(old, payload, self.pending)
        if source_events:
            self.recorder.event("combat_source_events", frame=int(payload.battleFrame), events=source_events)
        if source_damage and getattr(self, "detailed_status", True):
            self._publish(damage_sources=self.damage_sources.snapshot())
        if self.round_open and (not valid or changed) and outcome is None:
            self._mark_round_dirty("场景/回合切换，未捕获可信终局")
            self._cut("场景/回合切换，未捕获可信终局", reset_history=True)
            self._discard_staged_round("场景/回合切换，未捕获可信终局")
            self.round_open = False
            self.control.release()
        if self.round_open:
            parts = self.rewards.between(old, payload, outcome)
            nonzero_parts = {name: value for name, value in parts.items() if value}
            if self.pending is not None and nonzero_parts:
                self.pending.reward_events.append({
                    "frame": int(payload.battleFrame), "serial": serial,
                    "offset_frames": reward_offset, "parts": nonzero_parts,
                    "reward": sum(parts.values()),
                    "discounted_reward": self.config["ppo"]["gamma_per_frame"] ** reward_offset * sum(parts.values()),
                    "before": battle_summary(old) if old is not None else None,
                    "after": battle_summary(payload),
                    "damage_sources": copy.deepcopy(source_damage),
                })
            if self.round_stats["reward_hashes"][-1] != self.reward_hash:
                self.round_stats["reward_hashes"].append(self.reward_hash)
            # 按已发送动作覆盖的连续帧统计，不用 GUI 刷新次数推算游戏时间。
            self.approach_metrics.observe(
                old, payload,
                controlled=bool(self.pending is not None and self.control.active.is_set() and
                                (self.pending.collecting or self.evaluation) and self.future is None),
                closing=float(self.rewards.last_events.get("approach", 0.0)),
                reward=float(parts.get("approach", 0.0)),
                retreat=float(self.rewards.last_events.get("retreat", 0.0)),
                retreat_reward=float(parts.get("retreat", 0.0)),
            )
            self.round_stats["frames"] += delta
            self.round_stats["reward"] += sum(parts.values())
            ppo_debug.reward_event(self, old, payload, parts, reward_offset)
            self.round_stats["max_combo_hits"] = max(
                self.round_stats["max_combo_hits"], int(payload.left.comboHits)
            )
            self.round_stats["max_combo_damage"] = max(
                self.round_stats["max_combo_damage"], int(payload.left.comboDamage)
            )
            for key, value in parts.items():
                self.round_stats["parts"][key] = self.round_stats["parts"].get(key, 0.0) + value
            for key, value in self.rewards.last_events.items():
                self.round_stats["events"][key] = self.round_stats["events"].get(key, 0.0) + value
            if self.rewards.last_events["damage_dealt"] > 0 or self.rewards.last_events["damage_taken"] > 0:
                self.recorder.event("damage_reward", battle_frame=int(payload.battleFrame),
                                    round=self.round_key, policy_version=self.package["policy_version"],
                                    decision_id=f"{self.round_key[0]}:{self.pending.start_serial}" if self.round_key and self.pending else None,
                                    previous_hp=int(old.right.hp), current_hp=int(payload.right.hp),
                                    damage=self.rewards.last_events["damage_dealt"],
                                    previous_self_hp=int(old.left.hp), current_self_hp=int(payload.left.hp),
                                    damage_taken=self.rewards.last_events["damage_taken"],
                                    damage_reward=parts["damage_dealt"], damage_penalty=parts["damage_taken"],
                                    reward=parts["damage_dealt"] + parts["damage_taken"], reward_hash=self.reward_hash)
            for update_event in self.rewards.last_move_updates:
                move = str(update_event.get("move", "未识别招式"))
                move_stats = self.round_stats["moves"].setdefault(
                    move,
                    {"starts": 0.0, "hits": 0.0, "blocks": 0.0, "whiffs": 0.0, "damage": 0.0},
                )
                field = {
                    "start": "starts",
                    "hit": "hits",
                    "block": "blocks",
                    "whiff": "whiffs",
                }.get(update_event.get("event"))
                if field is not None:
                    move_stats[field] += float(update_event.get("value", 1.0))
                move_stats["damage"] += float(update_event.get("damage", 0.0))
            visible_events = {
                key: value for key, value in self.rewards.last_events.items()
                if value and key not in ("no_damage_frames", "flying_frames")
            }
            if visible_events:
                source_moves = list(dict.fromkeys(
                    str(item["move"])
                    for item in self.rewards.last_move_updates
                    if item.get("move")
                ))
                self.combat_timeline.append({
                    "battle_frame": int(payload.battleFrame),
                    "source_action": self.pending.raw_action if self.pending is not None else None,
                    "source_move": " / ".join(source_moves) if source_moves else None,
                    "action_start_frame": self.pending.start_frame if self.pending is not None else None,
                    "delay_frames": self.pending.frames if self.pending is not None else None,
                    "events": visible_events,
                    "reward_parts": {key: value for key, value in parts.items() if value},
                    "estimated_graze_contacts": list(self.rewards.graze.contacts),
                })
            if self.rewards.graze.contacts:
                self.recorder.event("graze_estimate", battle_frame=int(payload.battleFrame),
                                    contacts=self.rewards.graze.contacts,
                                    reward=parts.get("graze_estimated", 0.0), reward_hash=self.reward_hash)
            self.round_stats["damage_dealt"] += self.rewards.last_events["damage_dealt"]
            self.round_stats["damage_taken"] += self.rewards.last_events["damage_taken"]
            if self.pending:
                self.pending.reward += self.config["ppo"]["gamma_per_frame"] ** reward_offset * sum(parts.values())
                for key, value in parts.items():
                    self.pending.parts[key] = self.pending.parts.get(key, 0.0) + value
            if not self.control.active.is_set():
                self._mark_round_dirty("控制中断")
            if outcome:
                self.match_finished = max(payload.left.score, payload.right.score) >= 2
                self._end_round(outcome, serial, terminal_parts=parts,
                                terminal_start_frame=int(old.battleFrame) if old is not None else None,
                                terminal_end_frame=int(payload.battleFrame))
            elif self.round_stats["frames"] > self.config["environment"]["max_round_frames"]:
                self.control.pause("回合超过最大帧数；已切断轨迹，请检查游戏状态")
                self._mark_round_dirty("回合超过最大帧数")
                self._cut("回合超时")
        current_key = (int(payload.gameProcessId), int(payload.currentRound))
        can_start = self.ended_round_key != current_key or changed or (old is not None and old.matchState not in self.builder.valid_match_states)
        if active and not self.round_open and outcome is None and can_start:
            clean = old is not None and (changed or old.matchState not in self.builder.valid_match_states)
            self._start_round(payload, clean)
        if active:
            last_key = self.builder._last_frame_key
            if last_key and last_key[:2] == (payload.gameProcessId, payload.currentRound) and payload.battleFrame - last_key[2] > 1:
                self.gaps += int(payload.battleFrame - last_key[2] - 1)
                self._mark_round_dirty("游戏帧号不连续")
                # 新网络不补造 History；断帧切断 PPO 轨迹并重置记忆，再用当前观测恢复控制。
                self._cut("游戏帧号不连续")
            try:
                self.decision_rules.observe(old, payload)
                live = self.builder.build(payload)
                if live is not None:
                    # IQL 观测器已生成相同版本的 tactical_state，不能再覆盖为旧 PPO 字段。
                    self.last_live = live
                    self.last_live = self._decision_observation(self.last_live)
                    self.inference.append(payload, self.last_live.observation)
                    if getattr(self.inference, "continuous", False):
                        # 发布属于观测处理，不属于动作执行；未消费的结果不阻塞下一帧发布。
                        teacher = (not self.evaluation and self.package.get("bc_warmup_matches_completed", 0)
                                   < self.config["ppo"].get("bc_warmup_matches", 0))
                        decision_live = self.last_live
                        if teacher:
                            observation = dict(decision_live.observation)
                            observation["action_mask"] = torch.ones_like(observation["action_mask"], dtype=torch.bool)
                            decision_live = replace(decision_live, observation=observation)
                        context = ((serial, payload, decision_live, teacher, time.monotonic())
                                   if self.control.active.is_set() and self.future is None else None)
                        self.inference.publish_context(context)
            except LiveStateUnavailable as error:
                self._mark_round_dirty(str(error))
                self._cut(str(error), reset_history=True)
                self.control.pause(str(error))
        else:
            self.last_live = None
            if not outcome and self.pending:
                self._cut("退出有效战斗状态", reset_history=True)
            self.control.release_battle()
        # 提交训练与续局共用一个结束标记；结算界面可能早于比分字段更新。
        settlement = (int(payload.battleMode) in (2, 3) and int(payload.sceneId) == 5 and
                      int(payload.matchState) in (6, 7))
        if settlement and self.round_open:
            # 漏掉终局帧时只截断未闭合尾段，不伪造胜负或终局奖励，也不继续积累菜单帧。
            self._mark_round_dirty("已到结算界面，未捕获可信终局")
            self._cut("结算界面关闭残留回合", reset_history=True)
            self._discard_staged_round("结算界面关闭残留回合")
            self.round_open = False
            self.ended_round_key = self.round_key
        if (valid and max(payload.left.score, payload.right.score) >= 2) or settlement:
            self.match_finished = True
        if payload.inBattle:
            if old is not None and old.inBattle and not changed:
                self.game_frames += max(0, int(payload.battleFrame) - int(old.battleFrame))
            else:
                self.game_frames += 1
        self.previous = payload

    def _decision_observation(self, live):
        observation = dict(live.observation)
        observation["action_mask"] = torch.tensor(self.decision_rules.action_mask(), dtype=torch.bool)
        return replace(live, observation=observation)

    @torch.no_grad()
    @timed_method("decide_total_ms")
    def _decide(self, serial: int, payload) -> None:
        self.live_diagnostics.count("decision_attempts")
        if self.stop_requested.is_set():
            return
        if not self.control.ready():
            self.live_diagnostics.count("wait_control")
            self._publish(control_detail="等待游戏成为前台并完成安全延迟")
            return
        if self.last_live is None:
            self.live_diagnostics.count("wait_observation")
            self._publish(control_detail=self._battle_wait_reason(payload) or "正在建立实时观测")
            return
        if not self.inference.ready:
            self.live_diagnostics.count("wait_history")
            self._publish(control_detail=f"正在建立 {self.actor.context_frames} 帧真实 TCN 历史")
            return
        cfg = self.config["environment"]
        live = self.last_live
        age = self.stream.tick_ms() - payload.publisherTickMs
        self.max_snapshot_age_seen = max(self.max_snapshot_age_seen, int(age))
        if age > cfg["max_snapshot_age_ms"]:
            self._skip_stale_observation("推理前", int(age))
            return
        if self.pending:
            limit = self.config["actions"]["max_macro_frames"] if self.pending.execution else cfg["max_action_frames"]
            if self.pending.frames > limit and not (self.pending.execution and self.pending.execution.done):
                self.timing.rejected_timing_samples += int(self.pending.collecting)
                if self.pending.execution:
                    self.pending.execution.failed = "完整命令总时长超限"
                    self.command_counts["input_failed"] += 1
                    self.recorder.event("command_failed", report=self.pending.execution.report())
                self.control.release_battle()
                self._cut("动作持续超过可训练时长")
                return
        if self.pending and self.pending.execution:
            execution = self.pending.execution
            if execution.failed:
                self.command_counts["input_failed"] += 1
                self.recorder.event("command_failed", report=execution.report())
                self._publish(control_detail=execution.failed, command_counts=dict(self.command_counts),
                              last_command=execution.report())
                self._cut(execution.failed)
                return
            if not execution.done:
                if execution.advance_ready() and self.stream.latest_serial() - serial <= cfg["max_inference_lag_frames"]:
                    raw_step = execution.next_phase()
                    expected = self.control.apply(raw_step, execution.facing_right)
                    if expected is None:
                        self._cut("命令阶段未能发出")
                        return
                    barrier = self.stream.latest_serial()
                    execution.sent(expected, int(payload.battleFrame), barrier, serial)
                    self.pending.expected = expected
                self._publish(control_detail=f"执行 {execution.action.name}：输入阶段 {execution.index + 1}/{len(execution.phases)}",
                              macro_execution=execution.report(), pressed=list(self.control.keyboard.pressed_names))
                return
            if not decision_window_open(payload.left, self.decision_rules.combat, int(payload.activeWeather)) and self.pending.frames < self.config["actions"]["max_macro_frames"]:
                self._publish(control_detail=f"{execution.action.name} 输入已闭合，等待取消/恢复窗口；已累计 {self.pending.frames} 帧",
                              macro_execution=execution.report())
                return
        if self.pending:
            if self.pending.frames < cfg["action_repeat_frames"]:
                self._publish(control_detail=f"保持动作：{self.pending.frames}/{cfg['action_repeat_frames']} 帧")
                return
            if (getattr(self.inference, "require_post_send_frame", False) and
                    self.pending.execution is None and self.pending.post_send_observations == 0):
                # 发送前积压的帧不能作为换键依据；只等发送后的真实观测，不强制等匹配回读。
                self.live_diagnostics.count("wait_post_send_observation")
                self._publish(control_detail="保持动作：等待发送后的真实观测")
                return
        bc_warmup = (
            not self.evaluation and
            self.package.get("bc_warmup_matches_completed", 0) < self.config["ppo"].get("bc_warmup_matches", 0)
        )
        live = self._decision_observation(live)
        if bc_warmup:
            # BC 热身复现原始 Joint144 教师动作；正式评估沿用 PPO 实战遮罩。
            observation = dict(live.observation)
            observation["action_mask"] = torch.ones_like(observation["action_mask"], dtype=torch.bool)
            live = replace(live, observation=observation)
        start = time.monotonic()
        execution_serial, execution_payload = serial, payload
        if getattr(self.inference, "asynchronous", False):
            result = self.inference.forward(context=(serial, payload, live, bc_warmup, start))
            if result is None:
                self.live_diagnostics.count("inference_pending_poll")
                return
            context = self.inference.result_context
            if context is None:
                # 预热回执只确认模型就绪，不能拿预热观测的动作参与战斗。
                return
            serial, payload, live, bc_warmup, start = context
            logits, value = result
            if live.facing_right != self.last_live.facing_right:
                self.live_diagnostics.count("discard_facing_changed")
                return
        else:
            logits, value = self.inference.forward()
        self.live_diagnostics.count("inference_returned")
        sampling_started = time.perf_counter()
        decision_device = logits.device
        mask = live.observation.get("action_mask")
        distribution_observation = ({} if mask is None else
                                    {"action_mask": torch.as_tensor(mask).unsqueeze(0).to(decision_device)})
        distribution = masked_distribution(
            logits,
            distribution_observation,
            self.actor.distribution_settings,
            live_fast=getattr(self.inference, "require_post_send_frame", False),
        )
        # memory_before 已携带本回合真实的连续前导帧，不能再用 episode_start 将其清零。
        episode_start = False
        probabilities = distribution.probs[0]
        if not torch.isfinite(probabilities).all() or not torch.isfinite(value).all():
            raise ValueError("模型输出含 NaN/Inf")
        action = int(probabilities.argmax()) if self.evaluation or bc_warmup else int(torch.multinomial(probabilities, 1, generator=self.generator).item())
        log_prob = float(distribution.log_prob(torch.tensor([action], device=decision_device)).item())
        self.live_diagnostics.observe(policy_sampling_ms=(time.perf_counter() - sampling_started) * 1000)
        if not self.control.ready():
            self._mark_round_dirty("推理期间暂停或失焦")
            self._cut("推理期间暂停/失焦")
            return
        age_after = self.stream.tick_ms() - payload.publisherTickMs
        inference_ms = (time.monotonic() - start) * 1000
        self.timing.last_inference_ms = inference_ms
        self.timing.inference_ms.append(inference_ms)
        self.max_snapshot_age_seen = max(self.max_snapshot_age_seen, int(age_after))
        if age_after > cfg["max_snapshot_age_ms"]:
            self._skip_stale_observation("推理后", int(age_after), inference_ms)
            return
        send_lag = max(0, self.stream.latest_serial() - serial)
        if send_lag > cfg["max_inference_lag_frames"]:
            self.live_diagnostics.count("discard_lag")
            # 尚未发出的动作可以放弃；保留旧动作轨迹和记忆，下一轮直接用最新帧重算。
            self.timing.deferred_inferences += 1
            self._publish(control_detail=f"推理落后 {send_lag} 帧，自动使用最新观测重算（未暂停）", inference_ms=inference_ms)
            return
        # 等待推理期间仍逐帧累计旧动作奖励；新动作以本次消费到的真实帧为边界。
        self._finish_pending(float(value.item()), False, execution_serial, live.observation)
        memory_before = self.inference.policy_memory()
        update_due = (
            not self.evaluation and
            len(self.rollout) >= self.config["ppo"]["rollout_steps"] and
            not self.config["ppo"].get("update_on_match_end", False)
        )
        raw_action = self.package["spec"]["action_ids"][action]
        combat = getattr(payload, "combat", None)
        execution = MacroExecution(raw_action, self.config["actions"], live.facing_right, payload.left,
                                   combat.players[0] if combat is not None and combat.available else None) if self.macro_mode else None
        raw_step = execution.phases[0][0] if execution is not None else raw_action
        send_tick = self.stream.tick_ms()
        expected = self.control.apply(raw_step, live.facing_right)
        self.live_diagnostics.observe(observation_to_send_ms=max(0, send_tick - int(payload.publisherTickMs)))
        if expected is None:
            self.live_diagnostics.count("send_failed")
            self._mark_round_dirty("动作未能发送到游戏")
            self._cut("动作未能发送到游戏")
            return
        sent_after_serial = self.stream.latest_serial()
        self.live_diagnostics.count("sent")
        self.live_diagnostics.count("sent_nonzero" if any(expected) else "sent_neutral")
        self.live_diagnostics.state(last_action=raw_action, expected_input=list(expected),
                                    actual_input=list(input_readback(payload.left, self.package["spec"]["source_config"]["data"])),
                                    decision_frame=int(payload.battleFrame), serial=serial)
        send_lag = max(0, sent_after_serial - serial)
        self.pending = Pending(live.observation, action, raw_action, log_prob, float(value.item()),
                               execution_serial, sent_after_serial, int(execution_payload.battleFrame), expected,
                               not self.evaluation and self.future is None and not update_due and
                               self.round_open,
                               memory_before.squeeze(0).detach().cpu(), episode_start=episode_start)
        if self.pending.collecting and hasattr(self.inference, "raw_policy_window"):
            self.pending.raw_policy_window = self.inference.raw_policy_window()
        exploration = {name: float(value[0].detach().cpu())
                       for name, value in exploration_statistics(distribution).items()}
        exploration.update(self.actor.distribution_settings, decision_frame=int(payload.battleFrame),
                           entropy_coef=float(self.config["ppo"]["entropy_coef"]),
                           evaluation_argmax=bool(self.evaluation))
        self.pending.exploration = exploration
        self.pending.exploration.update(observation_serial=serial,
                                        observation_frame=int(payload.battleFrame),
                                        execution_boundary_serial=execution_serial,
                                        inference_lag_frames=max(0, sent_after_serial - serial),
                                        policy_version=self.package["policy_version"],
                                        request_id=getattr(self.inference, "request_id", None))
        self.pending.observation_tick_ms = int(payload.publisherTickMs)
        self.pending.start_state = battle_summary(execution_payload)
        if execution is not None:
            execution.sent(expected, int(payload.battleFrame), sent_after_serial, serial)
            self.pending.execution = execution
        self.pending.send_tick_ms = send_tick
        self.pending.send_lag_frames = max(0, sent_after_serial - execution_serial)
        self.pending.observed_action_id = int(execution_payload.left.action)
        self.pending.frozen_input = input_signature(execution_payload.left)
        self.pending.policy_trainable = not (
            not self.macro_mode and
            self.decision_rules.config["filter_redundant_hitstop"] and
            raw_action == self.last_sent_raw and
            expected == input_readback(payload.left, self.package["spec"]["source_config"]["data"]) and
            not any(self.pending.frozen_input[-2:]) and
            deep_hitstop(payload.left, int(self.decision_rules.config["hitstop_buffer_guard_frames"]))
        )
        # BC 热身轨迹只拟合价值头；确定性 argmax 行为不能冒充 PPO 随机策略样本。
        if bc_warmup:
            self.pending.policy_trainable = False
        self.pending.idle_limited = self.decision_rules.idle_limited
        self.pending.idle_frames = self.decision_rules.idle_frames
        self.last_sent_raw = raw_action
        if self.pending.idle_limited:
            self.idle_limited_decisions += 1
            if self.round_open:
                events = self.round_stats.setdefault("events", {})
                events["idle_limited_decisions"] = events.get("idle_limited_decisions", 0) + 1
        self.timing.observation_age_ms.append(max(0, send_tick - int(payload.publisherTickMs)))
        self.timing.send_lag_frames.append(send_lag)
        self.policy_memory = memory_before.detach()
        self.memory_reset_pending = False
        self.issued_actions += 1
        self.action_counts[action] += 1
        if self.round_open:
            self.round_action_counts[action] += 1
        now = time.monotonic()
        self.last_action_at = now
        self.decision_times.append(now)
        while self.decision_times and self.decision_times[0] < now - 1:
            self.decision_times.popleft()
        legal = distribution.valid_action_mask[0].cpu().tolist()
        for index, allowed in enumerate(legal):
            self.action_available_counts[index] += int(allowed)
        display_interval = getattr(self, "action_display_interval", 0.0)
        if now - getattr(self, "last_action_display_at", 0.0) < display_interval:
            # Pending、采样概率和累计计数已完整保存；这里只跳过纯展示数据的构造与发布。
            self.live_diagnostics.count("action_display_skipped")
            self._begin_update()
            return
        self.last_action_display_at = now
        if not getattr(self, "detailed_status", True):
            # 无界面 Worker 只需控制摘要，不构造随后会被标量过滤器丢弃的 144 项展示字典。
            self._publish(action=raw_action, model_action=action, value=float(value.item()),
                          control_detail=f"已发送动作：模型 {action} → 原始 {raw_action}",
                          inference_ms=inference_ms, decision_fps=len(self.decision_times))
            self.live_diagnostics.count("action_display_compact")
            self._begin_update()
            return
        self.live_diagnostics.count("action_display_built")
        raw_probabilities = distribution.raw_distribution.probs[0].detach().cpu().tolist()
        sampling_probabilities = probabilities.detach().cpu().tolist()
        reasons = self.decision_rules.mask_reasons
        action_probabilities = [
            {"index": index, "raw": raw, "raw_probability": raw_probabilities[index],
             "probability": sampling_probabilities[index], "allowed": bool(legal[index]),
             "reason": "" if legal[index] else reasons.get(raw, "持续站桩限制" if raw == 0 else "当前规则禁止"),
             "available": self.action_available_counts[index], "sampled": self.action_counts[index],
             "move_confirmed": self.action_move_confirmed_counts[index]}
            for index, raw in enumerate(self.package["spec"]["action_ids"])]
        self._publish(action=raw_action, model_action=action, value=float(value.item()),
                      macro_execution=execution.report() if execution is not None else {},
                      control_detail=(f"开始命令：{COMMAND_BY_ID[raw_action].name}" if self.macro_mode else
                                      f"已发送动作：模型 {action} → 原始 {raw_action}"),
                      entropy=float(distribution.entropy().item()), inference_ms=inference_ms,
                      exploration=exploration, action_probabilities=action_probabilities,
                      snapshot_age_ms=int(age), pressed=list(self.control.keyboard.pressed_names),
                      decision_fps=len(self.decision_times),
                      action_role_probabilities=role_probabilities(
                          self.package["spec"]["action_ids"], probabilities
                      ),
                      top_actions=sorted(action_probabilities, key=lambda item: item["probability"], reverse=True)[:6])
        self._begin_update()

    def _evaluation_report(self) -> None:
        count = len(self.eval_results)
        report = {"rounds": count, "requested_rounds": self.config["recording"]["evaluation_rounds"],
                  "win_rate": sum(r["outcome"] == "win" for r in self.eval_results) / max(1, count),
                  "damage_balance": sum(r["damage_dealt"] - r["damage_taken"] for r in self.eval_results) / max(1, count),
                  "protocols": sorted(self.eval_protocols), "difficulty_label": self.config["environment"]["cpu_difficulty_label"],
                  "policy_version": self.package["policy_version"], "results": self.eval_results}
        label = report["difficulty_label"]
        eligible = count >= report["requested_rounds"] and len(self.eval_protocols) == 1 and "请手动填写" not in label and bool(label.strip())
        best_path = self.output / "best.json"
        old = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else None
        comparable = old is None or (old["protocols"] == report["protocols"] and old["requested_rounds"] == report["requested_rounds"])
        score = (report["win_rate"], report["damage_balance"])
        if eligible and comparable and (old is None or score > (old["win_rate"], old["damage_balance"])):
            checkpoint.save(self._capture_package(), self.output / "best.pt")
            best_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            report["promoted_best"] = True
            self.best_report = dict(report)
        else:
            report["promoted_best"] = False
        (self.session / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        self._publish(evaluation_report=report, best_evaluation=self.best_report)

    def _create_control(self):
        return SafeControl(self.config)

    def _create_stream(self):
        return FrameStream()

    def _create_inference(self, model):
        return StreamingActorCritic(
            model, self.device,
            cuda_graph=bool(self.config["actor"].get("tcn_cuda_graph", True)),
            amp=bool(self.config["actor"].get("amp", False)),
            fused_single_frame=self.config["actor"].get("fused_single_frame", True),
        )

    def _visual_status(self, payload):
        if not getattr(self, "detailed_status", True):
            return {}
        return dict(game=summarize(payload),
                    current_round=self.round_stats, goal_metrics=self.approach_metrics.snapshot(),
                    dashboard=self.dashboard_metrics, best_evaluation=self.best_report,
                    combat_timeline=list(self.combat_timeline), timing_quality=self.timing.snapshot(),
                    graze_reward_available=self.rewards.graze_reward_available,
                    graze_estimation=dict(self.rewards.graze.status), graze_estimate_available=True,
                    actual_input=list(input_readback(payload.left, self.package["spec"]["source_config"]["data"]))
                    if self._roles_valid(payload) else [])

    def _run(self) -> None:
        failure = None
        try:
            self.control = self._create_control()
            self.stream = self._create_stream()
            self._save()
            self.recorder.event("started", source=self.package["spec"].get("source_name", "baseline_v2"),
                                action_ids=self.package["spec"]["action_ids"], evaluation=self.evaluation)
            while not self.stop_requested.is_set():
                self.control.heartbeat = time.monotonic()
                self._commands()
                self._poll_update()
                self.workbench.tick()
                if self.workbench.future is not None:
                    self.stream.read()
                    self.last_packet_at = time.monotonic()
                    self.stop_requested.wait(0.05)
                    continue
                frames, dropped = self.stream.read()
                if dropped:
                    self.gaps += dropped
                    self._mark_round_dirty("DLL 环形队列覆盖")
                    self._cut("DLL 环形队列覆盖")
                if not self.control.active.is_set():
                    self._mark_round_dirty("控制暂停")
                    self._cut("控制暂停")
                    self.restart.reset(self.control)
                if not frames:
                    stale = time.monotonic() - self.last_packet_at > self.config["environment"]["stale_timeout_seconds"]
                    if stale:
                        self.control.pause("未收到 PPO 帧队列：请加载新版 DLL；若游戏退出，请重新启动游戏")
                        self._cut("连接断开", reset_history=True)
                        self._discard_staged_round("连接断开")
                        self.round_open = False
                        self.previous = None
                        self.stream.close()
                    if stale or self.stream.address is None:
                        self._publish(state="waiting_bridge", message=self.control.reason or "等待 PPO 帧队列", game_pid=self.stream.pid)
                    elif (getattr(self.inference, "asynchronous", False) and
                          (self.inference.inflight is not None or getattr(self.inference, "continuous", False))
                          and self.previous is not None):
                        # 回执到达即可处理，不必额外等待下一帧；新请求仍必须包含新增帧。
                        if self.control.active.is_set():
                            self._decide(self.last_processed_serial, self.previous)
                        elif getattr(self.inference, "continuous", False) or self.inference.inflight[4] is None:
                            self.inference.forward()
                    self.stop_requested.wait(self.config["environment"]["poll_seconds"])
                    continue
                self.last_packet_at = time.monotonic()
                ingest_started = time.perf_counter()
                for serial, payload, raw in frames:
                    self.recorder.frame(serial, raw)
                    self._ingest(serial, payload)
                self.live_diagnostics.observe(ingest_batch_ms=(time.perf_counter() - ingest_started) * 1000)
                serial, payload, _ = frames[-1]
                self.last_processed_serial = serial
                self._begin_update()
                if (not self.control.active.is_set() and
                        self.future is None and
                        self.inference.ready and
                        ((getattr(self.inference, "last_backend", "").startswith("central_") and
                          self.inference.last_batch_size == 0) or
                         (getattr(self.inference, "requires_startup_warmup", False) and
                          not self.inference.startup_ready))):
                    # 放行前用真实满窗预热；独立模式直接前向，中央模式提交/领取回执。
                    self.inference.forward()
                if self.control.active.is_set():
                    self._decide(serial, payload)
                    if self.future is not None:
                        # 下一场必须由中央更新后的同一策略版本开始，更新期间禁止提前按确认键。
                        self._publish(control_detail="本场轨迹已提交，等待新策略同步后再自动进入下一场")
                    else:
                        settlement = bool(
                            self.match_finished or
                            self.restart.started is not None
                        )
                        restart_detail = self.restart.tick(payload, self.control, settlement)
                        if restart_detail:
                            self._publish(control_detail=restart_detail)
                if self.env_steps >= self.next_save:
                    self._save(snapshot=True)
                    self.next_save = self.env_steps + self.config["recording"]["save_every_steps"]
                if time.monotonic() - self.last_visual_at >= 0.2:
                    self.last_visual_at = time.monotonic()
                    state = "evaluating" if self.evaluation else "updating" if self.future else "collecting"
                    if not self.control.active.is_set():
                        state = "paused"
                    elif self.control.focus_state() in ("waiting", "delay"):
                        state = "waiting_focus"
                    elif self.future is not None:
                        state = "waiting_policy_update"
                    elif not self._roles_valid(payload):
                        state = "waiting_battle_configuration"
                    elif self.last_live is None:
                        state = "waiting_round"
                    with self.lock:
                        detail = self.status.get("control_detail", "")
                    self._publish(state=state, message=self.control.reason or detail or "运行中", game_pid=int(payload.gameProcessId),
                                  eval_complete_rounds=len(self.eval_results), queue_serial=serial,
                                  **self._visual_status(payload))
                if (getattr(self.inference, "require_post_send_frame", False) and
                        self.control.active.is_set() and self.future is None and
                        self.stream.latest_serial() > serial):
                    # 已有新帧时立即处理回读，不在积压队列前再固定休眠。
                    self.live_diagnostics.count("backlog_sleep_skipped")
                    continue
                self.stop_requested.wait(self.config["environment"]["poll_seconds"])
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            self._publish(error=failure)
            self.recorder.event("fatal", error=failure, traceback=traceback.format_exc())
        finally:
            self.workbench.cancel.set()
            if self.workbench.eval_context is not None:
                from .workbench_evaluation import finish_evaluation
                context, self.workbench.eval_context = self.workbench.eval_context, None
                try:
                    finish_evaluation(self, context)
                except Exception as error:
                    self._publish(error=f"恢复评估状态时失败：{error}")
            if self.control:
                self.control.close()
            if self.stream:
                if hasattr(self.stream, "shutdown"):
                    self.stream.shutdown()
                else:
                    self.stream.close()
            # 学习器在副本上更新。中断时保存最后已提交版本，不保存半次优化结果。
            if self.future:
                self.future.cancel()
            try:
                self._discard_staged_round("程序停止")
                if self.evaluation:
                    self._evaluation_report()
                elif self.control is not None:
                    self._save(snapshot=True)
            finally:
                self.writer.close()
                self.recorder.close()
                self._publish(state="error" if failure else "stopped", message=failure or "已停止并保存；重启后从新片段采样")
