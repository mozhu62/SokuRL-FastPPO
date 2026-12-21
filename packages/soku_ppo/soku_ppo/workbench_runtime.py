from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict, defaultdict
from datetime import datetime

from . import checkpoint
from .config import config_hash, validate
from .rollout import Rollout
from .training_controls import MODULES, POLICY_MODULES, frozen_names
from .workbench_storage import config_diff, write_json
from .workbench_experiments import run_experiment
from .workbench_evaluation import start_evaluation, finish_evaluation, restore_evaluation


class Workbench:
    """控制命令只在采样线程执行；HTTP 线程仅排队和读取不可变结果。"""

    def __init__(self, runtime):
        self.runtime = runtime
        self.lock = threading.RLock()
        self.requests = OrderedDict()
        self.future = None
        self.cancel = threading.Event()
        self.experiment = None
        self.pending_evaluation = None
        self.eval_context = None
        self.evaluation_done = False
        self.last_evaluation = None
        self.phase = runtime.package.get("workbench", {}).get("phase", "initial")
        self.locks = list(runtime.package.get("workbench", {}).get("locked_parameters", []))
        self.clock_at = time.monotonic()
        self.accounted_state = "paused"
        self.times = defaultdict(float)
        self.batch_started_at = self.clock_at
        self.last_publish = 0.0
        self.last_result = None

    @property
    def busy(self):
        return self.future is not None or self.eval_context is not None

    def submit(self, identifier: str, command: str, value: dict) -> dict:
        with self.lock:
            if identifier in self.requests:
                return copy.deepcopy(self.requests[identifier])
            # 会话内不淘汰幂等键；达到容量时拒绝新命令，避免旧请求被重复执行。
            if len(self.requests) >= 10000:
                raise ValueError("本次会话命令数达到上限，请保存后重启")
            self.requests[identifier] = {"id": identifier, "command": command, "status": "queued"}
        self.runtime.commands.put(("workbench", (identifier, command, value)))
        return self.request(identifier)

    def request(self, identifier):
        with self.lock:
            return copy.deepcopy(self.requests.get(identifier))

    def complete(self, identifier, status="completed", **values):
        with self.lock:
            self.requests[identifier] = {**self.requests[identifier], "status": status, **copy.deepcopy(values)}
            self.last_result = {key: value for key, value in self.requests[identifier].items() if key != "report"}

    def require_idle(self):
        r = self.runtime
        if self.busy or self.pending_evaluation or r.future is not None or r.control.active.is_set():
            raise ValueError("请先暂停，并等待当前训练、实验或评估结束")

    def validate_change(self, config):
        changes = config_diff(self.runtime.config, config)
        for row in changes:
            if row["path"] in self.locks:
                raise ValueError(f"参数已锁定，请先解锁：{row['path']}")
        fixed = set(POLICY_MODULES).issubset(frozen_names(self.runtime.config["ppo"]))
        protected = ("ppo.exploration_temperature", "ppo.exploration_uniform_mix",
                     "ppo.filter_redundant_hitstop", "ppo.hitstop_buffer_guard_frames")
        if fixed and any(row["path"] in protected for row in changes):
            raise ValueError("固定策略期间不能改变探索/动作规则；请先退出固定策略模式")

    def config_applied(self, old):
        self.phase = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        r = self.runtime
        r.package["workbench"] = {"phase": self.phase, "locked_parameters": self.locks}
        write_json(r.output / "workbench" / "configs" / (self.phase + ".json"),
                   {"phase": self.phase, "config": r.config, "changes": config_diff(old, r.config),
                    "source": "runtime_apply", "locked_parameters": self.locks})
        self.batch_started_at = time.monotonic()

    def dispatch(self, identifier, name, value):
        r = self.runtime
        try:
            if name in ("pause", "resume", "save", "stop"):
                if name == "resume" and self.future is not None:
                    raise ValueError("独立实验进行中，不能恢复游戏采样")
                if name == "stop":
                    self.cancel.set()
                if name == "save":
                    if r.evaluation:
                        raise ValueError("评估期间不覆盖训练模型；原模型已在评估前保存")
                    r._save(snapshot=True)
                else:
                    r.command(name)
                self.complete(identifier, message="模型已保存" if name == "save" else "控制命令已受理")
            elif name == "apply_config":
                self.require_idle()
                config = value["config"]
                validate(config)
                if value.get("expected_hash") != config_hash(r.config):
                    raise ValueError("运行配置已改变，请刷新后重新确认")
                self.validate_change(config)
                if not value.get("confirm_discard"):
                    raise ValueError("需确认丢弃未提交轨迹")
                r.commands.put(("apply_config", config))
                r._commands()
                if config_hash(r.config) != config_hash(config):
                    raise ValueError(r.snapshot().get("config_message", "配置未应用"))
                self.complete(identifier, message="配置已应用并保存快照")
            elif name == "locks":
                self.require_idle()
                paths = value.get("paths", [])
                allowed = {f"{section}.{key}" for section in ("ppo", "rewards") for key in r.config[section]}
                if not isinstance(paths, list) or any(path not in allowed for path in paths):
                    raise ValueError("只能锁定已登记的 PPO / 奖励配置项")
                self.locks = list(dict.fromkeys(paths))
                r.package["workbench"] = {"phase": self.phase, "locked_parameters": self.locks}
                r._save()
                self.complete(identifier, message="参数锁定状态已保存")
            elif name == "experiment":
                self.require_idle()
                if not (r.output / "workbench" / "latest_batch.pt").exists():
                    raise ValueError("还没有模型与轨迹配对的批次；请先完成一次新版训练更新")
                epochs = value.get("epochs", 10)
                if type(epochs) is not int or not 1 <= epochs <= 50:
                    raise ValueError("实验轮数必须为 1～50")
                if value.get("preset", "critic_only") not in ("critic_only", "joint", "heads_only", "custom"):
                    raise ValueError("未知实验预设")
                self.cancel.clear()
                destination = r.output / "experiments" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                def publish(report):
                    with self.lock:
                        self.experiment = report
                self.experiment = {"id": destination.name, "status": "running", "epochs": []}
                self.future = r._submit(run_experiment, r.output, destination, copy.deepcopy(value), self.cancel, publish)
                self.experiment_request = identifier
                self.complete(identifier, "running", experiment=destination.name)
            elif name == "cancel_experiment":
                self.cancel.set()
                self.complete(identifier, message="已请求在下一个小批次边界取消")
            elif name == "evaluate":
                if self.busy or self.pending_evaluation or r.evaluation:
                    raise ValueError("已有实验或评估任务")
                count = value.get("rounds", 20)
                if type(count) is not int or not 1 <= count <= 1000:
                    raise ValueError("评估小局数必须为 1～1000")
                difficulty = str(value.get("difficulty", "")).strip()
                if not difficulty or "请手动填写" in difficulty:
                    raise ValueError("请确认游戏内 CPU 难度并填写标签")
                if not value.get("confirm_discard"):
                    raise ValueError("评估会切断并丢弃剩余未提交轨迹，请确认")
                self.pending_evaluation = (identifier, value)
                self.complete(identifier, "waiting_boundary", message="等待当前更新及小局结束后评估")
                if r.round_open and r.future is None:
                    r.resume()
            elif name == "cancel_evaluation":
                if self.pending_evaluation:
                    self.complete(self.pending_evaluation[0], "cancelled")
                    self.pending_evaluation = None
                if self.eval_context:
                    self.evaluation_done = True
                self.complete(identifier)
            else:
                raise ValueError("不支持的工作台命令")
        except Exception as error:
            self.complete(identifier, "failed", error=f"{type(error).__name__}: {error}")

    def tick(self):
        r = self.runtime
        now = time.monotonic()
        state = "experiment" if self.future else "evaluation" if self.eval_context else "updating" if r.future else (
            "collecting" if r.control.active.is_set() and r.round_open else "waiting" if r.control.active.is_set() else "paused")
        self.times[self.accounted_state] += now - self.clock_at
        self.accounted_state = state
        self.clock_at = now
        if self.future is not None and self.future.done():
            try:
                report = self.future.result()
                with self.lock:
                    self.experiment = report
                self.complete(self.experiment_request, report["status"], experiment=report["id"], error=report.get("error"))
            except Exception as error:
                with self.lock:
                    self.experiment = {**(self.experiment or {}), "status": "failed", "error": str(error)}
                    report = copy.deepcopy(self.experiment)
                try:
                    write_json(r.output / "experiments" / report["id"] / "report.json", report)
                except Exception as save_error:
                    report["error"] += f"；失败报告保存异常：{save_error}"
                self.complete(self.experiment_request, "failed", error=str(error))
            self.future = None
        if self.pending_evaluation and r.future is None and not r.round_open:
            identifier, options = self.pending_evaluation
            self.pending_evaluation = None
            try:
                r.control.pause("准备评估")
                r._save(snapshot=True)
                source = options.get("model_path")
                package = checkpoint.load(source) if source else r._capture_package()
                r._cut("评估切换", reset_history=True)
                r.rollout = Rollout()
                r._discard_staged_round("评估切换")
                self.eval_context = start_evaluation(r, package, options["rounds"], options["difficulty"])
                self.evaluation_request = identifier
                self.complete(identifier, "running", message="固定权重评估中")
                r.resume()
            except Exception as error:
                if self.eval_context is not None:
                    context, self.eval_context = self.eval_context, None
                    try:
                        restore_evaluation(r, context)
                    except Exception as restore_error:
                        error = RuntimeError(f"{error}；恢复日志时异常：{restore_error}")
                self.complete(identifier, "failed", error=str(error))
        if self.eval_context and self.evaluation_done:
            context, self.eval_context = self.eval_context, None
            self.evaluation_done = False
            try:
                self.last_evaluation = finish_evaluation(r, context)
                self.complete(self.evaluation_request, report=self.last_evaluation)
            except Exception as error:
                self.complete(self.evaluation_request, "failed", error=str(error))
        if now - self.last_publish < 0.2:
            return
        self.last_publish = now
        if not getattr(r, "detailed_status", True):
            # 实验/评估生命周期已在上面处理；并行无界面入口不构造会被过滤的展示快照。
            return
        r._publish(runtime_config=copy.deepcopy(r.config), runtime_config_hash=config_hash(r.config),
                   workbench={"phase": self.phase, "locked_parameters": self.locks,
                             "last_request": self.last_result,
                             "experiment_busy": self.future is not None, "evaluation_pending": bool(self.pending_evaluation),
                             "evaluation_active": self.eval_context is not None, "times": dict(self.times),
                             "evaluation_rounds": len(r.eval_results) if self.eval_context else 0,
                             "evaluation_target": r.config["recording"]["evaluation_rounds"] if self.eval_context else None})
