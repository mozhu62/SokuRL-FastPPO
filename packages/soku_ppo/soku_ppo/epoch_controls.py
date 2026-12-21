from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .config import parse_epoch_count


class EpochControls(ttk.Labelframe):
    """直接设置同批 PPO 遍历次数，不走会清空轨迹的完整配置热应用入口。"""

    def __init__(self, parent, command, initial_epochs: int) -> None:
        super().__init__(parent, text="一批对战数据，连续训练多轮 PPO", padding=8)
        self.command = command
        self.last_epochs = int(initial_epochs)
        self.value = tk.StringVar(value=str(int(initial_epochs)))
        self.local_error = ""
        row = ttk.Frame(self)
        row.pack(fill="x")
        ttk.Label(row, text="同批训练轮数：").pack(side="left")
        self.input = ttk.Spinbox(row, from_=1, to=100, width=6, textvariable=self.value)
        self.input.pack(side="left", padx=5)
        self.button = ttk.Button(row, text="应用轮数", command=self.apply)
        self.button.pack(side="left", padx=5)
        self.notice = tk.StringVar(value=f"已生效：每批最多 {initial_epochs} 轮")
        self.notice_label = ttk.Label(self, textvariable=self.notice, wraplength=600,
                                      justify="left", foreground="#155e75")
        self.notice_label.pack(fill="x", pady=(5, 0))
        self.help_label = ttk.Label(
            self, wraplength=600, justify="left",
            text="1轮 = 把同一批数据完整训练1遍。填10就是最多10遍，不是再打10局；"
                 "受KL提前停止限制，完成整批后统一发布一个新策略版本。",
        )
        self.help_label.pack(fill="x", pady=(4, 0))
        self.bind("<Configure>", self._resize)

    def _resize(self, event) -> None:
        for label in (self.notice_label, self.help_label):
            label.configure(wraplength=max(200, event.width - 30))

    def apply(self) -> None:
        try:
            count = parse_epoch_count(self.value.get())
        except ValueError as error:
            self.local_error = str(error)
            self.notice.set(self.local_error)
            return
        self.local_error = ""
        self.command("set_ppo_epochs", count)
        self.notice.set(f"已请求每批 {count} 轮，等待采样线程确认……")

    def refresh(self, status: dict) -> None:
        epochs = int((status.get("ppo_config") or {}).get("epochs", self.last_epochs))
        # 不覆盖正在输入、尚未点击应用的数字；另一页设置成功时同步未编辑的输入框。
        if epochs != self.last_epochs and self.value.get() == str(self.last_epochs):
            self.value.set(str(epochs))
        self.last_epochs = epochs
        disabled = status.get("evaluation") or status.get("state") in ("stopped", "error")
        self.button.state(["disabled"] if disabled else ["!disabled"])
        if status.get("evaluation"):
            self.notice.set("固定策略评估不更新 PPO，不能设置训练轮数。")
            return
        pending = status.get("pending_ppo_epochs")
        progress = status.get("update_progress") or {}
        text = f"已生效：每批最多 {epochs} 轮。"
        if status.get("update_in_progress"):
            running = int(progress.get("epochs", epochs))
            text += f" 当前批次计划 {running} 轮，已进入第 {int(progress.get('epoch', 0))} 轮。"
        if pending is not None:
            text += f" 已排队：下一批改为 {pending} 轮；不改变正在执行的批次。"
        elif status.get("epoch_setting_message"):
            text += " " + status["epoch_setting_message"]
        latest = (status.get("dashboard") or {}).get("latest_update") or {}
        if "completed_epochs" in latest and "requested_epochs" in latest:
            text += (f"\n最近批次：完整训练 {int(latest['completed_epochs'])}/{int(latest['requested_epochs'])} 轮，"
                     f"执行 {int(latest.get('minibatches', 0))} 次小批优化；" +
                     ("KL触发提前停止（可能已执行部分下一轮）。" if latest.get("early_stop") else "已完成。"))
        self.notice.set(self.local_error or text)
