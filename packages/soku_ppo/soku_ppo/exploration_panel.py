from __future__ import annotations

import tkinter as tk
from tkinter import ttk


class ExplorationPanel(ttk.Frame):
    """展示最近一次实际决策的全动作分布，不把Top6或采样频率冒充全部概率。"""

    def __init__(self, parent, action_ids: list[int], label) -> None:
        super().__init__(parent)
        self.action_ids, self.label = list(action_ids), label
        self.summary = tk.StringVar(value="等待首次决策；合法动作保底与高熵诊断将在这里显示")
        self.caption = ttk.Label(self, textvariable=self.summary, justify="left", wraplength=800)
        self.caption.pack(fill="x", pady=5)
        self.description = ttk.Label(self, text=f"全部 {len(action_ids)} 个动作：原始概率为T=1；采样概率已含温度和均匀保底。次数为本会话累计。",
                                     wraplength=800)
        self.description.pack(fill="x", pady=(0, 4))
        container = ttk.Frame(self)
        container.pack(fill="both", expand=True)
        columns = (("id", "动作 ID", 80), ("action", "命令", 170), ("raw", "原始概率", 90),
                   ("sampling", "采样概率", 90), ("available", "可选次数", 85), ("sampled", "选中次数", 85),
                   ("confirmed", "招式启动", 85), ("reason", "合法性 / 屏蔽原因", 330))
        self.table = ttk.Treeview(container, columns=tuple(row[0] for row in columns), show="headings", height=9)
        for key, title, width in columns:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=width, stretch=False)
        vertical = ttk.Scrollbar(container, orient="vertical", command=self.table.yview)
        horizontal = ttk.Scrollbar(container, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)
        self.table.tag_configure("blocked", foreground="#777777")
        for raw in self.action_ids:
            self.table.insert("", "end", iid=str(raw), values=(raw, label(raw), "—", "—", 0, 0, 0, "等待决策"))
        self.bind("<Configure>", self._resize)

    def _resize(self, event) -> None:
        for label in (self.caption, self.description):
            label.configure(wraplength=max(220, event.width - 12))

    def refresh(self, status: dict) -> None:
        info = status.get("exploration") or {}
        rows = status.get("action_probabilities") or []
        if not rows or not info:
            self.summary.set("等待新策略的首次决策；尚无当前分布统计。")
            for raw in self.action_ids:
                self.table.item(str(raw), values=(raw, self.label(raw), "—", "—", "—", "—", "—", "等待决策"), tags=())
            return
        count = int(info["legal_action_count"])
        mode = "评估：实际取最高概率动作，不随机采样" if info.get("evaluation_argmax") else "训练：按采样分布随机选择"
        self.summary.set(
            f"最近决策帧 {info['decision_frame']:,}    {mode}\n"
            f"温度 T={info['temperature']:.2f}    均匀保底 {info['uniform_mix']:.0%}    "
            f"熵系数 {info['entropy_coef']:.4f}    合法动作 {count}    "
            f"单动作概率下限 {info['uniform_probability_floor']:.3%}\n"
            f"原始策略熵 {info['raw_policy_entropy']:.3f}（{info['raw_normalized_entropy']:.1%}） → "
            f"温度后 {info['tempered_policy_entropy']:.3f} → "
            f"实际采样熵 {info['sampling_entropy']:.3f}（{info['sampling_normalized_entropy']:.1%}）\n"
            + ("括号为H/log(合法动作数)；混合熵变高不等于原始策略学好了。招式启动不等于命中；移动/防御可能无招式确认。"
               if count > 1 else "只有一个合法动作，没有探索空间，熵为0。")
        )
        # 固定动作顺序、原地更新，用户查看低频动作时不会被排序或刷新推回顶部。
        for row in rows:
            self.table.item(str(row["raw"]), values=(
                row["raw"], self.label(row["raw"]), f"{row['raw_probability']:.3%}",
                f"{row['probability']:.3%}", row["available"], row["sampled"], row["move_confirmed"],
                "可选" if row["allowed"] else row["reason"],
            ), tags=() if row["allowed"] else ("blocked",))
