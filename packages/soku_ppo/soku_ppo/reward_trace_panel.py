from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from .reward_trace import export_trace_csv, list_traces, load_trace, reward_credit, reward_entries


def number(value, *, signed: bool = False) -> str:
    if value is None:
        return "未知"
    return f"{value:+.6g}" if signed else f"{value:.6g}"


def participation(step: dict, state: str) -> str:
    if step.get("policy_optimized") is True:
        return "策略已优化" if state == "committed" else "策略已优化／未确认提交"
    if step.get("policy_optimized") is False:
        return "仅价值头" if step.get("value_optimized") else "本次未优化"
    if not step.get("policy_eligible", True):
        return "策略样本被过滤"
    return "待更新／未确认" if state == "pending" else "历史覆盖未知"


class RewardTracePanel:
    """磁盘读取、轨迹解包和导出在独立线程中进行，不调用游戏控制和学习器。"""

    PAGE_SIZE = 150

    def __init__(self, parent, output: Path) -> None:
        self.parent = parent
        self.output = output
        self.trace = None
        self.entries = []
        self.filtered = []
        self.paths = {}
        self.page = 0
        self.selected_entry = None
        self.busy = False
        self.closed = False
        self.width = 0
        self.messages = queue.Queue()
        self.info = tk.StringVar(value="读取已提交批次的奖励与决策链；实时事件仍可在“战斗统计”查看。")
        self.health = tk.StringVar(value="等待记录器状态")
        self.source = tk.StringVar()
        self.filter = tk.StringVar(value="全部奖惩")
        self.before = tk.StringVar(value="20")
        self.after = tk.StringVar(value="10")
        self.whole = tk.BooleanVar(value=False)
        self.page_text = tk.StringVar()
        controls = ttk.Frame(parent)
        controls.pack(fill="x")
        for label, callback in (("刷新列表", self.scan), ("加载选中", self.load_selected),
                                ("打开文件…", self.open_file), ("导出整批 CSV…", self.export)):
            ttk.Button(controls, text=label, command=callback).pack(side="left", padx=(0, 4))
        self.files = ttk.Combobox(parent, textvariable=self.source, state="readonly")
        self.files.pack(fill="x", pady=5)
        self.files.bind("<<ComboboxSelected>>", lambda _: self.load_selected())
        self.health_label = ttk.Label(parent, textvariable=self.health, wraplength=700, foreground="#9a3412")
        self.health_label.pack(fill="x")
        self.description = ttk.Label(parent, textvariable=self.info, wraplength=700, justify="left")
        self.description.pack(fill="x", pady=5)
        filter_bar = ttk.Frame(parent)
        filter_bar.pack(fill="x")
        choice = ttk.Combobox(filter_bar, textvariable=self.filter, width=13, state="readonly",
                              values=("全部奖惩", "含正奖励", "含惩罚"))
        choice.pack(side="left")
        choice.bind("<<ComboboxSelected>>", lambda _: self._filter())
        ttk.Button(filter_bar, text="上一页", command=lambda: self._page(-1)).pack(side="left")
        ttk.Button(filter_bar, text="下一页", command=lambda: self._page(1)).pack(side="left")
        ttk.Label(filter_bar, textvariable=self.page_text).pack(side="left", padx=5)
        self.events = self._table(parent, "奖励记录：点击一条，展开对应的前后决策", (
            ("step", "决策序号", 75), ("frame", "事件帧", 85), ("action", "同期输入（非伤害归因）", 230),
            ("reward", "环境奖励／惩罚", 125), ("parts", "奖励分项", 240),
            ("source", "伤害来源证据", 230),
        ), 7)
        self.events.bind("<<TreeviewSelect>>", self._select_event)
        chain_bar = ttk.Frame(parent)
        chain_bar.pack(fill="x", pady=5)
        ttk.Label(chain_bar, text="前置决策").pack(side="left")
        ttk.Spinbox(chain_bar, from_=0, to=200, textvariable=self.before, width=5).pack(side="left")
        ttk.Label(chain_bar, text="后续决策").pack(side="left")
        ttk.Spinbox(chain_bar, from_=0, to=200, textvariable=self.after, width=5).pack(side="left")
        ttk.Checkbutton(chain_bar, text="整段（不跨断点）", variable=self.whole).pack(side="left", padx=5)
        ttk.Button(chain_bar, text="展开", command=self._show_chain).pack(side="left")
        ttk.Button(chain_bar, text="查看来源决策", command=self._show_source).pack(side="left")
        self.chain = self._table(parent, "决策链：左右滚动可查看完整列；点击某一步查看明细", (
            ("step", "序号", 60), ("frame", "游戏帧区间", 125), ("action", "决策输入", 190),
            ("duration", "帧数", 55), ("reward", "段内折扣奖励", 110),
            ("credit", "选中奖励→原始GAE贡献", 185), ("gae", "原始GAE", 110),
            ("adv", "策略用优势（归一化）", 170), ("old", "采样概率", 100),
            ("new", "更新后概率", 105), ("delta", "变化（百分点）", 125),
            ("train", "实际优化状态", 190), ("boundary", "片段结束", 85),
        ), 9)
        self.chain.bind("<<TreeviewSelect>>", self._select_step)
        detail_box = ttk.LabelFrame(parent, text="选中奖励与决策明细（双方状态、扣血、价值目标、输入确认）")
        detail_box.pack(fill="both", expand=True, pady=5)
        self.details = tk.Text(detail_box, height=10, wrap="word", font=("Consolas", 9), state="disabled")
        detail_scroll = ttk.Scrollbar(detail_box, orient="vertical", command=self.details.yview)
        self.details.configure(yscrollcommand=detail_scroll.set)
        detail_scroll.pack(side="right", fill="y")
        self.details.pack(fill="both", expand=True)
        self.note = ttk.Label(parent, wraplength=700, justify="left", text=(
            "GAE贡献只表示固定价值预测下的奖励回传，不证明该输入造成了伤害；弹幕可能延迟命中。\n"
            "正奖励不保证归一化优势为正，也不保证该动作概率必然上涨。断点两侧不会连成一条决策链。\n"
            "这里只展示提交给学习器的片段，不包含被拒绝或尚未提交的决策。\n"
            "新批次先显示待更新，模型提交后重新加载可看逐步优化结果；历史未保存的字段显示未知。"))
        self.note.pack(fill="x", pady=5)
        parent.bind("<Configure>", self._resize, add="+")
        parent.bind("<Destroy>", self._destroy, add="+")
        self.poll_id = parent.after(150, self._poll)
        self.scan()

    @staticmethod
    def _table(parent, title: str, columns: tuple, height: int):
        frame = ttk.LabelFrame(parent, text=title)
        frame.pack(fill="both", expand=True, pady=4)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        tree = ttk.Treeview(frame, columns=[item[0] for item in columns], show="headings", height=height)
        for name, label, width in columns:
            tree.heading(name, text=label)
            tree.column(name, width=width, minwidth=50, stretch=False, anchor="w")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        tree.tag_configure("positive", foreground="#15803d")
        tree.tag_configure("negative", foreground="#b91c1c")
        tree.tag_configure("focus", background="#dbeafe")
        return tree

    def _resize(self, event) -> None:
        if event.width == self.width:
            return
        self.width = event.width
        for widget in (self.description, self.health_label, self.note):
            widget.configure(wraplength=max(200, event.width - 20))

    def _destroy(self, event) -> None:
        if event.widget is self.parent:
            self.closed = True
            self.parent.after_cancel(self.poll_id)

    def _job(self, function, callback) -> None:
        if self.busy:
            self.info.set("正在读取或导出，请稍候。")
            return
        self.busy = True
        self.info.set("正在读取／处理轨迹，不会修改模型或重新训练……")
        def run():
            try:
                self.messages.put((callback, function(), None))
            except Exception as error:
                self.messages.put((callback, None, f"{type(error).__name__}: {error}"))
        threading.Thread(target=run, name="reward-trace-reader", daemon=True).start()

    def _poll(self) -> None:
        if self.closed:
            return
        try:
            callback, result, error = self.messages.get_nowait()
            self.busy = False
            if error:
                self.info.set("操作失败：" + error)
            else:
                callback(result)
        except queue.Empty:
            pass
        except Exception as error:
            self.info.set("显示轨迹失败：" + str(error))
        self.poll_id = self.parent.after(150, self._poll)

    def scan(self) -> None:
        def accept(paths):
            self.paths = {str(path.relative_to(self.output)): path for path in paths}
            self.files.configure(values=list(self.paths))
            if self.source.get() not in self.paths:
                self.source.set(next(iter(self.paths), ""))
            self.info.set(f"找到 {len(paths)} 批轨迹。选择后点击加载；新记录在提交一批数据时生成。")
        self._job(lambda: list_traces(self.output), accept)

    def load_selected(self) -> None:
        path = self.paths.get(self.source.get())
        if path is None:
            self.info.set("尚无轨迹。完成一批采样后刷新，或打开旧会话 rollouts 下的 PT 文件。")
            return
        self._job(lambda: load_trace(path), self._loaded)

    def open_file(self) -> None:
        if self.busy:
            return
        filename = filedialog.askopenfilename(parent=self.parent, initialdir=str(self.output),
                                             filetypes=(("奖励追踪／轨迹", "*.json *.pt"),))
        if filename:
            self._job(lambda: load_trace(Path(filename)), self._loaded)

    def _loaded(self, trace) -> None:
        self.trace = trace
        path = Path(trace["source"])
        label = str(path.relative_to(self.output)) if path.is_relative_to(self.output) else str(path)
        self.paths[label] = path
        self.files.configure(values=list(self.paths))
        self.source.set(label)
        self.entries = reward_entries(trace)
        state = {"committed": "模型更新已提交", "pending": "已采样，更新尚未确认",
                 "historical": "历史轨迹（重建视图）"}.get(trace["state"], trace["state"])
        updated = f" → 更新 v{trace['updated_policy_version']}" if trace.get("updated_policy_version") is not None else ""
        phase = " · 仅价值网络预热" if trace.get("critic_only") else ""
        self.info.set(f"采样策略 v{trace.get('policy_version')}{updated} · {len(trace['steps'])} 个决策 · {state}{phase}\n"
                      + str(trace.get("source", "")) + "\n" + "\n".join(trace.get("warnings", [])))
        self._filter()
        if not self.entries and trace["steps"]:
            self.selected_entry = {"step": 0, "discounted_reward": 0.0, "reward": 0.0}
            self._show_chain()

    def _filter(self) -> None:
        mode = self.filter.get()
        self.filtered = [index for index, entry in enumerate(self.entries)
                         if mode == "全部奖惩" or
                         (mode == "含正奖励" and any(value > 0 for value in entry.get("parts", {}).values())) or
                         (mode == "含惩罚" and any(value < 0 for value in entry.get("parts", {}).values()))]
        self.page = 0
        self._render_events()

    def _page(self, offset: int) -> None:
        self.page = min(max(0, (len(self.filtered) - 1) // self.PAGE_SIZE), max(0, self.page + offset))
        self._render_events()

    def _render_events(self) -> None:
        self.events.delete(*self.events.get_children())
        start = self.page * self.PAGE_SIZE
        visible = self.filtered[start:start + self.PAGE_SIZE]
        for index in visible:
            event = self.entries[index]
            step = self.trace["steps"][event["step"]]
            reward = event.get("reward")
            tag = "positive" if reward is not None and reward > 0 else "negative" if reward is not None and reward < 0 else ""
            self.events.insert("", "end", iid=str(index), values=(step["index"] + 1,
                "区间汇总" if event.get("aggregate") else event.get("frame", "未知"), step["action"],
                number(reward, signed=True), " / ".join(f"{key}={value:+.5g}" for key, value in event.get("parts", {}).items()),
                self._source_label(event)), tags=(tag,))
        self.page_text.set(f"{self.page + 1}/{max(1, (len(self.filtered) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)} 页，共 {len(self.filtered)} 条")
        if visible:
            self.events.selection_set(str(visible[0]))
            self._select_event()
        else:
            self.selected_entry = None
            self.chain.delete(*self.chain.get_children())
            self._detail(None)

    def _select_event(self, _event=None) -> None:
        selection = self.events.selection()
        if selection:
            self.selected_entry = self.entries[int(selection[0])]
            self._show_chain()

    def _show_chain(self) -> None:
        if self.trace is None or self.selected_entry is None:
            return
        try:
            before, after = int(self.before.get()), int(self.after.get())
            if not 0 <= before <= 200 or not 0 <= after <= 200:
                raise ValueError()
        except ValueError:
            self.info.set("前置／后续决策数量请输入 0～200 的整数。")
            return
        steps = self.trace["steps"]
        center = self.selected_entry["step"]
        segment = steps[center]["segment"]
        credit = reward_credit(self.trace, self.selected_entry)
        credit_known = self.trace.get("context") is not None and self.selected_entry.get("discounted_reward") is not None
        self.chain.delete(*self.chain.get_children())
        for step in steps:
            index = step["index"]
            if step["segment"] != segment or (not self.whole.get() and not center - before <= index <= center + after):
                continue
            delta = step.get("probability_delta")
            self.chain.insert("", "end", iid=str(index), values=(index + 1,
                f"{step['start_frame']} → {step['end_frame']}" if step["start_frame"] is not None else "未记录",
                step["action"], step["frames"], number(step["reward_discounted"], signed=True),
                number(credit.get(index, 0.0) if credit_known else None, signed=True),
                number(step.get("gae_raw"), signed=True), number(step.get("advantage"), signed=True),
                number(step["old_probability"] * 100) + "%",
                number(step["new_probability"] * 100) + "%" if step.get("new_probability") is not None else "未知",
                number(delta * 100 if delta is not None else None, signed=True),
                participation(step, self.trace["state"]), "终局" if step["terminal"] else "断点" if step["boundary"] else ""),
                tags=("focus",) if index == center else ())
        self.chain.selection_set(str(center))
        self.chain.see(str(center))
        self._select_step()

    def _select_step(self, _event=None) -> None:
        selected = self.chain.selection()
        if selected:
            self._detail(self.trace["steps"][int(selected[0])])

    @staticmethod
    def _sources(event: dict) -> list[dict]:
        target = {"damage_dealt": 1, "damage_taken": 0}.get(event.get("component"))
        return [source for source in event.get("damage_sources", [])
                if target is None or source.get("target_side") == target]

    def _source_label(self, event: dict) -> str:
        sources = self._sources(event)
        if not sources:
            return "未记录/非伤害奖励"
        labels = []
        for source in sources:
            confidence = source.get("confidence")
            if confidence == "collision_snapshot_inferred":
                candidate = source["candidates"][0]
                name = candidate.get("move") or f"对象{candidate.get('spawn_id')}"
                labels.append(f"碰撞候选：{name}（推断）")
            else:
                labels.append("多个候选，未分摊" if confidence == "ambiguous" else "来源未知")
        return " / ".join(labels)

    def _show_source(self) -> None:
        if self.trace is None or self.selected_entry is None:
            return
        ids = {source.get("source_decision_id") for source in self._sources(self.selected_entry)} - {None}
        if len(ids) != 1:
            self.info.set("没有唯一且已关联决策的伤害来源。请看明细中的候选/未知原因；不会按距离强行归因。")
            return
        source = next((step for step in self.trace["steps"] if step.get("decision_id") in ids), None)
        if source is None:
            self.info.set("来源决策不在本批提交片段内；可按decision_id到events.jsonl查询，不跨断点拼接GAE。")
            return
        self._detail(source)
        self.info.set(f"正在查看碰撞候选对应的来源决策 {source['index'] + 1}：{source['action']}。这是来源证据，不是GAE因果证明。")

    def _detail(self, step) -> None:
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("end", json.dumps({"选中奖励": self.selected_entry, "选中决策": step,
            "批次折扣与奖励配置": self.trace.get("context") if self.trace else None}, ensure_ascii=False, indent=2))
        self.details.configure(state="disabled")

    def export(self) -> None:
        if self.trace is None or self.busy:
            return
        filename = filedialog.asksaveasfilename(parent=self.parent, initialdir=str(self.output),
                    initialfile=f"reward_trace_v{self.trace.get('policy_version')}.csv", defaultextension=".csv",
                    filetypes=(("CSV", "*.csv"),))
        if filename:
            trace = self.trace
            self._job(lambda: export_trace_csv(Path(filename), trace),
                      lambda _: self.info.set("已导出整批逐决策记录：" + filename))

    def refresh(self, status: dict) -> None:
        log = status.get("event_log", {})
        error = log.get("error") or status.get("reward_trace_error")
        self.health.set(f"当前事件日志：已写 {log.get('written', 0)} 条，失败 {log.get('failed', 0)} 条，"
                        f"磁盘 {log.get('bytes', 0)} 字节。" + (f" 警告：{error}" if error else "")
                        + (" 新轨迹可用，点击刷新列表／加载选中查看。" if status.get("reward_trace_file") else ""))
        counts = status.get("damage_sources", {}).get("counts", {})
        if counts:
            self.health.set(self.health.get() + f" 来源：单候选 {counts.get('collision_snapshot_inferred', 0)}，"
                            f"歧义 {counts.get('ambiguous', 0)}，未知 {counts.get('unknown', 0)}。")
