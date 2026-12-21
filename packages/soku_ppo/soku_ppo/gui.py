from __future__ import annotations

import json
import math
import tkinter as tk
from tkinter import messagebox, ttk

import yaml

from soku_ai.data.action_space import decode_action

from .action_roles import CROUCHING_GUARD_ACTION, STANDING_GUARD_ACTION, action_group, is_graze_candidate
from .macro_actions import COMMAND_BY_ID
from .goal_metrics import reward_coefficients
from .goal_panel import GoalPanel
from .epoch_controls import EpochControls
from .reward_trace_panel import RewardTracePanel
from .exploration_panel import ExplorationPanel


REWARD_LABELS = {
    "attack_attempt": "攻击键输入（不等于出招）",
    "melee_whiff": "确认近身攻击空挥",
    "attack_blocked": "攻击被防御",
    "guard_success": "成功防御",
    "wrong_block": "错防（每次进入扣分）",
    "pressure": "防御削灵事件",
    "pressure_spirit_loss": "防御削灵量（仅统计）",
    "hit_confirm": "确认命中段数",
    "damage_dealt": "对手实际扣血（不区分来源）",
    "damage_ticks": "扣血记录次数（非命中段数）",
    "damage_taken": "受到伤害",
    "combo_continue": "连招继续",
    "graze_success": "成功擦弹（当前协议未提供）",
    "graze_state_entries": "进入擦弹状态（仅统计）",
    "graze_estimated": "估计擦弹（有效接触）",
    "graze_estimated_contacts": "估计擦弹接触（限频前）",
    "graze_estimated_suppressed": "估计擦弹限频（不计奖）",
    "flying_frames": "飞行帧数（仅统计）",
    "idle_limited_decisions": "站桩限制触发（非惩罚）",
    "filtered_policy_samples": "停顿重复决策过滤（轨迹保留）",
    "no_damage": "无命中/压防超时",
    "no_damage_frames": "无命中/压防超时帧",
    "win": "获胜",
    "loss": "失败",
    "approach": "主动接近（坐标单位）",
    "retreat": "主动远离（坐标单位）",
    "corner_hold": "停留角落",
}


def action_label(raw: int) -> str:
    if raw in COMMAND_BY_ID:
        return COMMAND_BY_ID[raw].name
    action = decode_action(raw)
    direction = ("水平空", "前进", "后退")[int(action.horizontal)] + "+" + ("垂直空", "上", "下")[int(action.vertical)]
    buttons = "+".join(
        label
        for name, label in (("a", "体术"), ("b", "小弹幕"), ("c", "重弹幕"), ("d", "DASH"))
        if getattr(action, name)
    )
    label = direction + "+" + (buttons or "无按钮")
    if raw == STANDING_GUARD_ACTION:
        return label + "（站立防御/上防）"
    if raw == CROUCHING_GUARD_ACTION:
        return label + "（下蹲防御/下防）"
    if is_graze_candidate(raw):
        return label + "（擦弹移动候选）"
    return label


class LineChart(tk.Canvas):
    def __init__(self, parent, title: str):
        super().__init__(parent, background="#101b2d", height=150, highlightthickness=0)
        self.title = title
        self.points = []
        self.bind("<Configure>", lambda _: self.draw())

    def append(self, value: float) -> None:
        if math.isfinite(value):
            self.points.append(value)
            self.points = self.points[-150:]
            self.draw()

    def set_points(self, values) -> None:
        # None 表示暂停或缺帧，保留断点，不能把两段观测连成一次连续移动。
        self.points = [float(value) if value is not None and math.isfinite(float(value)) else None
                       for value in values][-300:]
        self.draw()

    def draw(self) -> None:
        self.delete("all")
        width, height = max(140, self.winfo_width()), max(100, self.winfo_height())
        self.create_text(12, 14, text=self.title, fill="#dce6f3", anchor="w")
        valid = [value for value in self.points if value is not None]
        if not valid:
            self.create_text(width / 2, height / 2, text="等待数据", fill="#8297b2")
            return
        low, high = min(valid), max(valid)
        span = max(1e-6, high - low)
        xy = []
        def draw_segment() -> None:
            if len(xy) >= 4:
                self.create_line(*xy, fill="#4ed8b4", width=2)
            elif xy:
                self.create_oval(xy[0] - 2, xy[1] - 2, xy[0] + 2, xy[1] + 2,
                                 fill="#4ed8b4", outline="")
        for index, value in enumerate(self.points):
            if value is None:
                draw_segment()
                xy = []
                continue
            fraction = (value - low) / span if high != low else 0.5
            xy += [42 + (width - 60) * index / max(1, len(self.points) - 1), height - 25 - (height - 60) * fraction]
        draw_segment()
        self.create_text(6, 40, text=f"{high:.3g}", fill="#8297b2", anchor="w")
        self.create_text(6, height - 25, text=f"{low:.3g}", fill="#8297b2", anchor="w")
        self.create_text(width - 10, height - 9, text=f"最近有效值 {valid[-1]:.4f}", fill="#4ed8b4", anchor="e")


class ScrollableFrame(ttk.Frame):
    """让每个页签独立滚动，避免小屏幕把底部控件直接裁掉。"""

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.canvas = tk.Canvas(self, background="#eef2f7", highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.content = ttk.Frame(self.canvas, padding=10)
        self.window = self.canvas.create_window((0, 0), window=self.content, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.content.bind("<Configure>", self._resize_scroll_region)
        self.canvas.bind("<Configure>", self._resize_content)
        self.canvas.bind("<MouseWheel>", self._wheel)

    def _resize_scroll_region(self, _event=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _resize_content(self, event) -> None:
        self.canvas.itemconfigure(self.window, width=event.width)

    def _wheel(self, event) -> None:
        self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def bind_mousewheel_children(self) -> None:
        def bind(widget) -> None:
            if not isinstance(widget, (ttk.Treeview, tk.Text)):
                widget.bind("<MouseWheel>", self._wheel, add="+")
            for child in widget.winfo_children():
                bind(child)

        bind(self.content)


class Dashboard:
    def __init__(self, runtime) -> None:
        self.runtime = runtime
        self.action_ids = list(runtime.package["spec"]["action_ids"])
        self.require_clean_rounds = bool(runtime.config["ppo"].get("require_clean_rounds", False))
        self.root = tk.Tk()
        self.root.title("SOKU PPO — 萃香 vs CPU 灵梦")
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        window_width = max(640, min(1180, screen_width - 60))
        window_height = max(480, min(850, screen_height - 100))
        window_x = max(0, (screen_width - window_width) // 2)
        window_y = max(0, (screen_height - window_height) // 2)
        self.root.geometry(f"{window_width}x{window_height}+{window_x}+{window_y}")
        self.root.minsize(min(700, window_width), min(500, window_height))
        self.wrap_length = max(520, window_width - 70)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#eef2f7")
        style.configure("TLabel", background="#eef2f7", font=("Microsoft YaHei UI", 10))
        style.configure("TButton", font=("Microsoft YaHei UI", 10), padding=8)
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 19, "bold"))
        main = ttk.Frame(self.root, padding=16)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="SOKU / PPO 实战训练", style="Title.TLabel").pack(anchor="w")
        subtitle = "固定策略实战评估（不更新权重）" if runtime.evaluation else "Windows 实时采样 · 独立 PPO 学习器 · 1P 萃香 / 2P CPU 灵梦"
        ttk.Label(main, text=subtitle, wraplength=self.wrap_length, justify="left").pack(anchor="w", pady=(4, 10))
        keys = runtime.config["keyboard"]
        key_text = (
            f"当前按键映射：上/左/下/右={keys['up']}/{keys['left']}/{keys['down']}/{keys['right']}    "
            f"体术(A)={keys['a']}    小弹幕(B)={keys['b']}    "
            f"重弹幕(C)={keys['c']}    DASH(D)={keys['d']}"
        )
        ttk.Label(main, text=key_text, foreground="#334155", wraplength=self.wrap_length, justify="left").pack(anchor="w", pady=(0, 10))
        toolbar = ttk.Frame(main)
        self.toolbar = toolbar
        toolbar.pack(fill="x")
        self.control_buttons = []
        for label, command in (("开始 / 继续", "resume"), ("暂停（F10）", "pause"), ("保存一个版本", "save"), ("停止并保存", "stop")):
            button = ttk.Button(toolbar, text=label, command=lambda name=command: runtime.command(name))
            button.grid(row=0, column=len(self.control_buttons), sticky="ew", padx=(0, 6), pady=2)
            self.control_buttons.append(button)
        self.state = tk.StringVar(value="连接中")
        ttk.Label(toolbar, textvariable=self.state).grid(row=1, column=0, columnspan=4, sticky="w")
        self.message = tk.StringVar()
        ttk.Label(main, textvariable=self.message, wraplength=self.wrap_length, foreground="#9a3412").pack(fill="x", pady=8)
        self.metrics = tk.StringVar()
        ttk.Label(main, textvariable=self.metrics, wraplength=self.wrap_length, justify="left").pack(fill="x", pady=(0, 8))
        tabs = ttk.Notebook(main)
        tabs.pack(fill="both", expand=True)
        tab_containers = [ScrollableFrame(tabs) for _ in range(9)]
        goal, overview, performance, behavior, tracing, learning, quality, parameters, debug = [
            container.content for container in tab_containers
        ]
        for frame, label in zip(
            tab_containers,
            ("训练目标", "战斗", "战斗趋势", "战斗统计", "奖励追踪", "PPO", "质量", "参数", "原始"),
        ):
            tabs.add(frame, text=label)
        self.goal_panel = GoalPanel(goal, config=runtime.config, package=runtime.package,
                                    evaluation=runtime.evaluation, chart_type=LineChart,
                                    reward_labels=REWARD_LABELS, command=runtime.command)
        self.reward_trace_panel = RewardTracePanel(tracing, runtime.output)
        self.arena = tk.Canvas(overview, background="#101b2d", height=280, highlightthickness=0)
        self.arena.pack(fill="x")
        ttk.Label(overview, text="位置/弹幕与 DLL 原始判定框示意；是否命中以实际血量和游戏事件为准。点击面板会使游戏失焦并暂停控制。").pack(anchor="w", pady=6)
        self.exploration_panel = ExplorationPanel(overview, self.action_ids, action_label)
        self.exploration_panel.pack(fill="both", expand=True)
        self.current = tk.StringVar()
        ttk.Label(overview, textvariable=self.current).pack(anchor="w", pady=8)
        self.command_status = tk.StringVar()
        ttk.Label(overview, textvariable=self.command_status, wraplength=self.wrap_length,
                  justify="left", foreground="#155e75").pack(fill="x", pady=(0, 6))
        self.movement_status = tk.StringVar(value="等待飞行/擦弹状态")
        self.decision_status = tk.StringVar(value="等待站桩/决策质量统计")
        ttk.Label(overview, textvariable=self.decision_status, wraplength=self.wrap_length,
                  justify="left", foreground="#9a3412").pack(fill="x", pady=(4, 4))
        ttk.Label(overview, textvariable=self.movement_status, wraplength=self.wrap_length,
                  justify="left", foreground="#155e75").pack(fill="x", pady=(0, 8))

        self.performance_summary = tk.StringVar(value="等待完整小局")
        ttk.Label(performance, textvariable=self.performance_summary, wraplength=self.wrap_length).pack(fill="x", pady=(0, 6))
        performance_grid = ttk.Frame(performance)
        performance_grid.pack(fill="both", expand=True)
        performance_grid.columnconfigure((0, 1), weight=1)
        performance_grid.rowconfigure((0, 1), weight=1)
        self.reward_chart = LineChart(performance_grid, "完整小局奖励（最近20局均值）")
        self.damage_chart = LineChart(performance_grid, "完整小局伤害差（最近20局均值）")
        self.win_rate_chart = LineChart(performance_grid, "完整小局胜率（最近20局）")
        self.raw_reward_chart = LineChart(performance_grid, "每个完整小局原始奖励")
        for i, chart in enumerate((self.reward_chart, self.damage_chart, self.win_rate_chart, self.raw_reward_chart)):
            chart.grid(row=i // 2, column=i % 2, sticky="nsew", padx=4, pady=4)
        self.evaluation_runs = ttk.Treeview(
            performance,
            columns=("session", "version", "rounds", "win_rate", "damage"),
            show="headings",
            height=4,
        )
        for name, label, width in (
            ("session", "固定评估会话", 260), ("version", "策略版本", 90),
            ("rounds", "完整小局", 90), ("win_rate", "胜率", 90), ("damage", "平均伤害差", 120),
        ):
            self.evaluation_runs.heading(name, text=label)
            self.evaluation_runs.column(name, width=width, anchor="center")
        self.evaluation_runs.pack(fill="x", pady=(6, 0))

        self.behavior_summary = tk.StringVar(value="等待本局行为数据")
        ttk.Label(behavior, textvariable=self.behavior_summary, wraplength=self.wrap_length, justify="left").pack(fill="x", pady=(0, 6))
        behavior_panes = ttk.Panedwindow(behavior, orient="vertical")
        behavior_panes.pack(fill="both", expand=True)
        action_frame = ttk.Labelframe(behavior_panes, text=f"本局：{len(self.action_ids)} 动作分布", padding=6)
        reward_frame = ttk.Labelframe(behavior_panes, text="战斗事实统计（含不计奖事件；有效奖励见训练目标页）", padding=6)
        behavior_panes.add(action_frame, weight=1)
        behavior_panes.add(reward_frame, weight=1)
        self.action_distribution = ttk.Treeview(
            action_frame,
            columns=("id", "raw", "group", "action", "count", "ratio"),
            show="headings",
            height=18,
        )
        for name, label, width in (
            ("id", "下标", 48), ("raw", "原始ID", 58), ("group", "分类", 92),
            ("action", "动作", 250), ("count", "次数", 62), ("ratio", "占比", 62),
        ):
            self.action_distribution.heading(name, text=label)
            self.action_distribution.column(name, width=width, anchor="center" if name != "action" else "w")
        action_scroll = ttk.Scrollbar(action_frame, orient="vertical", command=self.action_distribution.yview)
        action_horizontal = ttk.Scrollbar(action_frame, orient="horizontal", command=self.action_distribution.xview)
        self.action_distribution.configure(yscrollcommand=action_scroll.set, xscrollcommand=action_horizontal.set)
        action_horizontal.pack(side="bottom", fill="x")
        action_scroll.pack(side="right", fill="y")
        self.action_distribution.pack(side="left", fill="both", expand=True)
        self.reward_distribution = ttk.Treeview(
            reward_frame,
            columns=("name", "events", "weighted", "effect"),
            show="headings",
            height=18,
        )
        for name, label, width in (
            ("name", "事件项目", 170),
            ("events", "本局事件量", 105),
            ("weighted", "本局贡献", 100),
            ("effect", "计奖状态", 140),
        ):
            self.reward_distribution.heading(name, text=label)
            self.reward_distribution.column(name, width=width, anchor="center")
        self.reward_distribution.tag_configure("reward", foreground="#15803d")
        self.reward_distribution.tag_configure("punishment", foreground="#b91c1c")
        self.reward_distribution.tag_configure("neutral", foreground="#64748b")
        reward_scroll = ttk.Scrollbar(reward_frame, orient="vertical", command=self.reward_distribution.yview)
        reward_horizontal = ttk.Scrollbar(reward_frame, orient="horizontal", command=self.reward_distribution.xview)
        self.reward_distribution.configure(yscrollcommand=reward_scroll.set, xscrollcommand=reward_horizontal.set)
        reward_horizontal.pack(side="bottom", fill="x")
        reward_scroll.pack(side="right", fill="y")
        self.reward_distribution.pack(side="left", fill="both", expand=True)
        move_frame = ttk.Labelframe(behavior, text="本局：实际动作号与结果（来源不明的伤害单列）", padding=6)
        move_frame.pack(fill="x", pady=(6, 0))
        self.move_distribution = ttk.Treeview(
            move_frame,
            columns=("move", "starts", "hits", "blocks", "whiffs", "damage"),
            show="headings",
            height=7,
        )
        for name, label, width in (
            ("move", "识别招式", 330),
            ("starts", "起手", 70),
            ("hits", "命中事件", 85),
            ("blocks", "压防", 70),
            ("whiffs", "确认空挥", 85),
            ("damage", "伤害", 85),
        ):
            self.move_distribution.heading(name, text=label)
            self.move_distribution.column(name, width=width, anchor="w" if name == "move" else "center")
        move_scroll = ttk.Scrollbar(move_frame, orient="vertical", command=self.move_distribution.yview)
        self.move_distribution.configure(yscrollcommand=move_scroll.set)
        move_scroll.pack(side="right", fill="y")
        self.move_distribution.pack(side="left", fill="x", expand=True)
        ttk.Label(behavior, text="最近事件显示同期输入，不代表伤害一定由该输入造成；招式按实际 action 识别，不猜测弹幕来源。", wraplength=self.wrap_length).pack(anchor="w", pady=(6, 2))
        self.timeline_text = tk.Text(behavior, height=7, font=("Consolas", 9), wrap="none")
        self.timeline_text.pack(fill="x")

        self.update_phase = tk.StringVar(value="尚未开始 PPO 更新")
        self.epoch_controls = EpochControls(learning, runtime.command, runtime.config["ppo"]["epochs"])
        self.epoch_controls.pack(fill="x", pady=(0, 8))
        ttk.Label(learning, textvariable=self.update_phase, wraplength=self.wrap_length).pack(fill="x")
        self.update_progress = ttk.Progressbar(learning, maximum=100)
        self.update_progress.pack(fill="x", pady=(4, 8))
        self.training_health = tk.StringVar(value="等待首次更新")
        ttk.Label(learning, textvariable=self.training_health, wraplength=self.wrap_length).pack(fill="x", pady=(0, 6))
        effects_frame = ttk.Labelframe(learning, text="最近更新：同批状态下，采样动作的概率如何变化", padding=6)
        effects_frame.pack(fill="x", pady=6)
        self.policy_effects = ttk.Treeview(effects_frame, columns=("action", "samples", "policy_samples", "excluded", "positive", "before", "after", "delta"), show="headings", height=6)
        for name, label, width in (("action", "动作", 260), ("samples", "轨迹样本", 80),
                                   ("policy_samples", "策略样本", 80), ("excluded", "过滤样本", 80),
                                   ("positive", "正优势占比", 100), ("before", "更新前概率", 100),
                                   ("after", "更新后概率", 100), ("delta", "变化（百分点）", 120)):
            self.policy_effects.heading(name, text=label)
            self.policy_effects.column(name, width=width, minwidth=width, stretch=False)
        self.policy_effects.tag_configure("up", foreground="#15803d")
        self.policy_effects.tag_configure("down", foreground="#b91c1c")
        effects_y = ttk.Scrollbar(effects_frame, orient="vertical", command=self.policy_effects.yview)
        effects_x = ttk.Scrollbar(effects_frame, orient="horizontal", command=self.policy_effects.xview)
        self.policy_effects.configure(yscrollcommand=effects_y.set, xscrollcommand=effects_x.set)
        effects_x.pack(side="bottom", fill="x")
        effects_y.pack(side="right", fill="y")
        self.policy_effects.pack(side="left", fill="x", expand=True)
        ttk.Label(learning, text="概率/正优势只统计未过滤的策略样本，过滤行仍用于价值训练和记忆时序。概率使用采样时的动作遮罩；不是全局出招频率。正优势不等于即时奖励为正，概率也不保证逐样本同向变化。", wraplength=self.wrap_length).pack(fill="x")
        learning_grid = ttk.Frame(learning)
        learning_grid.pack(fill="x")
        learning_grid.columnconfigure((0, 1), weight=1)
        self.loss_chart = LineChart(learning_grid, "策略损失（排除价值预热）")
        self.value_loss_chart = LineChart(learning_grid, "价值损失")
        self.kl_chart = LineChart(learning_grid, "近似 KL（排除价值预热）")
        self.explained_chart = LineChart(learning_grid, "价值解释方差")
        for i, chart in enumerate((self.loss_chart, self.value_loss_chart, self.kl_chart, self.explained_chart)):
            chart.grid(row=i // 2, column=i % 2, sticky="nsew", padx=4, pady=4)
        self.training_text = tk.Text(learning, height=13, font=("Consolas", 10), wrap="word")
        self.training_text.pack(fill="both", expand=True, pady=6)

        self.quality_summary = tk.StringVar(value="等待数据质量统计")
        ttk.Label(quality, textvariable=self.quality_summary, justify="left", wraplength=self.wrap_length).pack(fill="x")
        ttk.Label(
            quality,
            text=(
                "残缺小局不用于胜率/趋势评估；暂停前已经闭合的有效片段仍可训练，GAE 会在中断点切断。"
                if not self.require_clean_rounds else
                "严格完整小局模式已启用：残缺小局不会进入 PPO。"
            ),
            foreground="#9a3412",
        ).pack(anchor="w", pady=8)
        self.quality_text = tk.Text(quality, height=18, font=("Consolas", 10), wrap="word")
        self.quality_text.pack(fill="both", expand=True)
        ttk.Label(parameters, text="热应用仅允许修改 ppo / rewards；先暂停并等待更新结束。应用时丢弃未提交批次，奖励变更后先适配价值头。").pack(anchor="w")
        ttk.Label(parameters, text="只调整训练遍数请用“同批训练轮数”，不会清空已闭合样本。本页文本不会随快捷设置改写，再次应用以文本为准。",
                  wraplength=self.wrap_length).pack(fill="x", pady=(4, 0))
        self.config_text = tk.Text(parameters, undo=True, font=("Consolas", 11), wrap="none")
        self.config_text.insert("1.0", yaml.safe_dump(runtime.config, allow_unicode=True, sort_keys=False))
        self.config_text.pack(fill="both", expand=True, pady=8)
        ttk.Button(parameters, text="应用训练 / 奖励参数", command=self.apply_config).pack(anchor="w")
        self.debug_text = tk.Text(debug, font=("Consolas", 10), wrap="none")
        self.debug_text.pack(fill="both", expand=True)
        for container in tab_containers:
            container.bind_mousewheel_children()
        self.last_round = -1
        self.last_update = -1
        self.last_dashboard_revision = -1
        self.last_behavior_revision = None
        self.last_raw_serial = -1
        self.closing = False
        self.layout_width = 0
        self.main = main
        self.root.bind("<Configure>", self._resize_window, add="+")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        runtime.start()
        self.root.after(200, self.refresh)

    def _resize_window(self, event) -> None:
        if event.widget is not self.root or event.width == self.layout_width:
            return
        self.layout_width = event.width
        self.wrap_length = max(200, event.width - 70)
        for child in self.main.winfo_children():
            if isinstance(child, ttk.Label):
                child.configure(wraplength=self.wrap_length)
        columns = 2 if event.width < 780 else 4
        for index in range(4):
            self.toolbar.columnconfigure(index, weight=int(index < columns))
        for index, button in enumerate(self.control_buttons):
            button.grid_configure(row=index // columns, column=index % columns)
        for child in self.toolbar.winfo_children():
            if isinstance(child, ttk.Label):
                child.grid_configure(row=(len(self.control_buttons) + columns - 1) // columns,
                                     columnspan=columns)

    def apply_config(self) -> None:
        try:
            value = yaml.safe_load(self.config_text.get("1.0", "end"))
            self.runtime.command("apply_config", value)
        except Exception as error:
            messagebox.showerror("配置解析失败", str(error))

    def close(self) -> None:
        self.closing = True
        self.runtime.command("stop")
        self.message.set("正在释放按键并保存最后已提交模型……")

    def _draw_arena(self, game: dict) -> None:
        canvas = self.arena
        canvas.delete("all")
        width = max(200, canvas.winfo_width())
        ground = 245
        scale = (width - 60) / 1280
        canvas.create_line(20, ground, width - 20, ground, fill="#536680")
        for side, color, label in (("left", "#4ed8b4", "萃香"), ("right", "#fb7185", "CPU 灵梦")):
            player = game.get(side)
            if not player:
                continue
            px, py = player["positionX"], player["positionY"]
            if not math.isfinite(px) or not math.isfinite(py):
                continue
            x, y = 30 + px * scale, ground - py * scale
            canvas.create_oval(x - 8, y - 16, x + 8, y, fill=color, outline="")
            guarding = bool(int(player.get("frameFlags", 0)) & (1 << 11))
            grazing = bool(int(player.get("frameFlags", 0)) & (1 << 10))
            canvas.create_text(
                x,
                max(55, y - 48),
                text=(
                    f"{label} · {player.get('movement', {}).get('label', '状态未知')}  HP {player['hp']}\n"
                    f"灵力 {player['currentSpirit']} / 符卡 {player['handCount']}\n"
                    f"防御 {int(guarding)}/{player.get('guardSucceed', 0)}  "
                    f"擦弹 {int(grazing)}/{player.get('grazeTimer', 0)}  "
                    f"连伤 {player.get('comboDamage', 0)}"
                ),
                fill=color,
            )
            for key, line_color in (("hurtBoxes", "#60a5fa"), ("hitBoxes", "#fbbf24")):
                for box in player[key]:
                    if box["valid"]:
                        canvas.create_rectangle(30 + box["left"] * scale, ground - box["top"] * scale,
                                                30 + box["right"] * scale, ground - box["bottom"] * scale,
                                                outline=line_color)
            for obj in player["objects"]:
                ox, oy = obj["positionX"], obj["positionY"]
                if math.isfinite(ox) and math.isfinite(oy):
                    dx, dy = 30 + ox * scale, ground - oy * scale
                    canvas.create_oval(dx - 2, dy - 2, dx + 2, dy + 2, fill=color, outline="")
        left = game.get("left", {})
        right = game.get("right", {})
        canvas.create_text(
            15,
            18,
            anchor="w",
            fill="#dce6f3",
            text=(
                f"帧 {game.get('battleFrame')}    回合 {game.get('currentRound')}    "
                f"战斗标志 {game.get('inBattle')}    "
                f"模式 {game.get('battleMode')}/{game.get('battleSubMode')}    "
                f"状态 {game.get('matchState')}    "
                f"角色 {left.get('characterId')}/{right.get('characterId')}"
            ),
        )

    def _refresh_round_strategy(self, status: dict) -> None:
        current_round = status.get("current_round") or {}
        action_counts = status.get("round_action_counts") or []
        events = current_round.get("events") or {}
        reward_parts = current_round.get("parts") or {}
        coefficients = reward_coefficients(status.get("reward_config", self.runtime.config["rewards"]))
        revision = (
            status.get("rounds", 0),
            bool(status.get("round_open")),
            current_round.get("frames", 0),
            sum(action_counts),
            round(float(current_round.get("reward", 0.0)), 6),
            tuple(coefficients.items()),
        )
        if revision == self.last_behavior_revision:
            return
        self.last_behavior_revision = revision
        # 实时刷新数值时保留用户滚动位置，否则底部动作/事件会每隔一帧跳回顶部。
        views = [(table, table.xview()[0], table.yview()[0]) for table in
                 (self.action_distribution, self.reward_distribution, self.move_distribution)]

        for item in self.action_distribution.get_children():
            self.action_distribution.delete(item)
        action_total = sum(action_counts)
        for index, raw in enumerate(self.action_ids):
            count = action_counts[index] if index < len(action_counts) else 0
            self.action_distribution.insert(
                "",
                "end",
                values=(
                    index,
                    raw,
                    action_group(raw),
                    action_label(raw),
                    f"{count:.0f}",
                    f"{count / max(1, action_total):.2%}",
                ),
            )

        for item in self.reward_distribution.get_children():
            self.reward_distribution.delete(item)
        names = list(REWARD_LABELS)
        for name in sorted(set(events) | set(reward_parts)):
            if name not in names:
                names.append(name)
        for name in names:
            event_key = "no_damage_frames" if name == "no_damage" else name
            if name == "no_damage_frames":
                continue
            event_value = float(events.get(event_key, 0.0))
            contribution = float(reward_parts.get(name, 0.0))
            if contribution > 1e-9:
                effect, tag = "奖励", "reward"
            elif contribution < -1e-9:
                effect, tag = "惩罚", "punishment"
            elif coefficients.get(name, 0.0) == 0:
                effect, tag = "仅统计 / 不计奖", "neutral"
            else:
                effect, tag = "已启用 / 暂无贡献", "neutral"
            if name == "graze_success":
                effect, tag = "未提供事件", "neutral"
            self.reward_distribution.insert(
                "",
                "end",
                values=(
                    REWARD_LABELS.get(name, name),
                    f"{event_value:.2f}",
                    f"{contribution:+.4f}",
                    effect,
                ),
                tags=(tag,),
            )

        for item in self.move_distribution.get_children():
            self.move_distribution.delete(item)
        moves = current_round.get("moves") or {}
        for move, values in sorted(
            moves.items(),
            key=lambda item: (-float(item[1].get("starts", 0.0)), item[0]),
        ):
            self.move_distribution.insert(
                "",
                "end",
                values=(
                    move,
                    f"{float(values.get('starts', 0.0)):.0f}",
                    f"{float(values.get('hits', 0.0)):.0f}",
                    f"{float(values.get('blocks', 0.0)):.0f}",
                    f"{float(values.get('whiffs', 0.0)):.0f}",
                    f"{float(values.get('damage', 0.0)):.0f}",
                ),
            )

        groups = status.get("round_action_groups") or {}
        group_text = "    ".join(
            f"{name} {count / max(1, action_total):.1%}"
            for name, count in groups.items()
        )
        positive_reward = sum(float(value) for value in reward_parts.values() if float(value) > 0)
        negative_reward = sum(float(value) for value in reward_parts.values() if float(value) < 0)
        attempts = float(events.get("attack_attempt", 0.0))
        hits = float(events.get("hit_confirm", 0.0))
        blocks = float(events.get("attack_blocked", 0.0))
        phase = "本局实时" if status.get("round_open") else "上一局终局"
        self.behavior_summary.set(
            f"{phase}：净奖励 {float(current_round.get('reward', 0.0)):+.4f} = "
            f"正奖励 {positive_reward:+.4f} + 惩罚 {negative_reward:+.4f}    "
            f"造成/受到伤害 {current_round.get('damage_dealt', 0)}/{current_round.get('damage_taken', 0)}\n"
            f"进攻结果：攻击键输入 {attempts:.0f} 次，确认命中 {hits:.0f} 段，压防 {blocks:.0f} 次，"
            f"命中段/输入 {hits / max(1.0, attempts):.2f}（不是招式命中率）    "
            f"最大连击 {current_round.get('max_combo_hits', 0)} / {current_round.get('max_combo_damage', 0)} 伤害\n"
            f"防守结果：成功防御 {float(events.get('guard_success', 0.0)):.0f} 次，"
            f"进入擦弹状态 {float(events.get('graze_state_entries', 0.0)):.0f} 次（状态本身不计奖）    "
            f"估计擦弹有效/总接触 {float(events.get('graze_estimated', 0)):.0f}/{float(events.get('graze_estimated_contacts', 0)):.0f} 次    "
            f"确认近身攻击空挥 {float(events.get('melee_whiff', 0.0)):.0f} 次    "
            f"无命中/压防超时帧 {float(events.get('no_damage_frames', 0.0)):.0f}（是否扣分看系数与贡献）    "
            f"飞行 {float(events.get('flying_frames', 0)):.0f} 游戏帧\n"
            f"动作分布：{group_text or '尚未执行动作'}    "
            f"本局接受/拒绝训练样本 {status.get('round_accepted_samples', 0)}/{status.get('round_rejected_samples', 0)}"
        )
        for table, horizontal, vertical in views:
            table.xview_moveto(horizontal)
            table.yview_moveto(vertical)

    def refresh(self) -> None:
        try:
            self._refresh_status()
        finally:
            # 刷新异常仍交给 Tkinter 报告，但不能因此永久丢失下一次刷新或停止后的关窗。
            if self.closing and not self.runtime.thread.is_alive():
                self.root.destroy()
            else:
                self.root.after(250, self.refresh)

    def _refresh_status(self) -> None:
        status = self.runtime.snapshot()
        self.goal_panel.refresh(status)
        self.epoch_controls.refresh(status)
        self.reward_trace_panel.refresh(status)
        states = {"initializing": "初始化", "waiting_bridge": "等待 DLL", "waiting_focus": "等待游戏前台", "paused": "暂停", "collecting": "采样中", "updating": "更新中（过渡数据不收录）", "evaluating": "评估中", "waiting_cpu_reimu": "等待 CPU 灵梦对战", "waiting_round": "等待有效回合", "stopped": "已停止", "error": "错误"}
        self.state.set(states.get(status.get("state"), status.get("state", "")))
        if self.closing or status.get("state") in ("stopped", "error"):
            for button in self.control_buttons:
                button.state(["disabled"])
        self.message.set(status.get("config_message") or status.get("error") or status.get("message", ""))
        self.metrics.set(
            f"策略编号 v{status.get('policy_version', 0)}    更新次数 {status.get('updates', 0)}    "
            f"待更新样本 {status.get('rollout_size', 0):,}    本局暂存 {status.get('staged_rollout_size', 0):,}    "
            f"累计接受/拒绝 {status.get('accepted_samples', 0):,}/{status.get('rejected_samples', 0):,}    "
            f"游戏帧 {status.get('game_frames', 0):,}    推理 {status.get('inference_ms', 0):.1f} ms"
        )
        self.exploration_panel.refresh(status)
        roles = status.get("action_role_probabilities", {})
        counts = status.get("command_counts", {})
        execution = status.get("macro_execution", {})
        last = status.get("last_command", {})
        masked = status.get("decision_quality", {}).get("masked_commands", {})
        if self.runtime.macro_mode:
            confirm = ("观察到对应动作启动" if last.get("move_confirmed") else
                       "观察到技能启动，未绑定具体技能" if last.get("skill_start_observed_unbound") else
                       "未确认对应招式（不等于输入失败）")
            self.command_status.set(
                f"完整命令：{execution.get('name', '等待')}  输入阶段 {execution.get('phase', 0)}/{execution.get('phases', 0)}\n"
                f"本会话输入完成 {counts.get('completed', 0)} / 中断 {counts.get('interrupted', 0)} / 输入失败 {counts.get('input_failed', 0)}\n"
                f"最近命令：{last.get('name', '暂无')}，{confirm}\n"
                f"当前被 Mask 限制：{'；'.join(f'{name}: {reason}' for name, reason in list(masked.items())[:6]) or '无'}"
            )
        self.current.set(
            f"程序按下：{', '.join(status.get('pressed', [])) or '无'}    "
            f"游戏回读输入：{status.get('actual_input', [])}    "
            f"状态价值 V={status.get('value', 0):.4f}    实际采样熵={status.get('entropy', 0):.4f}\n"
            f"站防概率={roles.get('standing_guard', 0):.2%}    "
            f"下防概率={roles.get('crouching_guard', 0):.2%}    "
            f"擦弹动作概率={roles.get('graze', 0):.2%}\n"
            f"最近保存：{status.get('saved_model', '尚无')}\n"
            f"当前输出目录：{status.get('output', '')}"
        )
        if "game" in status:
            self._draw_arena(status["game"])
        game = status.get("game", {})
        self_motion = game.get("left", {}).get("movement", {})
        opponent_motion = game.get("right", {}).get("movement", {})
        estimate = status.get("graze_estimation", {})
        decision = status.get("decision_quality", {})
        last_filter = decision.get("last_filter")
        filter_text = (f"最近过滤：帧 {last_filter['battle_frame']}，动作 {last_filter['raw_action']}，"
                       f"持续 {last_filter['frames']} 帧；{last_filter['reason']}"
                       if last_filter else "本局尚无已闭合的停顿重复决策被过滤")
        self.decision_status.set(
            "中立无按键动作始终允许；"
            f"连续中立待机 {decision.get('idle_frames', 0)} 帧；"
            f"{decision.get('reason', '等待数据')}\n"
            f"停顿重复决策过滤：{'开启' if decision.get('filter_redundant_hitstop') else '关闭'}；"
            f"本局限制/过滤 {decision.get('round_limited_decisions', 0):.0f}/{decision.get('round_filtered_samples', 0):.0f}；"
            f"本会话限制/过滤 {decision.get('limited_decisions', 0)}/{decision.get('filtered_policy_samples', 0)}\n"
            f"{filter_text}\n"
            "过滤不删轨迹、不扣分；新按键、松键、换向、可取消和停顿末段仍参与策略训练。"
        )
        gap = estimate.get("nearest_gap")
        gap_text = "未知" if gap is None else f"{gap:.1f} 世界坐标单位"
        last_contact = estimate.get("last_contact")
        contact_text = (
            f"最近接触：帧 {last_contact['battle_frame']}，对象 0x{last_contact['object_address']:08X}，"
            + ("有效接触（是否计奖看系数）" if last_contact.get("awarded") else "已限频")
            if last_contact else "本局尚无估计接触"
        )
        self.movement_status.set(
            f"萃香：{self_motion.get('label', '未知')}，飞行={bool(self_motion.get('flying'))}，"
            f"擦弹能力={bool(self_motion.get('graze_active'))}；"
            f"灵梦：{opponent_motion.get('label', '未知')}\n"
            f"估计擦弹：{estimate.get('reason', '等待数据')}\n"
            f"可用敌方弹幕 {estimate.get('candidates', 0)} 个，最近攻击框间隙 {gap_text}，"
            f"本帧有效/限频/重复 {estimate.get('awarded', 0)}/{estimate.get('suppressed', 0)}/{estimate.get('duplicates', 0)}\n"
            f"{contact_text}\n"
            f"估计接触奖励系数 {estimate.get('reward_coefficient', 0):g}；这是几何代理，不是游戏确认的碰撞事件。"
        )
        result = status.get("last_round", {})
        training = status.get("training", {})
        dashboard = status.get("dashboard", {})
        summary = dashboard.get("summary", {})
        if dashboard.get("revision", -1) != self.last_dashboard_revision:
            self.last_dashboard_revision = dashboard.get("revision", -1)
            series = dashboard.get("series", {})
            self.reward_chart.set_points(series.get("reward_ma20", []))
            self.damage_chart.set_points(series.get("damage_balance_ma20", []))
            self.win_rate_chart.set_points(series.get("win_rate_ma20", []))
            self.raw_reward_chart.set_points(series.get("reward", []))
            self.loss_chart.set_points(series.get("policy_loss", []))
            self.value_loss_chart.set_points(series.get("value_loss", []))
            self.kl_chart.set_points(series.get("approx_kl", []))
            self.explained_chart.set_points(series.get("explained_variance", []))

            for item in self.evaluation_runs.get_children():
                self.evaluation_runs.delete(item)
            for evaluation in dashboard.get("evaluation_history", []):
                self.evaluation_runs.insert(
                    "",
                    "end",
                    values=(
                        evaluation.get("session", ""),
                        evaluation.get("policy_version", 0),
                        evaluation.get("rounds", 0),
                        f"{evaluation.get('win_rate', 0):.1%}",
                        f"{evaluation.get('damage_balance', 0):+.1f}",
                    ),
                )

        evaluation_history = dashboard.get("evaluation_history", [])
        best_evaluation = status.get("best_evaluation", {})
        evaluation_text = (
            f"最近固定评估胜率/伤害差：{summary.get('latest_eval_win_rate', 0):.1%}/"
            f"{summary.get('latest_eval_damage_balance', 0):+.1f}    "
            f"相比上次评估：{summary.get('eval_win_rate_delta', 0):+.1%}/"
            f"{summary.get('eval_damage_balance_delta', 0):+.1f}"
            if evaluation_history else "尚无固定评估结果；训练曲线只能观察趋势，不能替代固定评估"
        )
        reward_version_text = (
            "警告：历史包含多套奖励参数，奖励曲线不能直接横向比较"
            if summary.get("mixed_reward_versions") else "奖励曲线使用同一套已记录参数"
        )
        best_text = (
            f"best.pt：策略 v{best_evaluation.get('policy_version', 0)}，"
            f"胜率 {best_evaluation.get('win_rate', 0):.1%}，"
            f"平均伤害差 {best_evaluation.get('damage_balance', 0):+.1f}"
            if best_evaluation else "best.pt：尚无合格固定评估"
        )
        self.performance_summary.set(
            f"本页为战斗结果统计，不代表当前课程目标；当前计奖与学习进展请看“训练目标”。\n"
            f"历史完整/全部小局：{summary.get('clean_rounds', 0)}/{summary.get('all_rounds', 0)}    "
            f"完整率：{summary.get('completion_rate', 0):.1%}    "
            f"最近20局胜率：{summary.get('win_rate_20', 0):.1%}    "
            f"平均奖励：{summary.get('reward_mean_20', 0):+.3f}\n"
            f"最近20局平均造成/受到伤害：{summary.get('damage_dealt_mean_20', 0):.1f}/"
            f"{summary.get('damage_taken_mean_20', 0):.1f}    "
            f"平均伤害差：{summary.get('damage_balance_mean_20', 0):+.1f}    "
            f"每1000帧造成/受到伤害：{summary.get('damage_dealt_per_1000_frames', 0):.1f}/"
            f"{summary.get('damage_taken_per_1000_frames', 0):.1f}\n"
            f"{evaluation_text}\n{best_text}\n{reward_version_text}"
        )
        self._refresh_round_strategy(status)
        timeline_lines = []
        for event in status.get("combat_timeline", [])[-30:]:
            raw = event.get("source_action")
            action = action_label(raw) if raw is not None else "终局/无归因动作"
            move = event.get("source_move") or "未识别"
            event_text = ", ".join(
                f"{REWARD_LABELS.get(name, name)}={value:g}"
                for name, value in event.get("events", {}).items()
            )
            reward_text = sum(event.get("reward_parts", {}).values())
            contacts = event.get("estimated_graze_contacts", [])
            graze_text = "  估计擦弹对象[" + ", ".join(f"0x{item['object_address']:08X}" for item in contacts) + "]" if contacts else ""
            timeline_lines.append(
                f"帧{event.get('battle_frame', 0):>6}  延迟{event.get('delay_frames', 0) or 0:>3}帧  "
                f"动作[{action}]  招式[{move}]  事件[{event_text}]  奖励{reward_text:+.4f}{graze_text}"
            )
        self.timeline_text.delete("1.0", "end")
        self.timeline_text.insert("end", "\n".join(timeline_lines) or "等待命中、防御、擦弹或攻击事件")

        progress = status.get("update_progress", {})
        self.update_progress["value"] = progress.get("percent", 0.0)
        self.update_phase.set(
            f"阶段：{progress.get('phase', '等待轨迹')}    "
            f"进度：{progress.get('percent', 0):.1f}%    "
            f"Epoch {progress.get('epoch', 0)}/{progress.get('epochs', 0)}    "
            f"Minibatch {progress.get('minibatch', 0)}/{progress.get('minibatches', 0)}    "
            f"已用/预计剩余：{progress.get('elapsed_seconds', 0):.1f}s/{progress.get('eta_seconds', 0):.1f}s"
        )
        latest_update = dashboard.get("latest_update", {})
        effect_revision = (latest_update.get("session"), latest_update.get("policy_version"))
        if effect_revision != getattr(self, "last_effect_revision", None):
            self.last_effect_revision = effect_revision
            for item in self.policy_effects.get_children():
                self.policy_effects.delete(item)
            for row in latest_update.get("action_effects", []) or []:
                change = row["probability_delta"]
                eligible = row.get("policy_samples", row["samples"])
                self.policy_effects.insert("", "end", values=(
                    f"{row['raw_action']}: {action_label(row['raw_action'])}", row["samples"],
                    eligible, row.get("excluded_samples", 0),
                    f"{row['positive_adv_share']:.1%}" if eligible else "—",
                    f"{row['old_probability']:.2%}" if eligible else "—",
                    f"{row['new_probability']:.2%}" if eligible else "—", f"{change * 100:+.3f}" if eligible else "—",
                ), tags=("up" if change >= 0 else "down",))
        if latest_update:
            phase_note = ("有效策略样本不足，仅训练价值头" if latest_update.get("value_only_batch") else
                          "价值预热：本次没有优化策略头" if latest_update.get("critic_only") else "策略参与更新")
            if "post_sampling_entropy" in latest_update:
                entropy_note = (
                    f"更新后原始/采样熵：{latest_update['post_raw_policy_entropy']:.3f}/"
                    f"{latest_update['post_sampling_entropy']:.3f}；归一化："
                    f"{latest_update['post_raw_normalized_entropy']:.1%}/"
                    f"{latest_update['post_sampling_normalized_entropy']:.1%}；"
                    f"温度 {latest_update['exploration_temperature']:.2f}，"
                    f"保底 {latest_update['exploration_uniform_mix']:.0%}，"
                    f"熵系数 {latest_update['entropy_coef']:.4f}\n"
                )
            else:
                entropy_note = "此条历史更新未记录原始/采样熵对比，请等待新版本完成更新。\n"
            self.training_health.set(
                f"最近更新：{phase_note}    样本 {latest_update.get('samples', 0):.0f}    "
                f"熵 {latest_update.get('entropy', 0):.4f}    KL {latest_update.get('approx_kl', 0):.6f}    "
                f"裁剪比例 {latest_update.get('clip_fraction', 0):.2%}    解释方差 "
                f"{format(latest_update['explained_variance'], '.3f') if latest_update.get('explained_variance') is not None else '不适用/未记录'}\n"
                f"{entropy_note}"
                f"梯度范数 {latest_update.get('gradient_norm', 0):.4f}    "
                f"策略参数变化 L2 {latest_update.get('policy_parameter_delta_l2', 0):.6f}    "
                f"更新耗时 {latest_update.get('update_seconds', 0):.1f}s    "
                f"提前停止 {bool(latest_update.get('early_stop', 0))}\n"
                f"实际参与优化的不同样本：{latest_update.get('optimized_unique_samples', 0):.0f}/"
                f"{latest_update.get('samples', 0):.0f}（{latest_update.get('optimized_sample_coverage', 0):.1%}）；"
                f"正/负优势样本平均概率变化：{latest_update.get('positive_adv_probability_delta', 0) * 100:+.3f}/"
                f"{latest_update.get('negative_adv_probability_delta', 0) * 100:+.3f} 个百分点\n"
                f"策略样本/过滤 {latest_update.get('policy_samples', latest_update.get('samples', 0)):.0f}/"
                f"{latest_update.get('filtered_policy_samples', 0):.0f}；实际策略优化覆盖率 "
                f"{latest_update.get('optimized_policy_coverage', latest_update.get('optimized_sample_coverage', 0)):.1%}；"
                f"站桩遮罩样本 {latest_update.get('idle_limited_samples', 0):.0f}"
            )
        else:
            self.training_health.set("等待首次 PPO 更新；轨迹达到阈值且整场结束后才会开始")

        issued = status.get("issued_actions", 0)
        unconfirmed = status.get("unconfirmed_actions", 0)
        quality_warning = "正常"
        strict_rounds = status.get("require_clean_rounds", self.require_clean_rounds)
        if status.get("metrics_error"):
            quality_warning = f"指标历史写盘失败：{status.get('metrics_error')}"
        elif status.get("round_open") and not status.get("round_clean"):
            quality_warning = (
                ("当前小局完整性已失效，本局轨迹结束后将全部拒绝：" if strict_rounds else
                 "当前小局不计入完整局统计；中断前的闭合片段仍可训练：")
                + f"{status.get('round_invalid_reason', '未知原因')}"
            )
        elif result and not result.get("complete", False):
            quality_warning = (
                ("上一小局不完整，整局轨迹已拒绝：" if strict_rounds else
                 "上一小局不完整，但其中闭合的安全片段已保留：")
                + f"{result.get('invalid_reason', '未知原因')}"
            )
        timing = status.get("timing_quality", {})
        self.quality_summary.set(
            f"当前状态：{quality_warning}\n"
            f"本会话接受样本：{status.get('accepted_samples', 0):,}    "
            f"拒绝样本：{status.get('rejected_samples', 0):,}    "
            f"残缺片段：{status.get('incomplete_segments', 0):,}    "
            f"本局暂存：{status.get('staged_rollout_size', 0):,}    "
            f"整场有效样本全部保留（不再截取末尾）\n"
            f"历史接受/拒绝样本：{summary.get('accepted_samples', 0):,}/"
            f"{summary.get('rejected_samples', 0):,}    "
            f"未形成终局记录的残缺片段：{summary.get('orphan_incomplete_segments', 0):,}\n"
            f"按键确认率：{(issued - unconfirmed) / max(1, issued):.2%}    "
            f"未确认：{unconfirmed:,}    队列丢帧：{status.get('queue_gaps', 0):,}    "
            f"原始录制丢帧：{status.get('raw_dropped', 0):,}    "
            f"快照年龄：{status.get('snapshot_age_ms', 0)} ms\n"
            f"观测过期自动恢复：{status.get('stale_observations', 0):,}    "
            f"推理前/后：{status.get('stale_before_inference', 0):,}/{status.get('stale_after_inference', 0):,}    "
            f"历史最大快照年龄：{status.get('max_snapshot_age_seen', 0):,} ms\n"
            f"最近512次 P95：观测年龄 {timing.get('observation_age_ms_p95', 0):.0f} ms，"
            f"发键落后 {timing.get('send_lag_frames_p95', 0):.0f} 帧，"
            f"回读延迟 {timing.get('ack_delay_frames_p95', 0):.0f} 帧，"
            f"实际动作区间 {timing.get('action_duration_frames_p95', 0):.0f} 帧\n"
            f"推理自动重算 {timing.get('deferred_inferences', 0)} 次，"
            f"时序不合格样本 {timing.get('rejected_timing_samples', 0)}；回读确认不等于招式执行确认。"
        )
        self.quality_text.delete("1.0", "end")
        self.quality_text.insert("end", json.dumps({
            "上一小局质量": {
                "完整": result.get("complete") if result else None,
                "接受训练样本": result.get("training_samples_accepted", result.get("training_samples", 0)) if result else 0,
                "拒绝训练样本": result.get("training_samples_rejected", 0) if result else 0,
                "动作确认率": result.get("input_ack_rate", 0) if result else 0,
            },
            "当前连接": {
                "状态": status.get("state"),
                "队列序号": status.get("queue_serial"),
                "丢失帧": status.get("queue_gaps", 0),
                "原始帧写盘丢失": status.get("raw_dropped", 0),
                "观测过期自动恢复": status.get("stale_observations", 0),
                "推理前过期": status.get("stale_before_inference", 0),
                "推理后过期": status.get("stale_after_inference", 0),
                "历史最大快照年龄毫秒": status.get("max_snapshot_age_seen", 0),
                "超出单次优化上限": status.get("skipped_update_samples", 0),
                "连接错误": status.get("raw_error", ""),
                "指标历史写入错误": status.get("metrics_error", ""),
            },
            "最近拒绝片段": dashboard.get("recent_rejections", []),
        }, ensure_ascii=False, indent=2))
        self.training_text.delete("1.0", "end")
        self.training_text.insert("end", json.dumps({
            "当前更新进度": progress,
            "最近一次PPO更新": dashboard.get("latest_update", training),
            "当前小局": status.get("current_round", {}),
            "上一小局": result,
            "评估有效小局": status.get("eval_complete_rounds", 0),
            "评估结果": status.get("evaluation_report"),
        }, ensure_ascii=False, indent=2))
        if status.get("queue_serial") != self.last_raw_serial:
            self.last_raw_serial = status.get("queue_serial")
            position = self.debug_text.yview()[0]
            self.debug_text.delete("1.0", "end")
            self.debug_text.insert("end", json.dumps(status, ensure_ascii=False, indent=2))
            self.debug_text.yview_moveto(position)

    def run(self) -> None:
        self.root.mainloop()
