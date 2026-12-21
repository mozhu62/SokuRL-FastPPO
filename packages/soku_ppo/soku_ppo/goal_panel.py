from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

from .goal_metrics import (ApproachMetrics, approach_only, bidirectional_distance_only,
                           damage_only, policy_update_description, reward_coefficients)
from .epoch_controls import EpochControls


def _number(value, digits: int = 2) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):,.{digits}f}"


class GoalPanel:
    """课程目标优先的视图；读取线程快照，轮数设置通过命令队列提交。"""

    def __init__(self, parent, *, config: dict, package: dict, evaluation: bool, chart_type, reward_labels: dict, command) -> None:
        self.parent = parent
        self.initial_config = config
        self.evaluation = evaluation
        self.reward_labels = reward_labels
        self.wrap_labels = []
        self.last_width = 0
        self.last_trace = None
        self.history_revision = None
        self.card_frames = []
        self.card_values = {}
        self.goal = self._label(parent, "正在读取实际奖励配置", foreground="#155e75")
        self.rule = self._label(parent, "")
        self.update = self._label(parent, "正在读取策略更新记录", foreground="#9a3412")
        self.next_update = self._label(parent, "")
        self.collection = self._label(parent, "")
        self.epoch_controls = EpochControls(parent, command, config["ppo"]["epochs"])
        self.epoch_controls.pack(fill="x", pady=(0, 8))
        self.scope = self._label(parent, "等待有效战斗帧")
        self.cards = ttk.Frame(parent)
        self.cards.pack(fill="x", pady=4)
        for key, title in (("distance", "双方当前二维距离"), ("mean", "本局受控帧平均距离"),
                           ("speed", "净接近量 / 受控游戏秒"), ("reward", "本局距离净奖励（全部观测）")):
            frame = ttk.Labelframe(self.cards, text=title, padding=8)
            value = tk.StringVar(value="—")
            ttk.Label(frame, textvariable=value, font=("Microsoft YaHei UI", 16, "bold"),
                      foreground="#155e75").pack(anchor="w")
            self.card_frames.append(frame)
            self.card_values[key] = value
        self.details = self._label(parent, "")
        self.accounting = self._label(parent, "")
        rewards_box = ttk.Labelframe(parent, text="实际环境奖励：只列已启用项或已有贡献的项", padding=6)
        rewards_box.pack(fill="x", pady=6)
        self.rewards = self._table(rewards_box, (
            ("name", "计奖项目", 160), ("coefficient", "当前系数", 90),
            ("events", "本局事件量", 120), ("reward", "实际奖励贡献", 120),
            ("state", "状态", 170),
        ), height=3)
        self.rewards.tag_configure("positive", foreground="#15803d")
        self.rewards.tag_configure("negative", foreground="#b91c1c")
        self.rewards.tag_configure("neutral", foreground="#64748b")
        self.non_reward = self._label(parent, "")
        self.explanation = self._label(parent,
            "净接近量 = 有效接近量 - 有效远离量；近身占比仅作观测，不是奖励。"
            "结合平均距离和近身占比看表现，奖励系数放大本身不代表策略学得更好。")
        self.charts = ttk.Frame(parent)
        self.charts.pack(fill="x", pady=6)
        self.live_distance = chart_type(self.charts, "本局距离轨迹 · 点间约0.2游戏秒")
        self.distance_history = chart_type(self.charts, "同奖励配置完整局 · 平均距离")
        self.speed_history = chart_type(self.charts, "同奖励配置完整局 · 净接近量/游戏秒")
        self.near_history = chart_type(self.charts, "同奖励配置完整局 · 近身占比 %")
        self.chart_widgets = [self.live_distance, self.distance_history, self.speed_history, self.near_history]
        self.history_note = self._label(parent, "旧日志没有距离记录的局，不会伪造为0。")
        history_box = ttk.Labelframe(parent, text="最近小局明细：同时保留残缺局，不把残缺局混入完整局趋势", padding=6)
        history_box.pack(fill="x", pady=6)
        self.history = self._table(history_box, (
            ("round", "历史序号", 80), ("policy", "策略编号", 80),
            ("complete", "完整性", 80), ("seconds", "受控游戏秒", 100),
            ("distance", "平均距离", 100), ("speed", "净接近量/秒", 100),
            ("near", "近身占比", 100), ("reward", "受控帧距离净奖励", 150),
        ), height=5)
        spec = package["spec"]
        loaded = (package.get("initialization_report") or {}).get("loaded", [])
        self._label(parent,
            f"当前网络：{spec.get('network_version', '未知')} · {len(spec['action_ids'])} 个动作 · "
            f"GRU记忆 {spec.get('memory_dim', '未知')}维。策略v是更新编号，不是网络架构版本。\n"
            f"初始化迁移记录：{len(loaded)} 个参数张量；本 Baseline 使用选择性初始化，不等于完整继承旧战斗策略。")
        parent.bind("<Configure>", self._resize, add="+")

    def _label(self, parent, text: str, **kwargs) -> tk.StringVar:
        value = tk.StringVar(value=text)
        label = ttk.Label(parent, textvariable=value, wraplength=600, justify="left", **kwargs)
        label.pack(fill="x", pady=(0, 5))
        self.wrap_labels.append(label)
        return value

    @staticmethod
    def _table(parent, columns, *, height: int):
        table = ttk.Treeview(parent, columns=[column[0] for column in columns], show="headings", height=height)
        for name, title, width in columns:
            table.heading(name, text=title)
            table.column(name, width=width, minwidth=width, stretch=False, anchor="w" if name == "name" else "center")
        horizontal = ttk.Scrollbar(parent, orient="horizontal", command=table.xview)
        vertical = ttk.Scrollbar(parent, orient="vertical", command=table.yview)
        table.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        horizontal.pack(side="bottom", fill="x")
        vertical.pack(side="right", fill="y")
        table.pack(fill="both", expand=True)
        return table

    def _resize(self, event) -> None:
        if event.width == self.last_width:
            return
        self.last_width = event.width
        for label in self.wrap_labels:
            label.configure(wraplength=max(200, event.width - 20))
        columns = 1 if event.width < 620 else 2
        chart_columns = 1 if event.width < 850 else 2
        for index in (0, 1):
            self.cards.columnconfigure(index, weight=int(index < columns))
            self.charts.columnconfigure(index, weight=int(index < chart_columns))
        for index, frame in enumerate(self.card_frames):
            frame.grid(row=index // columns, column=index % columns, sticky="nsew", padx=3, pady=3)
        for index, chart in enumerate(self.chart_widgets):
            chart.grid(row=index // chart_columns, column=index % chart_columns, sticky="nsew", padx=3, pady=3)

    def refresh(self, status: dict) -> None:
        self.epoch_controls.refresh(status)
        config = status.get("reward_config", self.initial_config["rewards"])
        ppo = status.get("ppo_config", self.initial_config["ppo"])
        coefficients = reward_coefficients(config)
        only_approach = approach_only(config)
        bidirectional = bidirectional_distance_only(config)
        only_damage = damage_only(config)
        taken_coefficient = float(coefficients["damage_taken"])
        enabled = [name for name, coefficient in coefficients.items() if coefficient != 0]
        self.goal.set(("当前目标：对手扣血奖励、己方扣血惩罚；不区分来源，其他奖惩关闭" if taken_coefficient > 0 else
                       "当前目标：对手扣血就奖励，不区分任何伤害来源；其他奖励和所有惩罚均关闭") if only_damage else
                      "当前目标：主动靠近加分、主动远离扣分；其他环境计奖均关闭" if bidirectional else
                      "当前目标：只学习主动接近对手；其他环境奖励/惩罚均关闭" if only_approach else
                      f"当前启用 {len(enabled)} 项环境计奖，请以下方实际配置与贡献为准")
        scale = max(1e-12, float(config.get("movement_scale", 100)))
        self.rule.set(
            f"每有效接近1单位 {float(config.get('approach', 0)) / scale:+.4f}；"
            f"每有效远离1单位 {-float(config.get('retreat', 0)) / scale:+.4f}。"
            "按二维距离和我方位移贡献逐帧计分，排除对手独自移动、受击/停顿和跨帧重置。" +
            ("不动不计分；攻击、伤害和胜负本身不计奖惩。" if bidirectional or only_approach else "")
        )
        if only_damage:
            coefficient = coefficients["damage_dealt"]
            self.rule.set(f"对手每扣1点HP +{coefficient:g}；100点 +{100 * coefficient:g}，"
                          f"1000点 +{1000 * coefficient:g}。每次扣血就计分，不等待累计门槛。"
                          f"己方每扣1点HP -{taken_coefficient:g}；100点 -{100 * taken_coefficient:g}。"
                          "体术、弹幕、技能、削血等统一按HP变化结算，双方系数可独立调整。")
        update_status = {**status, "ppo_config": ppo, "evaluation": self.evaluation}
        recent, planned = policy_update_description(update_status)
        self.update.set(recent)
        self.next_update.set(planned)
        timing = ("整场比赛结束" if ppo.get("update_on_match_end") else
                  "小局结束" if ppo.get("update_on_round_end") else "有效批次就绪")
        self.collection.set(
            "评估模式不提交训练批次。" if self.evaluation else
            f"更新触发：待更新样本 {status.get('rollout_size', 0):,} / 最少 {int(ppo.get('rollout_steps', 0)):,}，"
            f"并等待{timing}。阈值不是每次更新的固定样本数。"
        )
        current = status.get("current_round") or {}
        metrics = status.get("goal_metrics") or {}
        if not status.get("round_open") and not current:
            current = (status.get("dashboard") or {}).get("latest_round") or {}
            metrics = current.get("approach_metrics") or {}
        phase = "本局实时" if status.get("round_open") else "上一局记录" if current else "尚无本局数据"
        frames = int(metrics.get("controlled_frames", 0))
        self.scope.set(f"{phase} · 距离指标覆盖 {frames:,} 个受控连续战斗帧 / "
                       f"{_number(metrics.get('game_seconds', 0), 1)} 游戏秒（60帧/秒；不计暂停、更新与缺帧区间）。")
        game = status.get("game") or {}
        distance = None
        if game.get("inBattle") and status.get("round_open") and status.get("state") not in ("waiting_bridge", "error", "stopped"):
            left, right = game.get("left") or {}, game.get("right") or {}
            coordinates = [left.get("positionX"), left.get("positionY"), right.get("positionX"), right.get("positionY")]
            if all(value is not None and math.isfinite(float(value)) for value in coordinates):
                distance = math.hypot(coordinates[0] - coordinates[2], coordinates[1] - coordinates[3])
        self.card_values["distance"].set(_number(distance))
        self.card_values["mean"].set(_number(metrics.get("mean_distance")))
        self.card_values["speed"].set(_number(metrics.get("net_closing_per_second")))
        parts = current.get("parts") or {}
        events = current.get("events") or {}
        distance_reward = float(parts.get("approach", 0)) + float(parts.get("retreat", 0))
        self.card_values["reward"].set(f"{distance_reward:+.4f}" if current else "—")
        near = metrics.get("near_ratio")
        ratio = metrics.get("approach_ratio")
        self.details.set(
            f"受控帧有效接近量 {_number(metrics.get('closing_distance'))} / "
            f"有效远离量 {_number(metrics.get('retreat_distance'))} · "
            f"主动接近帧占比 {_number(None if ratio is None else ratio * 100, 1)}% · "
            f"近身占比 {_number(None if near is None else near * 100, 1)}%（距离≤{ApproachMetrics.NEAR_DISTANCE:g}，仅显示阈值）\n"
            f"受控帧接近奖励 {_number(metrics.get('approach_reward'), 4)}，"
            f"远离惩罚 {_number(metrics.get('retreat_reward'), 4)}，"
            f"距离净奖励 {_number(metrics.get('distance_reward'), 4)}；"
            "与全部观测奖励口径不同，也不等于最终被PPO接受的样本奖励。"
        )
        titles = (("本局对手累计扣血", "本局对手扣血记录次数", "本局我方累计扣血", "本局伤害净奖励")
                  if only_damage else ("双方当前二维距离", "本局受控帧平均距离", "净接近量 / 受控游戏秒",
                                     "本局距离净奖励（全部观测）"))
        for card, title in zip(self.card_frames, titles):
            card.configure(text=title)
        if only_damage:
            self.scope.set(f"{phase} · 伤害与奖励按本局全部观测统计，不等于全部已进入PPO的样本。")
            for key, value in (("distance", events.get("damage_dealt")), ("mean", events.get("damage_ticks")),
                               ("speed", events.get("damage_taken")),
                               ("reward", float(parts.get("damage_dealt", 0)) + float(parts.get("damage_taken", 0)) if current else None)):
                self.card_values[key].set(_number(value, 4 if key == "reward" else 0))
            self.details.set(
                f"记录到对手扣血 {_number(events.get('damage_ticks'), 0)} 次；"
                f"当前二维距离 {_number(distance)}（仅观察，不计分）。\n"
                "不再划分体术/弹幕，也没有“来源未确认不计奖”。扣血记录次数不等于命中段数。"
            )
        self.explanation.set(
            "伤害净奖励 = 对手实际扣血 × damage_dealt - 己方实际扣血 × damage_taken。"
            "只核对同一进程、同一小局且时间前进的HP；回血、重复观测和换局不计奖惩，负HP溢出不重复结算。"
            "不检查伤害来源、招式、判定框、对象数量或受击状态。" if only_damage else
            "净接近量 = 有效接近量 - 有效远离量；近身占比仅作观测，不是奖励。"
            "结合平均距离和近身占比看表现，奖励系数放大本身不代表策略学得更好。"
        )
        total = float(current.get("reward", 0))
        positive = sum(float(value) for value in parts.values() if float(value) > 0)
        negative = sum(float(value) for value in parts.values() if float(value) < 0)
        self.accounting.set(f"本局环境奖励核对：合计 {total:+.4f} = 奖励 {positive:+.4f} + 惩罚 {negative:+.4f}。" +
                            (("双方扣血分别计奖和扣分，不按整局输赢统一奖惩。" if taken_coefficient > 0 else
                              "当前只按对手扣血计分，我方受伤仅统计。") if only_damage else
                             "命中/伤害等事件发生，不等于计奖。"))
        displayed = list(dict.fromkeys(enabled + [name for name, value in parts.items() if float(value) != 0]))
        children = self.rewards.get_children()
        if children:
            self.rewards.delete(*children)
        for name in displayed:
            contribution = float(parts.get(name, 0.0))
            coefficient = coefficients.get(name, 0.0)
            tag = "positive" if contribution > 0 else "negative" if contribution < 0 else "neutral"
            effect = "已启用 / 暂无贡献" if contribution == 0 else "奖励" if contribution > 0 else "惩罚"
            if coefficient == 0 and contribution != 0:
                effect = "旧配置贡献 / 当前已关闭"
            self.rewards.insert("", "end", values=(
                self.reward_labels.get(name, name), f"{coefficient:g}",
                _number(events.get("no_damage_frames" if name == "no_damage" else name, 0)),
                f"{contribution:+.4f}", effect,
            ), tags=(tag,))
        if not displayed:
            self.rewards.insert("", "end", values=("全部环境计奖关闭", "—", "—", "+0.0000", "仅记录事件"))
        mixed = len(set(current.get("reward_hashes", []))) > 1
        self.non_reward.set(
            ("注意：本局中途修改过奖励配置，累计贡献可能含旧规则。\n" if mixed else "") +
            f"非环境奖励机制：探索熵系数 {float(ppo.get('entropy_coef', 0)):g}；中立无按键动作始终允许。"
            "探索熵不是额外环境扣分；战斗事实请查看“战斗统计”。"
        )
        trace = metrics.get("distance_trace", [])
        trace_key = (status.get("rounds", 0), tuple(trace))
        if trace_key != self.last_trace:
            self.last_trace = trace_key
            self.live_distance.set_points(trace)
        self._refresh_history(status, only_damage=only_damage)

    def _refresh_history(self, status: dict, *, only_damage: bool = False) -> None:
        dashboard = status.get("dashboard") or {}
        revision = (dashboard.get("revision"), status.get("reward_hash"), only_damage)
        if revision == self.history_revision:
            return
        self.history_revision = revision
        rows = dashboard.get("goal_history") or []
        for chart, title in zip((self.distance_history, self.speed_history, self.near_history),
                                (("同奖励配置完整局 · 对手累计扣血", "同奖励配置完整局 · 扣血记录次数",
                                  "同奖励配置完整局 · 伤害净奖励") if only_damage else
                                 ("同奖励配置完整局 · 平均距离", "同奖励配置完整局 · 净接近量/游戏秒",
                                  "同奖励配置完整局 · 近身占比 %"))):
            chart.title = title
        for key, title in zip(("distance", "speed", "near", "reward"),
                              (("对手扣血", "扣血记录次数", "我方扣血", "伤害净奖励（全部观测）") if only_damage else
                               ("平均距离", "净接近量/秒", "近身占比", "受控帧距离净奖励"))):
            self.history.heading(key, text=title)
        comparable = [row for row in rows if row.get("complete") and
                      row.get("reward_hash") == status.get("reward_hash") and
                      len(set(row.get("reward_hashes", []))) <= 1 and
                      (bool(row.get("damage_metrics")) if only_damage else
                       (row.get("metrics") or {}).get("controlled_frames", 0) > 0)]
        chart_fields = ((self.distance_history, "damage_dealt", 1), (self.speed_history, "damage_ticks", 1),
                        (self.near_history, "reward", 1)) if only_damage else (
                            (self.distance_history, "mean_distance", 1),
                            (self.speed_history, "net_closing_per_second", 1), (self.near_history, "near_ratio", 100))
        metric_key = "damage_metrics" if only_damage else "metrics"
        for chart, key, multiplier in chart_fields:
            chart.set_points([row[metric_key][key] * multiplier for row in comparable
                              if row[metric_key].get(key) is not None])
        self.history_note.set(
            f"趋势横轴：同奖励配置且有{'扣血' if only_damage else '距离'}记录的完整小局顺序，"
            f"共 {len(comparable)} 局；不与残缺局/混合配置局混画。旧日志缺少对应字段时显示“—”，不补0。"
        )
        children = self.history.get_children()
        if children:
            self.history.delete(*children)
        for row in rows[-12:]:
            metrics = row.get("metrics") or {}
            near = metrics.get("near_ratio")
            damage = row.get("damage_metrics") or {}
            values = ((_number(damage.get("damage_dealt"), 0), _number(damage.get("damage_ticks"), 0),
                       _number(damage.get("damage_taken"), 0), _number(damage.get("reward"), 4)) if only_damage else
                      (_number(metrics.get("mean_distance")), _number(metrics.get("net_closing_per_second")),
                       "—" if near is None else f"{near:.1%}", _number(metrics.get("distance_reward"), 4)))
            self.history.insert("", "end", values=(
                row.get("history_index", "—"), f"v{row.get('policy_version', 0)}",
                "完整" if row.get("complete") else "残缺",
                _number(metrics.get("game_seconds"), 1), *values,
            ))
