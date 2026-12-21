# 完整命令动作与威胁输入

本页保留初版45命令设计。当前已升级为59命令和萃香专用取消图，空中技能按激活技能及等级判断；2B改为打击分类。请以 [最新动作、来源链与兼容说明](suika_rules_and_sources.md) 为准。

默认配置使用 `actions.mode: macros`，动作空间版本为 `suika_command_actions_v1`，不再让 PPO 在每两个游戏帧重新挑一个按键组合。旧 DQN 工程和已保存的模型不修改。

## 初版45种命令（历史）

方向按角色朝向使用数字键盘记法，输入开始时固定前后方向，序列中不随着角色转身反转已经发出的指令。

| 类别 | 命令 |
| --- | --- |
| 基础控制：5 | Wait/松键、Walk Forward、Stand Guard、Crouch Guard、Crouch |
| 普通跳跃：3 | Jump 7、8、9 |
| 地面冲刺：2 | Dash Forward、Backdash |
| 高跳：3 | High Jump 7、8、9 |
| 空中冲刺：2 | Air Dash 66、44 |
| 飞行：8 | Flight 1、2、3、4、6、7、8、9 |
| 体术：6 | 5A、6A、2A、jA、j6A、j2A |
| B射击：4 | 5B、6B、2B、jB |
| C射击：4 | 5C、6C、2C、jC |
| 地面技能输入：8 | 236B/C、623B/C、214B/C、22B/C |

这是45种输入命令，不是声称已经核验了45个萃香技能：5A可能由引擎执行成近A、远A或连续A；技能命令的实际招式还取决于机体和换卡。jA仅在空中提供，不包含自动起跳。未提供空中技能、技能换卡、符卡或自动整套连招。

## 一次决策怎样执行

以236B为例：松键 → 下 → 下前 → 前+B → 松键。22B在两次下之间插入中立，重复A/D也先松键，以形成新的按下边沿。

每个阶段通过游戏输入回读确认，连续达到要求帧数后才发送下一阶段；不使用墙钟 sleep，也不在一次积压帧读取中补发多个过期阶段。键位仍来自 YAML 的 WASD/J/I/L/K。

输入完成后，如果角色仍处于受击/防御硬直或未开放取消窗口的攻击状态，先等候，而不反复让 PPO 选择等待。出现取消窗口或恢复到可决策状态后继续选择；等候到 `max_macro_frames` 时允许闭合并重新估值，完整输入的长片段不会仅因硬直长而丢弃。

因此一个训练步是一段可变长命令及其等候期，不是固定一帧，也不是固定两帧，更不是把整场胜负作为所有动作的统一标签。PPO学习的是这些命令的选择概率及状态价值，不是新增一套 Q(s,招式) 网络。

伤害、受伤、压防等奖励仍逐游戏帧结算，并按帧折扣累加到当前决策；bootstrap 同样使用 `gamma_per_frame ** 实际持续帧数`。GAE和GRU继续跨连续命令分配时间上的收益。被打断/终局的已执行部分也可训练；输入发送故障、失焦、丢帧或无法回读的未闭合命令不冒充有效样本。

## Mask 的边界

- 地面/空中命令按有效 `FrameFlags.airborne` 分开；字段不可用时仅保留等待/站防。
- 受击/防御硬直不启动新的攻击、跳跃或冲刺命令。
- 出招期间攻击命令检查 `cancellable`；高跳/空中移动取消候选检查 `highJumpCancellable`。
- 非出招状态的普通高跳不要求高跳取消位。
- 等待与适用的防御输入保留，防止 mask 全空。
- 原有持续站桩条件限制仍保留；旧重复停顿样本过滤不用于命令模式。

位定义依据项目附带及上游 [SokuLib FrameData.hpp](https://github.com/SokuDev/SokuLib/blob/master/src/FrameData.hpp)，动作识别依据 [SokuLib Action.hpp](https://github.com/SokuDev/SokuLib/blob/master/src/Action.hpp)。这里是基于地空状态和窗口的保守候选 mask，不是完整的逐招式取消图，也未读取所有技能等级、空中行动余量等限制。窗口为真不代表任意招式都能相互取消；上述空中移动窗口复用也是本项目的保守执行规则，而不是宣称已验证全部游戏机制。

## 如何看执行结果

GUI 战斗页的动作表显示命令名和选择概率，另显示阶段进度、输入完成/中断/输入失败计数、最近命令的招式确认情况及部分 mask 原因。PPO 页的更新前后概率表也使用命令名。

日志事件：`command_finished`、`command_failed`、`command_aborted`；轨迹 metadata 中包含 `command_execution`，记录每段原始按键ID、发送序列号、回读帧和总时长。

- 输入完成：所有输入阶段均已回读，不能等同于技能执行成功。
- 招式确认：在触发输入阶段后观察到匹配的普通动作启动，仍不是确认命中。
- 技能启动但未绑定：观察到技能/符卡动作区间变化，未冒认成某个具体236或623技能。
- 未确认：也可能是动作识别覆盖不足；不会单凭这一标记额外罚分。

现有伤害/压防/确认空挥等奖惩不变。GUI的飞行状态、己方原始判定框、招式时间线仍可显示，但已删的特征不再输入模型。

## 可调参数

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| actions.direction_frames | 2 | 中间方向阶段所需连续回读帧数 |
| actions.button_frames | 2 | 体术/射击/技能末端按键保持帧数 |
| actions.release_frames | 1 | 起手/末尾松键阶段保持帧数 |
| actions.movement_frames | 6 | 移动、跳跃、冲刺、飞行输入阶段保持帧数 |
| actions.phase_timeout_frames | 12 | 单阶段回读/保持超时，包含发送后等待 |
| actions.max_macro_frames | 120 | 未完成输入的总超时；已完成输入的恢复等候软上限 |
| ppo.rollout_steps | 256 | 最少命令样本数，仍按整场结束策略提交 |

这些不是官方招式帧表；键盘实机时序尚未验证。续训时执行时序必须与 checkpoint 一致，以免将不同命令动力学混入同一实验。需要修改时序应新开实验；目前可从旧按键模型/基础DQN再次迁移，不支持直接热改已保存命令模型的执行时序。`environment.action_repeat_frames`/`max_action_frames`主要保留给 buttons 模式，不能再用来推算命令模式的决策频率。

## 启动与迁移

停止旧 Python 进程后，在 `soku_ppo` 目录执行。没有命令模型时，不能去 resume 尚不存在的新目录 last.pt。

从配置的 basemode1.pt 初始化：

```text
python scripts/run.py --config configs/cpu_reimu.yaml
```

或者从已经存在的旧按键 PPO 迁移（路径替换为实际已有模型）：

```text
python scripts/run.py --config configs/cpu_reimu.yaml --resume outputs/cpu_reimu_compact_v1/last.pt
```

新目录有模型后继续训练：

```text
python scripts/run.py --config configs/cpu_reimu.yaml --resume outputs/cpu_reimu_commands_v3/last.pt
```

输出是 `outputs/cpu_reimu_commands_v3`；此次目录版本变化对应 HP、对手坐标、历史和状态特征调整，45种命令及执行时序不变。旧编码器/GRU/策略隐藏层保留，从旧按键模型迁移时，新动作头用末端按键的旧权重初始化，但这不代表已经学会技能；价值输出层、优化器和训练计数重建，父实验计数留在 `parent_training`。旧按键教师不能约束新命令动作，首次迁移禁用旧参考策略。若来源已经是命令模型，则只迁移输入并重建优化器，不重置动作头、价值头或计数，详见 [精简输入与迁移](compact_inputs.md)。旧数据和旧checkpoint均不覆盖。

轨迹必须同时匹配输入schema、动作schema、动作ID顺序、执行配置哈希、策略版本和奖励版本。Windows采样器与Linux学习器都必须同步代码并重启。未执行编译、测试、实机输入验证或训练。
