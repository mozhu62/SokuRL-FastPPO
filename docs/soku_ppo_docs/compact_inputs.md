# PPO 精简输入清单

此文保留 v3 历史记录。当前 v4 已删除整个 History 分支；人物/战术/对象字段继续保留。请以 [Baseline v2 网络与当前输入](baseline_v2.md) 为准，下文的历史窗口与旧权重投影迁移不再适用。

当前基础输入版本：`suika_ppo_compact_v3`；战术分支：`soku_ppo_tactical_v8`；默认动作空间：`suika_command_actions_v1`。

本次调整 PPO 输入，完整命令与执行时序保持不变。未修改 `soku_ai/data/schemas.py`、DQN 训练、原始采集或奖励公式。双方 HP 现在作为当前帧观测输入；奖励仍可以使用实际伤害和 `comboDamage` 等原始数据。

本次恢复对手绝对位置 X/Y，新增双方 HP；删除双方角色 Hitstop、连击数、Combo Limit、体术/弹幕无敌、防御成功标记，以及敌方角色攻击框存在性、攻击框间隔和重叠、弹幕最近间隔和重叠。Raw 按键历史六列也已删除，动作和位置历史保留。双方擦弹状态、当前生效天气、对象相对速度及敌方弹幕攻击框存在性保留。对象自身的 `hitstop` 不属于本次删除的双方角色 Hitstop。

## 输入规模

| 分支 | 上一版 | 当前 |
| --- | --- | --- |
| 当前基础数值 | 20 | 18 |
| 当前基础类别 | 5 | 5 |
| 战术数值 | 22 | 10 |
| 历史每帧数值 / 类别 | 10 / 4 | 4 / 4 |
| 每个对象数值 / 类别 | 8 / 2 | 8 / 2 |

当前帧合计为 28 个数值字段、5 个类别字段，共 33 项，另有历史序列和双方对象集合；不能把这个数字当成整个网络的展平维度。历史长度和每方对象上限沿用所导入模型的 `source_config.data`；当前 YAML 的 GRU 记忆维度为 128。

## 1. 基础数值：18 项

以下 8 项分别有 `self_`、`opponent_` 两套，共 16 项：

| 字段后缀 | 含义 |
| --- | --- |
| position_x、position_y | 位置 X / Y |
| speed_x、speed_y | 速度 X / Y |
| direction | 朝向 |
| current_spirit | 当前灵力 |
| action_frame_count | 当前动作已进行的帧数 |
| hp | 实际血量，按固定比例缩放 |

其余 2 项：`relative_x`、`relative_y`。

双方相对速度、直线距离、`abs(dx)` / `abs(dy)` 仍不输入。保留双方各自速度、绝对位置和相对位置。

实际数值列顺序为：萃香位置 X/Y、速度 X/Y、朝向、灵力、动作经过帧数；对手同样七项；`relative_x/y`；`self_hp`、`opponent_hp`。HP 使用 `max(0, hp) / 10000`，不按本局观测到的最大 HP 改分母，也不将 10000 当奖励触发阈值。旧统计量没有 HP，HP 不经过旧 DQN 均值/方差归一化。

## 2. 基础类别：5 项

`self_action`、`self_action_block_id`、`opponent_action`、`opponent_action_block_id`、`active_weather`。

PPO 独立状态编码器只拼接这 5 项嵌入；角色、场景嵌入表与显示天气对应的输入权重列也已裁掉，不使用假 ID 或补零维持原输入尺寸。

## 3. 动作与位置历史：每帧 8 项

数值 4 项：`self_action_frame_count`、`opponent_action_frame_count`、`relative_x`、`relative_y`。

类别 4 项：`self_action`、`self_action_block_id`、`opponent_action`、`opponent_action_block_id`。

水平、垂直、A/B/C/D 六个原始按键历史值不再进入模型或 PPO 观测轨迹；TCN 输入投影层对应列也已删除。游戏按键回读与同步确认仍保留，不能因删除模型特征而取消输入确认。

## 4. 双方对象集合：每个对象 10 项

数值 8 项：`relative_position_x`、`relative_position_y`、`relative_speed_x`、`relative_speed_y`、`direction`、`action_frame_count`、`hitstop`、`hit_count`。

类别 2 项：`action`、`action_block_id`。

相对位置、相对速度均相对萃香。对象仍按距离选择最近的若干个，距离只用于排序，不送入网络。双方分别有对象槽位 mask；不再提供对象总数。原本不可信、固定为零的 `gravity_x` / `gravity_y` 也已移除。

## 5. 战术状态：10 项

### 防御 / 擦弹：4 项

`self_guarding`、`opponent_guarding`、`self_graze_active`、`opponent_graze_active`。

防御成功标记、擦弹计时器已删除。原来的九方向独热、236/623/214/22 进度、高度判断 airborne 也不输入模型。

### 敌方弹幕存在性：1 项

`opponent_projectile_attack_active`：敌方对象中是否存在有效的非旋转攻击框。

仅保留此存在性标记，不再输入角色攻击框存在性、框间隔、框重叠、完整框坐标或旋转辅助坐标。奖励/日志内部仍可读取判定框，不代表框特征重新输入网络。

双方 `attack_mid_hit`、`attack_low_hit`、`attack_air_blockable`、`attack_unblockable`、`attack_grab`、`attack_grazable` 共 12 项已全部删除，不再输入模型。

### 动作阶段 / 帧语义：双方各 2 项，共 4 项

以下后缀分别加 `self_`、`opponent_`：`hurt_state`、`airborne_flag`。

依次对应按动作号分类的受创状态、原生空中标志。体术无敌、弹幕无敌已删除。取消属性不作为神经网络特征，仅供动作 mask 和决策窗口调度使用。

双方飞行、空中冲刺、高跳、地面冲刺共8项已从输入移除；GUI 与日志的移动状态识别保留。

### 持键时间：1 项

`held_action_age`：当前决策段已经经过的游戏帧数，经缩放后输入；命令模式包括输入阶段和等候决策窗口的时间。它不是推理耗时、观测年龄或输入确认延迟。

## 6. 辅助张量

- `history_mask`：历史填充 mask。
- `self_object_mask`、`opponent_object_mask`：双方对象槽位 mask。
- `action_mask`：沿用现有决策规则，用于限制动作输出分布，不拼入状态编码器。
- GRU 隐状态：过去观测形成的记忆，不是额外读取的游戏字段。

`frameDataAvailable` 只在提取时屏蔽不可用的帧属性 / 几何，不作为数值特征。轨迹有效性和策略样本标记只控制训练，不作为模型游戏观测。

## 迁移和保存

保存并停止旧训练进程后再启动新代码。默认输出改为 `outputs/cpu_reimu_commands_v3`，保留旧目录和模型文件。若使用 Linux 远程学习器，两端都需要同步这次 Python 代码。完整命令、执行参数和迁移边界见 [命令动作说明](command_actions.md)。

在 `soku_ppo` 目录迁移现有命令 PPO（`--resume` 必须指向实际存在的模型）：

```text
python scripts/run.py --config configs/cpu_reimu.yaml --resume outputs/cpu_reimu_commands_v2/last.pt
```

已有命令 PPO 只做输入迁移：按字段名保留数值列、类别嵌入列、线性和非线性战术分支列，同时裁剪 TCN 的原始按键历史输入列。旧模型没有的 HP 列使用零连接权重初始化；v2 缺失的对手坐标也用零权重接入，由后续训练学习，若来源保留了坐标权重则沿用。不会为补权重而重新读取可能已变动的基础模型文件。

保留其余编码器、GRU、动作头、价值头与训练计数。优化器重建，并至少安排一次价值头预热；旧轨迹不复用。参考模型存在时执行相同迁移。输入调整会改变模型输出，不保证原策略行为或胜率不变。

若来源仍是旧按键 PPO，则额外转换完整命令：末端按键权重仅用于初始化新动作头，价值输出层清零、旧按键参考 KL 禁用，策略/更新/交互计数从0开始，父实验计数另行保存。这些重置不适用于仅裁剪输入的同动作空间迁移。

首次迁移必须显式指定新输出配置；仅传旧模型的 `--resume` 会继承旧输出目录，新版会拒绝在该目录覆盖保存。若旧模型温度或记忆维度与当前 YAML 不同，仍须保持二者一致，不能借输入迁移同时改变策略温度或 GRU 宽度。

新目录已有模型后使用：

```text
python scripts/run.py --config configs/cpu_reimu.yaml --resume outputs/cpu_reimu_commands_v3/last.pt
```

不使用 `--resume` 时仍从配置的 `basemode1.pt` 导入保留权重，而不是全网络随机初始化。旧 PPO 轨迹不能混入新版本，必须重新在游戏中采样。既有 `normalization` 保留为源字段统计量，先按旧统计量归一化再选保留列，不重新拟合、也不把删除的列填零送入网络。

每次启动会在会话目录写出 `model_inputs.json`，包含实际输入字段、张量尺寸、HP 缩放系数、记忆维度、动作清单与执行时序；例如 `outputs/cpu_reimu_commands_v3/train_/会话时间/model_inputs.json`。历史长度、对象槽位上限以这个文件为准。

本次仅做源码调整与静态核对，按要求未编译、未运行测试、未启动游戏或训练。
