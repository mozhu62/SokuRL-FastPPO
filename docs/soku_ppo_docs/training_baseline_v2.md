# Baseline v2 实战 PPO：启动与续训

已将新网络接入现有实时训练流程；没有启动游戏、执行训练、编译或运行自动测试。已做源码静态语法解析和接口检查，实机表现仍需实际运行确认。

## 第一次开始

在安装 PyTorch 的环境中，进入 `soku_ppo` 目录后运行：

```text
python scripts/run.py --config configs/cpu_reimu.yaml
```

不要带 `--evaluate`，第一次不要带 `--resume`。程序从 YAML 指定的 `../soku_ai/checkpoints/basemode1.pt` 读取归一化和可兼容嵌入，创建新的 Baseline Actor/Critic。不会把旧 DQN 的作战策略当作新 PPO 已经掌握的能力。

1. 游戏保持此前可用的 PPO 帧队列 DLL 加载方式，本次无 DLL 改动。
2. 进入 VS COM：1P 萃香、2P 游戏 CPU 灵梦，1P 使用现有 W/A/S/D、J/I/L/K 键位。
3. GUI 连接到游戏后，点击“开始/继续”，等待游戏恢复焦点。
4. 查看“已接受样本”和“训练目标”页。当前对方每扣 1 点 HP 奖励 +0.02，己方每扣 1 点 HP 惩罚 -0.01，不区分伤害来源，其余奖惩关闭。页面显示双方扣血量、对手扣血记录次数及伤害净奖励，计奖表分别列出奖励和受伤惩罚，详见 [扣血奖惩](damage_curriculum.md)。
5. 当前配置至少累计 256 个有效完整命令，并等整场结束才提交更新，不是在每个小局或每次前进后立即更新。

前 1 次更新仅拟合 Critic；第 2 次更新开放 Actor/GRU，人物与对象编码器仍冻结；从第 3 次起联合更新。这个阶段由现有 `critic_only_updates: 1` 与 `freeze_encoder_updates: 2` 决定，未为本次接入另调学习率或奖励。

## 保存与恢复

默认输出目录：`outputs/cpu_reimu_baseline_v2`。

- `last.pt`：启动初始化、每次成功策略更新、定期保存和停止时写入。
- `snapshots/step_..._update_....pt`：每 1000 个已接受命令决策、点击保存版本或停止时保存。
- `train_/时间戳/tensorboard/`：TensorBoard 数据。
- `train_/时间戳/training_metrics.csv`：update/name/value 长表，包含 PPO、梯度和特征统计。
- `train_/时间戳/action_usage.csv`：每次更新的 45 动作使用分布。
- `train_/时间戳/rollouts/`：采样轨迹，不要把这些 `.pt` 当作可续训模型。
- 会话目录另有 `config_used.yaml`、`model_inputs.json`、`initialization_report.json`。

暂停使用 F10 或 GUI“暂停”。退出使用“停止并保存”；如正在进行更新，停止时保留最后已提交版本，不把半次优化保存成完成模型。再次运行：

```text
python scripts/run.py --config configs/cpu_reimu.yaml --resume outputs/cpu_reimu_baseline_v2/last.pt
```

必须等上述路径真的生成 `last.pt` 后才能续训，注意扩展名是 `.pt` 而不是 `.p`。显式传入 YAML 可采用当前“对手扣血奖励、己方扣血惩罚”的规则；只传 `--resume` 原则上沿用 checkpoint 保存的系数，已废弃的体术奖励会转为同强度的扣血奖励。换奖励会切断旧批次并先预热一批 Critic，此批不改变选招策略；不能混合新旧奖励轨迹。

旧 `cpu_reimu_memory_v2/v3` checkpoint 不能无损续训新网络。确需迁移时使用 `--init-from` 和新输出目录，只继承可确认语义及形状的嵌入；训练计数与新主干从头开始。

查看训练曲线，在另一个终端运行：

```text
tensorboard --logdir outputs/cpu_reimu_baseline_v2
```

## 已接通的训练链路

- 采样保存当前状态、实际动作 mask、动作/log_prob/value、奖励、命令实际持续帧数，以及决策前的 GRU hidden 和重置标记。
- 连续片段最多 unroll 64 决策，带最多 16 个此前决策重建记忆；padding 和 burn-in 不参与主 PPO loss，顺序不跨轨迹边界。
- GAE 使用每帧折扣的实际时长幂；真正终局停止 bootstrap，暂停等截断保留已闭合样本的 next_value，但切断后续 GAE 链。
- `training_setup.py` 对当前人物编码、对象编码、局面融合设置 encoder_lr；对 GRU、记忆融合、Actor 设置 actor_lr；对 Critic 设置 critic_lr。参数不重复，也不遗漏。
- 优化器保存布局版本和动量，严格恢复。旧模型/轨迹/奖励/命令排序/执行时序不同会在更新前拒绝，不静默套用。
- 更新在模型副本中进行。提交期间不把新完成的旧策略尾段放入下一版训练；更新完成时清理残留旧片段并重置记忆。
- 新结果先验证并原子保存到 last.pt，再替换实时 Actor。日志失败明确标为“已提交后日志失败”，不谎称旧策略仍在使用。
- 本地与远程共用同一个更新函数；Linux 学习器已接受 Baseline v2 格式。远程机器需要同步两个 Python 项目并重启学习器，不能继续运行旧版服务。

默认参考策略 KL 系数为零，不使用旧 DQN Q 头作教师。保留的非零参考 KL 选项按窗口重建参考策略记忆，是有限上下文约束，不保证等价于从整局起点回放参考策略。

## 本次修复与验证边界

删除 trainer.py 意外拼接出的重复旧代码，修复其语法错误；替换已删除模块的引用。修复启动日志 source_name 缺失，以及远程格式仍只识别旧 PPO 的问题。网络层数、尺寸、45 个命令、游戏执行时序、当前奖励系数均未更改。

新增 `tests/test_training_integration.py`，覆盖完整小批更新、价值预热、优化器保存恢复、旧轨迹拒绝、hidden 边界、参数分组、64/16 连续序列和截断 GAE。**用例已新增但未执行；静态语法检查不执行项目模块，也不能替代实机或反向传播验证。**
