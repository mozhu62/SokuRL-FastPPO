# 当前 AgentAction 模型的离线预训练

执行 `C:\FXTZ_AI\train_offline.bat`。再次执行会恢复同一离线实验；用 `stop_offline.bat` 请求保存并停止。训练不需要游戏。

数据只读复用 `soku_cql/data/replay_cards_reimu_training_big_mirror` 的 5750 份灵梦 NPZ，以及原来的 5440/310 回放划分。分片受控角色必须由 capture metadata 明确声明为灵梦，原版与镜像不能跨训练、验证集合。

网络直接使用当前 `AgentActorCritic`：256 帧 TCN、双方动作事件 GRU、双方最近三对象编码、85 维 AgentAction 输出。监督学习使用交叉熵，不对专家数据套用 PPO 的旧策略概率比率。Critic 输出头不接受离线监督，转入 PPO 时保留新初始化的价值头和优化器。

标签通过真实输入及后续 GameAction 联合确认，定位到输入开始前的状态。技能需要匹配实际方向序列与装备对应的 GameAction；A 链逐段标注。未成功的输入、无法区分普通/蓄力的输入、歧义标签和卡牌输入附近的命令不作为正例。后续回读仅用于产生标签；观测与 256 帧历史始终截止于决策源帧，实际按键按 `action_shift=1` 反向对齐。

旧 NPZ 没有取消 flag、moveLock/actionLock、输入解析器、敌方按键、完整连击及逐对象判定框字段。转换时保留当前输入维度，运行时有效位标记不可用，锁值使用未知值，未保存的其他字段不作为真实回读证据；可用字段和具体缺失项写入转换报告。每个连续回放片段独立构建历史。不能根据这个旧数据重建实时 LegalActionResolver；离线分类使用全 85 类，游戏控制仍必须经过真实 Gate/Mask。

配置位于 `configs/offline_reimu_bc.yaml`：默认 CUDA、batch 8、学习率 0.0001、2000 步；每 50 步保存，每 100 步在固定隔离验证回放上统计 NLL 和准确率。验证是训练过程的度量，不接管游戏或运行执行器测试。

独立输出目录为 `outputs/action_level/offline_reimu_bc_v1`：

- `last_offline.pt`：离线模型、优化器和步数，用于继续离线训练。
- `pretrained.pt`：最近保存的离线权重，可作为新 PPO 的初始化来源。
- `conversion_report.json`：已读取的分片数量、各语义标签数量、跳过原因、缺失输入。它是增量报告，不代表尚未读取的分片也已完成转换。
- `status.json`、`stdout.log`、`training.jsonl`：训练进度、损失及验证指标。离线分类准确率不等于游戏胜率。

完成或停止离线训练后，执行 `C:\FXTZ_AI\start_pretrained_ppo.bat`：创建独立双窗口 PPO 实验，用离线权重初始化编码器和 Actor，并记录来源哈希。后续普通 `start_training.bat` 会继续这个新实验。原在线实验的检查点保持在原目录。

不能用旧 IQL/Joint144 checkpoint 直接替代 `pretrained.pt`；本入口接受当前语义动作网络的权重。离线预训练是否提高实战成绩，需要之后在相同 CPU 设置下对比。
