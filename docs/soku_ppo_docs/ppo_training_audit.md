# PPO 训练链路审计与事件调试

审计日期：2026-09-26。范围：`C:\FXTZ_AI\soku_ppo` 当前源码、IQL 观测/动作依赖、双环境历史日志和最新 PPO 检查点。本文中的源码路径以 `soku_ppo` 项目目录为根。

后续前端补充：现已增加网页实时奖惩区域，约250ms增量读取事件。`recording.live_reward_events` 默认开启且独立于详细调试；本文原始审计中“仅终端事件监控”的交付状态已由本次补充更新，详见 [监控页说明](parallel_monitor.md)。本次前端补充没有运行测试/实战，不属于下文原先12项CPU回归的验证范围。

## 结论与验证边界

1. **确认了严重的数据选择偏差：有效的终局负奖励因最后动作没有匹配回读被丢弃。** 不是“伤害正负号写反”，也不能简单归结为超参数。
2. 历史记录证明 Actor 确实更新，但参数变化不等于学会打固定对手。旧数据丢失大部分终局惩罚，影响了价值目标和前序动作的信用分配。
3. 已增加可关闭的事件奖励、入库核对、更新统计、固定状态探针；修复确认的问题。未调整正常训练的 learning rate、gamma、lambda、clip、entropy、epoch 上限。
4. **12 项针对性 CPU 回归检查通过**，包括真实 TCN144 学习器、输出/梯度等价性、环境隔离、检查点探针保存与 BC 冻结。Toy 正确动作概率由 50% 升到 99.9156%。不是全项目测试通过。
5. 提供木桩真实游戏入口，但**未执行木桩战斗、未验证修复后胜率、未验证 CUDA 实时吞吐**。审计时只有只读监控进程，没有游戏、神 AI 或训练进程。没有启动/关闭游戏，没有覆盖用户的训练模型，没有构建或替换 DLL。

## 一、历史证据

读取的是以下原始记录，不是根据最后一条报错推断：

- `outputs/reimu_youmu_external_ai_parallel2/parallel/20260926-101825-970423/updates.jsonl`
- `outputs/reimu_youmu_external_ai_parallel2/workers/env_0/train_/20260926-101840-159587/events.jsonl`
- `outputs/reimu_youmu_external_ai_parallel2/workers/env_1/train_/20260926-101850-356235/events.jsonl`
- `outputs/reimu_youmu_external_ai_parallel2/last.pt`：已提交 update=42，冻结计数=50；奖励事件版本=11。

| 最新采样会话 | env0 | env1 |
|---|---:|---:|
| round 日志中的败局 | 16 | 16 |
| round 日志中的终局负奖励合计 | -160 | -160 |
| accepted 决策中的终局负奖励次数 | **1** | **1** |
| rejected 决策中的终局负奖励次数 | **15** | **13** |
| 上述 rejected 终局有匹配输入回读 | 0 | 0 |
| 上述 rejected 终局时序检查失败 | 0 | 0 |
| damage_reward 事件数 | 800 | 1140 |
| 已记录伤害奖惩符号异常 | 0 | 0 |
| 伤害正奖励合计 | +45.721 | +38.999 |
| 自身掉血惩罚合计 | -157.733 | -157.206 |
| accepted 决策奖励合计，含区间折扣 | -69.4386 | -68.7240 |
| rejected 决策奖励合计，含区间折扣 | -161.1940 | -147.7628 |

env1 还有 2 次败局奖励没有在 `decision_finished` 的奖惩中找到，不能算作已经入库；旧日志不足以将它们精确归因到某个中断点。新监控会明确报告无在途动作/中断丢弃。

这些统计说明：Episode Reward 长期为负有实际输局和受伤依据；同时，Episode Reward 与实际训练奖励存在明显偏差。

update42 的记录：

- policy loss=-0.0242459；value loss=0.00301275；entropy=4.4981。
- approx KL=0.015266；clip fraction=0.22125；explained variance=0.439116。
- Actor 头梯度范数=0.839047；Critic 梯度范数=0.230368。
- Actor 头参数变化 L2=0.414180；**整个策略参数变化 L2=1.658283**，二者不是同一个指标。
- 更新前重算 log_prob 最大误差约 0.000609；requested epochs=8，完整完成 2 轮后触发 KL 提前停止。
- 10979 条样本，更新总耗时约 136.6 秒。这不是本次修改后的性能测量。

因此，不能说原项目“没有 backward / optimizer.step”，也不能用小 value loss 证明 Critic 已经学会正确的整局价值。

## 二、实际数据流与模块映射

```text
每个 PID 的 DLL 状态与资源队列
  → FrameStream → CapturedFrameStream
  → Runtime._ingest → IQL ObservationBuilder → 每环境独立的 256 帧历史
  → IndependentInference → masked Joint144 distribution
  → Runtime._decide：采样动作，保存当时 log_prob/value/原始历史
  → BridgeControl.apply → PID 对应的 1P 输入源
  → 后续真实帧：输入回读 + HP/防御/连击/终局事件
  → RewardEngine → Pending 中按真实帧间隔折扣累计
  → Runtime._finish_pending → Rollout（另带 Actor 资格掩码）
  → 各 Worker 提交 → merge_rollouts（每环境边界保留）
  → advantages：GAE 和 Return
  → 原始连续帧重放 → minibatch 的 new_log_prob/value
  → PPO-Clip + Value MSE - Entropy
  → backward → clip_grad_norm_ → Adam.step
  → 有效性检查 → 原子保存 → 下发新策略 → 各环境再续局
```

| 审计项 | 实际文件 / 类 / 函数 | 确认行为 |
|---|---|---|
| 1. 游戏环境 | `frame_stream.py::FrameStream`、`frame_capture.py::CapturedFrameStream`、`runtime.py::_ingest` | 按 PID 读取真实游戏帧，不是 Gym 的固定一步环境；资源需与帧匹配 |
| 2. Observation | `compact_observation.py::CompactObservationBuilder` → `soku_iql.live.observation::ObservationBuilder.build` | 己方 left；连续量按训练统计归一化并裁到 [-10,10]，这不是奖励裁剪 |
| 3. Action | `joint_actions.py::controller_input`、`runtime.py::_decide`、`bridge_control.py::apply` | 144 个联合离散动作；9 个屏幕绝对方向 × 16 种 A/D/B/C 组合 |
| 4. Reward | `rewards.py::RewardEngine.between`、`combat_rewards.py`、`wrong_block_reward.py` | 同 PID 同小局差分；终局单独计奖 |
| 5. HP / 输赢 | `rewards.py::between`、`outcome_between` | 敌方 oldHP-newHP 为正伤害；己方 oldHP-newHP 乘负系数；HP≤0 或比分增加识别小局结果 |
| 6. 终止/截断 | `runtime.py::_end_round/_cut/_finish_pending`、`bootstrap_validation.py` | 真终局 next_value=0；截断保留真实 bootstrap，只切断 GAE 递推 |
| 7. Buffer | `rollout.py::Rollout.append/export/extend/cut`、`frame_history.py` | 保存采样时概率/价值、区间奖励、边界、原始历史、Actor 资格和事件元数据 |
| 8. Critic | `models.py::SokuActorCritic` 的 `value_head` | 共享策略特征后接价值头；是否冻结由模块配置决定 |
| 9. Actor | `models.py`、IQL `bc_core`、`independent_inference.py` | 编码器 + TCN256 + 融合 + Joint144 头；当前不是 GRU 策略 |
| 10. GAE | `rollout.py::advantages` | gamma 按决策持续帧数幂次折扣，lambda 按决策递推 |
| 11. Return | 同上 | `returns = raw_advantages + sampled_values`，在优势归一化之前生成 |
| 12. PPO-Clip | `trainer.py::update` → `ppo_objective.py::clipped_policy_terms` | `max(-A*ratio, -A*clamp(ratio))`，正/负优势均已测试 |
| 13. Entropy | `policy_masking.py`、`trainer.py::update` | 完整联合动作分布的熵；loss 中减去 entropy_coef × entropy |
| 14. Value loss | `trainer.py::update` | `0.5 * mean((V-return)^2)`，再乘 value_coef；不是奖励缩放 |
| 15. Optimizer | `training_setup.py::prepare_optimizer` | 分模块 Adam；恢复 optimizer state，不每轮重置动量 |
| 16. 梯度裁剪 | `trainer.py::update` | backward 后 clip_grad_norm_，拒绝非有限梯度，再 step |
| 17. 多环境 | `parallel.py`、`parallel_worker.py`、`parallel_rollout.py` | 独立 PID/随机种子/观测历史；同策略版本整批合并；环境尾部强制 boundary |
| 18. Reset/续局 | `runtime.py::_start_round/_end_round/_cut`、`control.py::MenuRestart`、`foreground_restart.py` | 重建本局状态和历史；整场更新完成后再确认续局；本次不改 DLL/选角输入 |
| 19. 存取 | `checkpoint.py::load/save`、`parallel.py` 的提交阶段 | 权重/优化器/计数和对手元信息；临时文件 fsync 后替换；未提交候选不替换已提交模型 |
| 20. 固定对手 | `external_ai.py`、`opponent_bridge.py`、启动 YAML | 固定妖梦脚本 `05_youmu_main.ai`，独立 2P 进程和 PID 握手，不是 self-play |

## 三、完整奖励表

以下非零系数以审计时最新检查点及当前双环境启动配置为准。所有 reward 以 **1P 灵梦** 为视角；事件监控带 env_id 和 game PID。

| 事件 | 当前奖励 | 条件 / 说明 |
|---|---:|---|
| 对手掉血 | +0.001 × 扣血量 | `max(0, old_enemy_hp - max(0,new_enemy_hp))`；100 HP 对应 +0.1，不限定体术 |
| 自己掉血 | -0.001 × 扣血量 | 同样计算正扣血量再乘负系数；回血不算负伤害 |
| 小局胜 | +10 | 对方 HP≤0 或己方比分增加；同小局只结算一次 |
| 小局负 | -10 | 己方 HP≤0 或对方比分增加 |
| 双方同时死亡/比分同时增加 | 0 | draw，无独立奖惩 |
| 整场胜负 | 无额外加奖 | 小局奖励已经产生；整场主要决定何时提交训练和续局 |
| 自己错防 | -0.1 / 新事件 | 动作 159～166；进入/切换/新一击；修复同一 hitstop 帧重复罚分 |
| 打防削灵 pressure | +0.02 / 事件 | 连续帧中对手前/后任一帧在防御且灵力下降；不是每点灵力 ×0.02 |
| 连击 combo_continue | +0.05 / 新增续击 | 对手本帧掉血且己方 comboHits 增长，从第二击起；保持计数不重复奖 |
| 发起攻击 attack_attempt | 0，关闭 | 若启用，检测攻击输入上升沿并扣系数，不等于实际出招成功 |
| 近战挥空 melee_whiff | 0，关闭 | 依赖招式跟踪器 |
| 被对手防御 attack_blocked | 0，关闭 | 与打防削灵是不同事件 |
| 自己成功防御 guard_success | 0，关闭 | 防御进入/新 hitstop 事件 |
| 命中确认 hit_confirm | 0，关闭 | 与按 HP 的伤害奖励分开 |
| 精确擦弹 graze_success | 0，不可用 | 当前协议不足以确认精确擦弹成功；不把擦弹状态冒充成功 |
| 估计擦弹 graze_estimated | 0，关闭 | 有估计器，非碰撞真值 |
| 持续未造成伤害/未打防 no_damage_per_frame | 0，关闭 | 超过宽限帧后按帧扣分；不是“自己不受伤给奖” |
| 接近 approach / 远离 retreat | 0 / 0，关闭 | 位置差分 / movement_scale；不是自动给所有移动加分 |
| 边角停留 corner_hold | 0，关闭 | 非零时为负；场地参数不是奖励系数 |
| 站桩 idle | 无独立奖惩 | 当前是中立动作遮罩规则，不是负 reward |
| invalid action | 无独立奖惩 | 非法动作遮罩/输入回读校验，不伪造负奖励 |
| 击倒/被击倒 | 无独立奖惩 | 日志 `reward_knockdown=0`，不能声称已经实现 |
| timeout / 手工暂停重置 / 断帧 | 无独立奖惩 | 切断或拒绝无可信目标的片段，不凭超时给输局奖励 |

### 奖励如何进入 Buffer

没有发现 reward clipping、running reward normalization 或额外统一缩放。**有可变动作持续时间内的折扣累计**：

```python
pending.reward += gamma_per_frame ** offset_frames * sum(parts.values())
# Latest checkpoint: gamma_per_frame = 0.999165，gae_lambda = 0.95。
buffer.reward = pending.reward
```

因此，跨多帧的原始事件和不一定等于 Buffer 中的数值。这是显式区间折扣，不是漏乘/私自裁剪。新调试同时打印 `raw_reward / discounted_reward / buffer_reward`，断言后两者相等。

Episode Reward 包括观察到的本局全部奖励；Buffer 只包括可信采样区间。无在途动作、时序超限、真正断帧仍可能造成差异；新日志必须显示原因，不能把两条曲线强行做成一样。

## 四、按严重程度列出确认问题与修复

### CRITICAL — 未确认的末动作导致终局负奖励被系统性丢弃

- 文件/函数：`runtime.py::Runtime._finish_pending`；新增 `sample_acceptance.py::classify_sample`。
- 原逻辑关键条件：`accepted = ... and pending.ack and timing_valid ...`。ack=False 会拒绝整个状态转移并切断前一段 GAE。
- 影响：输了、被打断时角色输入回读可能与期望不匹配；已经可靠观察到的 -10 终局奖励也一起删除，造成结果相关的样本筛选偏差。
- 历史证据：上表中 28 次 rejected 终局全部无 ack，但没有时序检查失败。仅有 2/32 个负终局进入 accepted 决策。
- 修复：正在采样、时序有效、控制有效、存在真实发送后观测的 Joint144 状态转移，即使未确认输入，也保留给 Critic 和 GAE；其自身 `policy_trainable=False`，不能冒充已执行动作更新 Actor。真正丢帧、没有发送后观测、失联、时序超限仍拒绝。

```python
accepted = trustworthy and (pending.ack or observed_unconfirmed)
policy_trainable = accepted and pending.ack and pending.policy_trainable
```

- 验证：分类回归；二步 `[0,-10]` 的终局回报仍传到前一条动作；终局 next_value=0，边界不跨局。**修复后的真实终局回收率还需重跑游戏验证**。
- 限制：这不能证明无回读动作实际执行过，日志始终保留 acknowledged=false；也不保证所有非在途期间的奖励都能入库。

### HIGH — `joint` 预设覆盖了 BC 热身冻结条件

- 文件/函数：`trainer.py::update`。
- 原因：先计算包含 BC 小局计数的 warmup，随后非 legacy 预设重算 warmup 时遗漏它。
- 影响：即使采样端仍以 BC argmax 行为采集、屏蔽 Actor 样本，Critic 的梯度仍可能更新共享编码器/TCN，从而改变策略；不符合“热身仅训练价值头”。
- 修复：非 legacy 分支保留 `completed < bc_warmup_matches`；冻结所有策略模块，只训练价值头。
- 验证：真实学习器中 `joint + target=50`，策略参数 delta=0，Critic 参数 delta>0；冻结不依赖把梯度设为零，而是 requires_grad=False 并清理梯度。

### HIGH — 冻结期计数按“每环境一整场提交”累计，不是实际小局

- 文件/函数：`runtime.py::_end_round`、`rollout.py`、`parallel_rollout.py::merge_rollouts`、`trainer.py::update`、`parallel.py` 提交阶段。
- 原逻辑：每轮共享更新 `completed += len(pids)`；每个环境实际可能一场有 2～3 个小局。
- 影响：名字/说明是“小局”，实际按提交次数计数，冻结时长超出预期。
- 修复：每次真实 `_end_round` 保存小局摘要；随轨迹提交并合并；学习器按本批 `round_summaries` 数量累计，原子提交后才生效。达到阈值后下一批解冻。
- 验证：真实批次携带 1 个小局时计数只加 1；多环境合并保留 env/PID。原已保存的历史计数无法仅凭 checkpoint 倒推，**没有擅自重写旧计数**。当前 checkpoint 已是50，不会重新打50局。
- 语义：计的是观察到终局的小局，`complete=false` 的中途接入小局另有标记；与完整整场胜率分开。

### HIGH — 对手切换预热可能被标准初始化路径绕过

- 文件/函数：`parallel.py::_run_parallel`。
- 原因：标准入口提前加载模型，通过 `initial_package` 传入；内部的 resume/init_from 参数已为空，旧条件用它们判断是否需要对手变化预热。
- 影响：CPU→神 AI 等对手变化未必执行既定一次 Critic 预热。
- 修复：以 `previous_opponent != opponent_info` 的实际持久化身份差异判断，不依赖初始化参数是否仍非空；保留模型与优化器。
- 验证：静态追踪标准入口到 initial_package 的调用路径；本次未启动外部神 AI 做握手集成验证。

### MEDIUM — 错防在冻结动画帧上重复计罚

- 文件/函数：`wrong_block_reward.py::wrong_block_started`。
- 原代码：相同错防动作下使用 `current.actionFrameCount <= previous.actionFrameCount` 判断新事件。
- 影响：hitstop 中 frame count 相等，会把同一次错防按停顿帧重复罚。
- 修复：回卷严格 `<`；保留进入/改变错防动作，以及 hitstop 增加的新一击证据。
- 验证：相同动作、帧计数相等、hitstop 9→8 不处罚；计数回卷认定新事件。事件版本升为12，旧轨迹不可混用。
- 不确定性：极端同动作多击且协议中没有可见新边沿时可能漏判，不谎称完美碰撞级检测。

### MEDIUM — 缺少观测视角与控制视角的拒绝保护

- 文件/函数：`runtime.py::__init__` / `CompactObservationBuilder`。
- 原因：控制和奖惩固定 left，但源模型数据配置可以指定右侧观测。
- 影响：若误载右侧模型，观察和奖惩视角会错位；**目前没有证据表明已有日志就是这种情况**。
- 修复：实际构建器 side != left 时立即拒绝，而非悄悄交换玩家。
- 验证：静态检查；实战端仍需用双边 HP/坐标日志确认。

### MEDIUM — 缺少事件→入库→学习的连续可观测性

- 文件/函数：新增 `ppo_debug.py`、`policy_probe.py`；接入 runtime / trainer / worker / 提交点。
- 原情况：有伤害事件和汇总指标，但不能直接从终端追踪哪些 reward 被采纳、拒绝或折扣，缺乏固定状态比较。
- 修复：见第五节。调试默认关闭；未增加 DLL HUD 或渲染钩子；`reward_overlay=true` 明确报“不支持”，不假装开启。
- 验证：奖励入库一致/不一致断言；更新 JSON 可解析；分组动作占比和为1；固定探针和优化器经过检查点保存/恢复检查。

### LOW — Joint144 中立动作统计仍用旧动作0

- 文件/函数：`trainer.py::update` 中 `noop_index`。
- 原代码：`action_ids.index(0)`。当前 Joint144 中立是 `NEUTRAL_ACTION_ID`，不是旧动作0。
- 影响：`idle_limited_samples` 可能误报，不直接改变 loss。
- 修复：引用共享动作空间常量；同步纠正 BC 小局计数 CLI/YAML 注释、灵梦/妖梦校验报错文字。
- 验证：Joint144 输入映射144个互异；中立动作标签检查。

### LOW / 未修改 — 旧测试和展示术语仍有历史遗留

- 部分既有测试假设 GRU /45动作/旧奖励；不能将其当作当前 TCN144 的正确性证明。新增独立审计回归，不为了通过旧测试而改回旧架构。
- “standing_guard_ratio / crouching_guard_ratio” 的旧动作分类在 Joint144 下不能从动作ID独立推断防御，需要朝向与对手攻击上下文；当前这些值不能用来判断策略真的没防御。事件 guard_success / wrong_block 才是另一种证据。
- 以上不是本次数据流修复的必要依赖，保留并明确告知，未展开无关重构。

## 五、事件监控与训练指标

主训练配置支持：

```yaml
ppo_debug:
  enabled: true
  reward_events: true
  buffer_checks: true
  ppo_stats: true
  observation_stats: true
  action_distribution: true
  policy_probe: true
  probe_every: 1
  reward_overlay: false
```

启动 YAML `configs/parallel_external_ai_2.yaml` 的同名 `ppo_debug` 是 CLI 布尔开关，例如 `ppo_debug: true`；上面的嵌套字段属于训练配置，不要混放。

### 每个非零事件

终端 `[PPO DEBUG]` JSON 包含：

- env_id、PID、实际帧、serial、decision_id、当前 step。
- 模型的 Joint144 action、中文输入标签（如右+A）、期望输入、角色实际回读。
- 敌我 HP 前后值；事件名。
- `reward_damage_dealt / reward_damage_received / reward_win / reward_loss / reward_knockdown / reward_other`。
- parts、total_reward、episode_reward、gamma、offset_frames、discounted_reward、value、entropy。
- destination 为 pending 或 `NOT_BUFFERED_NO_ACTION`。有正负事件互相抵消时仍输出，避免“总和0”掩盖真实事件。

动作标签表示**发送的按键组合**，不冒充游戏已经打出某招；回读匹配也仅证明输入，不能证明命中。

示意（非本次实战记录）：

```text
REWARD env=0 pid=... action_label=右+A
enemy_hp=[1000,900] self_hp=[1000,1000]
reward_damage_dealt=+0.1 total_reward=+0.1 destination=pending

BUFFER_ACCEPTED decision_id=...
raw_reward=0.1 discounted_reward=0.1 buffer_reward=0.1
acknowledged=true policy_trainable=true
```

同类记录写入 Worker 的 `train_/<会话>/events.jsonl`，kind 为 `ppo_debug_reward`、`ppo_debug_buffer_accepted` 或 `ppo_debug_buffer_discarded`。

### 每次更新

`UPDATE_COMMITTED` 仅在模型提交后输出 update/total_steps、episode reward均值/极值、win_rate、伤害均值、长度均值，以及 policy/value loss、entropy、approx KL、clip fraction、EV、优势/return/value统计、各组学习率、梯度范数、参数变化、动作直方图/分组占比。

注意：episode 指**本批结束的小局**，不是整场比赛；没有小局摘要的中段批次不伪造胜率。原始/归一化优势、buffer reward、原始 decision reward、return、sampled value 均有 mean/std/min/max。只有允许更新 Actor 的样本参与优势归一化。

固定探针保存4个固定原始历史窗口和动作mask，后续每N次更新重算同一状态；保存完整144概率、分组概率、value、最大概率变化。探针先在学习器候选模型中测量，`candidate_not_committed` 不代表已经下发；是否生效以之后 `UPDATE_COMMITTED` 为准。探针跟随 checkpoint 保存。

告警包括：优势标准差接近0、EV≤0、应训练策略但参数未变、过大梯度、单动作占比>95%。温度/均匀混合后的熵与原始策略熵在原有指标中分开保留。

每5秒的 `FREQUENCY` 给出实际采集帧率、发送频率、最小保持帧数和实际持续帧 P95。目标每新帧推理，`action_repeat_frames=1`，**不是保证60 Hz，也不是固定15 Hz**；真实决策区间依赖计算、调度和发送后帧到达。按键是否足以形成招式需要实战检查，本次不擅自改成固定多帧重复或宏指令。

### 性能边界

关闭 enabled 后新增事件钩子直接返回，不深拷贝观测、不遍历事件核对、不运行探针/观测统计。小局摘要每小局一条，用于正确计数和常规汇总。

开启事件级终端输出、flush、逐事件写盘会有性能成本，3050 上应先短时诊断；不能用调试开启状态的 FPS 直接评估正常吞吐。没有进行关闭/开启的实战 A/B 性能测量。

## 六、GAE、概率和损失检查细节

```python
d = gamma_per_frame ** frames[t]
delta[t] = reward[t] + d * (not terminated[t]) * next_value[t] - value[t]
adv[t] = delta[t] + d * gae_lambda * (not boundary[t]) * adv[t+1]
returns = adv + value
```

- terminated 与 boundary 分离是正确的：真终局 both=True；可靠截断 terminated=False、boundary=True，保留 bootstrap 但不跨局/环境递推。
- 不用下一局重置后的观测做上一局 terminal 的 next_value；缺失非终局下一状态时拒绝价值回推。
- **lambda 是每决策一次，不是按帧幂次。** 即不是 `lambda ** frames`；这是当前定义，不是本次更改。若未来改动作频率，需重新审视时间尺度，但本次没有暗改。
- old_log_prob 来自采样时 `distribution.log_prob(action)`，放入 Pending→Rollout；update 不重新生成 old_log_prob。
- 完整联合动作是单个 Categorical；不需要相加多个head，也没有只保存一个head/求平均的错误。
- new_log_prob 使用相同mask/temperature/uniform mix，对已采样action重算。连续原始历史用当前编码器重算；不拿旧编码结果代替可训练编码器。
- 更新前有重放一致性检查；不能为了避开 KL 报错而覆盖 old_log_prob 或绕过 KL 保护。
- Clip 对正负优势使用同一正确目标，已覆盖ratio 0.5/1.5的四种组合。
- KEYFRAME 当前按动作改变或片段边界为 Actor loss 加权；Return/GAE 不加这个权重。它不等于降低推理频率，也不是额外reward。
- 8 epochs 是最大重复轮数，KL保护可能提前停止；当前历史确实有只完成1～2轮的更新。

## 七、验证结果与剩余风险

命令（本次已执行）：

```powershell
cd C:\FXTZ_AI\soku_ppo
conda activate yolo
python -X utf8 tests\test_ppo_audit.py -v
```

12项通过。包含：HP正负号/输赢/重置，错防冻结帧去重，打防削灵与连击，奖励折扣入库断言，terminal/truncation GAE，未确认终局仍传播，Joint144映射，PPO正负优势，关闭调试默认值，完整真实学习器更新，连续帧重放输出与**所有参数梯度**等价，Toy学习。真实学习器检查中另覆盖多环境合并边界、保存/恢复探针与优化器、joint模式BC冻结。

固定种子真实学习器小批次：policy delta L2≈0.0548045，critic grad≈8.325895，重放log_prob误差=0。此为CPU合成数据链路测试，不是实战学习能力或3050性能结果。

Toy 的固定状态、action0=-1/action1=+1，共用生产 GAE、优势归一化与 PPO-Clip 目标；小型二动作模型和较大学习率只用于测试，不改游戏配置：

| 更新数 | P(action=1) |
|---:|---:|
| 0 | 50.0% |
| 1 | 55.97% |
| 10 | 90.68% |
| 25 | 98.72% |
| 50 | 99.76% |
| 100 | 99.9156% |

仍不能据此宣称游戏链路全部正确：

- 木桩真实动作/命中/入库/固定状态概率提升尚未运行。
- comboHits 的内存语义和防御削灵事件归属依赖游戏字段；已有代码和合成数据检查，但未用本次逐帧实战复核所有天气/技能组合。
- 掉血奖励覆盖净HP扣减，包括天气/削血等，不能仅凭此事件称为“己方攻击命中”。
- 真丢帧、无在途动作、超时切断仍有奖励无法安全归属；不能跨断帧编造训练目标。
- 旧窗口种子路径、CUDA Graph、两进程争用GPU的真实性能不由CPU单元测试证明。
- Actor过高探索、KEYFRAME权重、每帧按键变化等可能影响战斗表现，但应先采集修复后证据，未按猜测调参。

## 八、实际使用命令

### 双环境，从最新已提交模型续训并开启事件调试

```powershell
cd C:\FXTZ_AI\soku_ppo
conda activate yolo
python scripts\run_parallel.py --launch-config configs\parallel_external_ai_2.yaml --ppo-debug
```

该启动配置已有 resume=双环境last.pt、epochs=8、bc_warmup_matches=50、固定神AI脚本及两目录绑定。仍由你选角并进入对战，入口等待就绪后绑定。新奖励语义版本12会按既有规则触发一次Critic预热；沿用已有权重和优化器，不重新从BC开始。

常规训练关闭本次新增调试：

```powershell
python scripts\run_parallel.py --launch-config configs\parallel_external_ai_2.yaml --no-ppo-debug
```

只读网页汇总（原有功能）：

```powershell
python scripts\monitor_parallel.py --output outputs\reimu_youmu_external_ai_parallel2
```

浏览器 `http://127.0.0.1:8767`。事件级监控在训练终端和JSONL中；本次未为网页/游戏画面虚构实时HUD。

只读重算最新日志审计，不启动游戏或训练：

```powershell
python -X utf8 scripts\audit_training_logs.py --output outputs\reimu_youmu_external_ai_parallel2
```

### 木桩验证：先隔离游戏交互，再看能否学习

1. 先停止常规PPO和神AI；保留或手动打开一份带现有DLL的游戏。
2. 手动进入本地 VS PLAYER，1P灵梦、2P妖梦。2P保持无输入，不使用游戏CPU。让双方处于同一地面高度；默认B弹幕可避免近战击退后打不到。
3. 用实际PID替换命令中的数字：

```powershell
python scripts\run_dummy_training.py --pid 12345 --attack b --updates 10 --minutes 30
```

默认从双环境last.pt读取**权重**，输出到新的 `outputs/dummy_<时间>`；木桩新任务重置优化器/计数，禁用BC冻结与中立动作限制，只有中立/单B输入两种合法动作，只给对手扣血正奖。未修改正常训练配置。F10暂停，Ctrl+C停止；命令不启动或关闭游戏。

不愿使用弹幕可选 `--attack a`，但需先放到近身位置；被击退后不在攻击距离内，不能把“没有伤害反馈”误判为PPO算法失败。工具不写游戏血量/位置，不自动传送木桩。

入口检查神AI通道没有活跃发送者，逐帧检查2P输入；发现2P在操作就停止。测试仍走真实DLL、真实观测、真实奖励/Buffer/GAE/TCN/PPO更新。首次预热满历史后才放行。

验收必须分别看：敌方实际掉血且正奖出现 → BUFFER_ACCEPTED数值一致 → UPDATE_COMMITTED → 固定状态中攻击概率有合理变化。10次更新不保证达到95%；既有模型、弹幕恢复、状态变化会影响难度。**目前入口仅通过参数帮助与模块配置加载检查，尚无木桩实战结果。**
