# 当前架构的服务器 IQL

训练只运行在 Linux 服务器。本机 `offline_iql_train` 入口主动拒绝 Windows，上传代码和下载模型不涉及本机训练。

远端工程：`/mnt/fastdata1/rltest/SOKU_ACTION_IQL`；现有 IQL：`/mnt/fastdata1/rltest/SOKU_AI_IQL`。在 `tmux attach -t rl` 中运行。完整配置是 `configs/offline_reimu_iql_server.yaml`，输出在 `outputs/reimu_youmu_initial_v1`。

```bash
cd /mnt/fastdata1/rltest/SOKU_ACTION_IQL
PYTHONPATH=/mnt/fastdata1/rltest/SOKU_AI_IQL:$PWD \
  /home/aiewi/anaconda3/envs/tianyu/bin/python -u \
  -m soku_ppo.action_ppo.offline_iql_train \
  --config configs/offline_reimu_iql_server.yaml
```

已有同配置检查点时必须加 `--resume`。停止可按 Ctrl+C，或写入 `outputs/reimu_youmu_initial_v1/STOP`；程序保存后退出。默认初始实验为 2000 步，保留原 IQL 1000 步 Actor warmup。实际初次实验保存 2000 步快照后，通过 `--resume --steps 6000` 延长训练，检查模型是否只学到动作频率。`--steps` 只改变目标总步数，续训不改变奖励、数据或算法；未指定时保留上次更长的目标。运行配置及模型中记录原 YAML 的 SHA256，未更改原实验或奖励代码。

网络采用当前 PPO 的 `AgentActorCritic`，输出 85 个非卡牌语义动作。每帧 366 维特征进入覆盖 256 帧的因果 TCN，包含双方位置、速度、HP、灵力、当前动作及双方最近三对象；另有双方最近 12 次动作事件的 GRU。当前特征、TCN 输出和事件编码融合后，Actor 输出 85 维。IQL 使用独立 Actor、双 Q、V，以及双目标 Q，保留原 expectile、优势加权、EMA、学习率和折扣配置。

原 IQL 的 `IQLReplayStore.get` 直接提供每帧奖励，不复制公式、不替换常数。语义动作到下一次观察到的输入选择之间，累积原奖励 `sum(gamma**i * r_i)`，后继折扣为 `gamma**实际帧数`；终局关闭 bootstrap。不会跨越未标注的新输入选择归因，也不会把整条 AAAA 作为单个动作。由于旧回放没有实时 Gate，离线转移属于输入变化边界近似，不能视为实机 Gate 的完整重建。

数据只读使用灵梦对战妖梦的 5750 个分片、原 5440/310 划分。`dataset_audit.json` 核对全部角色元数据；镜像回放不能跨训练和验证。标签来自实际按键与实际 GameAction 联合确认；不能从 GameAction ID 直接生成 Policy 命令。卡牌输入、无法区分蓄力的标签及其他歧义均排除。

旧数据缺少取消窗口 flag、锁状态、输入解析器、对手按键、完整连击状态及弹幕判定框。还没有高层 Executor 意图/持续时间、动画 pose、接触碰撞、蓄力标志、空冲与技能取消次数、guardSucceed/grazeTimer 计数。缺失项在 `conversion_report.json` 记录；离线全类别分类不伪称实时 LegalActionResolver。对象 summary 的 published_count 仅以 NPZ 已保存对象数作为通道发布量代理，不代表原 DLL 发布量；selected_count 来自实际保存槽位，total_count 未知置零。部分蓄力、持续操作与技能派生没有可靠标签，当前数据不足以完整监督全部 85 个意图。

`training.jsonl` 包含随机初始化验证基线、IQL 损失、更新是否生效，以及固定隔离验证回放的 NLL、准确率、Top5、宏平均准确率和各动作统计。验证覆盖固定 8 个回放、512 个标签，用于初始可学习性检查，不能外推整个验证集，更不能当作实战胜率。

`last_iql.pt` 保存完整 IQL 网络、优化器和 RNG，可续训；`pretrained.pt` 和 `best_pretrained.pt` 保存当前合同的 Actor，未来通过 PPO 的 `--init-offline` 加载。PPO 初始化只复制编码器和 Actor，价值头及优化器重新初始化；本次不启动 PPO 或实机测试。

## 2026-10-11 初始模型结果

服务器已完成 6000 步，从当前架构随机初始化，Actor/Q/V 实际完成 4998/5998/5999 次优化器更新。少量 AMP 溢出由 GradScaler 跳过，最终保存的权重均为有限值。每个 ActorCritic 共 855854 个参数；原奖励 YAML 与原奖励代码的 SHA256 都保持不变。

固定过程验证：8 个隔离回放、512 个标签，随机准确率 0.98%，最终 54.88%，NLL 从 4.4427 降到 1.5364。额外验证：32 个未用于过程监控的独立回放、1024 个标签、47 类动作，随机准确率 1.76%，固定最多见动作基线 11.43%，最终准确率 52.44%，Top5 87.99%，宏平均准确率 32.87%。这些结果证明该网络能学习部分动作选择关系，不能证明游戏胜率或擦弹效果。

额外验证中，5AA/5AAA/5AAAA 分别为 16/11/5 个样本，全部预测正确；站防 67/94、蹲防 29/35、空防 5/14。样本规模有限，且未接游戏验证。5A 为 0/23，214B、214C 的少量样本也未正确预测；其他技能缺少足够验证样本。初始模型不能宣称已经掌握完整进攻能力。

17 类意图因缺少可靠标签而不监督：全部 11 类 CHARGE、KEEP_FLY/STOP_FLY、KEEP_CHARGE/RELEASE_CHARGE、SKILL_FOLLOWUP_B/C。另有当前已读取分片中未出现的稀少招式，详见 `training_summary.json`；转换报告为当前进程的增量统计，不是全部 5750 个分片的标签穷举。

模型已下载到本机 `outputs/action_level/server_iql_reimu_youmu_initial_v1/pretrained.pt`，与服务器文件 SHA256 一致。本机仅保存文件，没有进行训练。另保留最小固定验证 NLL 的 `best_pretrained.pt`（5750 步）和 `initial_2000.pt`。

## 2026-10-11 首次只推理实战

用户授权实战后，用 6000 步 `pretrained.pt` 在 PID 25232 的 VS COM 接管 1P 灵梦，对手为游戏 CPU 灵梦，难度保持游戏菜单设置且未读取到具体难度。选择合法 Mask 内最大概率动作；没有额外探索噪声，没有创建优化器或更新权重。独立入口为 `scripts/evaluate_action_iql.py`，复用正式 DecisionGate、LegalActionResolver、BufferedActionExecutor、TCN 增量缓存和逐帧审计，不修改训练实验。运行后自动释放按键，源检查点 SHA256 未改变。

本次完整一场、两小局，比分 **0:2**，耗时 142.25 秒（包含接管、续局及结算等待）。有效战斗回读 7545 帧，零不可恢复帧缺口、零旁路失联松键，DLL 输入确认 7514 次。平均推理 7.38 毫秒、P95 12.06 毫秒，首次峰值 37.80 毫秒。

共 686 个请求，665 成功、16 被实战受击/防御/倒地打断、1 次空中后受身超时、4 次移动/冲刺未进入预期动作，总执行记录成功率 **96.94%**。WAIT 占 **28.57%**。该成功率包含 WAIT 与持续控制的输入确认，不等于所有请求都发生了攻击动作转换；严格 GameAction 匹配 422 次、转换 332 次，具体判据逐条保存在审计日志。

确认真实连续取消 **22 次**：`DA → 214B` 17 次，`DA → 214C` 5 次，两种技能回读均成功。最大取消链只有一条边，即两招衔接，没有观察到 AAAA 或更长进攻链。DA 请求 93 次，其中 89 成功、4 被打断；策略大量重复走前、前冲、DA、技能，尚未形成丰富的招式选择。

站防、蹲防、空防分别请求 31/26/22 次。站防和蹲防期间实际读到防御硬直，空防仅有持续输入确认，不能据此认定挡住空中攻击。我方擦弹状态 flag 累计 764 帧，仅能证明处于可擦弹状态，不证明真实躲开弹幕或已经学会有效擦弹。实战对手是灵梦，离线数据对手是妖梦；单场输赢不能估计胜率，也不能仅凭此分离数据泛化、动作选择与执行器问题。

结果目录：`outputs/action_level/inference_iql_live_20261011`，主要文件为 `evaluation_report.json`、`match_history.jsonl`、`transition_audit.jsonl`、`decisions.jsonl`、`live_events.jsonl`。只读前端可用原 `monitor_action_ppo.py` 指向该目录，实时事件仍按 100 毫秒推送。

后续只推理实战命令（在 `C:\FXTZ_AI\soku_ppo` 执行，替换实际游戏 PID；输出默认新建）：

```powershell
& 'C:\ProgramData\Miniconda3\envs\yolo\python.exe' -X utf8 -B scripts/evaluate_action_iql.py --pid 25232 --checkpoint outputs/action_level/server_iql_reimu_youmu_initial_v1/pretrained.pt --matches 1 --seconds 180
```

默认 `--selection greedy` 固定取最大概率合法动作，可显式使用 `--selection sample` 按原策略分布采样。Ctrl+C、F10 或独立结果目录中的 STOP 文件可停止控制；达到场数或时间上限也会自动停止，不保存新模型。

## 2026-10-11 累计 20000 步结果与妖梦实战

后续动作链审计见 [离线 Graph 与执行合同审计](offline_graph_assurance.md)。本节 20000 步模型和准确率属于原 v1 标签合同；2026-10-11 修订的 v2 过滤尚未用于重新训练，分类准确率不构成 Gate/Mask/Executor 的执行认证。

按用户要求，在服务器 `rl` 从 6000 步恢复网络、优化器和 RNG，续训到累计 20000 步。该次续训只延长目标总步数，不改变相对 6000 步实验的数据、奖励、架构或采样配置。服务器训练已正常退出；原奖励配置及奖励代码 SHA256 保持不变。Actor/Q/V 实际优化器步数为 18993/19991/19992，差额来自前 1000 步 Actor 预热和少量 AMP 跳过。

必须区分本语义适配实验和原按键 IQL：原服务器配置每步为 96 条序列、每条 32 个监督帧，最多 3072 个有效监督点；本适配器每步是 32 个语义决策，每个输入 256 帧历史。原样保留在配置里的 `sequence_length`、`burn_in`、`replays_per_batch`、`prefetch_batches` 不控制当前语义采样器；当前实际按每批最多四个回放取语义转移、每 100 步更换八回放候选池、使用单线程预取。原始奖励函数及 IQL 核心损失保留，但网络、动作空间、标签筛选、转移间隔和实际采样单位均已变化，不能把新旧训练步数当作等量训练。

最终固定过程验证：512 个标签，准确率 66.60%，NLL 1.0653；6000 步为 54.88%、1.5364。相同独立回放子集（32 个回放、1024 个标签）：准确率从 52.44% 提升到 64.55%，NLL 从 1.5224 降到 1.0560。5A 从 0/23 提升到 19/23。验证改善不能单独证明全部动作、擦弹或泛化能力。

下载目录为 `outputs/action_level/server_iql_reimu_youmu_20000`，最终 `pretrained.pt` 的本机与服务器 SHA256 均为 `735d0b311887127d75544ef9486f52641ef0332bebe967f196be6b892dd6f678`。6000 步本机文件保持不变；服务器也保留 `milestone_6000` 快照。完成后才自动接管实战，没有在本机训练。

实战回读确认双方角色为 1P 灵梦、CPU 妖梦；仍用最大概率合法动作选择，CPU 难度由游戏菜单决定，具体难度未读到。完整一场两小局结果 **2:0 获胜**。此前 6000 步对 CPU 妖梦的一场结果为 0:2；这不是同天气、随机种子锁定的对照实验，仅两次单场观察，不能作为稳定胜率结论。

本次 910 个语义请求中，901 成功、6 个合法请求未进入预期动作、3 个被实战状态打断，执行确认率 99.01%。成功包含 WAIT 和持续输入意图确认，不等于全部请求都发生 GameAction 转换。6 次未执行分别为 4A 四次、FLY_1 两次；4A 本次 0/4，需要继续定位，不能宣称执行器已经百分百可靠。

实机连续取消事件共 40 次，最长三条边。确认四次完整 `5A → 5AA → 5AAA → 5AAAA` 路径，以及一次 `5A → 5AA → 2B → 214B` 路径；其中一次 AAAA 路径为防御接触，不能把所有取消都当作命中连击。5A/5AA/5AAA/5AAAA 请求分别 27/8/4/4 次，全部执行成功。WAIT 占比由此前妖梦对局的 37.30% 降到 25.49%。站防、蹲防、空防都有选择，不能仅凭请求次数认定防御成功率。

平均策略推理 4.54 毫秒，P95 6.41 毫秒，最大 9.87 毫秒。7045 个有效战斗回读帧、7037 次 DLL 输入确认、零不可恢复帧缺口和旁路失联松键。我方擦弹状态 flag 为 1105 帧，只表明可擦弹状态，不证明有效躲避弹幕。对局结束后控制器已退出并释放按键，源模型 SHA256 未改变。

实战结果目录：`outputs/action_level/inference_iql_youmu_20000_20261011_153452`。`evaluation_report.json` 和 `match_history.jsonl` 保存结果；`live_events.jsonl` 保存真实取消路径；`transition_audit.jsonl` 保存逐请求回读与失败原因。只读监控端口 8769 已切换到该结果目录。

后续实战默认要求妖梦，角色不匹配则等待、接管后变化则拒绝继续输入。显式命令示例：

```powershell
& 'C:\ProgramData\Miniconda3\envs\yolo\python.exe' -X utf8 -B scripts/evaluate_action_iql.py --pid 25232 --checkpoint outputs/action_level/server_iql_reimu_youmu_20000/pretrained.pt --opponent-character 5 --matches 1 --seconds 300
```
