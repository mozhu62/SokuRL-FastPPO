# 灵梦 AgentAction PPO

当前 Action PPO 为 85 个稳定 AgentAction、ActionMask、按真实帧数折扣和运行时转移审计。2026-10-06 已在源码恢复 256 帧完整状态及弹幕历史：TCN256 加双方各 12 条动作事件 GRU，继续排除符卡。本轮未编译或测试，旧版 smoke 不能代替新版验收。默认对战游戏自带 CPU，不启动神 AI：VS COM、1P 灵梦，CPU 难度与角色不限。

双窗口入口为 `scripts/run_action_ppo_two_cpu.py`；两个窗口共享一套 85 动作模型并在对局边界合并轨迹。请用新实验目录 `outputs/action_level/noncard_tcn256_cpu_first` 从零训练，旧 GRU-only 检查点保留但不能直接续训到新结构。启动命令及续训见 [当前训练说明](docs/noncard_action_training.md)。

探索监控：`python scripts/monitor_action_ppo.py --output outputs/action_level/noncard_tcn256_cpu_first --port 8767`，浏览器打开 `http://127.0.0.1:8767`。展示动作分布、PPO 更新、失败请求、历史有效帧及弹幕输入数量；打开监控不会启动训练。

旧按键实验代码与权重保留，旧单环境入口需显式添加 `--legacy-key-ppo`；以下内容均为历史说明，不是新 Agent56 的初始化或训练流程。

历史 `run_parallel.py` 的默认对手也已改为 CPU；只有显式 `--opponent external_ai` 或主动指定包含神 AI 模式的 `--launch-config` 才选择神 AI。该历史并行入口仍不是新的 Agent56 训练入口。

四环境间歇性停顿修订：共享槽传输、任意增量帧数 Graph 分段、跨环境合批、菜单确认状态机已接入。源码审阅完成，尚未实机验收，见 [推理与续局修订](docs/inference_and_restart_update.md)。

四环境中央推理现已接入 BC/IQL 增量 TCN、独立环境缓存与多形状 CUDA Graph。实现范围、后端日志及尚未执行的验收见 [中央增量推理](docs/central_streaming_inference.md)。

四环境共享 PPO 统一入口为 `scripts/run_parallel.py`。推荐传入四个游戏目录，入口会按 `th123.exe` 的完整路径反查 PID，并按目录参数顺序固定映射 `env0～env3`；添加 `--launch-missing` 可自动启动缺失实例。`--pids` 仅保留为排障入口。正常速度、普通 CPU 或外部神 AI 对战、按 PID 后台输入，四批轨迹合并后只更新一个模型。准备、续训和输出说明见 [四环境并行训练](docs/parallel_training.md)。下文单环境键盘控制的限制不适用于这个入口，单环境入口保持原有行为。

2026-09-06 训练工作台：新增本机浏览器六模块界面、Critic 同批前后诊断、模块冻结、独立固定批次实验与手动实战评估。默认 `--ui web`，原界面可用 `--ui tk`。首次需安装新增 Python 依赖并由使用者构建前端；启动方式、冻结规则与未执行的验收清单见 [工作台说明](docs/workbench.md)。不更换模型架构，不改当前奖励与高熵参数，不覆盖旧模型；以下历史说明中的默认界面/奖励数值请以运行配置为准。

2026-09-06 探索更新：新增10%合法动作均匀保底，采样温度2.0，熵系数0.03；原始/实际采样熵分开展示，战斗页显示全部59动作。保留当前模型续训，切换分布时备份源模型并递增策略版本。这次仅改Python，不需重编译已工作的PPO v3 DLL；具体配置、续训和日志见 [探索保底说明](docs/exploration.md)。未运行编译或测试。

2026-09-06 更新：59个萃香命令、逐招取消规则、资源条件、碰撞来源事件链和严格bootstrap校验已接入源码。**本次需要重建并替换PPO v3 DLL**；旧45动作Baseline续训时保留主干与旧输出，扩容新动作并备份原模型。见 [本次完整说明与边界](docs/suika_rules_and_sources.md)。下文旧版本的“无需重编译”“45动作”和初始化说明不适用于这次升级。

“奖励追踪”页可展开前后决策链，查看分项、GAE、逐步优化参与情况与概率变化，并导出CSV；新增伤害来源证据列和来源决策入口。来源目前是逐帧碰撞候选，不是覆盖全部伤害路径的结算Hook。按要求未编译、未运行测试。

当前网络已经重构为 `soku_ppo_baseline_v2`：MLP + 共享对象池化 + 单层 GRU + Actor/Critic。新网络的实时采样、循环 PPO 更新、保存续训和远程格式已完成代码接入；尚未进行实机训练验证。启动、保存位置和更新条件见 [新网络训练启动说明](docs/training_baseline_v2.md)，网络结构见 [Baseline v2 网络说明](docs/baseline_v2.md)。

当前直接按双方扣血计分：对手每扣 1 点 HP 奖励 0.02，己方每扣 1 点 HP 惩罚 0.01，两项独立调整，不区分体术、弹幕、削血或其他来源。旧体术归因模块已删除，其余奖惩均关闭。规则与启动方式见 [扣血奖惩说明](docs/damage_curriculum.md)。奖励版本为 9，需停止保存并重启；续训时显式指定新 YAML，加载受伤惩罚。模型文件名是 `last.pt`，不是 `last.p`。

下文保留旧训练流程说明；其中“保留 DQN 编码器/输出头”“旧模型无损迁移”和旧输出目录不适用于新网络。新网络默认仅继承可兼容的类别嵌入，Actor/Critic 与主干重新初始化，默认输出目录为 `outputs/cpu_reimu_baseline_v2`。未执行自动测试或实机联调。

这是与 `soku_ai` 并列的独立训练项目，使用已有 DQN 模型初始化策略，随后从游戏实时对战学习。原 DQfD 训练代码、离线数据和 `basemode1.pt` 均不修改。

本次提供源代码，按要求没有执行编译、测试或实机联调；不把源码交付等同于已验证可运行的 DLL。第一次使用必须由你构建并加载带 PPO 扩展的 DLL。

2026-09-05 的命令动作与输入调整仅涉及 Python 和配置；已经能使用 PPO 帧队列的游戏不需要为这次改动重新编译 DLL。请保存并停止旧 Python 进程后重启。新版默认写入 `outputs/cpu_reimu_commands_v3`，旧训练目录不删除。当前帧输入为 28 项数值和 5 项类别，包含双方 HP 与绝对坐标；Raw 按键历史已删除。由旧命令模型迁移时，保留同名输入权重、新增列零权重接入并重建优化器，保留其余权重和训练计数，必须使用新的输出目录。

当前完整输入见 [精简输入清单](docs/compact_inputs.md)，45种命令、执行参数、Mask边界及旧模型迁移见 [命令动作说明](docs/command_actions.md)。此前的参数和诊断说明见 [memory_v3 使用说明](docs/memory_v3.md)；旧输入和按键动作说明以这两份新清单为准。

## 当前范围与边界

- 支持 VS COM / PLAYING1：1P 萃香（角色 9），2P 游戏 CPU 灵梦（角色 0）。
- Windows 上读取 DLL 帧队列、进行本地推理、通过模拟键盘控制。
- PPO 可以在 Windows 本机训练，也可以把整批轨迹发送给 Linux 学习器。
- 保留 `basemode1.pt` 的编码器和归一化；用旧按键偏好初始化45种完整命令，不把它冒充已经学会的新技能策略。
- 回合识别、奖励分解、GAE/PPO、版本化采样、保存恢复、实战评估和桌面面板均有实现。
- 整场结束后默认连续点按 Z 进入下一场；检测到有效战斗帧后立即停止菜单输入。
- 没有直接注入游戏输入、逐帧锁步、冻结游戏、实战快进或自动修改 CPU 难度。这些都不是现有 DLL 暴露的能力。
- 不支持同一桌面多游戏实例并行控制，也不能同时运行旧实时 AI 和本 PPO 控制器。

## 1. 准备依赖

在已安装合适 PyTorch 的环境中，将终端切换到这个 README 所在的 `soku_ppo` 目录。然后执行：

```text
python -m pip install -r requirements.txt
```

此命令以可编辑方式使用旁边的 `soku_ai` 包；不会执行旧训练，也不要求复制那 81 份离线数据。Linux 学习器同样需要两个代码文件夹，但不需要游戏、DLL、REP 或原始 DQN 文件。

Windows 采样器使用 Python 自带 Tkinter。PyTorch 的 CUDA/ROCm 环境由你已有的环境提供；依赖文件不指定显卡后端。

建议保留相邻目录结构：

```text
项目根目录/
  soku_ai/
  soku_ppo/
  tools/soku-data-monitor/
  tools/SokuLib-dev/
```

## 2. 构建并加载 DLL（必须）

现有旧 DLL 只有最新帧单槽，不能替代 PPO 所需的队列。先关闭游戏，再在本目录执行：

```text
bridge\build.bat
```

脚本是 ASCII，失败会保留窗口。需要已有 Visual Studio C++ 工具链和 CMake，构建目标是 **Win32 DLL**；Python 本身可以是 64 位。

输出位置：

```text
bridge/build/monitor/Release/SokuDataBridge.dll
```

备份游戏当前加载的 `SokuDataBridge.dll`，再将新 DLL 复制到同一位置，沿用原有模组加载配置。只加载一份 SokuDataBridge，不要把新旧版本同时注册成两个模组。

PPO 扩展使用 `Local\SokuDataBridge.State.v3`，另发布按游戏进程 PID 命名的 `Local\SokuDataBridge.PPO.v2.<PID>`。v3 新增双方防御成功和擦弹计时字段；128 个槽覆盖后会计数并切断对应轨迹，不补造漏掉的帧。

旧监控工程的 PPO 构建选项默认关闭；本项目的构建入口会显式开启。另将 SokuLib 的默认位置改为相对路径，避免绑定机器盘符。

## 3. 第一次启动

检查 `configs/cpu_reimu.yaml`：

- `paths.source_checkpoint` 默认是 `../soku_ai/checkpoints/basemode1.pt`。
- `keyboard` 必须与游戏 **1P 档案**按键一致。默认移动为 W/A/S/D，体术为 J，小弹幕为 I，重弹幕为 L，DASH 为 K。
- `environment.cpu_difficulty_label` 改成实际游戏难度，例如 `Lunatic`。这只是记录标签；当前 DLL 不能读取或修改难度，仍需在游戏中设置。
- CPU 选灵梦，玩家选萃香，游戏模式是 VS COM，不能是 REP、练习或网络对战。

可选：先把 DQN 权重导出成独立 PPO 初始文件：

```text
python scripts/import_model.py
```

生成 `outputs/cpu_reimu_commands_v3/initial.pt`，已存在时拒绝覆盖。会迁移输入并迁移动作头，不保证与旧模型输出一致；不会运行训练或游戏。

启动面板（不需要事先运行导入命令）：

```text
python scripts/run.py
```

或者在已激活 Python 环境的终端执行 `launch.bat`。

操作顺序：

1. 启动已加载新版 DLL 的游戏，进入 VS COM 并准备双方角色。
2. 启动面板，查看是否发现游戏 PID 和帧队列。
3. 点击“开始 / 继续”，程序尝试聚焦游戏。
4. 在游戏中开始对战；确认角色和模式后，积累完整历史帧再发送策略动作。
5. 整场结束且策略更新完成后自动点按 Z 进入下一场。需要操作面板时先暂停，或直接按 F10。

“开始 / 继续”与原 DQN 面板相同，会在按钮回调线程中立即请求聚焦游戏。Windows 仍可能拒绝程序主动抢占前台；此时共享内存数据会继续显示，面板进入“等待游戏前台”，手动点击游戏窗口或按 Alt+Tab 即可。程序检测到游戏成为前台后，等待安全延迟再开始按键。若手动切换后仍无法发送输入，请让游戏和 Python 使用相同权限等级，例如不要一个用管理员权限、另一个不用。

点击面板会让游戏失去焦点，因此会自动暂停控制并松开按键。这不等于游戏本身被暂停。继续时不会把中断前后的样本拼接成连续轨迹。

仅命令行运行：

```text
python scripts/run.py --headless
```

无面板模式会在发现游戏后自动尝试聚焦一次。F10 只负责暂停；需要继续控制时可 Ctrl+C 保存，再用带面板的续训命令启动。

## 4. 保存、停止、继续

默认保存位置全部在本项目内：

```text
outputs/cpu_reimu_commands_v3/
  initial.pt                   可选的 DQN 迁移结果
  last.pt                      最新已提交的 PPO 续训状态
  snapshots/
    step_000001000_update_000000.pt
  best.pt                      达标的固定设置实战评估产生
  best.json                    最佳版本对应的评估结果
  metrics_history.json         跨启动保留的训练/评估可视化历史
  train_/<会话时间>/
    config_used.yaml
    events.jsonl
    tensorboard/
    rollouts/policy_000000.pt
  eval_/<会话时间>/evaluation.json
```

- 初始化训练器即保存 `last.pt`。
- 每 1000 个游戏交互决策步保存快照，每次 PPO 更新完成保存 `last.pt`；被完整性检查拒绝的样本不会进入 PPO，但仍属于已经发生的交互步。
- 点击“保存一个版本”、停止、关闭窗口、命令行 Ctrl+C 都会保存最后已提交状态。
- 至少积累 768 个有效决策步，并等待整场结算后更新；整批有效样本全部保留，不再删除前半场。学习器将轨迹留在 CPU，按小批次搬到训练设备；KL 提前停止可能使部分样本未参与本次梯度更新，面板单独报告实际覆盖率。
- 第一次更新仅拟合价值头；前两次更新冻结编码器。不是每收一帧就修改一次策略。
- “游戏帧”“有效采样步”“PPO 更新轮次”“内部小批次优化次数”不是同一个数。
- “暂停”可以在同一窗口继续；“停止”会结束本次运行，继续训练需要重新执行续训命令。

续训：

```text
python scripts/run.py --resume outputs/cpu_reimu_commands_v3/last.pt
```

输出目录已有 `last.pt` 时，无 `--resume` 的新训练会拒绝启动，避免覆盖。要开新实验，修改 YAML 的 `paths.output`。

续训时不提供 `--config`，训练参数与奖励参数沿用 checkpoint；本机键位始终从 `configs/cpu_reimu.yaml` 读取，避免旧 checkpoint 把已经修改的游戏键位覆盖掉。只有明确传入 `--config` 才使用整份配置覆盖 checkpoint 配置。

续训保留策略、价值头、优化器、采样/更新计数和随机数状态。CPU/GPU 采样设备不同则重新初始化该设备的动作采样 RNG。游戏现场和未提交 rollout 不恢复，从新的有效片段继续。关闭时仍在副本上执行的更新不会冒充已完成更新写入 checkpoint。

## 5. PPO 与奖励参数

重要默认参数：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `ppo.rollout_steps` | 768 | 每次更新前收集的有效决策数 |
| `ppo.limit_neutral_idle` | true | 只在实际可行动的中立待机超时后，禁止继续选动作0 |
| `ppo.neutral_idle_frames` | 30 | 连续中立待机阈值，60 FPS 时约 0.5 秒 |
| `ppo.filter_redundant_hitstop` | true | 停顿中段重复持键仅退出直接策略损失，不删除轨迹 |
| `ppo.hitstop_buffer_guard_frames` | 8 | 剩余停顿不超过此帧数时保留策略训练；不是已确认的游戏缓存时长 |
| `ppo.actor_lr` | 0.00005 | 策略头和记忆模块学习率 |
| `ppo.encoder_lr` | 0.000015 | 已有编码器及战斗特征分支学习率 |
| `ppo.critic_lr` | 0.0003 | 价值头学习率 |
| `ppo.epochs` | 3 | 同一新批次最多训练几轮；增加会延长更新，KL 超限仍提前停止 |
| `ppo.minibatch_size` | 256 | 单个优化小批次的样本上限，提高 GPU 利用率 |
| `ppo.clip_range` | 0.20 | PPO 概率比率裁剪范围 |
| `ppo.target_kl` | 0.03 | 策略变化过大时提前结束本次更新 |
| `ppo.entropy_coef` | 0.003 | 策略探索项系数；增大探索压力，不等于固定概率随机出招 |
| `ppo.reference_kl_coef` | 0.005 | 保持接近冻结基础策略的约束；按更新计数衰减至 0.0005 |
| `ppo.recurrent_sequence_length` | 64 | GRU截断反向传播的连续决策长度 |
| `ppo.recurrent_burn_in` | 16 | 额外前导上下文，只重建记忆，不重复计算损失 |
| `ppo.update_on_round_end` | false | 是否在达到阈值后的当前小局结束时立即更新 |
| `ppo.update_on_match_end` | true | 整场结算后才提交达到长度的轨迹 |
| `ppo.max_update_samples` | 已废弃 | 旧配置保留兼容，但不再截取最近样本 |
| `ppo.require_clean_rounds` | false | 允许中断前已经闭合的安全片段训练；中断点会切断 GAE |
| `ppo.gamma_per_frame` | 0.9995 | 每游戏帧的折扣率 |
| `ppo.gae_lambda` | 0.98 | 每决策点的 GAE 参数，提高延迟结果的直接回传权重 |
| `environment.action_repeat_frames` | 2 | 最短动作保持游戏帧数，不是锁步保证 |
| `environment.max_inference_lag_frames` | 6 | 发键前允许的队列领先帧数，超出则自动重算 |
| `actor.combat_hidden_dim` | 128 | 非线性战斗特征分支宽度；已训练分支不能直接改变宽度 |

奖励公式（非终局部分逐帧计算）：

```text
攻击键新按下 × -attack_attempt
- 角色真实攻击框出现并结束、且未命中也未压防 × melee_whiff
+ 攻击被防御事件 × attack_blocked
+ 自己成功防御事件 × guard_success
+ 实际命中事件 × hit_confirm
+ 造成伤害 × damage_dealt
- 受到伤害 × damage_taken
+ 连招第二击及以后 × combo_continue
+ 成功擦弹事件 × graze_success（当前协议无可靠事件，该项为零）
+ 通过去重与限频的估计擦弹接触 × graze_estimated
- 超过 no_damage_after_frames 未造成伤害的帧数 × no_damage_per_frame
+ 获胜时 win
- 失败时 loss
+ 可选位置塑形
```

默认进取档：攻击键新按下 -0.00025，这不是游戏已接受出招的证明。普通体术实际起手、出现过攻击框并自然结束，期间没有命中或压防且来源可信时扣 -0.05；受击打断、取消、终局、断帧或己方对象并存时不猜测空挥。攻击被防御 +0.02，自己成功防御 +0.02，新命中每段额外 +0.10，每点伤害 +0.0035、每点受伤 -0.002；连招从第二击开始每次增加 +0.075。擦弹状态仍进入观测，但不再当作成功擦弹发奖励。连续 180 帧没有伤害或压防后，每多一帧 -0.001；命中或压防清零。小局胜利 +1、失败 -1；双 KO 无胜负项。调整前后参数、生效方式和回退说明见 [进取档说明](docs/memory_v3.md#追加进取参数档)。

持续站桩现在使用条件动作遮罩，不新增扣分，也不全局删除动作0。无效决策过滤只针对完整停顿中段的重复持键，不泛化到所有受击或攻击动画。GUI 将轨迹样本、策略样本、过滤样本分列；详细边界与续训说明见 [站桩与重复决策](docs/memory_v3.md#追加持续站桩与重复停顿决策)。

位置塑形默认关闭：`approach`、`retreat`、`corner_hold` 为 0。受击/停顿期间不奖励被动接近；不把按后退直接当成防御成功。没有动作 0 屏蔽、强制攻击、隐式动作替换，也不继承 DQfD 的 PER 或动作 0 损失。

当前配置使用128维GRU策略记忆和45种完整命令。输入裁剪与动作空间改变都可能改变模型行为，不能保证与基础模型输出一致。采样保存隐藏状态，学习器在连续命令轨迹内部按时间展开。命令模型不使用旧按键教师的参考KL。训练时按概率探索，固定策略评估使用argmax。首次转换命令模型重建价值输出层、优化器和训练计数，保留编码器、GRU和策略隐藏层；旧按键权重仅用于新动作头初始化。

战术观测为36项：双方防御/擦弹8项、敌方几何威胁7项、攻击语义12项、受击/空中/两类无敌8项、决策经过时间1项。输入方向独热/指令进度/高度代理和双方移动模式已删除。取消标志只供动作Mask与决策窗口调度使用，不再拼入神经网络。完整字段见 [精简输入清单](docs/compact_inputs.md)。

PPO一次选择5A、jA、236B等完整输入，执行器按回读推进阶段；输入完成后在可取消/恢复窗口再决策，不机械等整招收完。奖励逐游戏帧累计，折扣使用实际命令时长。输入完成、普通招式启动、未绑定技能启动分别记录；没有声称掌握完整取消链，也不注入新的游戏控制接口。

站立防御对应“后退+垂直空+无按钮”，原始动作96；下蹲防御对应“后退+下+无按钮”，原始动作128。两者都保留在动作集合中，没有动作0保护或强制替换。面板会单独显示站防、下防和带方向DASH擦弹动作的概率，TensorBoard记录它们在训练批次中的实际占比。

保留独立飞行状态显示，但不再把移动模式喂给模型。连续非旋转攻击/受击框的估计擦弹奖励不变：`rewards.graze_estimated` 默认0.01，同一对象去重、全局间隔至少12帧；原生 `graze_success` 仍为零。具体条件和局限见 [估计擦弹说明](docs/memory_v3.md#追加飞行状态与估计擦弹)。

界面的“参数配置”允许暂停后修改 `ppo` / `rewards`。应用时丢弃未提交批次，写入当前会话的 `config_used.yaml`。奖励变化后先做一次价值头适配，不重置已学策略。其余配置需要停止后修改文件再启动。

普通 `--resume` 已会沿用面板保存的新参数。如果要明确指定一份参数文件，也可以这样写：

```text
python scripts/run.py --config outputs/cpu_reimu_commands_v3/train_/实际会话时间/config_used.yaml --resume outputs/cpu_reimu_commands_v3/last.pt
```

上面的“实际会话时间”需要替换为真实目录名；不要原样照抄。所有配置内的路径始终相对 `soku_ppo` 根目录解析，不相对 YAML 所在位置，也不相对终端当前目录。

## 6. 面板与 TensorBoard

- 实时战斗：双方 HP/位置/灵力/符卡数量、弹幕点和 DLL 原始判定框示意。
- 趋势：只用完整小局计算最近20局奖励、伤害差、胜率、每1000帧伤害效率；最近20局只负责观察长期趋势，不用于解释当前小局。
- 本局策略：实时显示当前动作空间（默认45命令）及分类分布、招式起手/命中/压防/确认空挥/伤害、正奖励、惩罚、净奖励、连击、防御、擦弹和事件时间线；小局结束后保留终局结果，下一小局开始时清零。
- TensorBoard 的 `moves/` 分类会按小局记录每种识别招式的起手、命中事件、压防、确认空挥和伤害，便于观察同一招式跨局是否改善。
- PPO健康：明确区分价值预热、编码器冻结和完整联合训练，显示 Epoch/Minibatch 百分比、耗时、预计剩余时间、策略/价值损失、KL 与解释方差。
- 所有页签均可纵向滚动，窗口会根据屏幕分辨率自动调整；窄屏下“动作分布”和“奖励/惩罚”自动改为上下排列。
- 数据质量：完整小局率、接受/拒绝样本、残缺原因、按键确认率、队列丢帧、快照年龄和原始录制丢帧。
- 原始数据：角色/对象明细、场景状态、队列编号及完整运行状态。

小局完整性用于判断胜率和战斗趋势是否可信，不再等同于“能否训练”。人工暂停、失焦或丢帧发生时，当前未闭合动作会拒绝，已经拥有下一状态价值的片段会保留，并在中断点设置 GAE 边界，暂停前后的体验不会串联。若确实需要整局严格模式，可把 `require_clean_rounds` 改成 `true`。`metrics_history.json` 会在同一个输出目录中跨启动保留图表；首次升级时会导入已有 `train_` / `eval_` 会话中的 `events.jsonl`。

快照年龄超过 `environment.max_snapshot_age_ms` 时属于可恢复的实时性抖动：程序只释放当前战斗按键、拒绝未闭合动作并切断该处 GAE，随后自动使用下一份新鲜快照继续，不暂停控制，也不把整局标记为残缺。“数据质量”页会分别累计推理前/后过期次数与历史最大快照年龄。只有连续超过 `stale_timeout_seconds` 完全收不到 DLL 帧，才会执行安全暂停并等待重新连接。

```text
tensorboard --logdir outputs/cpu_reimu_commands_v3 --port 6006
```

训练图表要等第一个有效 rollout 完成更新才出现；战斗趋势图只接收完整小局。价值预热更新不会写进“策略损失”和“策略 KL”曲线，避免误认为策略已经变化。`last.pt` 则无需等第一次更新。

## 7. 让 Linux 服务器训练

Windows 采样器依然在游戏旁边推理。只把整批轨迹和学习器状态发到 Linux，不逐帧通过网络请求动作。

服务器终端，切换到服务器上的 `soku_ppo` 目录。设置双方一致的长随机令牌（下面只是占位示例），然后启动：

```bash
export SOKU_PPO_TOKEN=replace-with-your-long-random-token
python scripts/learner_server.py --device cuda:0
```

默认只监听服务器回环地址。Windows 单独开一个终端建立 SSH 隧道，将用户和主机替换为真实值：

```text
ssh -N -L 8765:127.0.0.1:8765 user@server
```

Windows PowerShell 中设置相同令牌：

```powershell
$env:SOKU_PPO_TOKEN="replace-with-your-long-random-token"
```

Windows 配置中设置：

```yaml
learner:
  mode: remote
  device: auto
  url: http://127.0.0.1:8765
  token_env: SOKU_PPO_TOKEN
  timeout_seconds: 600
```

新训练按普通命令启动。如果从本机训练切换到远程续训，明确传入修改后的配置，覆盖 checkpoint 中旧的学习器设置：

```text
python scripts/run.py --config configs/cpu_reimu.yaml --resume outputs/cpu_reimu_commands_v3/last.pt
```

远端使用 `--device` 决定 GPU；Windows 的 `actor.device` 不受影响。

通信只反序列化 PyTorch `weights_only=True` 支持的张量和基础类型，校验策略/奖励版本、大小限制及访问令牌。不要把服务直接暴露到公网；默认方案使用 SSH 加密隧道。服务是单请求学习器，不需要服务器上的 checkpoint 绝对路径，结果回到 Windows 保存。网络失败不会提交半次更新，已有策略仍保留。

一台正常速度的游戏是产样瓶颈之一。两块显卡不会把单场游戏加速；首版学习器只用指定的一块 GPU。

## 8. 固定策略实战评估 / best.pt

停止训练后运行：

```text
python scripts/run.py --evaluate --resume outputs/cpu_reimu_commands_v3/last.pt
```

评估使用最大概率动作，不采样探索、不更新网络。固定游戏 CPU 难度、场地和双方卡组，默认收集 20 个完整小局；从中途接管、失焦或丢帧的小局不算有效评估小局。

满足以下条件才有资格生成/替换 `best.pt`：

- 收满配置要求的完整小局；
- 已填写 CPU 难度标签；
- 评估期间场地和双方初始卡组一致；
- 与已有最佳结果的设置指纹、要求小局数一致；
- 胜率更高，或胜率相同但平均伤害差更好。

不同设置不会互相覆盖“最佳”。这不是离线数据集划分，也不是根据训练 loss 选最好。当前难度只能靠标签与实际游戏设置人工对应，不能自动验证难度真假。

可评估导入的 `initial.pt`，作为你现有模型的基线。最佳 checkpoint 不自动回滚/替代正在训练的策略，避免隐藏策略切换。

## 9. 数据保存格式

每个提交批次默认保存一个 rollout 文件，包含：

- `observations` / `next_observations`：与源模型一致的张量字段。
- 动作压缩下标、log_prob、旧状态价值、逐帧折扣后的奖励、下一状态价值、持续游戏帧数。
- `terminated`：可信终局；`boundary`：GAE 不跨越的片段边界。
- `next_observation_valid`：终局无下一有效观测时为 false，填充张量不能当成真实状态。
- 原始动作 ID、帧队列起止编号、按键发送后的序号、输入回读首次匹配延迟、奖励分项。
- 批次对应策略版本与奖励配置哈希。

旧帧只在历史构建中顺序消费，动作只根据最新有效观测发送。控制侧沿用 DQN 的短缺帧历史补齐方式，训练侧则切断不连续轨迹。模拟键盘有实际延迟，动作可能持续多于配置的一帧；按真实持续帧数计算折扣和奖励。输入回读超时只丢弃该条训练样本并继续控制，不会把 AI 锁死或擅自替换动作。

完整原始帧（含符卡、全部采集对象及其完整字段）可设置 `recording.raw_frames: true`。模型已使用双方角色判定框和弹幕威胁摘要，但不会把原始帧的每一个字段原样塞入网络。默认关闭原始写盘，避免高容量写盘影响采样。启用后保存分块 `raw_XXXXXX.bin.gz`，具有独立有界写队列和丢弃计数；原始录制丢弃不等于训练帧队列丢帧。

导出一个原始分块：

```text
python scripts/read_raw.py outputs/cpu_reimu_commands_v3/train_/实际会话时间/raw_000000.bin.gz outputs/raw_preview.jsonl
```

二进制协议沿用 DLL 的字段上限：双方各最多采集 128 对象；旧模型分别使用最近 64 对象（以源 checkpoint 的配置为准）。原始计数、可用标记和截断上限必须一起解读，不能声称获得了无限数量对象。输入字段扩展成新模型需要另做 schema 迁移，首版不破坏已有模型维度。

## 10. 赛后自动续局

默认启用 `restart`。程序确认整场比分结束后，每隔 `interval_seconds` 点按一次菜单确认键 `Z`，每次保持 `hold_seconds`；检测到下一场有效战斗后立即释放确认键并停止续局操作。`max_presses` 和 `timeout_seconds` 负责避免异常界面下无限发送按键。

如果以后需要处理更复杂的结算菜单，可以填写 `restart.rules`，按精确的 `scene_id` 与 `match_state` 执行不同按键。只要 `rules` 非空，程序就优先使用精确规则模式。

## 常见状态

| 状态 | 检查项 |
|---|---|
| 等待 DLL / 没有 PPO 队列 | 游戏是否加载了本目录构建的新版 DLL，而非原来的 v2 单槽版 |
| 等待 CPU 灵梦 | 是否 VS COM、1P 萃香、2P 灵梦、非 REP |
| 按键未确认 | 1P 档案绑定、管理员权限是否一致、是否另一个控制器正在按键 |
| 历史不足 | 新回合初期在收集源模型所需历史，暂不发送新策略动作 |
| 状态积压 / 动作间隔过长 | 查看推理耗时；先关闭原始帧录制，排查 CPU 占用，不要直接无限放宽阈值 |
| 更新中但游戏仍在打 | 旧策略继续操作，该过渡段不加入下一批 PPO 训练 |
| 没有 best.pt | 尚未完成合格实战评估，或评估设置/完整小局数不满足条件 |

## 模块结构

`models` 负责迁移与策略/价值网络；`frame_stream` / `control` 负责采集和键盘；`runtime` 负责闭环调度；`rewards` 负责奖励与原始事件；`rollout` / `trainer` 负责 PPO；`metrics` 负责跨会话指标、移动平均和评估摘要；`remote` 负责可选远程学习；`checkpoint` / `telemetry` 负责保存与记录；`gui` 只负责显示和提交控制命令。

算法参考：[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)。
