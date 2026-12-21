# 非卡牌 Action PPO：双窗口训练与监控

本版本模型输出 85 个稳定语义意图，使用 256 帧完整状态及弹幕历史，默认对战游戏 CPU，不启动神 AI。自博弈须显式使用 selfplay 入口。动作范围及限制见 [Universe](reimu_agent_action_universe.md)。

本机推荐直接执行根目录 `C:\FXTZ_AI\start_training.bat`：按目录发现或启动两个游戏，有检查点自动续训；加 `--new` 创建新实验。`stop_training.bat` 停止并保存，`monitor_training.bat` 查看当前实验。新实验建立后普通启动、停止和监控都跟随最新实验，无需手填 PID。设置文件为 `configs/local_action_training.json`，完整快捷说明见根目录 `训练启动说明.txt`。

## 实战事件流与取消链判据

监控首页新增独立的 SSE 事件流，每 100 ms 增量读取并推送新日志。决策、执行结果、GameAction 变化、扣血与链中断均保留游戏帧号；累计统计仍单独刷新。页面显示最近 100 条事件，服务保留 4096 条重连缓存，缓存溢出会明确提示。实时表示日志随产生而推送，不保证游戏到浏览器端到端延迟恒定为 100 ms。

- `env*/live_events.jsonl` 由新采样进程生成。旧进程仍可通过现有 `decisions.jsonl` / `transition_audit.jsonl` 推送每次决策和结果，页面明确显示缺少逐帧链追踪。
- 取消边必须是连续控制帧中，从源攻击直接进入当前请求的预期 GameAction；中立收招、落地后另起一招、缺帧、受击和意外转换均不能拼接成链。同 ID 的再发动保守不计取消。
- 攻击取消与高跳等移动取消分别统计。三招链至少需要两条连续确认的取消边。链期间扣血是观测值，可能来自之前留在场上的弹幕，不等于每一招均命中，也不宣称为真实连击。
- WAIT 显示最近最多 200 次决策比例、前后两个等长窗口趋势、策略平均 P(WAIT)，以及有合法攻击派生时选择 WAIT 的次数。合法候选来自 Resolver，不代表所有候选均已实机证明能执行。WAIT 比例不等于游戏待机帧比例。
- Gate 现在保护已送达且仍在游戏输入缓冲中的未完成请求；等待转换或缓冲过期后才开放下一决策，超时仍由 Executor 处理。取消合法性仍由 Resolver 决定。

只读检查已有日志：

```powershell
& C:\ProgramData\Miniconda3\envs\yolo\python.exe -X utf8 -B C:\FXTZ_AI\soku_ppo\scripts\analyze_action_chains.py --output C:\FXTZ_AI\soku_ppo\outputs\action_level\noncard_tcn256_cpu_first
```

生成 `combat_chain_analysis.json`。旧日志只覆盖请求执行期间，跨请求缺少帧证据时不拼接取消链，因此报告的最大链长是日志可确认的下限，不能证明其他链绝对没有发生。该统计与本次新增源码均不等于“模型已经学会稳定输出链”的验收。

**2026-10-06 已恢复 256 帧状态及弹幕输入；本版双窗口训练已完成 9 次更新。之后的推理优化已通过 128 条已保存观测的数值对比，并从第 9 次更新恢复实战采样。** 2026-10-05 的双窗口 CPU smoke 属于旧 GRU-only 网络，不能视为本版已验收。本版复用已部署的 InputDebug v2 和现有对象通道，不需要为观测扩展修改 DLL。以下命令使用新实验目录，保留旧 `noncard_cpu_first` 检查点；旧 56 维、旧 85 维 GRU-only 权重均不能直接续训到本版。

## 256 帧观测与弹幕

- 窗口覆盖当前帧及前 255 个游戏帧，按 60 FPS 约 4.27 秒。DecisionGate 关闭时仍记录；两窗口、两角色视角和回合相互隔离。
- 历史包含双方位置、速度、相对距离、朝向、血量、灵力、动作/阶段、硬直/取消状态、技能装备、天气、实际按键与方向持续时间。明确恢复 guarding 和 graze flag，继续排除卡牌。
- 每一帧保存双方各最近 3 个对象：相对位置/速度、朝向、动作及阶段、动作帧数、hitstop、hit_count、帧数据有效位、攻击框存在性。恢复旧版的对象选择范围，并加入全部已发布对象的数量及带攻击框对象数量；不是场上所有对象的无限列表，也没有永久对象身份追踪。
- 256 帧经过 TCN 编码，弹幕先经集合编码后随每帧状态进入 TCN；另外保留双方各 12 条动作事件的 GRU。Actor/Critic 共用一次编码。
- 收到批量帧时尽量补录中间真实帧；无法取得的帧使用无效槽，不复制旧帧。起始不足 256 帧和中途漏帧分开统计。缺失资源/调试数据保留未知/有效位，不使用未来数据填补。
- 轨迹共享不可变帧快照，仅当前微批次展开 256 帧，`microbatch_size=16` 累积到原 `minibatch_size=128` 后更新。

奖励仍是伤害与回合胜负。补回弹幕观测提供学习擦弹所需的感知信息，不代表已经训练出擦弹行为；实际速度与效果须在本版实测。

## 前置条件

两份游戏均为 1.10a，加载本版本 `bridge/InputDebugPublisher.*` 对应的 SokuDataBridge.dll。源码改动后必须另行编译、备份替换并重启两个游戏才能提供 v2；当前训练入口会检查，无法用旧 DLL 静默跳过受身/结界。

游戏 CPU 模式：两个窗口都进 VS COM，1P 灵梦，CPU 角色和难度不限，使用游戏菜单当前设置。程序不自动设置或验证难度，也不要求 Easy。

自博弈模式：两个窗口都进 VS PLAYER，双方灵梦。两个 1P 共享学习模型；2P 由本实验当前/历史策略控制，程序检查双方输入回执。

## 从零对战普通 CPU

```powershell
Set-Location C:\FXTZ_AI\soku_ppo
$py = 'C:\ProgramData\Miniconda3\envs\yolo\python.exe'
$gameRoots = @(
  'C:\Games\th123_env',
  'C:\Games\th123_env - 副本'
)
& $py .\scripts\run_action_ppo_two_cpu.py `
  --game-roots $gameRoots --launch-missing `
  --output .\outputs\action_level\noncard_tcn256_cpu_first
```

不传 `--resume`，从随机权重开始；没有 BC/IQL 初始化入口。游戏全部就绪后接管 1P，先采集两边完整对局并完成一次 PPO update，生成真实 `smoke_report.json` 后自动继续训练。

首次仅做最小实机验收时，在末尾加 `--smoke-only`，合格更新后退出；之后用本次保存的 checkpoint 续训。不要另外安排穷举取消图测试。

## 从零纯 PPO 自博弈

沿用上面的 `$py`、`$gameRoots`，游戏改为两个 VS PLAYER、双方灵梦：

```powershell
& $py .\scripts\run_action_ppo_selfplay.py `
  --game-roots $gameRoots --launch-missing `
  --output .\outputs\action_level\noncard_tcn256_selfplay_first
```

两种入口均可改用 `--pids <第一个PID> <第二个PID>` 绑定已运行实例，不再传 `--game-roots/--launch-missing`。上例的输出目录必须是新的实验目录；已有 `last.pt` 时从零入口拒绝覆盖。

## 停止、续训

训练终端 Ctrl+C、游戏 F10，或在对应输出目录创建 `STOP` 文件。程序释放输入并保存当前模型和优化器；异常退出以状态文件与已有检查点为准。

CPU 实验续训：

```powershell
$run = '.\outputs\action_level\noncard_tcn256_cpu_first'
if (Test-Path -LiteralPath "$run\STOP") { Remove-Item -LiteralPath "$run\STOP" }
& $py .\scripts\run_action_ppo_two_cpu.py `
  --game-roots $gameRoots --launch-missing `
  --output $run --resume "$run\last.pt"
```

自博弈续训使用 `run_action_ppo_selfplay.py` 和对应原目录。动作 ID、观测/模型合同及采样窗口数必须匹配。Graph 可在不改变动作 ID 的情况下修订；各版本按哈希保留。旧 Joint144、旧 56 维模型、旧 85 维 GRU-only、BC/IQL 权重不能直接加载到本版；从本版新实验生成 `last.pt` 后才使用以上续训命令。

续训允许修改 `ppo.epochs`、`learning_rate`、`clip`、`value_coef`、`entropy_coef`、`max_grad_norm`、`target_kl`、`minibatch_size`、`microbatch_size` 和 `rollout_decisions`；也允许调整对手、续局设置、线程数及 Graph。`seed`、`gamma`、`gae_lambda` 和奖励定义仍须一致。变更会打印到终端，并记录在 `resume_config_*.json` 及 `run_config.json` 的 `resume_changes` 中。模型权重、优化器动量、更新次数与 Torch RNG 从检查点恢复；学习率在恢复优化器后应用本次配置。

## 查看探索与失败

另开一个终端启动只读页面：

```powershell
Set-Location C:\FXTZ_AI\soku_ppo
& 'C:\ProgramData\Miniconda3\envs\yolo\python.exe' `
  .\scripts\monitor_action_ppo.py `
  --output .\outputs\action_level\noncard_tcn256_cpu_first --port 8767
```

浏览器访问 `http://127.0.0.1:8767`。该页面不启动或恢复训练。观察每个动作的请求数、合法候选及真实采样概率，重点筛选 `MASK_ALLOWED_BUT_NOT_EXECUTED`，展开按键、解析器、GameAction 回读。

每个窗口还显示历史有效帧/256、缺失与起始填充帧数、双方对象通道可读状态、入网对象数量和带攻击框对象数量。旧实验没有这些字段时显示未记录，不能据此认定旧模型具备本版输入。监控已占用 8767 时，先停止旧监控或为新实验选其他端口。

“执行器成功”包括保持/释放/防御意图的输入确认；“目标状态匹配”“实际新转换”和核验依据分开显示。相同 Action ID、解析器识别、按键回执都不能单独证明蓄满招式或追加段成功。

## 报告与限制

- `configs/reimu_noncard_manifest.json`：稳定 ID 与逐动作说明。
- `graph_<SHA256>.json`：本次使用的规则快照；日志另记录哈希。
- `env0/`、`env1/`：按窗口记录决策概率、Mask、执行审计。
- `status.json`、`training.jsonl`：当前状态、动作使用、熵、Mask 大小、失败和更新。
- `last_rollout.pt`、`last.pt`：动作级轨迹与模型/优化器。
- `smoke_report.json`：只有实际完整对局和 PPO update 完成才写入通过。

`scripts/smoke_action_ppo.py` 是离线最小检查入口，已同步动态维度、非法概率为零、缺恢复字段时保守屏蔽及 GAE/一次合成 update；本轮没有执行。离线报告不是实机成功率。

当前两个追加输入 `SKILL_FOLLOWUP_B/C` 仍为 UNKNOWN，默认屏蔽。其余新增意图虽然有输入实现，尚没有新版实机成功率；尤其蓄力起手/保持/释放的输入确认，不能替代每种技能真实蓄力结果的验证。

## 增量推理优化（2026-10-06）

对照旧版 `soku_iql/live/streaming_tcn.py`、`graph_tcn.py` 以及 PPO 的 `streaming_inference.py`，迁移逐层输入缓存、状态编码复用、NCT 连续工作区和 kernel=2 的两点卷积展开。Action PPO 的缺失帧仍受 mask 控制；决策末帧可能经 Executor 装饰，因此仅提交其之前的稳定帧，新增历史与当前帧合并为一次前向。

当前模型在 CPU 上推理，尚未迁移 GPU CUDA Graph、锁页传输和多环境 GPU 批处理。参数结构、256 帧窗口、弹幕输入和训练前向保持兼容，原 TCN256 检查点直接续训。各窗口/视角分别保存缓存；参数更新、权重加载、历史不再重叠时重建，缓存不写入模型检查点或策略池副本。

同一检查点和 128 条已保存观测，完整窗口平均 8.30 ms，增量路径平均 2.90 ms、P95 4.41 ms；logits/价值最大绝对差均小于 1e-6。另核对了缺帧、短窗口、新回合和权重变化后的重建。该数据是本机轨迹对比，实战耗时以监控为准，不能与不同负载下旧日志直接当作严格对照实验。程序为 `scripts/benchmark_action_tcn_cache.py`，报告在实验目录 `tcn_cache_benchmark.json`。
