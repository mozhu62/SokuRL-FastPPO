# 四个普通对战环境，共享一个 PPO 模型

双环境入口现默认使用两个独立推理进程，配置及启动方式见 [双环境独立推理](independent_inference.md)。下文中央推理部分仅适用于 `inference_mode: central`。

## 交付范围

`scripts/run_parallel.py` 是统一启动入口：它按四个游戏目录中 `th123.exe` 的完整路径反查 PID，启动四个独立采样进程和一个中央学习器。游戏维持正常速度与渲染，不做无渲染或快进。默认 `--opponent cpu`；`--opponent external_ai` 使用 VS PLAYER / PLAYING1 和四份固定 PID/2P 神 AI，构建与启动见 [external_ai.md](external_ai.md)。

## 目录映射

推荐使用 `--game-roots`，四个目录的参数顺序就是稳定的 `env0～env3` 顺序。每个目录可直接包含 `th123.exe`，也可采用整合包的 `th123/th123.exe` 结构。入口不依赖窗口标题、窗口顺序或 PID 大小。

只绑定已经启动的四个游戏：

```powershell
python scripts/run_parallel.py --game-roots "目录0" "目录1" "目录2" "目录3" <其余训练参数>
```

自动启动尚未运行的目录实例并绑定：

```powershell
python scripts/run_parallel.py --game-roots "目录0" "目录1" "目录2" "目录3" --launch-missing <其余训练参数>
```

启动前会拒绝以下情况：目录重复、目录没有唯一的游戏程序、同一目录已经运行多个游戏实例、进程解析超时。解析结果保存在训练输出目录的 `game_instances.json`，包含环境编号、目录、程序完整路径、PID、进程启动时间以及是否由本次入口启动。

`--pids PID0 PID1 PID2 PID3` 仍可用于排障，但不会提供目录归属校验。

## 配置化启动

本机四目录、神 AI、BC 初始模型和设备参数集中保存在 `configs/parallel_external_ai.yaml`。使用默认配置时，启动命令简化为：

```powershell
conda run -n yolo python scripts/run_parallel.py
```

另一个启动配置可通过 `--launch-config 路径` 选择。配置文件提供默认值，任何显式命令行参数都具有更高优先级。例如从已有检查点续训：

```powershell
conda run -n yolo python scripts/run_parallel.py --resume outputs/reimu_youmu_external_ai_parallel4/last.pt
```

启动编排配置和训练算法配置相互独立：前者负责目录、进程、神 AI 与设备，后者由 `training_config` 指向，负责模型、奖励和 PPO 超参数。

## 首局就绪与统一放行

统一入口启动游戏后会循环执行战斗前检查，不再因为游戏仍在主菜单或选人界面而立即退出。人工准备阶段不设总超时，终端只在状态变化时打印未就绪原因；可使用 `Ctrl+C` 主动取消等待。

四局全部进入正确模式和角色组合后，启动器先加载模型；随后神 AI 以禁用输出状态完成固定 PID/2P 握手，四个 PPO Worker 也以禁用输出状态完成模型推理和输入桥初始化。八个控制端全部就绪后统一放行，放行前双方方向和按键均保持清零。

## 四环境动态批量推理

四个采样 Worker 不再各自创建 CUDA 上下文。中央推理进程在 `actor.device` 上只加载一份模型，并为 `env0～env3` 分别维护互不共享的 TCN 历史。Worker仍逐帧提交真实观测；中央进程最多等待 `actor.dynamic_batch_wait_ms`，把已经到达的1～4个请求组成动态batch，不强制等待慢环境。

每次PPO更新后，中央推理进程先确认加载新权重，四个Worker随后才接收同一策略版本。状态行中的 `backend=central_dynamic_batch` 用于确认该路径。

本次为源码实现，未编译、未运行测试、未进行四实例实机联调。尤其是后台游戏是否持续推进、输入源在模组加载顺序下是否被后续模组覆盖、赛后确认能否正确续局，仍需实机验收。不能把源码接入等同于已经成功跑起四局训练。

## 一次性准备

1. 停止原来的单环境 PPO/其他控制 1P 的程序。四局不要启用外部神 AI。
2. 关闭四个游戏后，由使用者执行 `bridge\build.bat`，得到 `bridge/build/monitor/Release/SokuDataBridge.dll`。
3. 备份四份游戏各自正在加载的旧 DLL，再替换为这次构建的新 DLL。沿用现有模组注册，不重复加载。
4. 启动四份游戏，各自进入普通 CPU 对战。初次选角色、选难度仍需手动完成；保持窗口模式，不最小化。
5. 确认四个窗口在后台也继续对战。使用 PowerShell 查询 PID：

```powershell
Get-Process th123 | Select-Object Id, Path
```

旧版 DLL 虽然有 PPO 帧队列，但没有 `PPOControl.v1.<PID>` 后台输入通道，启动器会明确拒绝，不能只更新 Python 后直接四开。

## 启动

在 `C:\FXTZ_AI\soku_ppo` 目录运行。以下四个 PID 为示例，必须替换为实际游戏 PID：

```powershell
python scripts/run_parallel.py --pids 1111 2222 3333 4444 --config configs/cpu_reimu.yaml --output outputs/cpu_reimu_parallel4 --steps-per-env 512 --actor-device cpu --actor-threads 1 --learner-device cuda:0
```

从现有同架构 PPO 模型继续训练，但写入新的并行实验目录：

```powershell
python scripts/run_parallel.py --pids 1111 2222 3333 4444 --resume outputs/cpu_reimu_high_entropy_v1/last.pt --output outputs/cpu_reimu_parallel4 --learner-device cuda:0
```

再次续训并行模型：

```powershell
python scripts/run_parallel.py --pids 1111 2222 3333 4444 --resume outputs/cpu_reimu_parallel4/last.pt --output outputs/cpu_reimu_parallel4 --learner-device cuda:0
```

续训未指定 `--config` 时，奖励、网络等配置取自模型。`--steps-per-env`、`--actor-threads`、`--output` 仍使用命令行默认值；需要其他值请显式传入。不会擅自更改奖励系数、学习率或训练轮数。

- 默认每环境收集至少 512 条有效决策，合并约 2048 条更新一次。单位不是游戏帧；完整回合采样选项可能使批次超过此值。
- 初始建议 CPU 推理每进程 1 个 PyTorch 线程，单张 GPU 更新。第二张卡不是必需，也没有实现双卡 DDP。
- 沿用 `learner.mode: remote` 时，四局在 Windows 运行，汇总后的整批轨迹交给现有服务器学习器；`--learner-device` 不会覆盖远程服务自身的设备配置。
- 第一版入口是命令行，不启动四个旧网页工作台，也不提供并行期间的独立环境热改参数。
- `F10` 停止整组控制；`Ctrl+C` 停止训练并保存已提交模型。停止后游戏本身可能继续对战，不会自动关闭游戏。

## 模块和数据隔离

| 模块 | 职责 |
| --- | --- |
| `bridge/PpoControl.*` | 每游戏 PID 独立的输入命令通道、1P 输入源接管、心跳松键、赛后确认 |
| `soku_ppo/bridge_control.py` | 后台控制接口、按 PID 的独占锁、F10 停止 |
| `soku_ppo/frame_stream.py` | 显式指定 PID 时绕过全局发现槽，校验每帧 PID |
| `soku_ppo/parallel_worker.py` | 复用 Runtime 的奖励、宏动作、回合识别与回读确认；独立 GRU、RNG 和日志 |
| `soku_ppo/parallel_rollout.py` | 检查采样协议和策略版本；环境边界截断 GAE/GRU，不把截断伪装成终局 |
| `soku_ppo/parallel.py` | 汇总四批、执行一次 PPO 更新、保存模型、向四个 Worker 发布新权重、监控故障 |

四环境不是四个独立优化器。只有中央学习器保存 `last.pt` 和优化器状态；Worker 中的模型仅用于推理。

已交批的环境在等待期间继续按旧策略正常对战，但这段体验不进入下一版本训练。切换权重时丢弃未闭合动作、切断轨迹并重置循环状态；不把等待期间的奖励拼接到新策略。启用完整干净回合限制时，换策略所在小局被标记为不完整，等待下一完整小局。

后台 DLL 只写 1P 输入源，不写角色的输入回读字段。共享内存回执表示命令已被桥接处理，真正的训练样本仍必须通过原有逐帧输入回读和时序校验。游戏不消费动作或后台停帧时，不会靠伪造回读继续训练。

## 输出与故障处理

```text
outputs/cpu_reimu_parallel4/
  last.pt                         # 唯一的共享模型及优化器
  snapshots/                      # 中央模型快照
  parallel/<时间>/updates.jsonl   # 每次联合更新指标
  parallel/<时间>/rollouts/       # 按配置保存的四环境合并轨迹
  parallel/<时间>/reward_traces/  # 学习器返回的逐步诊断
  workers/env_0/train_/...         # 独立对局日志和 TensorBoard
  workers/env_1/train_/...
  workers/env_2/train_/...
  workers/env_3/train_/...
```

任一环境暂停、失联、输入无有效采样、采样进程退出或学习失败，停止整组训练并保留最后已提交模型，不退化成隐式三环境，也不自动重启或关闭用户的游戏。默认无有效样本超时为 180 秒，可用 `--timeout` 调整。四环境同步采样会受最慢环境影响，不保证四倍吞吐。

PID 在游戏重启后变化，需重新查询并重新启动并行训练。进程重启后保留模型/优化器，但从新轨迹和新循环状态开始，不恢复中途对局。

## 待执行的实机验收（本次未执行）

- 非前台窗口的帧号持续增长，四路 `game_pid` 与参数一致。
- 四个游戏分别出现有效输入回读和 `steps` 增长，没有串键或角色错绑。
- 第一次四批合并后只产生一次策略版本递增，四路随后确认相同版本。
- 正常结束一场后能通过游戏内部 A 确认进入下一场，不跳到选人或退出。
- F10、Ctrl+C、退出一局分别触发整组停止；游戏恢复逻辑帧后，超时输入不残留。
- 从共享 `last.pt` 重启，优化器和版本延续，四路历史/GRU 从新片段开始。
