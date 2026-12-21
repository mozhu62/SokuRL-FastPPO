# 四环境 PPO＋神 AI 桥接

已完成本机 Win32 Release 编译及专项自动化测试，**未进行游戏联调**。使用新版神 AI 和 DLL，旧 exe 不可使用。详见 [编译测试报告](build_test_report.md)。窗口消失的原始原因尚未通过实机验证；不能承诺此改造已解决所有崩溃问题。

## 架构与安全边界

- 四个正常速度、有渲染的游戏；每局独立 PPO Worker 控制 1P，独立神 AI 进程控制 2P，一个中央 PPO 学习器。
- 默认萃香（9）对灵梦（0），脚本 `script/00_reimu_main.ai`。实机确认本地双人战为 **VS PLAYER / PLAYING2**（枚举值 3/1）；神 AI 只接受这一组合，不能选 VS COM、REP 或联机。
- AI 固定 `--pid` 和 `--player 2`，按 PID＋玩家互斥。游戏退出后不寻找其他窗口，不自动换边。身份校验包括 1.10a 窗口类、DLL 协议版本、PID 和游戏创建时间；DLL 加载时另有 PE 内存布局检查。
- 桥接程序禁用自动找游戏、系统键盘、抢前台、远程激活和 F9～F12。F10 由 Python 管理入口处理，停止整组。
- AI 保留 Lua 决策、相对朝向、按帧延迟队列；方向、A/B/C/D、AB 切卡、BC 符卡转为逻辑状态，写独立 2P 输入源。场景切换清空队列，菜单不发送 2P 操作。
- DLL 1P/2P 各自维护持键计数；一秒无有效心跳松键。游戏完全停帧时 DLL 无法执行松键，恢复逻辑帧后先拒绝过期命令。AI 逻辑失联后不恢复旧动作。
- `applied_sequence` 只是 DLL 处理回执；`actual_input` 是角色上一游戏帧的真实输入回读，不是发送命令的镜像。它也不保证某个招式已成功发动。

## 1. 构建（由使用者后续执行）

需要 Visual Studio C++ Win32 工具链、Windows SDK、CMake 3.20+ 和 Boost 1.74+ 头文件。文件路径操作已改为 C++17 标准库，无需构建 Boost filesystem/system 二进制库。上游 Lua 5.1.4 已保留，不使用系统 Lua 5.4。详细依赖见 `tools/th123-ai/BRIDGE_UPSTREAM.md`。

本机 Boost 1.83 已从官方归档下载到工作区。可用以下命令重建：

```bat
C:\FXTZ_AI\tools\th123-ai\build_bridge.bat C:\FXTZ_AI\tools\boost_1_83_0
C:\FXTZ_AI\soku_ppo\bridge\build.bat
```

产物：

- `C:\FXTZ_AI\tools\th123-ai\build-bridge\Release\th123_ai_bridge.exe`
- `C:\FXTZ_AI\soku_ppo\bridge\build\monitor\Release\SokuDataBridge.dll`

关闭四个游戏，备份并替换各自加载的 DLL。不要覆盖桌面原神 AI 程序。Python 训练依赖仍按项目 requirements 安装；单局准备/验证入口只使用 Python 标准库，不导入 PyYAML、PyTorch。

## 2. 先验证单局

先停止原神 AI 和其他控制器；旧程序无法遵守新增互斥锁，不能与桥接版同时运行。手动选择 VS PLAYER、1P 萃香 / 2P 灵梦并进入战斗。四个游戏都需保持后台正常运行，不最小化。

在 `C:\FXTZ_AI\soku_ppo` 的 PowerShell 中执行（PID 换成实际值）：

```powershell
Get-Process th123 | Select-Object Id, Path
python scripts/prepare_external_ai.py --source "C:\Games\th123_env\th123ai" --ai-exe "C:\FXTZ_AI\tools\th123-ai\build-bridge\Release\th123_ai_bridge.exe" --pids 25340 --launch
```

去掉 `--launch` 仅准备副本。入口不改标题、不启动游戏。F10 / Ctrl+C 只停止它启动的 AI；游戏继续存在。

隔离目录 `outputs/external_ai/<时间>/`：

- `manifest.json`：游戏/AI PID、脚本与程序 SHA256、脚本目录摘要、握手状态。
- `env_0/ai.log`：神 AI 标准输出和错误。
- `health.jsonl`：心跳、发送/接收身份、命令回执和 2P 实际输入。

`actual_input` 顺序：横向、纵向、A、B、C、D、切卡、符卡。正负轴与持键帧数来自游戏，不是布尔操作码。采样日志每 0.5 秒记录快照，不能保证捕获每个单帧按键；完整逐帧证据仍应查看游戏帧流/Worker 日志。握手成功仅代表通信绑定成功，不代表输入已通过实机验收。

## 3. 四环境训练

四局均进入上述本地 VS PLAYER 对战后执行：

```powershell
python scripts/run_parallel.py --pids 1111 2222 3333 4444 --opponent external_ai --ai-exe "C:\FXTZ_AI\tools\th123-ai\build-bridge\Release\th123_ai_bridge.exe" --ai-source "C:\Games\th123_env\th123ai" --ai-script script/00_reimu_main.ai --resume outputs/cpu_reimu_parallel4/last.pt --output outputs/reimu_ai_parallel4 --steps-per-env 512 --actor-device cpu --actor-threads 1 --learner-device cuda:0
```

没有 PPO 检查点时，改用 `--config configs/cpu_reimu.yaml`，省略 `--resume`。CPU 入口仍默认有效：`--opponent cpu`，游戏选 VS COM；不需要 AI 参数。

四份 AI 全部完成目标 PID 的 DLL 握手后才创建 Worker。各自使用独立工作目录；四路轨迹合并后只更新一个策略，环境边界切断 GAE，每个 Worker 独立 GRU/RNG。网络架构、奖励、学习率保持已有配置。

`--resume` 保留模型与优化器；CPU→神 AI 或对手摘要改变时，下一次更新仅做 Critic 预热，随后恢复原预设。使用 `--init-from` 仍是原有的结构迁移语义，不保留优化器。远程学习器必须同步本次训练代码，否则预热验证会拒绝提交更新。

再次续训使用 `--resume outputs/reimu_ai_parallel4/last.pt --output outputs/reimu_ai_parallel4`，仍须明确 `--opponent external_ai` 及 AI 参数（默认对手始终是 CPU）。重查当前 PID；所有轨迹/循环状态从新片段开始。模型中的 `opponent` 保存来源摘要，运行 PID 则保存在本次会话 manifest 中。

## 故障处理与验收清单

任一 AI 退出、心跳失联、模式变化、Worker 停止或 F10 / Ctrl+C：整组停止，丢弃未提交批次/更新，只保存最后已提交模型；仅清理本次子进程，不关闭游戏。强制结束 AI 后靠 DLL 一秒超时松键。若操作系统拒绝终止子进程，会打印其 PID，需要手动检查。

验收必须依次执行，当前均未执行：

1. 单局验证固定 PID/2P，方向、攻击、切卡、符卡均有真实回读，窗口不消失。
2. 四局分别施加不同动作，验证无串键、换边、前台争抢；同时验证 1P 后台输入。
3. 验证场景切换、回合结束、PPO 自动确认续局、AI/游戏退出、F10、Ctrl+C，以及后台停帧恢复不重放旧输入。
4. 确认四路合并只更新一个策略，四 Worker 接收同一版本，GAE/GRU 不跨环境。
5. 续训恢复模型和优化器，重新绑定四组游戏/AI，换对手只进行一次新增 Critic 预热。

本实现不提供自动选择角色/开始游戏、不运行无渲染游戏、不做双 GPU DDP，也不自动安装 DLL。完整包模组加载顺序对输入源的影响仍需实机验收。
