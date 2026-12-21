# Agent56 双窗口从零训练：对战游戏自带 CPU

> 历史 56 维版本说明。当前入口已升级为非卡牌动作版本，请使用 [新版训练说明](noncard_action_training.md)；旧检查点不能直接加载，以下旧命令不再代表当前模型合同。

旧 `scripts/run_parallel.py` 已能同时使用两个游戏窗口，但属于旧按键级 PPO。新版语义动作 Agent56 使用 `scripts/run_action_ppo_two_cpu.py`：两个游戏实例共用一个随机初始化的 56 动作策略和一个优化器，各自独立回读、控制 1P、审计执行结果；各窗口的轨迹在对局边界合并更新。此入口只接受游戏自带 CPU，不启动神 AI。

在 PowerShell 中，从项目目录启动。以下两个游戏目录均已存在；脚本会复用正在运行的实例，并只启动缺少的实例：

```powershell
Set-Location C:\FXTZ_AI\soku_ppo
$py = 'C:\ProgramData\Miniconda3\envs\yolo\python.exe'
& $py .\scripts\run_action_ppo_two_cpu.py `
  --game-roots 'C:\Games\th123_env' 'C:\Games\th123_env - 副本' `
  --launch-missing `
  --output .\outputs\action_level\ppo56_cpu_two_first
```

然后在**两个**游戏窗口分别进入 `VS COM`，选 `1P 灵梦`。CPU 角色和难度不限，使用游戏菜单当前设置。程序只读等待两边都进入战斗，再接管两边的 1P。难度无法从现有 DLL 自动设置或确认，因此 `status.json` 记录 `requested=null, verified=false`，不要求 Easy。

从零训练时不传 `--resume` 或任何 `--init-from`。新入口不加载旧 Joint144、BC、IQL 权重。两边都完成完整对局、汇总轨迹并成功更新一次后，写入 `smoke_report.json`，随后继续训练。输出目录中的 `status.json`、`training.jsonl`、`last.pt`、`last_rollout.pt` 和 `env0/`、`env1/` 审计分别反映训练及两个窗口的结果。旧目录有 `last.pt` 时，新的从零命令会拒绝覆盖。

停止可在训练终端按 `Ctrl+C`、按 `F10`，或在输出目录创建 `STOP` 文件。续训前若使用了 `STOP`，先移除它，再执行：

```powershell
Set-Location C:\FXTZ_AI\soku_ppo
$py = 'C:\ProgramData\Miniconda3\envs\yolo\python.exe'
& $py .\scripts\run_action_ppo_two_cpu.py `
  --game-roots 'C:\Games\th123_env' 'C:\Games\th123_env - 副本' `
  --launch-missing `
  --output .\outputs\action_level\ppo56_cpu_two_first `
  --resume .\outputs\action_level\ppo56_cpu_two_first\last.pt
```

也可用 `--pids PID_0 PID_1` 绑定两个已经启动的游戏进程，此时无需 `--game-roots` 和 `--launch-missing`。`--smoke-only` 在第一次合格更新后退出；`--max-updates N` 在累计更新到 N 次后退出。

## 探索与执行可视化

只读界面单独启动，不恢复训练：

```powershell
Set-Location C:\FXTZ_AI\soku_ppo
& 'C:\ProgramData\Miniconda3\envs\yolo\python.exe' .\scripts\monitor_action_ppo.py --output .\outputs\action_level\ppo56_cpu_two_first --port 8767
```

浏览器打开 http://127.0.0.1:8767 。界面每两秒读取最新日志，显示 56 个动作的累计频次、覆盖数量、成功率、失败/超时/中断、失败原因排行，以及逐请求的按键、指令解析、预期与实际 GameAction。可按窗口、动作和结果筛选；统计覆盖整个实验目录，列表只在每窗口最近 2,000 条记录内筛选，最多展示 200 条。

新增 decisions.jsonl 从下一次训练开始保存每次采样时的真实 Mask、56 维策略概率、选中动作、熵和价值预测。旧审计日志不能还原当时完整策略概率，界面明确显示未记录，不用动作频次代替策略概率。

停止后的 initialization_audit.json 将保存的权重与相同种子重新构造的初始模型逐项比较，并核对优化器状态。2026-10-05 本次停止时：种子 20261005、9 组参数完全相同、优化器状态 0 项、更新次数 0。程序此前是在合法 Mask 下进行随机策略探索采样，尚未发生 PPO 梯度更新。检查点修改后，界面将把这份核对标记为旧结果，不沿用为当前证明。

本次按项目要求未编译、未运行测试或实机训练。旧双窗口按键级 PPO 的验收不等于新 Agent56 双窗口入口已验收；首轮请以两个窗口的 `status.json`、各自审计和真实 `smoke_report.json` 为准。

2026-10-05 启动阻塞修复：两个运行实例实际回读均为 mode=2、submode=1、scene=5、matchState=2、inBattle=1。旧 Python 等待条件与 DLL 的 VS COM 条件都只允许 submode=0，导致训练一直等待，未调用模型。源码已将 CPU 本地子模式统一为 0/1，仍排除录像子模式 2；等待日志增加 submode、match_state 和 waiting_reason。允许从 CPU 结算接管自动续局，并新增 1P DLL 消费回执检查，避免写入按键后没有实际消费却继续静默采样。回执与状态帧非原子同步，仅连续两秒未收到成功回执才报错，避免回合切换的瞬时 status=0 误报。

经用户明确授权，本次已重新编译并替换两个游戏目录的 DLL，重启两局；已确认两边有 DLL 接收回执与实际动作转换，例如 623B→560、214C→521、214B→520。该证据验证输入已恢复，不能代替整场 PPO 更新验收或全部招式成功率。旧 DLL 与摘要清单保存在 outputs/dll_backups/20261005_200033_v33co0/；新 DLL SHA256 为 3CFEB5014C4C550BBDD0A4C343F8B3A640CF540B9D09C8FD30532B2F286AF7CA。

双窗口续局的前台锁已补上进程内互斥。旧多进程 PPO 依靠 Windows 命名互斥锁串行化；Agent56 在同一线程轮询两局，而 Windows Mutex 允许拥有者线程递归获取，因此两个实例会同时自认为拥有前台，反复切换焦点并重置按键前的等待时间。新增非递归进程内锁后，一个实例必须等当前实例进入下一局或主动让出重试机会，才能申请前台；原命名锁仍负责不同进程之间的互斥。监控页的窗口状态新增续局阶段、Z 实际发送次数、焦点切换次数，便于区分等待焦点、等待按键和等待场景变化。此修改只涉及 Python，无需重新编译或重启游戏。
