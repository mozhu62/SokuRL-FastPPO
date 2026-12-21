# 并行 PPO 只读监控页

训练仍使用 `scripts/run_parallel.py`。另开一个 PowerShell 窗口启动监控：

```powershell
cd C:\FXTZ_AI\soku_ppo
conda activate yolo
python scripts\monitor_parallel.py --output outputs\reimu_youmu_external_ai_parallel2
```

打开 `http://127.0.0.1:8767/`。四环境时把 `--output` 换成四环境的输出目录。监控服务只绑定本机地址，只读取该输出目录；退出监控不会停止训练。静态页面不需要 Node 构建。

## 实时奖惩

页面上方新增“实时奖励 / 惩罚”，独立请求 `/api/rewards`，每次请求完成约250ms后再读取；后台标签页降到1秒。此间隔不是硬实时延迟保证，仍受日志写盘、磁盘和浏览器调度影响。训练汇总继续每2秒刷新，不用等小局结束才能看到奖励。

- 每环境最近事件卡：正负分、分项事件、敌我血量前后值、按键动作、本小局累计、事件年龄。
- 最近100条事件流水：按环境/奖励/惩罚筛选。正负项相抵为0的事件也显示；“包含惩罚”按分项判定，不只看总和。
- 入库结果区分 Actor/价值、仅价值/GAE、丢弃、无在途动作、尚无闭合记录。入库不等于已优化；悬停可看丢弃原因、区间折扣奖惩和输入回读。
- 暂停滚动只冻结页面，不暂停游戏/训练；恢复后显示最新记录，不保证保存暂停期间全部事件。
- 相同事件不会反复闪烁；停止/过期数据明确标记历史记录，不假装当前仍在加分扣分。

当前训练代码默认开启 `recording.live_reward_events: true`，即使使用 `--no-ppo-debug` 也会记录网页事件。`--ppo-debug` 额外启用终端打印、入库断言和完整审计，不是看网页的必要条件。希望关闭所有新增事件开销时，同时设置 `recording.live_reward_events: false` 并关闭 ppo_debug。

更新后要重启**监控进程**才能加载新接口；浏览器刷新以获取新页面。已经运行的**旧训练进程**不会热加载改动：若它此前开启了 `--ppo-debug`，新网页可直接读取其事件；否则需在安全停止并保存后重新启动训练，才能产生完整事件记录。不要为了更新网页强杀正在训练的进程。

```powershell
# 在原监控终端 Ctrl+C 后重新启动；不要在训练终端操作。
python scripts\monitor_parallel.py --output outputs\reimu_youmu_external_ai_parallel2

# 下次启动训练（仍使用原模型续训配置）：
python scripts\run_parallel.py --launch-config configs\parallel_external_ai_2.yaml
```

后端增量追踪 Worker `events.jsonl` 的字节偏移，保留完整JSON行再解析；内存只保留每环境160条近期奖励和512条决策结果。首次打开只读取尾部，长时间积压超过上限则跳到近期尾部并告警。它是实时近期窗口，不是全量统计账本，完整记录仍在原事件文件。

本次修改按要求未编译、未运行测试或实战验收；没有重启训练或替换DLL。

页面显示共享策略版本、更新次数、BC 热身计数、每个环境的进程与采样状态、5 秒窗口的发送频率和关键耗时、回读异常、本次 Worker 会话小局的伤害与错防事件，以及本次共享会话的 Critic/Actor 更新指标。中央模式显示包含排队和通信的往返 P95；独立模式显示模型前向 P95，两者口径不同。诊断或主进程状态超过 15 秒没有刷新时显示过期，不把旧会话记录当成实时结果。

训练主进程每 5 秒原子更新 `parallel_status.json`，Worker 原有的 `live_diagnostics.jsonl` 和 `metrics_history.json` 以及学习器原有的 `updates.jsonl` 仍是指标来源。状态快照写盘失败不会中断训练，网页会显示数据过期。监控进程不读取显卡模型、不加载 `last.pt`，不会增加训练热路径的 GPU 负载。新的状态快照只会由重启后的训练进程生成；旧会话不能补出当时的主进程状态。
