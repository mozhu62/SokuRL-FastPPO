# 飞翔控制 v3 与服务器 BC 重训

2026-10-11，按用户确认：先重训 BC，修正 PPO 共用控制；不启动在线 PPO，不处理卡牌，不在本机训练，不编译 DLL，不新增实机或单元测试。

## 原因与原生依据

旧执行器的飞行不是固定时长宏：方向+D 会持续保留，直到被后续输入替换。问题是 WAIT 也保留 D，旧离线标签没有 KEEP_FLY/STOP_FLY，而且停止 Mask 错误地要求普通攻击 cancellable。

灵梦 1.10a update 的只读反汇编见 [native_reimu_flight.asm](../research/native_reimu_flight.asm)。动作 214 进入 0x493560；0x493953 检查实际 D（Player+0x768）以及 gpShort[3]（Player+0x7D6）>10，或灵力耗尽，随后进入结束阶段；0x497AEB 最终 setAction(9)。该停止分支没有检查攻击 cancellable。动作子阶段 5/6 已经属于结束动画。gpShort 已在现有 InputDebug 发布，不需要重新构建 DLL。

计数器门槛不是固定飞行时长，也不是可以全局替代实时动作回读的 Wiki 帧数。可以提前松 D，但游戏仍会等待自身启动/结束阶段；执行器只按实际回读确认完成。

## 共用控制模块

- `action_level/flight_control.py`：飞行开始、有效阶段、停止等待与持续输入上下文。
- `runtime_rules.py` / `resolver.py`：STOP_FLY 不要求 cancellable；提前松 D 标为可提交但等待原生退出；结束阶段不再提供飞行保持/转向。飞行中的 WAIT 不可选择。
- `gate.py`：复用上述 Mask；停止事务发出松 D 后等待实际退出，不能被另一条命令覆盖。
- `executor.py`：KEEP_FLY 维持已确认方向+D，并核验输入回执和有效飞行状态；STOP_FLY 立即发中立松键，只在输入回执与实际进入 9 后成功。落地/受击等替代停止过程记为中断。失败后不继续保留 D。120 帧是异常确认超时，不是飞行持续时间。

BC 推理、单窗口 PPO、双窗口 PPO 均使用这些模块，不另做 PPO 专属按键宏。原图的其他边与原始实测配置保留，没有把本次修改升级成新的实机 VERIFIED 证据。带 Executor 指纹的历史配置仍需匹配原实现，不能伪造新指纹绕过核验。

## 离线监督与观测

`offline_flight.py` / `offline_labels.py` 新增 `flight_control_v3`：

- 开始飞行保留原动作进入标签。
- 同动作 214 内的方向变化也生成 FLY_direction；不再仅按 GameAction ID 变化提取动作。
- 同方向按 D 产生 KEEP_FLY；每四个保持帧取一个标签，避免重复保持帧淹没其他操作。这只是离线取样，运行时可每个合法窗口重新选择。
- 从实际 D 按住到松开，且之后持续无按钮、灵力未耗尽、未受伤，并连续进入空中中立 9，才生成 STOP_FLY。落地、受击、耗尽、攻击取消不冒充主动停止。

`state[t]` 的当前按键及飞行意图只用 `input[t-1]` 和更早输入恢复；待预测的 `input[t]` 与未来动作只用于标签，不进入 256 帧 TCN。无法恢复的原 AgentAction 请求、实时取消标志、锁定和缓存仍然缺失，不能宣称离线恢复了全部实时合法性。

网络层、256 帧历史、弹幕编码、12 次动作事件 GRU 和 85 个输出维度不变。检查点新增 `control_semantics=reimu_flight_control_v3`，防止旧飞行标签的权重静默冒充新版模型；旧 BC/IQL/PPO 实验保留。

## 重训与验证记录

配置：[offline_reimu_bc_flight_server.yaml](../configs/offline_reimu_bc_flight_server.yaml)。独立服务器目录 `/mnt/fastdata1/rltest/SOKU_ACTION_BC_FLIGHT_V3`，输出 `outputs/reimu_youmu_bc_flight_v3_20000`。从随机参数开始，目标 20000 次 Adam 更新，学习率 0.0001，batch=32，Critic 冻结，纯无权重交叉熵，无奖励/Q/V/优势权重。

原灵梦对妖梦数据及固定 5440/310 划分只读复用。训练批次四分之一单独覆盖停止、保持、转向，其余普通操作；这是采样分布调整，需与 v2 比较时注明。验证按自然标签分布，另对三类飞翔控制取最多 64 个唯一标签，报告覆盖量、召回、Top5 和 NLL，并报告非飞行准确率。分类验证不等于实战验收。

```bash
cd /mnt/fastdata1/rltest/SOKU_ACTION_BC_FLIGHT_V3
PYTHONPATH=$PWD:/mnt/fastdata1/rltest/SOKU_AI_IQL \
 /home/aiewi/anaconda3/envs/tianyu/bin/python -u -B \
 -m soku_ppo.action_ppo.offline_bc_train \
 --config configs/offline_reimu_bc_flight_server.yaml
```

训练完成后的独立验证使用 `offline_bc_evaluate --output <输出目录>`；结果记录在 `training_summary.json` / `fresh_validation.json`。此次不自动启动游戏实战或在线 PPO。

## 数据管线优化与续训

缓存改为逐帧紧凑数组，按 12 GiB 数组预算、最多 1024 个分片限制；不保存展开后的重叠历史。取批次时使用 NumPy 批量索引完整 256 帧，原回合边界、padding、12 次事件历史、弹幕与观测数值沿用原转换。四个独立进程只做回放转换，提前准备未来两个回放池，避开单个 Python 数据线程的转换停顿。

批次预取深度为四，后台批量构建、锁页内存及独立 CUDA stream 上传，使用 event 和 record_stream 保证训练前数据就绪及显存生命周期。验证前暂停批次采样；验证结束后从同一逻辑步数重建预取队列，不跳过未消费的批次。

已有 BC 检查点只允许修改缓存、进程/预取与 CPU 线程等性能参数，继续恢复模型、Adam 动量和 RNG。训练损失、batch=32、学习率、随机种子、回放池切换与标签次序不变。续训前配置存档，修改记录在 `resume_audit.jsonl`。保留旧最佳模型，即使其缓存配置与最终模型不同，独立验证仍以相同训练语义和 Graph 核对。

训练日志新增 `data_wait_seconds`、`data_sample_seconds`、`batch_build_seconds`、`pin_memory_seconds`、`h2d_submit_seconds`、缓存命中/缺失与内存用量、含等待及验证的窗口更新率与有效监督样本吞吐。`context_frame_slots` 只表示输入上下文槽位，不能当作独立监督样本数。

此次性能续训从实际保存的 10184 步恢复。优化前的 2000 次更新窗口为 7.51 次/秒、240 个监督样本/秒；优化后截至 14280 步的 4100 次更新窗口为 30.55 次/秒、977 个监督样本/秒，约提高 4.07 倍。两者都取正常训练日志并计入验证与保存，优化后排除重启初始化。切换回放附近的更新耗时中位数从 0.97 秒降到 0.026 秒。原始对比记录为输出目录的 `performance_before.json` 与 `performance_after.json`，没有另跑性能测试。
