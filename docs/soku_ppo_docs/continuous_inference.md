# 中央主动扫描的连续推理

本次只进行源码修改和静态阅读，未编译、未运行测试、未实战验证。不得将此前请求式推理基准视为本版本验收结果。

## 新旧区别

`--inference-schedule fixed` 的并行 Worker 现在使用 `ContinuousInferenceProxy`：

1. 独立采集线程读取游戏；Worker 顺序处理观测时即发布到各自共享观测环，不等待动作结果，也不从 `_decide()` 提交请求。
2. 中央按统一节拍扫描四路观测环，读取各自尚未消费的连续帧段。每帧只推进一次 TCN；没有新帧的环境不参加该批次，不重复推进缓存。
3. 中央结果写入独立的最新结果槽，随后即可继续计算。未被消费的旧结果允许覆盖，不产生动作或 PPO 样本。
4. Worker 消费结果时原子复制 logits、value、策略历史和元数据，使用其对应的观测/掩码/朝向上下文。复制后中央覆盖不会改变已记录的训练输入。

每个观测环容量等于模型上下文长度。中央落后超过容量时使用完整真实窗口重新播种，而不是跳帧沿用旧缓存。Worker 本地上下文缓存有界；结果对应上下文已淘汰则直接拒绝。输入发布与结果消费仍共用短临界区，但不以对方处理完成作为推进条件。

`--inference-schedule dynamic` 保留之前请求式异步入口；原同步基准脚本保持兼容，不覆盖此次连续路径。

## 生命周期与轨迹

- 校验环境、PID/回合/帧、策略版本、历史代次与结果序号。
- 跨回合重置代次；暂停/切轨迹丢弃旧决策结果。
- 等待新结果期间仍累计旧动作奖励，只有实际发出动作才建立 Pending，仍靠游戏输入回读判断执行。
- 提交批次前关闭该侧发布，旧计算结果即使稍后返回也不能跨代次被采用；等待更新期间的历史重置不能重新开启发布。
- 新策略提交后再恢复发布、建立新历史。模型结构、奖励及折扣不变。

## 启动与观察

先停止旧训练进程，然后使用原四目录配置和四局游戏：

```powershell
cd C:\FXTZ_AI\soku_ppo
conda activate yolo
python scripts\run_parallel.py --resume outputs\reimu_youmu_external_ai_parallel4\last.pt --inference-schedule fixed --inference-hz 60
```

无需编译或替换 DLL。有效推理后应显示 `backend=central_continuous_batch`、`mode=continuous_fixed`。

新增 `连续 env...`：

- `published`：累计发布观测数。
- `results`：Worker 累计领取且通过上下文校验的结果数，不等于实际动作数。
- `computed_hz`：该环境在诊断间隔内中央完成推理的频率。
- `overwritten`：尚未消费便被新结果覆盖的次数，包含暂停/预热期间的结果。
- `result_age_p95`：中央标记计算完成到 Worker 消费的延迟。

`send_hz` 仍是实际动作发送频率；`batch_avg` 是所消费结果的平均批大小。四路同时正常战斗时比较 computed_hz 和 send_hz，结合 CUDA、RTT、观测构建及缓冲积压判断瓶颈。不能仅凭配置了 60 Hz 宣称已实现四路实时。
