# Worker 实战计时入口

计时已直接接入原训练入口，无需额外参数、不更换 DLL。只增加观测计时，不改变模型、奖励、动作阈值或推理调度。未运行编译/测试或启动实战。

先 Ctrl+C 停止旧训练，保留两个目标游戏。已有两环境检查点时运行：

```powershell
cd C:\FXTZ_AI\soku_ppo
conda activate yolo
python scripts\run_parallel.py --launch-config configs\parallel_external_ai_2.yaml --resume outputs\reimu_youmu_external_ai_parallel2\last.pt
```

进入正常对战后采集至少 60 秒，将同一环境连续三组 `Worker计时`、`统计计时`、`领取计时`、`写盘计时` 以及原诊断行一起保留。日志同时自动落在该环境本次 `train_/<时间>/live_diagnostics.jsonl`，`timing_schema=1`。

计时采用 perf_counter 墙钟，包含调度抢占，不代表纯 CPU 指令执行时间；不调用 CUDA 同步。每项最多保留 512 条分位数样本，JSONL 另存累计 total/total_n，可用相邻快照差计算区间调用量和耗时。预热、暂停和更新阶段与正常对战应分开分析。

- 主循环间隔：相邻循环开始的间距；休眠是 Event.wait 实际耗时，不是配置的请求时长。
- 帧批处理包含每帧处理；每帧处理包含观测构建、奖励、发布及部分事件日志。
- 决策总计包含领取、采样、轨迹结算、动作发送及统计；提前返回也计时。
- 动作统计包含状态发布，状态发布包含 deepcopy；事件总计包含锁、JSON、write、flush。
- 结果槽内等待：写入结果时间戳至 Worker 取得共享锁；中央发布时间戳紧邻锁释放，存在少量记账开销。
- 中央发布与中央取锁、Worker 取锁与复制分开记录。结果复制为 CPU 侧历史和输出复制。

这些指标有嵌套关系、不同采样频率和不同窗口，不能把各项 P95 相加。flush 只代表 Python 文件缓冲刷新，并不等同磁盘 fsync。每 5 秒输出一次摘要，不逐帧写计时日志；计时本身仍有少量开销。
