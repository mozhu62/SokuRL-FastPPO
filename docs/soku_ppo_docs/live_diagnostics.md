# 对战间歇性停顿诊断

重新启动训练进程即可启用。每个 Worker 每 5 秒输出一行诊断，并在自己的 `train_/时间戳/live_diagnostics.jsonl` 追加记录。无需重建 DLL。本次仅做源码审阅，未运行测试或实战采样。

终端中的 sent、ack、stale、lag 是本次会话累计次数；send_hz 是最近一个统计周期每秒发送的动作数量。ack 表示游戏角色输入回读匹配，不表示招式成功或命中。中立动作也可能得到 ack，因此还需看文件中的 sent_nonzero 与 sent_neutral。

文件包含：

共享槽修订后，实时张量不再经过队列序列化，`tensor_queue_bytes` 和 `response_tensor_queue_bytes` 应为 0；设备与共享内存复制仍存在。`tcn_segments` 记录实际 TCN 分段合批，`restart` 记录续局阶段及桥接回执。详见 [修订说明](inference_and_restart_update.md)。

- runtime.counts：等待控制、等待观测、等待历史、等待更新、推理返回、推理前后观测过期、落后帧数丢弃、发送失败、发送成功、回读确认，以及按原因分类的轨迹中断。
- runtime.latest：最近发送动作、期望输入、发送前观测到的实际输入和决策帧。发送前输入不是该动作执行证据；readback_confirmed 才统计发送之后的匹配。
- inference.counts：请求、响应、超时、连续帧中断、历史重置、各推理后端使用次数。
- inference.metrics：打包、排队及合批、解包、中央计算区间、CPU 回传等待、完整往返耗时，以及请求/响应字节数、批大小和新增帧数。每项保留最近 512 次的均值、P95、最大值和最新值。
- interval_counts：最近周期的计数增量；初次记录没有完整周期，interval_s 和 sent_per_second 为 null。

CUDA_stream_ms 是 CUDA Event 测得的流时间区间，包含期间可能的 GPU 空闲/主机提交间隔，并非各 kernel 耗时之和。compute_wall_ms 包含状态编码、TCN、输出头和 CPU 回传；d2h_wait_ms 包含等待先前 GPU 工作完成。以上阶段有包含关系，不能直接全部相加。CPU 路径不生成 CUDA 指标，终端默认的 0 不表示测到了零耗时。

排查时观察连续多个周期：

1. roundtrip_ms 高、queue_and_batch_ms 高：重点检查中央排队及 IPC；compute_wall_ms 高则进一步看 CUDA_stream_ms、批大小及 window_seed 的频率。
2. stale:推理后 或 discard_lag 不断增长，sent 增长缓慢：结果在动作发送之前被延迟保护丢弃。
3. history_resets、frame_discontinuities、wait_history 不断增长：连续历史被反复打断。
4. sent_nonzero 持续增长但 readback_confirmed 很少：检查输入执行及回读；同时查看 cut_pending_unconfirmed，避免遗漏被中途切断的动作。
5. sent_neutral 占比高且回读正常：继续检查模型动作分布和观测内容，不能单凭站立判断是吞吐问题。

不同环境的日志包含 env_id、PID、策略版本和请求编号，便于按时间对照。计时已加入热路径，会产生少量额外开销；诊断数据不调整动作、延迟阈值或奖励。
