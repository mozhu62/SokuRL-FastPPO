# 四环境中央增量推理

本次移植的是 BC/IQL 实战的增量 TCN 和 CUDA Graph 路径，不改变模型参数结构、奖励、动作空间或 PPO 学习器。源码已接入；尚未编译、运行测试或进行 RTX 3050 实机性能验收。

## 模块与数据流

- `batched_tcn.py`：复用 IQL 的 `StreamingTCN`、`BatchCacheTCN`，按环境 ID 保存每层卷积输入缓存。动态批次先装入各环境缓存，完成后独立写回，不用批次行号充当环境身份。
- `batched_inference.py`：单 GPU 模型接收四个 Worker 的共享槽请求；状态编码合批，物体编码只处理最新帧。TCN 按共同真实帧段合批，策略头和价值头再次合批。
- `parallel_worker.py`：各 Worker 保留独立游戏帧、采样状态和轨迹；批次提交后停止旧策略请求，收到新版本后重新建立历史。
- `parallel.py`：等待模型加载与 Graph 捕获完成，再启动 Worker；每个 Worker 满窗口真实试推理成功后才报告就绪。

## 与 BC 对齐的行为

初次使用完整真实连续窗口播种缓存；之后按时间顺序推进所有收到的新帧，只对最新帧输出一次决策。没有新帧时不重复推进缓存。帧号断开、回合变化、历史积压超过窗口或者换权重时重置缓存。返回的 `memory_before` 是最新决策之前的状态历史，仍供 PPO 训练重算使用。

CUDA 启用 `actor.tcn_cuda_graph` 时，在初始化阶段预捕获批大小 1～4、帧数 1/2/3/4/8/18 的 TCN Graph。任意增量帧数拆成已有形状顺序推进，不丢帧、不填造历史。状态编码、策略头和物体编码也已接入独立 Graph。完整窗口首次播种保持 eager。共享传输与续局修订见 [修订说明](inference_and_restart_update.md)。

`actor.amp` 默认关闭；开启时仅 TCN 使用 FP16 autocast，捕获与增量回退精度一致。加载新权重使用原参数存储的原地复制，Graph 不引用另一个模型；同时清空各环境历史重新播种。

## 日志与验收边界

实际后端标识为 `central_window_seed`、`central_segment_graph` 或关闭 Graph 时的 `central_incremental_batch`。`batch` 表示策略头批大小，`tcn_segments` 记录 TCN 每段真实批次。动态 batch 不意味着必须等齐四个环境。

初始化错误会报告给主进程；初始化不再受固定 30 秒限制。单次推理请求仍保留 30 秒故障检测，超时会停止控制，而不是容许使用过期动作。未承诺四环境达到 60 FPS；后续需验证单环境对齐、缓存隔离、换权重、显存峰值与四路端到端延迟。
