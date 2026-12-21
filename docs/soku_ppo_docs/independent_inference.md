# 双环境独立推理

`configs/parallel_external_ai_2.yaml` 默认使用 `inference_mode: independent`。

- 两个 `ppo-env-*` 进程分别绑定一个游戏 PID，各自加载完整 ActorCritic、流式 TCN/CUDA Graph、历史缓存及独立随机数状态。
- 每个 Worker 直接处理本环境采集到的真实帧并前向推理，不启动 `ppo-gpu-inference`，不使用中央推理共享槽、结果邮箱或跨环境 batch。
- 使用单环境 `IndependentInference`，复用 BC/IQL 的流式 TCN 算法及中央路径的编码/输出头 Graph；一次补处理多帧历史仍属于同一个环境，不是跨环境组 batch。架构、Joint144、奖励、BC 热身和采样分布不变。
- 首局双方保持禁用输出，两个 Worker 的真实历史满窗推理均成功后统一放行。
- 两路轨迹仍交给同一个学习器。打完等待更新、新版本校验、权重分发和赛后续局沿用原流程；每个 Worker 加载新权重、清空历史并复用自己的 Graph。
- 任何 Worker 出错，仍停止整组控制，仅保存最后已提交策略，不关闭游戏。

## 启动

先在旧训练终端按 Ctrl+C，等待退出和保存，再启动新进程；运行中的进程不会自动切换推理模式。

从已有双环境模型续训：

```powershell
cd C:\FXTZ_AI\soku_ppo
conda activate yolo
python scripts\run_parallel.py --launch-config configs\parallel_external_ai_2.yaml --resume outputs\reimu_youmu_external_ai_parallel2\last.pt
```

若双环境输出目录尚无模型，省略 `--resume`，使用 YAML 中的四环境检查点初始化双环境实验。已有双环境输出时必须显式续训自己的 `last.pt`，禁止覆盖。

启动日志应显示两个不同的 `worker_pid`、各自游戏 PID、`inference_mode=independent` 和 `device=cuda:0`。状态行 `backend=independent_* batch=1` 表示单环境推理；不应出现中央推理初始化或 `central_*` 后端。

诊断保留关键链路的墙钟耗时、发送频率及输入回读分类。各项均使用最近 5 秒窗口，GPU 分段计时已移除；详见下方 E 版说明。

两份模型仍共享同一块 GPU 的算力与显存，进程独立不保证性能翻倍或稳定 60 Hz。本次未编译、未运行测试，需通过实际双环境对战确认性能、回读、更新及续局。

如需对照旧路径，可在同一命令后增加 `--inference-mode central`。`inference_schedule` 和 `inference_hz` 只调度中央服务；独立模式没有中央节拍。

## E 版：3050 双独立进程精简路径

- 保留两个独立 CUDA 模型、完整编码/TCN/输出头 Graph、Joint144、奖励和真实帧历史，不强行开启 FP16 或 TF32。
- 输入按 float32/int64/bool 合并为三块锁页内存传输；结果及新增历史编码仍一次回传。
- CPU 历史改为连续环形缓冲，避免每个决策拼接 255 个小 Tensor。返回的 PPO memory 是独立快照，不会被后续环形覆盖。
- 独立 Worker 更新时原位复制同结构权重，复用参数地址和 Graph，清空真实帧缓存；不重复创建第二份模型/Graph。不改变中央学习器或优化器。
- 实战分布复用归一化及熵计算，保留有限值、合法动作遮罩和分布配置校验。训练前向仍走原分布构造；CPU 随机序列与旧 CUDA 序列不同。
- 每个 Worker 的 PyTorch 算子内线程由配置保持 1，算子间线程固定 1，减少两个采样进程的 CPU 竞争。
- 发送后真实观测检查、输入回读、超时安全、F10/Ctrl+C、共享模型更新与赛后续局不删。

### 精简诊断

已移除独立分段 GPU 事件模块 `inference_profile.py` 和旧通用微计时模块 `performance_timing.py`；必要的决策计时合并到 `live_diagnostics.py`。去掉休眠、锁、JSON、flush、展示等细碎打点，以及多行 GPU/调度诊断。

启动标记为 `optimization=E`。每个环境每 5 秒只输出一行关键摘要：

- 稳态前向、CPU 采样、整个决策、观测到发送、匹配回读领取的 P95。
- 本次报告间隔内的发送 Hz、确认次数、无发送后观测和不匹配次数增量。
- 耗时统一覆盖最近 5 秒；没有近期样本显示 `-`。完整 JSON 额外保留预热、帧批处理、积压等待、样本数、P50/最大值和安全计数。

`live_diagnostics.jsonl` 路径不变，格式版本为 3。没有 GPU 分段计时，不要再把旧的 `CUDA_p95` 与当前墙钟前向耗时直接比较。观测到发送依赖游戏毫秒时间戳，回读时间是 Worker 领取时刻，不冒充游戏精确执行时刻。

中央推理代码仍被四环境配置和基准入口引用，因此保留，但双环境独立入口不会运行它们。未删除检查点、训练轨迹、事件日志、奖励模块或游戏文件。

本次删除的模块及旧 Worker 源码已备份至：

`C:\Users\<user>\AppData\Local\Temp\soku-ppo-cleanup-20260925-210604`

本次仅静态检查，未编译、未运行测试。优化幅度和双环境实时性仍需实战日志确认。

## IQL 融合推理迁移（2026-10-03）

独立 Worker 现在默认开启 `actor.fused_single_frame: true`。CUDA Graph 启用且已有完整真实历史、
本次恰好新增一个连续帧时，状态编码、TCN、物体编码、融合、Actor/Critic 输出和结果打包均在一次
Graph 回放中完成。固定单帧输入视图直接填写锁页缓冲，仍按 float32/int64/bool 三种类型上传。
结果保留 logits、价值和新增 228D 编码，沿用一次回传、CPU 采样和 CPU 历史环形缓冲。

迁移按模块组织：

| 模块 | 变化 |
| --- | --- |
| `fused_actor_graph.py` | 适配 IQL 单帧融合 Graph，增加 PPO 价值输出及训练历史编码；与分段路径共用 TCN 固定缓存 |
| `independent_buffers.py` | 新增单帧固定视图；通用合并缓冲也支持中央多环境批次 |
| `independent_graph.py` | 捕获整窗初始化 Graph，增加 6/7 帧直接回放，并预先保存分段长度列表 |
| `independent_inference.py` | 稳态单帧直接走融合路径，避免扫描整窗和重新构造字段布局；新增单行 CPU 历史直写 |
| `streaming_inference.py` | 单环境入口共用编码/输出头、缓冲、整窗及单帧融合模块；保留原输出设备和采样 RNG |
| `batched_tcn.py` / `batched_inference.py` | 中央模式增加整窗初始化及 6/7 帧 Graph，输入按类型合并、结果与历史一次回传 |

分段与融合输出会被下次回放覆盖，因此保存在历史中的状态编码和末帧时序特征持有独立副本。
多帧积压按真实帧数顺序推进，不补虚构帧；断帧、换回合和权重更新后重新播种。
整窗 Graph 每次先清空各层历史；中央模式仅回写实际参与批次的环境行。
独立 Worker 原位更新参数后继续使用原 Graph，不把上一版本的历史带入新策略。

PPO 继续使用 IEEE FP32。没有迁移 IQL 专用于 AMP 的权重半精度预转换及双时间点矩阵乘法，
也没有修改网络结构、checkpoint 参数布局、奖励、动作遮罩或采样/训练概率一致性校验。
CPU 或 `tcn_cuda_graph: false` 使用普通流式路径。额外 Graph 在初始化时捕获，会增加启动时间与显存占用；
游戏逐帧控制时不捕获 Graph，也不进行即时编译。

重启 Python 推理进程后生效，无需重新训练或编译 DLL。启动行新增 `fused_single_frame=True/False`，
独立路径后端可显示 `independent_full_fused_single_frame_graph` 或
`independent_full_window_seed_graph`；中央整窗路径为 `central_window_seed_graph`。

对照关闭单帧融合：在并行启动命令末尾增加 `--no-fused-single-frame`，或在启动 YAML 设置
`fused_single_frame: false`；普通训练配置使用 `actor.fused_single_frame: false`。
关闭融合仍保留编码/输出头和分段 Graph。该开关只控制独立和单环境入口，中央模式继续使用跨环境批量路径。

本次按要求未编译、未运行测试、未启动游戏或性能基准。仅审阅源码和调用关系，实际耗时、显存及
采样/训练数值一致性仍须在实机运行后确认；不宣称达到 IQL 的实测速度。
