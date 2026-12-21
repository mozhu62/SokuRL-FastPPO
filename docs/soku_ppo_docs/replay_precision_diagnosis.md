# 策略48回放等价性报错定位

2026-09-26，原错误：`连续帧与逐窗口回放不等价：logits 最大差值=0.00304508`。

## 原始证据

只读加载同一组文件，确认两个 policy_version 均为48：

- `outputs/reimu_youmu_external_ai_parallel2/last.pt`
- `outputs/reimu_youmu_external_ai_parallel2/parallel/20260926-121815-482330/rollouts/policy_000048.pt`

环境：RTX 3050 Laptop，PyTorch 2.13.0+cu132；默认 cuDNN TF32=true，matmul TF32=false。批次13908条决策，按原函数抽取32条校验决策；原始历史窗口与决策末帧校验通过。

| 不改变权重/输入，仅改变计算后端 | 连续段与逐窗口 logits 最大差值 | 原阈值是否通过 |
|---|---:|---|
| CUDA 默认 TF32 卷积 | 0.0030450821 | 否，精确复现报错 |
| CUDA 严格 FP32 | 0.0000076294 | 是 |
| CPU FP32 | 0.0000019073 | 是 |

关键原因：同一因果 TCN 的连续段与逐窗口路径，卷积张量形状不同；当前 TF32 后端数值误差触发了原始 logits 等价性断言。这次不是已发现的历史错位、环境串位或 PPO Clip 错误。不能仅凭误差数值猜原因，是上述对照将其定位到后端精度。

TCN 的实际感受野为 `1 + 1 + 2*(1+2+4+8+16+32+64) = 256`，LayerNorm只沿单帧通道，无Dropout或BatchNorm。参考：[PyTorch 数值精度说明](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html)。

## 针对性修改

- `segment_replay.py::check_replay`：正常精度校验仍先运行；只有CUDA的logits等价性校验失败时，额外复核严格FP32两条路径。
- `replay_precision.py::strict_replay_precision`：精度设置仅在复核范围内改变，finally恢复原值；新旧PyTorch精度API分别处理，不混用。
- 不改原 `atol=2e-3 / rtol=2e-4`，严格FP32仍不等价就拒绝更新。
- 新增快速路径对严格FP32的**全部合法动作 log_prob**核对，仍以0.005为上限；不是只看到FP32通过就无条件接受快速结果。
- 保留原实际训练路径与实战保存 log_prob 的0.005检查，以及原PPO KL保护。
- 不改正常minibatch精度、Worker推理精度、模型结构、损失或超参数。

## 修改后的只读回放结果

同一份失败轨迹、同一权重、同一32条抽查：

- 严格FP32两路径logits差值：0.0000076294。
- 快速与严格FP32全部合法动作log_prob最大差值：0.00181437。
- 快速路径对保存采样log_prob最大差值：0.0010085106。
- 校验通过；精度设置恢复为原来的 `conv='tf32', matmul='none'`。

没有执行训练优化，没有保存或修改检查点，没有运行整套单元测试、编译DLL或重新启动游戏。这里只证明该失败批次的原抽查能够通过修正后的校验，不代表已验证后续所有批次或整场训练。
