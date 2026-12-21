# 两环境负载对照

新增配置 `configs/parallel_external_ai_2.yaml` 绑定原来的前两个游戏目录。目录到 PID 自动映射保持不变，只创建两个 Worker、两个神 AI、两行 TCN 缓存，以及 batch=1/2 的策略头和 TCN Graph。四环境配置仍可使用。

先 Ctrl+C 停止旧训练，再手动关闭不参加对照的另外两个游戏，以移除游戏渲染/模拟负载。代码不会关闭现有游戏。

首次启动从四环境 last.pt 沿用模型、优化器、训练配置；模型结构与奖励不变，新模型保存到 `outputs/reimu_youmu_external_ai_parallel2`：

```powershell
cd C:\FXTZ_AI\soku_ppo
conda activate yolo
python scripts\run_parallel.py --launch-config configs\parallel_external_ai_2.yaml
```

后续续训两环境输出，必须显式指定其检查点，防止重新读取旧四环境模型：

```powershell
python scripts\run_parallel.py --launch-config configs\parallel_external_ai_2.yaml --resume outputs\reimu_youmu_external_ai_parallel2\last.pt
```

两局都进入战斗并完成预热后对比 send_hz、computed_hz、RTT、CUDA 与 batch_avg（目标接近 2）。本配置每环境样本阈值仍为 256；环境数减少后聚合样本量/局数会变化，不能视为完全相同批量的学习质量对照。本次仅修改源码，未编译、未运行测试或启动实战。
