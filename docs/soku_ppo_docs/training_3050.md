# RTX 3050 Laptop 4GB 训练路径

双环境各完成一场并提交轨迹后，共享学习器计算逐帧折扣 GAE、训练 8 个 epoch，保存并广播新策略，再进入下一场。`waiting_policy_update` 是等待这次共同更新完成。

原 `forward_sequence` 对每个训练决策调用一次 `_step`，每次又重算整个 256 帧 TCN。64 步序列需要 64 次 TCN 调用；冻结主干时，各 epoch 和更新后统计也重复这些调用。此前恢复整批历史展开，只减少 CPU 窗口构造，未消除网络重复计算。

现在标准序列将 255 帧前导历史与最多 64 步训练序列拼接，一次执行因果 TCN。其感受野仍为 256 帧，LayerNorm 只统计单帧通道，不引入未来帧或其他环境。存在段内重置或有效帧空洞的非标准调用回退到逐步路径。网络参数、单帧推理入口、动作空间和损失不变。

当全部 Actor 模块冻结时，学习器只预计算一次每个训练样本的融合特征，存放 CPU，三个 epoch 及更新后统计复用。缓存按原有序列切分和 burn-in 构造，不改样本历史；主干解冻后禁用缓存，每次 update 创建新的缓存。策略仍训练时不缓存特征。保持原 FP32 精度。

双环境启动配置采用学习器 CPU 线程数 2、冻结特征预计算 minibatch 上限 512（仍至少容纳单条序列），实际优化 minibatch 沿用检查点的 256，序列长度 64、epoch 3。缓存每条样本存 1024 个 float32，38,414 条约占 150 MiB CPU 内存。按此前用户选择，整批历史仍展开到 CPU，约 8.4 GiB，未整体放入 4GB 显存。

进度先显示“预计算冻结主干（本次更新只算一次）”，之后进入 epoch；新增 `feature_cache_seconds`、`optimization_seconds`、`diagnostic_seconds` 区分预计算、优化和统计耗时。ETA 不再把一次性预计算成本按 epoch 重复外推；不含未来统计开销。

```powershell
cd C:\FXTZ_AI\soku_ppo
conda activate yolo
python scripts\run_parallel.py --launch-config configs\parallel_external_ai_2.yaml
```

配置默认从双环境 `last.pt` 续训；旧检查点权重及优化器继续使用。重启 Python 后生效，无需替换游戏 DLL。远程学习器若使用同一路径，也须同步 Python 源码。

本次仅做代码静态检查，未运行训练测试或速度基准；具体更新时间和显存峰值尚未实测。
