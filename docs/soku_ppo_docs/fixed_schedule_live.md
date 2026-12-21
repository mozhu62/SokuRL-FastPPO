# 固定节拍训练入口

后续已接入独立采集、非阻塞推理和可刷新邮箱，见 [异步链路说明](async_capture_inference.md)。以下历史基准结果不代表新版本的实战性能。

统一入口 `scripts/run_parallel.py` 默认读取 `configs/parallel_external_ai.yaml`，其中 `inference_schedule: fixed`、`inference_hz: 60.0` 会覆盖续训检查点中的旧调度设置。也可显式传入 `--inference-schedule fixed --inference-hz 60`。无需更换 DLL。

中央服务使用统一的 16.7 ms 时钟收集四个 Worker 的请求。四路均到达时在同一时钟点一起执行；未到达的环境在本轮缺席，不能用重复观测推进它的 TCN，也不能让结算环境无限阻塞其他环境。日志 batch 是真实请求数，目标为四路，不用填充行伪造 batch=4。多帧积压仍按时间顺序推进，只有最新帧产生动作。

这是训练服务的调度改造，不是把离线基准脚本当作训练入口；游戏读取、奖励计算、轨迹整理和按键发送仍由现有 Worker 完成。它们可能使实战请求迟到，因此固定节拍不构成四路 60 Hz 的保证。

启动：

```powershell
cd C:\FXTZ_AI\soku_ppo
conda activate yolo
python scripts\run_parallel.py --resume outputs\reimu_youmu_external_ai_parallel4\last.pt --inference-schedule fixed --inference-hz 60
```

保持四局灵梦 1P、妖梦 2P。入口等待四路历史建立和试推理，再统一放行。启动应显示 `调度=fixed target_hz=60 target_batch=4`，实战后端为 `central_fixed_batch`。

诊断里的 `batch_avg` 是最近窗口内真实合批均值；`missing` 是最近时钟点缺席环境。四路都在战斗时重点看平均合批、send_hz 和 RTT；结算、播种历史、等待策略更新时允许不足四路。更新等待显示 `waiting_policy_update`，不再被 `waiting_round` 掩盖。

此前 fixed4 基准只运行约五秒，采集端耗时终点取自中央计算完成，尚未覆盖收到通知后的全部成本。不能将该结果称作实战验证。`scripts/check_training_inference.py` 使用实际训练服务、共享槽和 Worker 代理，计时包含调用方收到结果及取回历史；它也不连接游戏，不等同于实机闭环。
