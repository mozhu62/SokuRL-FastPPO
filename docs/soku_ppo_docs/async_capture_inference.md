# 四环境采集、推理与执行解耦

后续固定节拍入口已进一步改为独立观测环和最新结果槽，参见 [连续推理说明](continuous_inference.md)。下文的单在途请求机制仅描述上一版及保留的 dynamic 入口。

本次仅修改 Python 源码，不需要替换 DLL 或神 AI。未编译、未运行测试、未实战验收，不保证四路 60 Hz。

## 模块职责

- `frame_capture.py`：每个 Worker 内的独立线程持续读取所属 PID 的 DLL 帧与同帧资源，复制到最多 1024 帧的 CPU 缓冲。只有该线程操作帧映射。覆盖会报告丢帧，Worker 切断轨迹，不补造游戏帧。
- `batched_inference.py`：并行 Worker 使用非阻塞代理；提交后立即返回，后续循环领取结果。等待期间继续构建逐帧观测、统计奖励及回读。单环境本地/旧基准同步调用接口保留。
- `inference_slots.py`：待领取邮箱允许随新观测刷新，中央时钟到点后加锁领取最新的连续帧段；领取后不允许覆盖，后续帧暂存本环境队列。每个环境最多一个在途请求，不无限积压推理任务。
- `runtime.py`：使用被中央实际领取的观测、动作掩码和历史生成动作；不把旧结果套到最新观测。结果校验环境、PID/回合/帧、请求号、策略版本和历史代次；过期、落后超限、朝向变化的动作拒绝发送。
- `parallel_worker.py`：提交训练批次前先作废并排空在途请求，四侧全部提交后才允许中央学习器更新权重。

## 奖励与生命周期

等待新动作期间的奖励仍归上一个已发出的动作。新动作的奖励区间从 Worker 当前消费到的帧边界开始，不倒填到推理观测帧；观测帧、执行边界、发送屏障与模型版本分别记录。桥接处理回执仍不等于真实游戏输入执行，继续使用角色输入回读确认。

暂停、切轨迹、回合切换会作废相应在途决策；回执仍需消费后才能复用共享槽。重置历史与正在计算的旧请求按序处理。断连由采集线程重新连接，正常退出停止采集线程。游戏帧号缺失时沿用原来的切轨迹与重新建立完整历史规则。

## 实战入口

先 Ctrl+C 停止旧训练程序，勿同时运行两个控制器。四个游戏保持原有目录配置，手动进入灵梦对妖梦。

```powershell
cd C:\FXTZ_AI\soku_ppo
conda activate yolo
python scripts\run_parallel.py --resume outputs\reimu_youmu_external_ai_parallel4\last.pt --inference-schedule fixed --inference-hz 60
```

查看新增 `异步 env...` 日志：`capture_hz` 是原始帧采集频率，`buffer` 是采集缓冲深度，`capture_wait_p95` 是最新帧从采集到 Worker 消费的等待，`mailbox_refresh` 是中央领取前刷新次数。它们不等于动作发送频率。详细 JSONL 同时记录 `ingest_batch_ms`、`consumed_frames`、中央排队/计算/返回耗时和 `input_apply_ms`。

四路同时战斗时观察 batch_avg、send_hz 和 RTT；结算/历史预热/等待更新环境不强行填充 batch。该版本解除了 GPU 等待对 Worker 的阻塞，但 CPU 观测构建、日志、模型计算和系统调度仍可能成为瓶颈，必须用实战数据确认。
