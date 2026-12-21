# 关键帧 BC 数据流水线优化

本次只优化 `soku_ppo.action_ppo.keyframe_train` 的数据准备、传输和统计，不修改 256 帧 TCN、93 类输出、冻结标签、Graph、关键帧权重或损失函数。现有 40,778 步最终模型和 31,000 步最佳验证模型继续保留；部署优化不会启动训练。

## 模块

| 模块 | 职责 |
| --- | --- |
| `keyframe_sampling.py` | 复用已审计的原读取和归一化逻辑；多进程提前加载回放、父进程有界 LRU、按回放批量 gather |
| `keyframe_prefetch.py` | 后台构建批次、锁页内存、独立 CUDA stream 上传、显式事件等待及跨 stream 张量生命周期管理 |
| `keyframe_performance.py` | 吞吐与阶段耗时、性能参数续训检查 |
| `keyframe_warmup.py` | 校验完整数组预算和服务器可用内存，训练前一次预热训练/验证全部回放 |
| `keyframe_train.py` | 训练、验证、保存和停止；验证前暂停训练预取，避免并发修改缓存 |

抽样仍使用 `SeedSequence([seed, step])`：先抽原来的四份回放，再按原来的逐行顺序抽 q 和无监督区间的兜底位置。并行只改变准备顺序。验证仍使用 `[seed, 999, index]`。不把自然分布改成按动作类别采样，不丢 Graph 不匹配的标签。

TCN 仍接收完整的 `255 + sequence_length` 帧状态；对象分支原来只计算监督段，因此只将该段弹幕数值、类别和 mask 上传。训练模型的参数名称、形状和推理接口保持兼容。

冻结标签的校验、原始分片校验和 Graph 审计前置要求仍然保留。原 `keyframe_data.py` 及标签/控制规则源码没有修改，已通过的全量审计无需因这次数据搬运优化重新标注。

## 参数和续训

当前飞行修复版服务器 YAML 增加以下性能参数：

```yaml
cache_gb: 32
preload_replays: true
loader_workers: 4
loader_lookahead_batches: 4
prefetch_batches: 3
```

实测本数据集每帧常驻数组 563 字节，另有每帧至多 8 字节的 usable 索引。54,672,021 帧的全部数组上限约 29.07 GiB，原 12 GiB 放不下。现在父进程预算为 32 GiB，训练前一次预热全部回放，避免全数据随机抽样反复解压及归一化。预热只读取数据，不推进训练 step；进度写入 `status.preload`，支持 STOP。

预热前按完整审计帧数核算预算，并检查 `/proc/meminfo` 可用内存，另留 4 GiB 余量；不足则明确退出。预热结束再次确认全部分片仍在缓存，禁止预热后默默循环淘汰。`preload_replays: false` 可恢复有界 LRU 按需加载。

子进程不维护另一份常驻缓存；在途回放、IPC、批次和锁页缓冲会另外占用内存。回放在途任务上限为 `4 * (prefetch_batches + loader_lookahead_batches + 1)`，批次预取也有界。低内存机器可关闭全量预热并减少这些参数；`loader_workers: 0` 使用同步回放读取，但仍保留批次预取。

续训只允许调整上述参数及 `cpu_threads`，会记录到 `resume_audit.jsonl`。学习率、步数、批大小、监督长度、随机种子、数据、损失权重、观测/动作合同仍严格校验。恢复模型、优化器和 RNG 后从原步数重新派生抽样，预取未消费的批次不会推进训练步数。

现有实验 YAML 的 65,000 是历史配置，性能补丁不修改它，也不会自动继续补满。创建全新实验时应显式确定 `steps` 和独立的 `output`。

服务器手动续训入口（仅在明确需要继续时执行）：

```bash
cd /mnt/fastdata1/fxtzai/SOKU_KEYFRAME_FLIGHT_V7_20261017
PYTHONPATH="$PWD" /home/aiewi/anaconda3/envs/tianyu/bin/python -u -B \
  -m soku_ppo.action_ppo.keyframe_train \
  --config configs/offline_reimu_bc_keyframe_flight_server.yaml --resume
```

仍禁止 Windows 本机训练；写入输出目录的 `STOP` 后会保存退出。

## 性能读数

`status.json` 和 `training.jsonl` 的 `performance` 明确区分：

- `window_updates_per_second`：参数更新次数/秒。
- `window_supervised_frames_per_second`：真正有标签的监督帧/秒，不包含前导历史、padding 或 IGNORE。
- `window_context_frame_slots_per_second`：实际有效历史槽位/秒，用于解释模型计算量，不能当作额外监督样本。
- `data_wait_seconds`：训练线程等待下一批 CPU future 的时间，不包含等待 GPU 上传事件的时间。
- `data_sample_seconds`：后台加载和批次索引时间，与计算可能重叠。
- `pin_memory_seconds`、`h2d_submit_seconds`：CPU 锁页及提交时间。
- `h2d_gpu_seconds`、`compute_gpu_seconds`：对应 CUDA stream 的事件间隔，可能含调度等待和部分 CPU 提交空隙，不能简单相加当墙钟耗时。

墙钟吞吐窗口包含窗口内的验证/保存等待。`data_report` 另报命中、未命中、加载次数、缓存字节和在途分片数。逐步 loss 和梯度非有限检查保留；分类统计只在日志边界同步。

优化前最近约 4,000 步的墙钟读数为 4.99 更新/秒、3,303.54 有效监督帧/秒。2026-10-18 按用户要求在服务器做了同批次短时前后向测量：每组预热 4 批，计时 24 批，不创建优化器，不更新模型，不写训练检查点。

| 数据状态 | 旧入口有效监督帧/秒 | 优化流水线有效监督帧/秒 | 倍率 |
| --- | ---: | ---: | ---: |
| 回放缓存未命中 | 2,805 | 7,048 | 2.51 |
| 相同回放预加载 | 19,421 | 30,442 | 1.57 |

冷缓存旧入口每批数据准备/传输平均 214 毫秒，GPU 计算平均约 23 毫秒，主要瓶颈是读取/解压和观测转换。热缓存优化入口准备等待约 1.7 毫秒/批。测量不含优化器更新、完整验证和检查点保存；不能把以上数值当作已实测的长期训练速度。新增全量预热在下次正式训练启动时执行，本次未启动训练。
