# SOKU IQL：BC → 离线 IQL → 原 BC 实战端

当前正式配置已升级为 **TCN256**（255 帧前导历史），请优先阅读 [TCN256 结构、旧模型迁移与启动](docs/tcn256.md)。旧 TCN32/64 IQL 必须先显式迁移，新输出位于 `outputs/iql_suika_tcn256`。256 帧 Actor 请使用本项目更新后的实战端，不是未更新的原 BC 端。以下 TCN32 验收记录描述的是旧版本，不覆盖本次修改。

本目录是独立 Python 项目，不修改 `soku_bc`、`soku_cql` 或 `soku_ai`。保留当前 BC 的 228D 扩展状态输入、Current 256、TCN32 256、每侧最近三个对象、Fusion 1024、Joint144 分类策略。不是 DQfD，也不把 BC logits 直接作为 Q 值。

现已增加独立的浏览器训练工作台（默认 8806）和 Windows 实战工作台（默认 8826），不依赖 BC 项目安装。详见 [工作台安装、启动与安全说明](docs/workbench.md)。本轮新增界面和控制代码尚未构建/运行验收，之前的离线验收记录不覆盖本轮改动。

## 首次训练

使用已能运行 BC、且 PyTorch/CUDA 与驱动匹配的 Python 环境。在本项目根目录：

```powershell
pip install -e .
npm --prefix web ci
npm --prefix web run build
python scripts/train.py --config configs/iql_suika.yaml --init-bc ../soku_bc/outputs/bc_suika_tcn32_joint144/last.pt
```

模型路径是示例，换成实际训练好的当前 Joint144 BC 文件。旧 Joint432/GRU checkpoint 明确拒绝。`configs/iql_suika.yaml` 中的数据目录与 split_file 可以指向独立的 IQL 数据集和验证集，不再要求与 BC 的原划分哈希一致；split_file 仍须完整覆盖当前数据目录，保证本次训练内部可复现。服务器上按实际位置调整。所有配置路径相对 IQL 项目根目录，命令行模型路径按当前工作目录解析。目录实际为 `C:\FXTZ_AI\soku_iql`。

初始化严格复制全部 Actor 权重；沿用 BC normalization 的数值、方向规则和 action_shift，不重新拟合归一化。当前 IQL 划分使用自己的 split_hash，并在 checkpoint 中记录；若与来源模型不同，会记录警告和 provenance。Q1、Q2、V 的编码器从 BC 复制但参数独立，评分头新初始化，target Q 从 Q 复制。首次训练先记录 BC 基线，默认前 1000 步只学习 Q/V，此时 Actor 不更新，之后采用 IQL 优势加权 CE 更新策略。

模型完成严格加载后会立即写出 step 0 的 `last.pt`、`actor_bc.pt` 和
`bc_initial_actor.pt`，随后才执行基线验证；因此基线验证失败或耗时较长时也有
可恢复的初始 checkpoint。固定划分可以是按玩家划分等任意比例，以当前 IQL
配置生成或指定的 `split_hash` 为准，不再要求等于 BC，也不强制 8:2。

加载时核对文件签名并立即计算来源 SHA256；若训练中的 BC `last.pt` 同时被覆盖，会明确拒绝。迁移建议先把所选 BC 文件复制为固定版本，避免数据预读期间来源变化。

## 续训和实战

```powershell
python scripts/train.py --config configs/iql_suika.yaml --resume outputs/iql_suika/last.pt
```

默认启动浏览器服务，终端打印地址；准备完成后在网页点击“开始 / 继续”，加 `--start` 可自动开始。纯命令行训练加 `--headless`，无需构建前端。Ctrl+C 请求在完整更新结束后保存；训练入口不启动游戏。默认训练日志间隔 20 步、保存/验证间隔 1000 步。

Windows 实战入口：`python scripts/play.py --config configs/live_eval.yaml`。网页顶部选择模型后加载，支持 IQL 完整包、Actor 导出包和当前 BC 基线。实战保持独立服务，沿用当前游戏采集 DLL，不在 Linux 训练服务器发送游戏按键。

续训锁定 batch_size、sequence_length、burn_in、replays_per_batch、validation_batches，以及 seed/模型/IQL/奖励定义。数据划分允许变更；变更后旧 `best_nll` 自动失效，下一次验证按新验证集重新建立最佳模型基线。设备、缓存、总步数及记录间隔可以调整；跨设备数值不承诺逐 bit 重现。

| 文件 | 用途 |
|---|---|
| `last.pt` | 完整 IQL 续训：Actor、Q1/Q2、V、target Q、优化器、随机状态 |
| `actor_bc.pt` | 最新策略，直接在原 BC 实战界面“选择模型”加载 |
| `bc_initial_actor.pt` | IQL 更新前的 BC 策略基线 |
| `best_actor_bc.pt` | 验证 NLL 优于初始 BC 基线后才产生；不是实战最强的保证 |
| `train.jsonl` / `validation.jsonl` | 损失、优势权重、速度、TD 误差、EV、动作一致率 |
| `bc_baseline.json` | BC 初始化策略的固定验证基线；其中 Q/V 是初始化评分，不是 BC 训练结果 |

`actor_bc.pt` 为原 BC 加载器兼容格式，`algorithm=bc` 表示文件协议兼容，不表示仍用普通 BC 训练；`provenance.trained_algorithm=iql` 明确记录训练来源。文件只带 Actor 和 Actor 优化器，不带 Critic/Target 或数据集，不应像 PER 树那样随数据量增大。

也可单独导出，不需要数据集：

```powershell
python scripts/export_actor.py --checkpoint outputs/iql_suika/last.pt --output outputs/iql_actor_for_live.pt
```

输出文件必须不存在。导出的 BC 兼容文件不用于 IQL `--resume`；IQL 续训只用完整 `last.pt`。BC 实战端的 DLL、连续 32 帧窗口及按键映射无需因 IQL 改动。

## 算法和默认奖励

按 [IQL 官方实现](https://github.com/ikostrikov/implicit_q_learning) 实现离散动作版本：

1. 数据动作的 target `min(Q1,Q2)` 与 V 做 expectile 回归，默认 expectile=0.7。
2. 双 Q 回归 `r + 0.99 × (未终局) × V(next)`，使用平方误差。
3. Actor 最小化 `mean(min(exp(3×(Q−V)),100) × CE)`；优势完全 detach，不通过 Actor 更新 Critic。不是把权重归一化后平均，也不是 CQL 的全动作惩罚。
4. target Q 用 tau=0.005 EMA 更新；没有 argmax 后继动作、PPO/GAE、PER 或专家 margin。

BC 不学习奖励，因此本版显式给 IQL 定义可配置的 HP 奖励：每造成 1 点对方扣血 +0.001，每受到 1 点扣血 −0.001；只在有效同段转移计奖，不额外加胜负/接近/出招奖励。不读取 NPZ 旧 rewards，避免混入旧 CQL shaping。此默认是实现选择，可在首次训练前修改 YAML；续训不允许静默改变奖励/IQL 参数。

IQL 替代了 BC 的训练目标，本版不叠加关键帧加权或 PALR；Actor 结构和输入保持不变。Q/V 是训练所需额外网络，不参与实战推理，不能声称训练内存或速度与 BC 一致。

## 数据与时序

复用 BC 分片校验、Joint144 投影、START=144、技能类型、对象 mask 和 normalization。每条样本包含 31 帧真实前导上下文、L 个监督位置和额外 1 帧后继。当前/后继从同一个因果 TCN 序列计算，历史不会因为计算 next_state 被清空；不足上下文按原 BC 对齐与 mask 处理。终局不 bootstrap；非终局片段末尾只在确有合法同段下一帧时 bootstrap。连续性以既有 NPZ 的 episode_id/transition_valid/terminated 契约为准，不凭空恢复缺失帧。

采用分片缓存和单后台线程预取，训练采样 RNG 由 seed、step 派生，验证使用另一组固定种子；预取丢弃不改变续训抽样序列。验证不进入训练，不更新参数。模型结构源码保存在 `soku_iql/bc_core`，14 个文件与当前 BC 的规范化文本完全一致，哈希见 `BC_CORE_MANIFEST.json`；不依赖服务器上另装一份 BC 仓库。

## 验收状态

2026-09-12：用户提供真实 BC checkpoint 并授权后，已完成 **6 项自动用例、全量 6000 分片校验/读取、3 步 CUDA 短训及续训、原 BC 加载器导出兼容性验收**。原模型哈希未变，同输入导出前后 logits 最大差为 0；默认 16×32 批次也完成了 GPU 更新。详情与边界见 `IMPLEMENTATION_AUDIT.md`。这不代表完成长期训练或实战效果验证。

可复现离线验收（会运行几步训练，输出到独立目录，不启动游戏）：

```powershell
python scripts/verify_offline.py --init-bc "实际的BC模型.pt"
```

以下为初次源码交付时的验收说明；其中“未执行”已由上述授权验收结果补充：

已完成源码实现及静态协议核对，未执行编译、测试、训练、推理或对局。`tests/` 提供损失公式、连续窗口、迁移/导出和参数隔离用例。实际 BC→IQL 训练与原 BC 实战加载还需要运行验收，不能把源码兼容当作已经打过对局。

建议先核对：初始化 Actor 输出与 BC 一致；预热期间 Actor 不变；非预热阶段仅优势加权 Actor 更新；终局目标没有 V(next)；导出后原 BC 加载器严格加载成功；实战比较 `bc_initial_actor.pt` 与 `actor_bc.pt`。离线 NLL/EV 不是伤害差或胜率，仍需固定对手实测。

## 推理优化、耗时与观测录制（2026-10-03）

移植 PPO 独立推理的锁页缓冲、按 dtype 合并上传、编码/对象/输出头 Graph，以及真实补帧分段 Graph。不依赖 PPO，不增加价值头，不改变磁盘模型权重、观测或 argmax 动作规则。选择 `--device cuda:0` 启用全 GPU 路径；原 `hybrid` 仍可作为对照。`--no-full-graph` 关闭新增编码/输出头 Graph。初次移植仅交付源码；后续录制回放验证结果见本节末尾。

终端每 5 秒输出关键耗时 P95，工作台 `/api/status` 增加 `timing` 和 `recording` 字段。取帧、观测构建、输入整理、模型路径（seed/single/batch/segment）、发键前复查、发键及观测年龄分开统计。`submit` 为 CPU 提交耗时，`head_and_result_wait` 包含前面排队的 GPU 工作，不能当作单独的输出头耗时；每 60 次推理抽样的 `gpu_stream_sample/*` 为 CUDA 流区间时间（含流空闲），不是 kernel 独占时间。各段 P95 不可相加。

在 yolo 环境、本项目目录中启动录制：

```powershell
python scripts/play.py --config configs/live_iql_dedicated.yaml --device cuda:0 --record-frames 3600
```

选择并加载模型，进入对战，点击继续。录制从控制就绪后开始，重新积累真实历史；最多保存 3600 个有效观测（连续 60 FPS 时约一分钟）。每个新加载会话独立录制。达到上限自动后台保存，推理继续；正常关闭也会保存不足上限的数据。不要强杀进程，否则未落盘数据会丢失。后台写盘有一次性开销，严谨对比以录制完成后的离线测试为准。

终端输出保存路径：`outputs/evaluations_iql_dedicated/<会话>/trace-<编号>`。目录中含 `manifest.json` 和 `observations.npz`，记录归一化观测、连续帧标识、重置点、推理调用时点、参考 logits、模型 SHA256 及配置。不保存任意 Python pickle；不录屏、不录键盘操作。内存按录制帧数有界，默认关闭录制。

使用同一录制比较不同后端（把路径替换为终端输出的真实路径）：

```powershell
python scripts/benchmark_inference.py "outputs/evaluations_iql_dedicated/<会话>/trace-<编号>" --device hybrid --repeats 3
python scripts/benchmark_inference.py "outputs/evaluations_iql_dedicated/<会话>/trace-<编号>" --device cuda:0 --full-graph --repeats 3
```

首轮完整回放只预热，不计入结果；后续按原始推理时点回放，保持补帧节奏与重置边界。输出分路径 P50/P95/max，并报告与录制 logits 的最大差及 argmax 改变次数。`--no-amp` 可比较 FP32；不同设备/AMP 可能有数值差异，动作不一致应先检查，不能只看速度。可加 `--output bench-cuda.json` 保存结果（不覆盖已有文件）。模型换位置用 `--checkpoint`，但 SHA256 必须一致，禁止将已归一化观测套到另一个模型。

离线回放不打开游戏、不发送按键、不训练；计时不包含 DLL 取帧、原始观测构建、窗口调度及发键延迟。固定同一推理调用序列用于比较后端，不代表更快后端在实时游戏中会收到完全相同的补帧数量。

默认尽快连续回放，可能与游戏间歇调用时的 GPU 调度/频率不同。增加 `--pace-fps 60` 可按每秒 60 个观测的节奏回放（预热仍不限速，等待时间不计入 predict 耗时）；这仍是离线观测回放，不是完整实战延迟测试。

### 3050 数据驱动优化（同日后续）

`live_eval.yaml` 和专用配置默认使用 `cuda:0`，开启以下选项：

- `fused_single_frame`：单帧编码、TCN、对象及输出头合成一次 Graph；历史重建也预先捕获，补帧仍按真实帧数处理。
- `precast_amp_weights`：AMP 的 Linear/Conv 权重转换在加载阶段完成，不逐帧转换，不改磁盘 checkpoint。
- `compact_single_conv`：只在全 CUDA＋AMP＋权重预转换路径，把单帧双时间点卷积转换为矩阵乘法。FP32 和 hybrid 保留原卷积。

第三项保持数学公式和历史语义，但不是 FP16 逐位等价：实测录制的 logits 最大差 0.015625，动作未变化。混合补帧/重置检查的最大概率差约 0.000743；其他模型或其他输入不能保证动作永远相同。需要严格旧路径时，使用 `--no-fused-single-frame --no-precast-amp-weights --no-compact-single-conv`；不需要更换模型或 DLL。尚未进行完整实时对战验收，离线优化结果不等于游戏端到端 60 FPS。

完整测试结果位于 `outputs/evaluations_iql_dedicated/20261003-115150-9a0a535a/trace-9bc87b8edb6e/bench-*.json`。这次测试没有修改 GPU 时钟、功耗限制、电源管理或驱动配置，也没有运行保频空转任务。

复现新的 60 Hz 性能测试：

```powershell
python scripts/benchmark_inference.py "录制目录" --device cuda:0 --full-graph --fused-single-frame --precast-amp-weights --compact-single-conv --pace-fps 60 --repeats 3
```

验证同帧重算、混合补帧、超过窗口长度的积压和三次历史重置：

```powershell
python scripts/verify_fused_inference.py "录制目录" --compact-single-conv --logits-atol 0.02
python scripts/verify_fused_inference.py "录制目录" --compact-single-conv --no-amp
```

第一条明确验证 AMP 核函数改写的数值容差，同时要求动作完全一致、概率最大差不超过 0.005；第二条验证 FP32 自动保留原卷积路径，不放宽原有严格容差。

最终验证（同一 iql_v5.pt、同一 3600 帧录制、RTX 3050 Laptop、AMP、2 CPU 线程）：旧完整 Graph 的 60 Hz 复测单帧 P50/P95 为 6.776/9.103 ms；新路径三轮单帧 P50/P95 为 6.360/6.840 ms，P95 降低约 25%。9975 次决策相对录制动作变化为 0，logits 最大差 0.015625。新路径仍有约 24.72 ms 的罕见单帧尖峰，历史初始化约 21～22 ms，因此不能据此承诺每帧端到端低于 16.7 ms。

`bench-optimized-final-paced60-20261003.json` 为三轮正式结果；`bench-baseline-recheck-paced60-20261003.json` 为优化后回跑的旧路径对照。AMP 和 FP32 的边界验证各覆盖 129 次决策、3 次重置、21 次同帧重算；FP32 回退路径 logits 最大差为 0。`pytest tests/test_tcn64.py tests/test_tcn256.py -q` 的 8 项测试通过。
