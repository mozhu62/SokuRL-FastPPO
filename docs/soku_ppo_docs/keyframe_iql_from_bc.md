# 当前 BC 架构上的 IQL

这条入口与旧 `offline_iql_train.py` 相互独立。旧入口的标签和网络不能用于当前实验。

## 保留的控制合同

- Actor 完整加载 flight v7 BC 的 31,000 步验证集最优权重，启动时校验 SHA256。
- 仍是连续 256 个游戏帧、228 维逐帧状态、TCN256、1024 维融合层、93 个非卡牌 AgentAction。
- 当前帧双方各三个弹幕/对象仍经过对象编码器；历史仍读取双方位置、速度、动作、资源、战术状态等原有信息。
- 上一个动作输入仍是实际观测 GameAction，不改回按键标签，不增加 GRU。
- 标签复用 BC 全量 Graph 审计通过的冻结结果；不重新用按键变化推测 Actor 目标。

## IQL 与 BC 的区别

训练增加独立双 Q、V 和双目标 Q。它们的编码器从 BC 复制；Q 输出头重新初始化，V 输出头置零。BC 的 critic 未经训练，不能拿它冒充已训练的 V。

V 用 expectile=0.7 回归数据动作的目标双 Q 最小值。Q 回归真实折扣奖励加后继 V。Actor 用 `exp(beta*(Q-V))` 加权原动作交叉熵，上限 100；关键帧仍额外加权 32。优势权重不参与分母归一化。

相邻冻结语义请求相隔 d 帧时，回报为 `sum(gamma**i * reward[t+i])`，bootstrap 系数为 `gamma**d`；KO 关闭 bootstrap。多帧指令的内部输入不伪造为若干独立 AgentAction。后继状态只进入目标 V，当前 Actor/Q 仍只看到当前帧及此前 255 帧。TCN 是因果卷积，因此批次内后面的监督帧不泄漏给前面的动作。

缺帧、跨回合、卡牌/系统状态、超过 256 帧或包含未归属主动招式的区间不用于 Q/V。相应原标签仍参加 BC 监督，优势权重固定为 1，不删除标签或伪造终局。统计写入 `transition_report.json`。原 NPZ 没有 DLL 的全部实时取消与输入缓存字段，因此这些仍是按冻结标签建立的离线转移，不能称为完整的实机 Gate 验证。

奖励复用既有 IQL 的计算函数：造成伤害 +0.001/点、承伤 -0.001/点、错防事件 -0.1、对手防御且灵力下降 +1、KO 胜/负 ±10；远距离惩罚关闭。按游戏帧折扣 gamma=0.999165。

本批全量转移报告中 KO 胜、负和终局请求均为 0，因此 ±10 只是接口支持，实际没有生效。不能根据文件末尾、剩余血量或缺失的终局快照伪造胜负。当前 28,208,398 条标签中 28,070,131 条用于 TD，138,267 条仅保留 BC 监督；均在报告中列出原因。

## 本轮训练

服务器独立根目录：`/mnt/fastdata1/fxtzai/SOKU_KEYFRAME_IQL_FROM_BC_V7_20261018`。

该目录保留 BC 训练时经过签名审计的标签规则、Graph 与冻结标签引用，新增 IQL 模块，不覆盖旧 BC 或其他任务。训练入口再次校验完整数据索引、split、Graph、规则源文件和标签缓存。

```bash
cd /mnt/fastdata1/fxtzai/SOKU_KEYFRAME_IQL_FROM_BC_V7_20261018
PYTHONPATH=.:soku_iql /home/aiewi/anaconda3/envs/tianyu/bin/python \
  -m soku_ppo.action_ppo.keyframe_iql_train \
  --config configs/offline_reimu_iql_keyframe_from_bc_server.yaml
```

只在已有实验续训时追加 `--resume`。完整恢复 Actor、Q/V、目标网络、三个优化器和随机数状态；训练目标与 BC 来源不允许偷偷更换。Windows 入口主动拒绝本机训练。

首轮 20,000 步，其中前 1,000 步只更新 Q/V，Actor 保持 BC 原权重；随后 Actor 学习率 1e-5，Q/V 为 3e-4。每 1,000 步验证和保存一次 Actor 快照。验证的 NLL、关键帧准确率、动作分布和熵只描述模仿行为，不能代表实战胜率，不据此自动宣称强度提升。

复用并行 NPZ 加载、紧凑全量缓存、按回放分组采样、锁页异步上传和有界预取。缓存预算 40 GiB，实际大小单独记录。吞吐区分有效监督帧和上下文计算槽位；IQL 每步包含多个独立网络更新，不能与 BC 的单网络吞吐混为同一指标。

输出目录 `outputs/action_level/reimu_keyframe_iql_from_bc_v7`：

- `status.json`：当前步数、Actor 实际更新次数、Q/V/Actor 损失、优势、梯度和吞吐。
- `training.jsonl`：BC 起点验证、训练历史和固定验证集结果。
- `transition_report.json`：TD 可用数量、排除原因、终局与平均持续帧统计。
- `run_config.json`：BC 来源、规则审计、网络合同和 IQL 源码哈希。
- `last_offline.pt`：完整续训状态；`pretrained.pt`：当前策略；`actor_步数.pt`：对照快照。

安全停止：在输出目录创建 `STOP` 文件，当前更新完成后保存退出。不要删除锁文件后并行启动第二个学习器。

推理和 PPO 离线初始化已识别新的 `action_keyframe_iql_v1` 类型。PPO 只加载编码器与 Actor，价值头和 PPO 优化器重新初始化；Q/V 预热尚未结束的导出不能伪称已训练 IQL 策略。

## 执行速度优化 v1

`keyframe_iql_execution.py` 独立管理执行方式，服务器推荐配置开启以下四个选项：

- `reuse_value_history`：V 更新后，将当前和后继查询放入一次因果 TCN 前向；分别查询两个时刻的状态与弹幕，当前状态仍只接收自身及此前 255 帧。
- `fused_optimizer`：使用融合 AdamW；读取旧优化器时保留动量、方差和步数，并按融合实现需要迁移 step 张量的设备。
- `foreach_targets`：目标双 Q 以批量 lerp 更新，保留原 tau 和更新次数。
- `compile_features`：仅编译角色状态的嵌入和拼接，卷积、归一化及对象编码仍使用既有实现。编译函数不替换模型模块，因此检查点没有 `_orig_mod` 前缀。

batch=16、sequence_length=32、历史 256 帧、参数结构、采样顺序、奖励和 IQL 目标均保持不变。两套 Q 仍各自前向和反传。

性能测量使用原 20,000 步完整检查点和相同四个真实批次，交错执行优化前后的短时测量。临时更新仅在服务器内存中，正式模型、训练记录和所有检查点不改写。数值对照包括损失、梯度统计及六套网络更新后的参数；测量结果保存于服务器 `performance_patch_v1/benchmark_result.json`。

五轮交错测量的中位单步耗时从 87.67 ms 降至 69.61 ms，同批次有效监督吞吐从 3570.01 增至 4496.43 帧/秒，提升约 25.95%。单次更新对照的损失差为 0，全部网络参数最大绝对差为 1.49e-8。这里是热态计算基准，不包含首次编译、验证与保存；共享 GPU 的实际长训速度仍会波动。首次编译会在状态中显示 `compiling_execution`。

未完成旧实验的源码变更仍会被拦截；只有显式 `--execution-migration` 才能加载对应迁移记录。记录绑定旧检查点、新旧源码哈希和数值验收报告，且禁止迁移数据、标签、奖励或预取源码。新权重、三个优化器和随机数状态完整恢复后才记入迁移日志。已完成的实验再次 `--resume` 会直接返回，不重复预热或覆写检查点。


## ? 20,000 ?????? 40,000 ?

????????????????? `--resume --total-steps 40000` ???`--total-steps` ?????????????????????????????????????????? `--execution-migration resume_40000/execution_migration.json`?

? 20,000 ??????????? `initialization/iql_full_20000.pt`????? `actor_20000.pt` ???????????????????????? CPU/CUDA ????????? 1,000 ? Q/V ????????? `resume_audit.jsonl`?????? `resumed_from_steps` ? `target_steps`???????????? `training_resume40000.log`?
