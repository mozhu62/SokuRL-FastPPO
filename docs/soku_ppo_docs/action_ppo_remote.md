# TCN256 实战 PPO：本机采样、服务器更新

## 启动与停止

运行 `C:\FXTZ_AI\start_training.bat`。当前实验从已实战测试的 BC 31,000 步权重初始化，后续自动续训同一实验。SSH 密码只在终端输入，不保存到配置。当前实验按用户要求选择神 AI 妖梦作为对手。

两个窗口均进入 VS PLAYER、1P 灵梦、2P 妖梦后开始采样。1P 机签为 `LV1 AI_灵梦_只打妖梦.pf`，2P 为 `AI（请勿复制修改）.pf`；启动前只读核对真实加载的文件名，不同且角色对应正确才启动两个独立神 AI。运行 `C:\FXTZ_AI\monitor_training.bat` 打开监控服务，访问 http://127.0.0.1:8768 。停止使用 `C:\FXTZ_AI\stop_training.bat`；如果正在服务器更新，等待当前操作结束并保存。

当前配置为 `configs/reimu_keyframe_ppo_bc31k_godai_lowexplore.yaml`，启动目录映射为 `configs/local_action_training.json`，输出为 `outputs/action_level/keyframe_ppo_bc31k_lowexplore_chargev6_20261018`。普通人机配置、旧 PPO 实验和原 IQL 权重保留；对手由所选配置决定，不因安装神 AI 而自动启用。

## 与 BC/IQL 对齐

每次决策仍读取连续 256 个游戏帧。每帧 228 维状态特征进入原 TCN，包含双方运动、动作状态、资源、天气等原有输入，以及上一实际 GameAction 和动作持续时间。弹幕保留双方各三个对象槽，经过原对象集合编码器，与当前状态编码和 TCN 末帧结果融合。弹幕没有被删去，也没有擅自改成新的时序网络。

融合层为 1024 维，Actor 输出相同的 93 个非卡牌 AgentAction。共享骨干和 Actor 从 BC 完整加载；PPO 的 value 头置零，首次更新先只拟合 value 头。历史单位仍是游戏帧；Gate 控制何时产生新的语义动作。Executor 仍只翻译输入和验证回读。

当前控制语义为 v6：WAIT 松键，KEEP_CHARGE 明确保持，RELEASE_CHARGE 不等待新取消窗口。新实验显式允许从旧 BC 迁移权重，并记录旧标签和控制版本；动作编号、网络、归一化等仍严格核对。此例外只用于新实验离线初始化，不能用来续训旧 PPO 或把旧 BC 称为已经按 v9 标签重训。

PPO 不沿用 BC 对关键动作的 32 倍监督权重。它使用真实在线决策的旧概率、实际间隔帧数、奖励和 value，计算按游戏帧折扣的 GAE 和 clipped PPO。受击等没有新决策的帧仍累计到前一个决策的后果中。没有针对 DA 的次数、距离或出手时机规则。

## 远端更新与续训

本机仅执行推理、两个游戏的控制和采样；远端模式没有本机优化器。两个窗口各完成一场对局后合并独立时间轴的数据，在结算阶段等待服务器，避免更新时让角色在对战中站着不动。

当前默认 `sampling.device: cpu`、`sampling.mode: independent_processes`、`sampling.inference_backend: worker_cpu`。两个游戏采样进程各自直接持有完整策略及独立 TCN 缓存，不经过逐次决策的进程通信或 GPU 队列；协调器只接收周期统计和整场轨迹。

`action_ppo/keyframe_cpu.py` 用 TorchScript 捕获既有 `NativeActionEncoder`、`DecisionStreamingTCN`、对象编码器、融合层和 Actor/value 头，减少 Python 逐层调用。没有另写 TCN 公式，没有改网络结构、IEEE FP32 精度、256 帧历史或弹幕输入。缓存仍提交到当前决策末帧之前，只读取新增真实帧；不创建本机优化器。新权重在赛后原位加载并重新捕获、预热 CPU 执行图，随后清空旧缓存，才开始下一批采样。虚构预热输入不进入游戏、Rollout 或真实历史。

GPU 后端保留为显式选择：`worker_cuda` 每个采样进程直接复用旧 PPO 增量 Graph；`shared_cuda` 在单一 GPU 进程中复用旧批量 Graph，并保持各环境独立缓存。需将 `sampling.device` 同时设置为 `cuda:0`。本机双 GPU 上下文曾出现约 250ms 的等待尖峰，因此当前默认使用已完成数值和双进程定时回放核对的 CPU 执行图，不能仅凭中位耗时宣称 GPU 后端更快。

输入历史帧去重后，与旧策略、Adam 状态、固定诊断状态和版本合同一起通过 SSH 转发上传。服务器使用 IEEE FP32，核对采样 log probability 后更新，返回模型和 Adam 状态。本机校验版本、配置和有限权重，再切换策略、清空推理缓存并保存检查点。下一批采样使用更新后的同一版本模型。

低探索配置使用温度 0.7 的合法动作分类分布，熵奖励系数 0.0005；仍按概率采样。CPU/CUDA 采样和服务器 PPO 重算概率均使用同一温度，服务器在更新前继续核对 old log probability。纯固定权重 greedy 实战入口保持原有选择方式。

每批最多训练 60 遍，不是把同一场旧对局无限复用。minibatch KL 超过 0.03 时提前停止，监控显示实际遍数和优化步数。策略头、共享骨干、value 头学习率分别为 2e-4、1e-5、3e-4，策略头比原设置更快更新，共享编码器采用较小步长。

当前奖励（2026-10-21 调整）：每造成 1000 点伤害 +1，每受到 1000 点伤害 -1；真实小局胜负 ±10。此前的 -3 受伤系数已停用。惩罚作用于全部动作，GAE 将后续受伤后果向前传播，不针对 DA 添加单独规则。

本次在第 40 次更新保存后停止旧采样，通过启动器 `--allow-reward-change` 显式迁移奖励系数。迁移前备份 `last.before_reward_*.pt`，保留模型权重、优化器和更新次数，创建新的训练 revision，并在 `reward_change.json` 记录变更；只使用重新采集的轨迹。Critic 会继续拟合新奖励下的回报，旧值函数不代表新目标已收敛。新配置立即写入检查点，后续仍直接运行 `start_training.bat` 续训，无须重复传入迁移参数。不同奖励版本的总奖励不能直接比较，胜率仍按 revision 和模型版本区分。

## 判断 Actor 是否学习

监控的 Actor 更新面板展示排除 value 头后的真实参数差、固定真实输入和相同 Mask 下的动作概率变化、首选动作改变数、实际优化步数和 KL。每种动作另显示请求次数、原始 GAE 优势、负优势次数，以及请求区间内造成/受到的伤害。不能用累计 WAIT 或 DA 占比代替同状态策略变化。

`actor_update.json` 保存最新更新，`training.jsonl` 保存更新历史，`match_history.jsonl` 保存按策略更新版本关联的实际胜负和伤害。`alignment_audit.json` 记录只读数值核对；首批实际远端梯度更新完成前，不把编译、通信就绪或权重初始化称为学习验收通过。

2026-10-18 本次低探索实验已完成首批服务器更新：4277 条样本，82 次优化器步，完整完成 4 轮并在第 5 轮触发 KL 提前停止。采样与更新 log probability 最大误差为 3.81e-6，策略头参数相对原 BC 的 L2 差为 0.56605；两个采样器均已切换至版本 1 自动继续。

固定的 50 个 DA 可选状态中，DA 平均概率从 0.23819 降到 0.20795；整组 96 个固定状态中有 5 个首选动作改变。本批 60 次 DA 请求中 50 次原始 GAE 优势为负，DA 请求区间内记录造成伤害 7120、受到伤害 7539；区间伤害包含场上既有弹幕，不能直接归因为 DA 招式本体。一次更新不能证明后续概率或实战胜率必然持续改善。

独立证据为当前实验的 `first_update_verification.json`，其中用本机保存的更新后权重再次核对策略头确实改变，不仅依赖服务器自报。`execution_anomaly_review_first_update.json` 保存本次发现的低空受身窗口结束、D 输入迟到，以及一次控制输出间隔过大后松键回读超时的逐帧证据；这些执行问题尚未修复，不能用 Actor 已更新代替修复证明。

## 用真实离线操作检查控制合同

完整训练集和验证集使用 `python -m soku_ppo.action_ppo.offline_mask_audit --data 数据目录 --split train_val_split.json --output 新审计目录 --workers 8`。该入口只做 CPU 审计，不创建模型、优化器或游戏输入。它保留所有原生动作变化的分类，检查已标注请求及全部非 WAIT 持续控制标签，并为每份回放保存带行号的压缩冲突清单。

Graph 静态覆盖与 Mask 实时合法性分开报告。旧检查中的 `STATIC_CANDIDATE_RUNTIME_UNKNOWN` 只表示找到候选路径。新检查调用正式 `LegalActionResolver`，区分重建状态下允许、拦截和无法检查；飞翔、蓄力上下文只从已经发生的输入重建，缺失输入历史不能补零。WAIT 是派生监督，不是证明某条原生招式可执行的正例，单独统计。

历史 NPZ 没有实时取消标志、碰撞、锁定、输入缓存和完整动画游标；由载入动画表重建的状态不等于当时 DLL 的实际回读。因此全量运行完成也不自动获得实机认证，不能把未知条件视为通过。冲突先查标注时序、收招/落地边界和输入序列，再依据原生实现修正规则，不通过删标签或放开全部 Mask 消除差异。

## 从原 REP 补齐实时 Mask 证据

`scripts/audit_replay_runtime_masks.py --games 各独立游戏exe --output 核验输出目录` 在 ReplayDnD 回放中逐逻辑帧同步记录证据，不创建训练器。当前完整任务目录为 `<REPO_ROOT>_AI_evidence/runtime_mask_full_20261018`，`status.json` 显示完成的原 REP、核验分片、真实帧数、读取失败及拦截原因。在输出目录创建 `STOP` 文件后会完成当前 REP 并停止；移除该文件、重复同一命令可以复用完整证据继续核验。

DLL 仅在显式提供 `SOKU_MASK_EVIDENCE_PATH` 时写旁路档案，包含实时 frameFlags、碰撞与接触、moveLock/actionLock、姿势内帧、实际加载动画与目标锁表、地面高度/重力、技能装备、空中移动次数、受身/结界状态、蓄力状态，以及原生当前/缓存按键、bufferTimer、commandInputBuffer 末尾与命令解析位。旁路和既有 sokubin 都正常结束才产生完成凭据，随后保存 SHA256 并压缩；截断、读取失败和轨迹差异均不算通过。

`runtime_mask_evidence.py` 要求原训练分片的动作、段、位置/速度、血量、灵力、天气、技能和下一帧按键与重放一致，才重建同帧 GameState；`runtime_mask_audit.py` 直接调用正式 Resolver，记录请求时刻、实际转换前一帧、原生解析状态和失败时间线。原 REP SHA256 与固定划分的 NPZ SHA256 分别核对。镜像分片通过与原数据增强一致的水平反射检查，标为 `HORIZONTAL_REFLECTION_OF_RECORDED_RUNTIME`，不冒称重新在游戏中打出了镜像。

报告把原生动作请求、持续飞翔控制和派生的按住标签分开统计。自然恢复、未能辨别的蓄力分支及输入时序冲突继续保留。真实人类轨迹是检查 Mask 漏放的正例；这不等于验证了 Mask 放行的所有未见动作组合，也不等于由当前 Executor 重新执行全部请求。`graph_and_mask_certified` 在冲突和覆盖缺口解决前保持 false。
