# Suika V-Next 架构决策记录集（Architecture Decision Records, ADR）

> **方法论依据**：遵循 Michael Nygard（ThoughtWorks / IEEE Software）标准 **ADR（Architecture Decision Record）** 范式。
> **核心工程目的（切斯特顿栅栏保护 / Chesterton's Fence）**：软件演化与多轮 AI 协作中最常见的灾难，是后续开发者/AI 看到某处代码“似乎可以换成更潮的方法或更简单的启发式”，却不知道该替代方案**已经被实测证伪**。任何后续修改若试图推翻以下任一 `Accepted` 决策，必须先阅读对应的**“被否决方案与实测失败证据”**！

---

## ADR-001：100% 纯 PyTorch 标准算子与跨平台零编译可移植性
- **状态**：Accepted
- **背景**：同一份网络需要兼容 Windows ROCm、CUDA 和 CPU 参考推理。部署设备可能没有对应的 GPU 算子编译环境。
- **决策**：模型全部网络层（包括 `RG-LRU` 的 $O(\log T)$ 并行前缀扫描与 `64f` 环形 KV 局部注意力）**100% 采用原生 PyTorch 张量算子 + `F.scaled_dot_product_attention`**，且单步部署封装 `TraceableLiveStepVNext` 保持 0 警告 `torch.jit.trace` 兼容。
- **被否决方案与失败原因**：
  - *引入 `mamba_ssm`、`causal_conv1d`、`flash_attn` 或手写 CUDA `.cu` 扩展*：强绑定 NVIDIA Linux CUDA 工具链，在 Windows ROCm `AMD GPU` 与纯 CPU 玩家端无法编译或直接崩溃。且在 `d_model=256, B=1` 60fps 小矩阵场景下，瓶颈是内核启动延迟而非算力峰值，TorchScript trace 实测 CPU `6.63 ms` / GPU `4.83 ms` 已远优于 `16.67 ms` 帧预算。
- **守护断言**：`test_5_live_60fps_latency`、`test_8` (`8E` 零警告 TorchScript trace)。

---

## ADR-002：剔除 `13D habit`、`32D 四扇区雷达`、`129D s_pend` 与 `100% 装饰特效`
- **状态**：Accepted
- **背景**：旧版 Yidhar v13 包含手搓全局动作粗频率 `13D habit`、硬阈值切分 `32D 四扇区弹幕雷达`、空间层 `129D s_pend` Stem，以及混入大量无判定白烟/碎石粒子的背景对象池。
- **决策**：
  1. 彻底切除 `opp` 中的 `13D habit`（交由 `RG-LRU` 隐状态自动从时序中归纳对手习惯）；
  2. 彻底切除 `rel` 中的 `32D 四扇区雷达`（交由 24 槽连续敌弹注意力池 + `MaxPool` 处理，无框前摇实体按欧氏距离回退排序）；
  3. 彻底切除空间 `129D s_pend`，改为在时序核入口 `extra[96D]` 拼接紧凑 `4×16D` 在途按键环形槽位；
  4. 在分片落盘前由 `prune_vfx_objects_in_block` 100% 硬裁剪纯装饰特效（无攻击框、无受击框、未来不出框且无触发相位的粒子）。
- **被否决方案与实测证据**：
  - *保留 `13D habit`*：顺风压制与逆风挨打计数混杂，且无遗忘衰减，误导开局博弈；
  - *保留 `32D 四扇区雷达`*：`180px` 内方向跳变失真，与连续 `Cross-Attention` 职责重复；
  - *保留未过滤特效进模型*：全量语料实测高达 **`62.52%`** 的 `ExtObject` 是纯视觉烟雾特效，既挤占 24 槽真实战术实体名额，又使 65,539 局磁盘体积膨胀近一倍（裁剪后仅 `52.80 GiB`，且战术池特征差异 `< 5e-4`）。
- **守护断言**：`verify_vnext_hard_assertions.py` (`D-3` 98,348 帧模型侧 `0` 拒绝闭环)。

---

## ADR-003：否决 MoE，定型 `DualFiLM (DiT adaLN-Zero)` + 两层稠密 `SwiGLU` (`2.61M` 实机参数)
- **状态**：Accepted
- **背景**：曾评估在空间主干使用 Mixture-of-Experts（MoE）针对不同对手激活不同专家。
- **决策**：砍掉 MoE，采用 **原版 DiT `adaLN-Zero` 双源调制 `DualFiLM`（`h * (1 + γ) + β`，晴天基准 `_weather_ref` `.detach()` + 14 对手角色嵌入）+ 两层稠密 `Dense SwiGLU`（`d=256, ff=512`）**，实机推理参数精确控制在 **`2,613,278`（`2.61M`）**。
- **被否决方案与实测证据**：
  - *MoE 专家路由*：在 `B=1` 60fps 实时格斗推理中，MoE 动态路由/gather-scatter 带来额外内核启动开销，显存与延迟不仅没有改善，反而在单角色（西瓜专精对 14 角色）任务中造成专家负载失衡与样本割裂；`DualFiLM` 已知对手角色 ID 与天气真值，无需学习含噪路由器即可实现零额外延迟的精确特征仿射调制。
- **守护断言**：`test_2`、`main()` 参数量审计。

---

## ADR-004：连续物理凸组合 `(1 - a_t)` `RG-LRU`（无偏置）与窗口校准 `RoPE 256` 4H MHA
- **状态**：Accepted
- **背景**：直接照搬大语言模型（NLP）论文中的两处默认公式在 60fps 连续物理格斗长序列中暴露严重失配：
  1. Griffin 原论文假设离散词元近似独立白噪声，输入缩放采用 $\sqrt{1 - a_t^2}$ 且线性层带 `bias`；
  2. LLM 默认 `rope_base = 10000.0` 针对 `4K~128K` 上下文设计。
- **决策**：
  1. `RGLRUBlock` 改为**连续物理凸组合 EMA** `u_t = (1.0 - a_t) * i_t * xv_t`，且 `x_proj` 强制 `bias=False`；
  2. `SlidingWindowGQABlock`（`W=64` 帧）采用全秩 **4Q / 4KV 多头注意力**，并将旋转位置编码基数校准为 **`local_rope_base = 256.0`**；
  3. 空间主干与 Griffin 时序核共享**同一条不间断 256D Pre-RMSNorm 残差流**（移除生造的 `temp_in` 与 `0.7071` 手工混合门）。
- **被否决方案与实测失败证据**：
  - *保留 Griffin 白噪声 $\sqrt{1 - a_t^2}$ + `x_proj(bias=True)`*：60fps 格斗帧间自相关高达 `0.99` 且含非零直流分量，$\tau=4000\text{f}$ 慢通道稳态直流增益高达 $\sqrt{1-a^2}/(1-a) \approx \mathbf{89.4\times}$！在 `15,694` 帧（4.5 分钟）真实帕秋莉对战录像上实测，旧版原始 `||rglru_h||_2` 暴涨至 **`146.91`**，彻底淹没 `20f` 快战术通道。改为凸组合 `(1 - a_t)` 后直流增益在全时间尺度恒为 `1.0x`，同一录像全程 `||rglru_h||_2` 稳定在 **`2.83 → 3.51 → 3.46`**，快通道（`RMS=0.23~0.27`）与慢通道（`RMS=0.03~0.18`）完美共存！
  - *保留 LLM `rope_base = 10000.0`*：在 `W=64` 帧窗口内最低频通道最大旋转角仅 `0.36°`（约 25% 通道退化为常数死维度）。校准为 `256.0` 后全窗口最小旋转角提升至 `16.8°`（0 死维度）且 `56%` 频率对在 64 帧内单调不缠绕。
- **守护断言**：`test_9_paper_fidelity_and_long_horizon_invariants` (`9A`, `9D`)。

---

## ADR-005：永久剔除 `Muon`，全流程统一采用解耦 FP32 主权重 `AdamW`
- **状态**：Accepted
- **背景**：曾尝试在 BC 阶段引入针对超大 LLM 预训练提出的 Newton-Schulz 矩阵正交化优化器 `Muon`。
- **决策**：**永久移除 `Muon`**，在 [`suika_vnext/optim.py`](../suika_vnext/optim.py) 中统一使用原生 C++/HIP 融合内核的解耦 **`DecoupledAdamW` / `build_adamw`**（强制断言模型主权重为 FP32，`lr=3e-4, betas=(0.9, 0.999), eps=1e-6`，所有 `nn.Embedding` 词表、Norm、Bias 与 `*_empty` 严格设置 `weight_decay=0.0`，并支持 PPO 阶段 `film_stem_lr_mult=0.2`）。
- **被否决方案与失败原因**：
  - *保留 `Muon` 或“BC 用 Muon、PPO 换 AdamW”*：① `Muon` 强制将任意小梯度方向放大为单位谱范数正交步，在在线 PPO 高方差优势估计下极易把重要性采样比 $r_t(\theta) = \pi_\theta / \pi_{\text{old}}$ 推爆出 `[1-ε, 1+ε]` 信任域；② 若 BC 用 `Muon` 而 PPO 切换 `AdamW`，优化器动量二阶矩从零重建且更新几何突变（约 `5x` 步幅跳变），开局即冲毁 BC 策略先验；③ `2.61M` 模型在 `AMD GPU` 上完全不受优化器带宽限制，正统 `AdamW` 在 AlphaStar / Slippi-AI / 格斗 RL 中久经验证。
- **守护断言**：`test_4`、`audit_production_corpus.py`。

---

## ADR-006：单源控制器三路统一 `hold` 动作树（精确 MLE）与纯引擎真值蓄力锁
- **状态**：Accepted
- **背景**：西瓜同时拥有体术蓄力（`6[A]/2[B]/6[C]/J2[B]`）、必杀蓄力（`236[B]` 妖鬼-密、`22[B/C]` 火鬼）及持续雾化空冲（`66/44` hold），但卡组中同一搓招指令也可装备**不可蓄力**的异种必杀卡（如 `236` 装备 `520..523 元鬼玉`、`623` 装备 `525..527 厌雾`）。
- **决策**：
  1. 离线打标 `split_hold_runs_vnext` 与在线发键统一由同一个 `MacroExecutorVNext` 驱动，三路分支末拍统一汇入 `h_hold(1..4f)`；
  2. `compute_bc_loss` 移除人为 `card_pos_weight=2.0` 偏置（恢复无偏 `1.0`），确保动作树 BC 损失与 `-net.evaluate_actions` **精确等价（误差 `0.0e+00`）**；
  3. 在线蓄力防断触检测 `active_charge_button` **100% 依据 `suika.pat` 精确导出的引擎 `(action_id, sequence, pose)` 真值表 `is_suika_charging_state`**，配合采样与评估共享的 `>= 0.55` Logits 多数派门控（0 计时器）。
- **被否决方案与实测失败证据**：
  - *用帧数计时器或根据上一拍 `intent ∈ {1,2,3,4}` 启发式猜测处于蓄力态（`_pending_skill_charge_btn`）*：**已在 10 局真实人类录像硬断言 `B-4` 中被直接证伪**——当玩家卡组 `236` 携带不可蓄力的 `元鬼玉 (520)` 或 `623` 携带 `厌雾 (525)` 时，基于 `intent` 的启发式在 `K=1` 下产生了 **56 次错误锁键**（`95,842 / 95,898` 失败）！而纯引擎状态真值检测在 `K = 0..4` 全部 `96,772` 个非蓄力帧上实现了 **`0` 次误锁（`100.00%` 精确率）**。**严禁重新引入任何脱离引擎 `action_id` 确认的 `intent` 猜锁或计时器！**
- **守护断言**：`test_8` (`8A`, `8B`), `test_9` (`9C`), `verify_vnext_hard_assertions.py` (`A-1..A-4`, `B-1..B-4`, `D-1`).

---

## ADR-007：弹幕池先对非空输出做 `RMSNorm` 再回退 `*_empty` 占位符
- **状态**：Accepted
- **背景**：回合开场或立回空场时，`obj_e_mask` 或 `obj_b_mask` 全为 `False`（场上 0 颗子弹）。
- **决策**：在 `encode_spatial` 中，先对注意力与掩码最大池化（先将 `-inf` 掩零）输出执行 `ln_ca` / `ln_mp` / `ln_bc` (`RMSNorm`)，**最后**再用 `torch.where(any_valid, normed_out, *_empty)` 回退到零初始化可学习参数 `ca_empty / mp_empty / bg_empty`。
- **被否决方案与实测失败证据**：
  - *先回退零初始化 `*_empty` 再过 `RMSNorm`*：① 第 0 步零向量进入 `RMSNorm(0)` 导致分母为 $\sqrt{\epsilon} = 10^{-3}$，反向传播对 `*_empty` 产生 **$1000\times$ 梯度爆炸奇点**；② 第一步更新后，空场占位符被 `RMSNorm` 强行放大为单位能量 `RMS = 1.0`，向空间主干注入与“满屏弹幕”等量级的虚假能量；③ 若 `MaxPool` 的 `-inf` 先未掩零就乘 `0` 会直接产生 IEEE-754 `0 * (-inf) = NaN`。
- **守护断言**：`test_9` (`9B` 空场能量严格 `0.0` 且 `*_empty` 梯度 `< 1.0` 无奇点)。

---

## ADR-008：强制 `LiveAgentSession` 统一闭环（根除忙帧漏推隐患 A）与 `data/` 零 PyTorch 防火墙
- **状态**：Accepted
- **背景**：
  1. 实机 60fps 对战时约 68%~82% 的物理帧处于 `MacroExecutorVNext.is_busy == True`（正在发 `236` 前缀或 `hold` 保持）；
  2. Windows 下 16 进程并发提取 `.rep` 时，若子进程触发 `import torch`（加载 ROCm/HIP DLL），每个进程额外消耗 ~1.5 GB 提交内存，直接挤爆系统页文件。
- **决策**：
  1. 封装 [`suika_vnext/session.py`](../suika_vnext/session.py) `LiveAgentSession`：每一物理帧无条件推进 `net.step_features`，仅在 `not executor.is_busy` 决策帧调用 5 个动作头；
  2. 将数据管线独立为 [`suika_vnext/data/`](../suika_vnext/data/__init__.py) 纯 NumPy 子包，建立物理级零 PyTorch 防火墙。
- **被否决方案与实测失败证据**：
  - *在 `is_busy == True` 的帧为了省算力跳过 `step_features`（隐患 A）*：`Test 10` 反事实实测表明，仅半局 55 帧内跳过忙帧记忆更新就会导致 `core_feat` 产生 **`4.21` 的灾难性漂移**（`RG-LRU` 衰减时钟与 `64f RoPE` 相对帧距彻底错乱）。使用 `LiveAgentSession` 每帧推进记忆、仅跳过动作头，在 81.8% 忙帧占比下省去全部忙帧动作头调用的同时，与离线 `forward_sequence` 跨两小局 110 帧误差仅为 **`4.53e-06`**！
- **守护断言**：`test_10_live_agent_session_busy_frame_parity_and_module_hygiene`。

---

## ADR-009：底层物理按键流同源马尔可夫连续遮罩与跨块 `key_keep_tail` 传递
- **状态**：Accepted
- **背景**：策略输入 `extra[96D]` 包含上一帧已执行按键（列 `0..14`）以及 `K=1..4` 在途队列（列 `32..95`）。若不对它们做防因果混淆遮罩，策略会退化为“无脑复读上一帧按键”的惰性自回归器。若仅独立对每一帧做 IID 随机丢弃，`64f MHA` 注意力只需回看 `t-1 .. t-4` 的在途槽位即可 100% 偷看到同一个物理按键！
- **决策**：在底层**物理按键时间轴** $f \in [0 .. T + 3]$ 上生成两状态马尔可夫连续遮罩（静止遮盖率 `p = 0.25`，平均连续遮盖跨度 `mean_span = 14` 帧，大于最长动作宏周期），把同一物理按键 $f$ 的遮罩位同步施加到它在 `t = f` 的已执行列与 `t = f-1 .. f-4` 的全部在途槽位。并在 Stateful TBPTT 跨块边界通过 `LiveStateVNext.key_keep_tail` 无缝传递末尾 4 个物理键的遮罩状态。
- **守护断言**：`test_8` (`8C`), `test_9` (`9E` 块内与跨块 `K=0..4` 偷看泄漏率严格 `0.00%`), `verify_vnext_hard_assertions.py` (`C-1`)。

---

## ADR-010：复用无头 `worker0..15` 的批量采样在线 PPO 与种群自博弈架构（严格零和奖励 + 正向 KL 先验 + Main/Exploiter 轮流训练）
- **状态**：Accepted
- **背景**：为 `SuikaPolicyVNext` 构建萃香内战（`char_id = 9 vs 9`）强化学习阶段时，需解决：① 避免重复造无头环境或多进程重复加载 ROCm PyTorch；② 随机初始化的 `HLGaussCritic` 在训练初期产生高方差优势破坏对四 BC 策略；③ 单点采样反向 KL 会遗忘低频符卡/必杀分支；④ 剔除旧工程中没有理论依据的手工启发式（如重复招式打折、后退扣分、单侧加 `10..13f` 延迟致盲对手、手写像素框翻倍 KL 等）。
- **决策**：
  1. **直接复用现有无头运行时与批量采样**：复用 `data/workers/worker0..15` 锁步桥与 `soku_ai.env.{Delay, InputDelay}`。单进程多线程并发推进多路 `th123.exe`，通过 `LiveAgentSession.step_frame_batch` 批量推理。**正在进行的 BO3 对局跨 PPO 更新边界绝不中途腰斩**，打满整场 BO3 后再自动翻转 `1P <-> 2P` 座位与重抽对手。
  2. **动作树正向 KL + Critic 预热 + 整批优势标准化**：`compute_tree_forward_kl` 计算全状态一致的 $D_{\text{KL}}(\pi_{\text{BC}} \,\|\, \pi_\theta)$（`kl_threat_scale = 1.0`）。开训前先冻结策略预热 `HLGaussCritic`，每轮更新先训练价值网络再重算 GAE，并在整批有效决策帧上统一标准化优势。
  3. **严格零和奖励与对称种群自博弈**：奖励函数（`zero_sum_v1`）仅保留小局胜负（`±1.50`）、大局胜负（`±0.50`）、净血量差（`±1.00` 上限）和碎灵珠差（`±0.25` 上限），每帧严格满足 $r_{\text{1P}} + r_{\text{2P}} \equiv 0$。双方统一采用 `2..4` 帧对称公平观测延迟与标准采样温度 `T = 1.0`。公开联赛默认约 30% 自博弈、5% BC、其余由 PFSP 抽样。训练期胜率仅更新抽样分布。冻结对局矩阵单独保存。
- **守护断言**：`test_13_ppo_forward_kl_gae_critic_warmup_and_nash_league`。

## ADR-011：联赛改为按帧数计训练量、AlphaStar 70% 毕业线、16 场评估，并实现无人值守与采样提速

- **背景**：审查发现（1）每代 Main 30 次 / Exploiter 24 次更新是无依据的固定数，只相当于约 35 / 28 场 BO3，Exploiter 几乎离不开 BC；（2）每次评估只有 6 场 BO3，入池判断基本是噪声；（3）任一 `th123.exe` 崩溃即整个训练退出，且跑完固定代数就停；（4）BO3 结束重开游戏时所有 worker 同步空等，每帧推理有约 150 次小的主机到 GPU 拷贝，对手池变大后每帧推理次数线性增长。
- **决策**：
  1. 训练量按游戏帧数计（`main_phase_frames`、`exploiter_max_frames`，默认各 150 万帧），代数无上限（`generations = 0`），`STOP` 文件优雅停止。
  2. ME 提前毕业需阶段评估与独立复评都满足胜率 ≥70% 且 Wilson 单侧 95% 下界 >50%。超出训练预算后另走入池门槛。评估默认 8 对换边，共 16 场 BO3，失败时有限补赛。
  3. `league_state.json` + `active_learner/<role>_resume.pt` 每 10 次更新原子存档；`scripts/league_supervisor.py` 负责崩溃重启、心跳卡死检测与 1 小时 6 次崩溃熔断。严格分离在线 PFSP 快速 EMA（`live_pfsp`，decay=0.85）与纯冻结快照纳什胜率矩阵（`payoff_matrix.json`，不记录训练中途对局及未入池 Exploiter）。
  4. 采样端：后台异步重开对局（填充帧 + GAE 截断 + 下一帧必为新 BO3 的 `reset_mask`，保证 Step-0 概率比不变）；KO 判定后立即将慢动作/胜利姿势死帧标记为非活跃。单局崩溃作废重启。每 8 次更新按 PFSP 独立抽 2 个对手、新对局在其中等概率选择。默认启用 CPU TorchScript `optimize_for_inference` 多模型并行推理 + 融合 `sample_action_with_log_prob` 单遍动作头 + 复用 `anchor_core`（跨设备与 GPU FP32 误差 `< 2e-6`，采样吞吐提升 4x–5x）。
- **守护断言**：`test_14_unattended_league_async_respawn_crash_and_resume`。

---

## ADR-012：纯 C++ AVX2 自主 Worker 推理引擎（`VNextFastInfer.dll`）与零漂移特征热路径加速（Option A+）

- **背景**：即使切到 0-Torch 多进程环境池（`SubprocSuikaMirrorEnv`，`661–930 FPS`），主进程 Python 逐帧调度 PyTorch 推理（`collect_infer_s = 14.8–23.0s`）与 `LiveFeatureBuilderVNext` 每帧 4,292 次 Python/NumPy 小对象分配（`collect_env_s = 5.7–6.6s`）仍让 GPU 90% 以上时间处于空等。
- **决策**：
  1. 编写零依赖纯 C++ AVX2+FMA3 流式推理引擎 **`suika_vnext/cpp/VNextFastInfer.cpp` -> `VNextFastInfer.dll`** 与零 Torch 封装 **`suika_vnext/fast_infer.py`**，将 `10.46 MB` POD 权重通过 `SharedMemory` 共享并常驻 x64 CPU 96 MB L3 缓存（单核 `0.125–0.151 ms/帧`，实测 `max_core_err = 3.6e-6`, `max_lp_err = 3.8e-6`）。
  2. 将完整 `T_roll = 1024` 帧采样循环（含双侧推理、`MacroExecutorVNext`、`should_interrupt_vnext`、自然 BO3 重开与预分块状态快照）下沉到 0-Torch worker 子进程内自主并发执行，通过零拷贝 rollout `SharedMemory` 一次性交付给主进程 GPU 训练（每轮仅 1 次 IPC，彻底消除每帧 IPC 与 TorchScript 重编译开销）。
  3. 保持 `soku_bridge.dll`（单窗已达 `0.125 ms/帧`）不变，在不改变任何数值语义的前提下将 `LiveFeatureBuilderVNext` 热路径替换为 O(1) 查表字典、`kn.fighter_rows`、`GEO.fighter_box_features_one` 与纯标量计算（601 帧实战逐元素对比 `max_abs_diff == 0.000e+00`，特征耗时压缩 `6.88×`）。
- **实测收益（参考平台 x64 CPU + AMD GPU，真实无头 `th123.exe`，`W=16`）**：端对端训练吞吐从 `300 FPS`（ThreadPool）→ `661–930 FPS`（0-Torch MP + PyTorch）→ **`~4,900+ Learner FPS`**（`init_lp_diff = 1e-5`，`collect_infer_s = 0.5s`，`update_s = 1.4s`）。
- **守护断言**：`scripts/verify_fast_infer.py` + `tests/test_vnext_architecture.py`（`Test 14H`）+ 每轮 PPO 强制 `init_lp_diff < 2e-3` 硬断言。
