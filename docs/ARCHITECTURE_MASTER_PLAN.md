# Suika-Griffin-v1 模型设计与训练规划

> 从录像到实机的两段训练流程。文中历史测试记录用于说明设计取舍，受硬件和语料影响，不是本地复现的性能承诺。
> - [项目入口与环境配置](../README.md) · [交互式网络全景](suika_vnext_architecture.html)
> - **软件工程分层架构与接口契约（Clean Architecture & DbC）**：[`docs/SOFTWARE_ARCHITECTURE.md`](SOFTWARE_ARCHITECTURE.md)
> - **架构决策记录（ADR-001 ~ ADR-009 实证否决档案）**：[`docs/ADR_DECISIONS.md`](ADR_DECISIONS.md)

---

## 1. 项目总目标与硬约束

### 1.1 核心目标
用人类录像训练伊吹萃香（Suika，角色 ID 9）的操作策略，再在萃香内战中进行固定 BC 锚定的 PPO 联赛。游戏每秒推进 60 帧，单帧预算约 16.67 ms。模型、特征构造和游戏通信共享这段时间，不能把纯网络耗时当作端到端延迟。

### 1.2 算力与存储预算

| 资源 | 参考设置 | 如何复现 |
|---|---|---|
| CPU | x64，支持 AVX2 与 FMA | 无头回放从 2 路开始，逐步增加并发，按端到端帧率和重开耗时选取 worker 数 |
| GPU | 支持 PyTorch 的 CUDA 或 ROCm 环境 | 训练主干使用标准算子，避免依赖仅支持特定平台的编译扩展。BF16 需检查设备支持 |
| 内存 | 按同时驻留的解压分片数、批量和序列长度估算 | 测量预取队列、共享内存和主进程的峰值，预留游戏和系统用量 |
| 磁盘 | 录像、分片和运行目录各自独立 | 全量未压缩中间量曾估算达 1.45 TB。抽样测每帧落盘大小，按总帧数外推，并为重建和临时文件留空间 |
| 运行环境 | 独立 Python 环境 | 依赖见 [requirements.txt](../requirements.txt)，原生推理和游戏桥分别编译 |

### 1.3 输入只读和输出隔离

- `data/replays` 是用户提供的输入，`SOKU_AI_PYTHON_DIR` 指向只读协议适配器。
- `SOKU_HEADLESS_DIR` 是无头模板。每个游戏进程使用独立副本，只有只读资源包允许硬链接，玩家档案不能共用。
- `SOKU_SHARDS_DIR` 指向压缩分片，`runs` 保存训练、验证和联赛结果。不要让测试覆盖训练目录。

---

## 2. 录像筛选与规模估算（历史样本）

- **数据集目录**：`data/replays/`
- **总主索引**：`data/replays/manifest_all.jsonl`（已按 `min(P1_elo, P2_elo)` 从高到低全局排序，且标记跨源去重 `is_global_dup`）
- 以下是一次建库的统计示例，仓库不附带这些录像。不同评分阈值下的样本数是累计量。
  - 实盘有效 `.rep`：**91,659 份**（3.39 GiB，0 损坏、0 缺失、0 `.tmp` 残留）
  - 全局 SHA-256 唯一对局：**91,584 局**。按内容去重，按对局组切分，避免同一对局双方视角分散到不同集合。
  - **纯有评分对局（Rated）**：**83,196 局**（训练优先用这 83,196 局，尾部 8,388 局无评分作可选扩充）
  - **高分段课程分级（用于两阶段课程训练）**：
    - Tier S（双方 ≥ 2000）：**21,727 局**
    - Tier A（双方 ≥ 1900）：**31,943 局**
    - Tier B（双方 ≥ 1800）：**44,722 局**
    - Tier C（双方 ≥ 1700）：**58,337 局**
  - **严格角色边界（二进制头实测 0 违规）**：
    - 100% 包含己方 **西瓜（`suika`, ID=9）**（含 **8,376 局西瓜内战**，可双视角翻倍利用）
    - 严格排除 **6 名禁角**：早苗 (`sanae`, 15)、琪露诺 (`cirno`, 16)、阿空/高达 (`utsuho`, 18)、小町 (`komachi`, 12)、紫 (`yukari`, 8)、诹访子/青蛙 (`suwako`, 19)
    - 覆盖 **14 个目标对手**：`youmu, suika, sakuya, remilia, reimu, alice, meiling, yuyuko, patchouli, reisen, tenshi, marisa, aya, iku`

---

## 3. Yidhar v13 与 `SuikaPolicyVNext` 架构重构方案

### 3.1 保留 Yidhar v13 最有价值的 3 个实战机制
1. **高纯度物理与游戏机制输入契约（主动剔除 13D 伪习惯、32D 四扇区雷达、129D 空间 `s_pend` 与 100% 纯视觉特效）**：向下兼容 `assemble_v13` / `live_v13` 底层物理提取，但做了四项彻底净化，将第一层精简为 **5 个纯空间/机制 Stems + 2 个零特效变长战术弹幕池**：
   - **砍掉 `opp` 中混杂顺逆风挨打计数的 13 维全局粗频率 `habit`**（`opp` `182D → 169D`，去 `keyhold` 后 `161D` 进 `s_opp`。旧版 182D 输入自动切除 `168..180` 列），把对手风格记忆交给长程 `RG-LRU` 隐状态；
   - **砍掉 `rel` 中 `180px` 内方向全盲且硬阈值跳变的 32 维手搓四扇区弹幕雷达**（`rel` `66D → 34D` 纯敌我本体几何：`16D` 相对位移/破防窗 + `8D` 真红蓝框边到边距离 + `10D` 空战高度重力提前量。旧版 66D 输入自动切除 `24..55` 列），弹幕感知统一由连续 24-token 敌弹注意力池 + `MaxPool` 承担，并将 `.detach()` 后的 `enemy = cat(ca, mp) (256D)` 直接喂给 Critic；
   - **砍掉空间层错位且臃肿的 `129D s_pend` Stem**（若输入字典含旧 `"pend"` 键直接忽略），改为在时序核入口 `extra (96D)` 中合并 `32D` 基础时序状态与 **紧凑近 4 帧在途联机按键槽位（`4×16D`，本地 `K=0` 自动填零，兼容旧版 `32D` 输入自动补零）**，确保 Giuroll `K=1..4` 联机延迟下必杀蓄力与连段衔接 100% 不盲按；
   - **前处理 100% 硬过滤无用视觉特效 + 无框实体欧氏距离回退，将“背景池”净化为 `≤24` 槽《战术支援与可破坏实体池 `obj_b`》**：前处理阶段（`partition_tactical_object_pools`）在排序截断前直接丢弃一切无有效红框、无受击蓝框且确认后续永不出框的白烟/碎石/法阵粒子（对尚无红框的前摇火球/潜伏陷阱自动回退欧氏坐标距离排序，杜绝 `geo_edge=0` 假贴脸排序），同时模型入口保留 `is_tactical_object_token` 双重兜底屏蔽。
2. **敌/己对称双池战术弹幕 Attention ‖ Masked MaxPool + 纯训练期弹道撞击辅助监督**（敌方威胁池 ≤24 个走 `Self-Attn + (Cross-Attn ‖ MaxPool)`，零特效战术支援池 ≤24 个走 `Cross-Attn`。砍掉 Yidhar 直插动作头的 `Threat Skip` 私有门控旁路——`trunk → core` 双高速路本身零时序延迟——将 `h_bullet` 撞击倒计时预测收归纯 BC 训练期辅助头）。
3. **单源控制器驱动的三路统一收束 `hold` 动作输出树 + 无计时器引擎观测真值蓄力防抖（彻底解耦必杀轻重 `h_trig`，闭环排空 100.00% 对齐，采样与评估 Logits 100.00% 同构）**：摒弃重型外部取消表管家、手写离线跳帧算术与开环帧数计时器启发式，由独立纯 Python 控制器模块 `suika_vnext/controller.py`（`MacroExecutorVNext` + `should_interrupt_vnext`）同源驱动离线标签切分与在线 60fps 发键（消除 `pre_skip` 真空带、预输入短按盲区与 `[0]` 上升沿补拍错位，闭环排空对齐率 `100.00%`）。先由 `h_intent(9)` 选择分支：① **普通直键（`0`，含 `6D/4D`/八向飞翔/体术蓄力）**走 `h_dir(9) → h_btn(6)`；② **必杀搓招（`1,2,3,4,8`）**走独立 `h_trig(2: B/C)`；③ **双击冲刺（`6,7` 即 `66/44` 零耗灵空冲与地面雾化）**直通。**三路最后一拍统一汇入 `h_hold(1~4帧)`**，并配合直接从 `suika.pat` 导出的**无计时器观测真值蓄力检测（`_last_emitted_btn` + `is_suika_charging_state`，`K=0..4` 全状态 `0.00%` 误锁）** + **`sample_action` / `evaluate_actions` 共享的 Logits 空间多数派滞回门控（$\ge 0.55$ 防硬币断触，PPO 采样/评估密度 `100.00%` 同构，全部 2,352 个叶节点总概率严格归一为 `1.0 ± 1.2e-7`）**。

### 3.2 五项设计的依据与验证方法

| 模块 | Yidhar v13 现状短板 | `SuikaPolicyVNext` 最终定型方案 | 验证出处 | 单机/实时收益 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 尺度稳定与空池零奇点** | 无观测归一化；`AlignedLinear` 每帧动态 `F.pad`。空池零向量若进 `RMSNorm` 产生首步 1000 倍奇点 | **全网单一不间断 Pre-RMSNorm 残差流 + 弹幕池先 `RMSNorm` 后回退 `*_empty`（空场零假能量、零奇点）+ 原生 `nn.Linear`** | **RMSNorm** (NeurIPS 2019) + **Pre-LN** (ICML 2020) | 消除动态 `F.pad` 与空池梯度奇点，全程输出 `core` 均方根恒定 `1.00` |
| **2. 条件分化与门控主干** | 仅天气有 FiLM；20×20 混训无对手专属调制，320D 宽主干带冗余 | **5 路完整输入 `Query` (`448D→256D`，纳入天气连续计时器) + 原版 DiT `adaLN-Zero` 双源 `DualFiLM` (`1 + γ` 零初始化，`clear` 基准 `.detach()`) + 两层稠密 `Dense SwiGLU`（`d=256, ff=512`）** | **FiLM** (AAAI 2018) + **DiT** (ICCV 2023) + **Faynt / AlphaStar** | 专为“西瓜 vs 14 对手”聚焦容量。实机参数 **`2.61M`**（比 Yidhar v13 轻 **40.5%**），零生造拼接层 |
| **3. 时序记忆核（连续物理凸组合与窗口校准）** | 单层老式 `GRUCell`（320D）：BC 长序列串行慢，ROCm BF16 MIOpen 原生反向报错。且切局清零导致每把开局失忆 | **单一残差流 Griffin 时序核（`d=256`）：零初始化加法注入 `extra_in(96D)` + 连续物理凸组合 `(1 - a_t)` 对数多尺度 `RG-LRU`（快慢通道直流增益恒等 `1.0x`，无挤压）+ 64 帧全 4 头因果 `MHA`（`4Q/4KV`，`rope_base=256.0`）+ 小局/大局双级重置** | **Griffin** (DeepMind 2024) + **GRU Convex EMA** + **Faynt** | 15,694 帧超长真实对局实测原始 `‖rglru_h‖` 恒稳在 `2.83~3.51`（20f 快通道绝不被 4000f 慢通道淹没）。流式与跨块切分严格等价（误差 `< 5e-6`） |
| **4. 完整视野分布 Critic 与精确动作树 MLE** | 标量 MSE 回归。动作损失各分支独立求均值破坏联合概率先验 | **精确自回归动作树极大似然 `compute_bc_loss == -evaluate_actions`（无偏 `card_pos_weight=1.0`）+ `HL-Gauss` `[-5.0, +5.0]` 81 桶分布 Critic（纳入敌弹池 + 己方陷阱/敌方人偶要石池 `own_obj`，`.detach()` 零泄漏）** | **AlphaStar** (Nature 2019) + **Stop Regressing** (ICML 2024) | BC 损失与 PPO `evaluate_actions` 误差 `0.0e+00` 同构；`[-5, +5]` 兼容进攻奖励塑形不截断，实机 0 参数开销 |
| **5. 正统解耦 FP32 主权重 `AdamW`** | 跨阶段混用未验证的 LLM 正交化优化器会导致 PPO 信任域爆炸与切换冲击 | **全程统一采用经过正统格斗/RTS RL 验证的原生解耦 `AdamW`（强制 FP32 主权重防 BF16 舍入停滞，`betas=(0.9, 0.999)`，`nn.Embedding` 严格排除出权重衰减保护长尾招式 ID，支持 PPO 阶段 `film_stem_lr_mult=0.2` 阻尼）** | **Decoupled AdamW** (ICLR 2019) + **AlphaStar / Slippi-AI / Shūkai** | 彻底消除 BC→PPO 换优化器的 5 倍步幅冲击与低信噪比噪声放大，工程绝对稳健 |

---

## 4. `SuikaPolicyVNext` 网络数据流规范（推理参数量约 `2.61M`，三路统一 `hold` 定型版）

```text
[输入 Dict x] (向下兼容 assemble_v13。严格剔除 keyhold0..7 / 13D habit / 32D radar / 129D pend)
   ├── 5 Pure Spatial / Mechanics Stems (nn.Linear + RMSNorm + SiLU, 总宽 448D = 14×32, 归属 AdamW)
   │     s_self(128), s_opp(128), s_rel(64), s_card(64), s_weather(64)
   ├── DualFiLM 生成器 (原版 DiT AdaRMSNorm-Zero `h * (1 + γ) + β`，零初始化，绝不截断残差主干流)
   │     Δw = s_weather(w) - s_weather(clear)  +  opp_char_emb(opp_cid)
   │     → 产出 3 组 (γ_i, β_i) ∈ R^256，在各层 RMSNorm 后、非线性算子前做分支内仿射调制
   ├── Query = SiLU(DualFiLM_0(RMSNorm(Linear(cat(全部 5 路 Stems = 448D) → 256))))
   ├── 双池零特效战术弹幕注意力 (先对有效非空池做 RMSNorm 再回退 `*_empty`，空场零奇点、零假能量)
   │     • 敌方威胁池 obj_e[≤24, 56+12] → en_in(128) → 4H Self-Attn → en_kv_norm → (ln_ca(4H CA)[128] ‖ ln_mp(MaxPool)[128])
   │     • 战术支援池 obj_b[≤24, 56+12] (前处理已滤除100%烟雾/特效) → bg_in(128) → ln_bc(2H Cross-Attn)[128]
   ├── 空间融合主干 (Spatial Trunk, d=256，单一不间断 Pre-RMSNorm 残差流起点)
   │     • trunk_in (正交初始化): cat(q 256, ca 128, mp 128, bc 128) = 640 → 256
   │     • Block 1 & Block 2: x ← x + SwiGLU(DualFiLM_1/2(RMSNorm(x)), ff=512) → trunk [256D]
   ├── 混合 Griffin 时序核 (在同一条 256D Pre-RMSNorm 残差流上直通演进，支持跨块 kv_cache + key_keep_tail TBPTT)
   │     • 时序加法注入: x ← trunk + extra_in(RMSNorm(extra[96]))  (零初始化输出层，第 0 步 100% 空间恒等直通)
   │     • Layer A: Convex RG-LRU (`h_t = a_t * h_{t-1} + (1 - a_t) * i_t * xv_t`, `x_proj` 无偏置，快慢全通道直流增益恒等 `1.0x`)
   │     • Layer B: SlidingWindowMHA (W=64 帧, 4Q/4KV 全秩多头, hd=64, 均衡窗口频谱 `rope_base=256.0` + 跨块/环形 KV Cache)
   │     • Layer C: x ← x + SwiGLU(RMSNorm(x), ff=384) → core = final_norm(x) [256D, 严格单位 RMS = 1.00]
   ├── 三路统一收束 `hold` 动作输出树 (Unified 3-Branch Universal-Hold Tree, 2352 叶节点 ∑P = 1.0, BC == -evaluate_actions)
   │     • 根节点: h_intent(256 → 9)
   │         ├─► 路 1 (intent=0 普通直键/6D/飞翔/体术): h_dir(256→9) → h_btn(256+9→128→6) ──┐
   │         ├─► 路 2 (intent∈{1,2,3,4,8} 必杀搓招):     h_trig(256+9→64→2: B/C 轻重二选一) ──┼─► h_hold(256+9+9+6→128→4)
   │         └─► 路 3 (intent∈{6,7} 双击 66/44 冲刺):     直接贯通 ──────────────────────────┘     [最后一拍保持 1~4 帧!]
   ├── [仅 BC 训练，实机剥离] 5 个边界安全辅助头 (ignore_index=-1 + risk_ok/hp60_ok)：h_bullet + opp8/opp15/risk20/hp60
   └── [仅 PPO/IQL 训练，实机剥离] HL-Gauss [-5,+5] 81 桶分布 Critic: cat(detach(5 Stems 448 + core 256 + enemy 256 + own_obj 128)) = 1088 → 256 → 256 → 81 bins
```

- **一次历史基准测试（含 15,694 帧长对局的时序稳定性检查）**
  - **体量对比**：总参数 **`3,148,879`（3.15M）**。**实机 60fps 推理仅 `2,613,278`（2.61M，比 Yidhar `PolicyV13` 的 `4.39M` 轻 40.5%）**（BC 5 个辅助头 `168,608` 与 81 桶完整视野 Critic `366,993` 实机完全剥离）；
  - **连续物理长程平稳性、MLE 同构与三方流式等价校验**：`15,694` 帧（4.5 分钟）真实长对局从第 `128` 帧至第 `15,693` 帧，原始 `‖rglru_h‖_2` 始终平稳保持在 **`2.83 → 3.51 → 3.46`**（`20f` 快战术通道 `RMS = 0.23~0.27` 与 `4000f` 慢习惯通道 `RMS = 0.03~0.18` 同量纲共存、零挤压），`core` 均方根全程 **`1.0000`**；`compute_bc_loss` 与 `-evaluate_actions` 误差 **`0.0e+00`**。全部 `2,352` 叶动作概率和 **`1.0 ± 3.6e-7`**。整序列、逐帧流式与跨块 `kv_cache` 三方误差 **`4.77e-06`**；
  - **实机 60fps 延迟（`torch.jit.trace + freeze`，帧预算 16.67 ms）**：
    - 纯 CPU `x64 CPU`（FP32 / 2 线程, `B=1`）：**`6.63 ms/帧`（`150.9 FPS`）**（比 Yidhar v13 同条件 `8.22 ms` 快 **19.3%**）；
    - GPU（ROCm 7.2.1 BF16, `B=1`）：**`4.83 ms/帧`（`207.0 FPS`）**；
    - GPU（ROCm 7.2.1 BF16, `B=32` 并发 RL）：**`4.31 ms/步`（`7,421.4 env-FPS`）**。

---

### 4.1 为什么可以并行计算递归记忆

对单个通道，将门控后的候选记为 $u_t$，保留门为 $a_t\in[0,1]$。令 $b_t=(1-a_t)u_t$，则状态递推为

$$h_t=a_t h_{t-1}+b_t.$$

当 $a_t=a$ 且输入恒定为 $u$ 时，展开 $n$ 步得到 $h_n=a^n h_0+(1-a^n)u$。只要 $a<1$，快慢通道的稳态都趋于 $u$，响应速度由 $a$ 决定。定值门的半衰期为 $\log(1/2)/\log(a)$。实际门随帧变化，此式用来理解参数初始化。

把每帧看成仿射映射 $(a,b)$，两个相邻区间合并时有

$$(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,\ a_2b_1+b_2).$$

组合有结合律，离线可用前缀扫描并行求出各时刻状态。在线每次只推进一帧。整场重置时切断旧状态的系数，小局重置只清局部注意力。数值验证应同时检查分块输出和块尾状态，否则下一块才会露出的错误容易被漏掉。

### 4.2 如何核算动作树的 2,352 个叶子

根有 9 个输出位置，索引 5 被屏蔽。普通分支有 9 个方向和 6 个二值按键，必杀有 5 种意图各配 2 个触发键，冲刺有 2 种意图。三路末拍各有 4 种持续时长，所以未施加局面约束的结构计数为

$$4(9\cdot 2^6+5\cdot 2+2)=2352.$$

这是策略空间的叶子数。BC 实机的蓄力连续阈值为 0.55。PPO 默认关闭这项硬阈值，采样和重算必须使用同一配置，详见 [PPO 数学契约](PPO_TRAINING_ARCHITECTURE.md)。控制器把宏展开为物理输入后，多条路径可能产生相同按键。对普通分支，记按键位为 $b_j$，对应条件概率为 $p_j$，其联合对数概率为

$$\log P(i=0)+\log P(d\mid i=0)+\sum_{j=1}^6[b_j\log p_j+(1-b_j)\log(1-p_j)]+\log P(h\mid i,d,b).$$

必杀只加相应的触发键概率，冲刺省略方向和按键的独立采样。训练时先将各分支转成规范末拍，再计算 hold。比较 BC NLL 和回放动作负对数概率时，须对齐有效帧、合法掩码、删失时长和附加权重。

## 5. 从输入校验到联赛的验收顺序

| 阶段 | 任务内容 | 验收标准（硬门槛） | 当前状态 |
| :--- | :--- | :--- | :--- |
| **Phase 0** | 编写核心规划文档 + 完成 模型 `2.61M` 定型架构（凸组合 `RG-LRU` + `64f` 4H MHA + 正统解耦 `AdamW`）及 9 大项硬断言验证 | ① 三方流式/跨块 KV 等价（`4.77e-6`）；② 15.7k 帧长对局 `‖rglru_h‖≈3.5` 快慢通道零挤压；③ 空池零奇点 & `BC == -evaluate_actions` 误差 `0.0`；④ 全程解耦 FP32 主权重 `AdamW` | **已完成（9/9 通过）** |
| **Phase 1** | 无头 16 路常驻守护并发将 `65,541` 局有效对局提取为 **`52.80 GiB` 零特效 Zstd 分片**（`data/shards/`） | ① 提取 `65,539 / 65,541`（`99.997%`，仅 2 份原始断线/挂机坏档排除）；② `train=62,196` / `val=3,343`（256 桶均衡、0 跨集泄漏）；③ 滤除 `62.52%` 纯装饰特效；④ 32 分片抽检 `103,089/103,089` 闭环排空 `100.00%` 对齐 | **已完成（100% 审计通过）** |
| **BC 两段课程** | 整场有状态 TBPTT，`T=256`。先广覆盖学习，随后高分段精调。峰值学习率分别为 `3e-4` 和 `1e-4` | 按对局组留出验证集，统计联合动作树 NLL、开局覆盖与跨小局记忆 | `scripts/train_bc.py` |
| **人类锚定 PPO** | 冻结 BC，训练隔离梯度的 HL-Gauss Critic 和带正向 KL 的策略，PFSP 调度历史对手 | 比较完整换边对局、分边胜率、净血差和截断。公开联赛限定萃香内战 | `scripts/run_suika_league.py` |

---

## 6. 工程防退化铁律（每次改动必须回归验证）
1. **流式等价性铁律**：任何修改 `RG-LRU`、`SlidingWindowGQA` 或 `DualFiLM` 后，必须跑 `test_streaming_parity`，保证长度 $T > W_{\text{local}}$（跨越环形 KV Cache 回绕边界）时并行前向与逐帧 `step()` 的输出误差 `< 1e-4`（fp32）。
2. **因果混淆红线**：严禁将 `keyhold` 或未遮罩的未来帧泄漏进策略输入；BC 训练在底层物理按键轴 `f ∈ [0 .. T + 3]` 上执行同源马尔可夫连续区间遮罩（`p = 0.25, mean_span = 14f`），同步遮盖已执行键与 `K = 1..4` 全部在途槽位（`64` 帧 GQA 跨步回看泄漏率严格为 `0.00%`）。
3. **Critic 隔离红线**：任何时候调用 `value_logits(st, h)` 必须对 Actor 侧全部张量执行 `.detach()`，单测验证 `max_actor_grad == 0.0`。
4. **平台边界**：网络使用 PyTorch 标准算子。游戏桥依赖 x86 Windows，AVX2 推理依赖 x64 Windows。
5. **实机 / PPO 宏锁定期每帧记忆必推铁律（`LiveAgentSession` 消除隐患 A）**：实战 60fps 运行时约 68% 的物理帧处于 `MacroExecutorVNext.is_busy == True`（正在搓 `236` 前缀或按住 `hold` 保持）。严禁任何实机或 PPO 采样脚本裸调底层模块并在忙帧跳过 `net.step_features`！一切实机对战与在线 PPO 采样应遵循 `suika_vnext/session.py` 中的 `LiveAgentSession.step_frame(...)` 与 C++ 等价实现的逐帧契约——**每一帧 60fps 物理帧（无论忙闲）无条件推进 `step_features` 更新 `RG-LRU` 衰减与 `64f RoPE` 环形 KV 步长，仅在 `not executor.is_busy` 决策帧运行 5 个自回归动作头**，从代码结构上根除忙帧漏推导致的时序失配。

---

## 7. 模块化代码分层清单（`suika_vnext/`）

| 模块路径 | 单一职责说明 | PyTorch 依赖 |
| :--- | :--- | :---: |
| `suika_vnext/config.py` | 模型超参、动作树维度常量与 `suika.pat` 引擎精确蓄力状态判定表 | 否（纯 Python） |
| `suika_vnext/controller.py` | 三路统一 `hold` 宏执行器 `MacroExecutorVNext` 与 6 触发器公平视角反射打断 | 否（纯 Python） |
| `suika_vnext/features.py` | 零特效战术实体准入判定、敌我双池划分与 `K=0..4` 在途指令张量编码 | 是 |
| `suika_vnext/modules.py` | `RMSNorm`、`SwiGLU`、`DualFiLM`、连续物理凸组合 `RG-LRU` 与 `64f RoPE256` 4H MHA | 是 |
| `suika_vnext/model.py` | `SuikaPolicyVNext` 主干/动作树/辅助头/HL-Gauss Critic 与 `LiveStateVNext` | 是 |
| `suika_vnext/losses.py` | 删失生存 `hold` 似然与严格对齐 `-evaluate_actions` 的精确动作树 BC 损失 | 是 |
| `suika_vnext/optim.py` | 正统解耦 FP32 主权重 `DecoupledAdamW` / `build_adamw`（排除 Embedding 权重衰减） | 是 |
| `suika_vnext/session.py` | 统一 60fps 闭环会话 `LiveAgentSession`（根除忙帧漏推隐患 A）及 TorchScript 追踪封装 | 是 |
| `suika_vnext/data/{types,capture,labeling,shard_io,dataset}.py` | 无头回放捕获、三路统一 `hold` 标注、无损特效裁剪、Zstd 分片读写与 Stateful TBPTT 数据流 | **严禁（0 Torch）** |
