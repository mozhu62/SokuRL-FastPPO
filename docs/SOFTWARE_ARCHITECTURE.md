# Suika V-Next 软件工程架构与接口契约规范（Software Architecture & DbC Specification）

> **方法论依据**：遵循 Robert C. Martin **整洁架构（Clean Architecture 单向依赖法则）**、Simon Brown **C4 组件分层模型**、Bertrand Meyer **契约式设计（Design by Contract, DbC）** 与 *Building Evolutionary Architectures* **架构适应度函数（AST Fitness Functions）**。
> **配套文档**：
> - [安装、目录和命令行示例](../README.md)
> - 在线 PPO 与种群自博弈训练架构说明：[`docs/PPO_TRAINING_ARCHITECTURE.md`](PPO_TRAINING_ARCHITECTURE.md)
> - 架构决策记录（为什么否决了各种替代方案）：[`docs/ADR_DECISIONS.md`](ADR_DECISIONS.md)
> - 数学模型推导与训练流程：[`docs/ARCHITECTURE_MASTER_PLAN.md`](ARCHITECTURE_MASTER_PLAN.md)

---

## 1. 分层整洁架构与单向无环依赖图（Clean Architecture & Acyclic DAG）

为彻底杜绝“循环导入”、“多进程数据 Worker 误载入 PyTorch 撑爆 25 GB 页文件”以及“控制器离线标注与在线发键逻辑分叉”，全仓库严格划分为 **5 个单向依赖层（Layer 0 → Layer 4）**。任何内层模块**严禁**反向导入外层模块（由 `tests/test_vnext_architecture.py` 中的 AST 架构适应度函数在每次测试时自动静态校验）。

```mermaid
flowchart TD
    subgraph L0["Layer 0: 纯领域常量与同源控制器 (0 Torch, 0 NumPy)"]
        CFG["suika_vnext/config.py<br/>超参 / 动作树维度 / suika.pat 引擎蓄力真值表"]
        CTRL["suika_vnext/controller.py<br/>MacroExecutorVNext / should_interrupt_vnext"]
        CFG --> CTRL
    end

    subgraph L1A["Layer 1A: 纯 NumPy 数据子包 (0 Torch 物理防火墙)"]
        DT["data/types.py<br/>SVNXZST1 常量 / InMemoryMatchBlock"]
        CAP["data/capture.py<br/>无头 th123 守护 / JobObject / AVX2 解包"]
        LBL["data/labeling.py<br/>split_hold_runs_vnext / 公平视角标签"]
        SIO["data/shard_io.py<br/>无损特效裁剪 / 稀疏框打包 / Zstd 读写"]
        DS["data/dataset.py<br/>assemble_vnext / Stateful TBPTT 数据流"]
        LDR["data/tbptt_loader.py<br/>ShardCorpusIndex / SharedMemory 多槽位流预取器"]
        DT --> CAP
        DT --> LBL
        LBL --> SIO
        DT --> DS
        DS --> LDR
        SIO --> LDR
    end

    subgraph L1B["Layer 1B: PyTorch 特征代数与基础神经算子"]
        FEAT["suika_vnext/features.py<br/>战术实体准入 / 双池划分 / K=0..4 在途编码"]
        MODS["suika_vnext/modules.py<br/>RMSNorm / SwiGLU / DualFiLM / Convex RG-LRU / 64f MHA"]
    end

    subgraph L2["Layer 2: 核心策略与双层记忆实体"]
        MDL["suika_vnext/model.py<br/>LiveStateVNext / SuikaPolicyVNext"]
    end

    subgraph L3["Layer 3: 用例编排层 (训练损失 / 优化器 / 60fps 闭环会话 / PPO 联赛)"]
        LOSS["suika_vnext/losses.py<br/>hold_survival_nll / compute_bc_loss"]
        OPT["suika_vnext/optim.py<br/>DecoupledAdamW / build_adamw"]
        SESS["suika_vnext/session.py<br/>LiveAgentSession / step_frame_batch"]
        FINF["suika_vnext/fast_infer.py + cpp/VNextFastInfer.cpp<br/>纯 C++ AVX2 流式推理 DLL (0-Torch 封装, L3 共享 10.46MB 权重)"]
        TRN["suika_vnext/training/{bc_trainer,checkpoint,metrics,calibration}.py<br/>三阶段课程 Stateful TBPTT BC 训练引擎"]
        RL["suika_vnext/rl/{decks,rewards,ppo_loss,headless_env,mp_env,ppo_trainer,league}.py<br/>纯 C++ AVX2 多进程自主采样 + GPU PPO + 无人值守内战联赛"]
    end

    subgraph L4["Layer 4: CLI 流水线脚本 / C++ 原生桥 / 回归审计套件"]
        SCRIPTS["scripts/{build_vnext_manifest,extract_vnext_corpus,train_bc,train_ppo,run_suika_league,league_supervisor,play_live}.py"]
        TESTS["tests/test_vnext_architecture.py"]
    end

    CFG --> DT
    CFG --> LBL
    CTRL --> LBL
    CFG --> DS
    CFG --> FEAT
    CFG --> MODS
    FEAT --> MDL
    MODS --> MDL
    CFG --> MDL
    MDL --> LOSS
    MDL --> OPT
    MDL --> SESS
    MDL --> TRN
    LOSS --> TRN
    OPT --> TRN
    LDR --> TRN
    CTRL --> SESS
    L1A --> SCRIPTS
    L3 --> SCRIPTS
    L1A --> TESTS
    L3 --> TESTS
```

### 1.1 各层静态依赖硬边界（AST Fitness Rules）
1. **Layer 0 (`config.py`, `controller.py`)**：仅允许使用 Python 标准库（`dataclasses`、`typing` 等）。**严禁 `import torch` 或 `import numpy`**。这保证了离线多进程打标器与在线 60fps 发键器 100% 共享同一套 `MacroExecutorVNext` 状态机。
2. **Layer 1A (`suika_vnext/data/*` 与薄门面 `extraction.py`)**：仅依赖 Python 标准库、`numpy`、`pyarrow`（Zstd C++ 压缩）、Layer 0 及只读挂载的 `soku_ai` 几何表。**严禁出现 `import torch`**（任何子进程执行 `import suika_vnext.data` 后必须满足 `'torch' not in sys.modules`）。
3. **Layer 1B (`features.py`, `modules.py`)**：仅依赖 `torch` 与 `config.py`，**严禁向上导入 `model.py`、`losses.py`、`optim.py`、`session.py` 或 `data/`**。
4. **Layer 2 (`model.py`)**：仅依赖 `torch`、`config.py`、`features.py`、`modules.py`。**严禁在模块加载期急切导入 `losses.py`、`session.py`、`optim.py` 或 `data/`**（文件末尾仅保留 PEP 562 `__getattr__` 惰性钩子以兼容旧代码）。
5. **Layer 3 (`losses.py`, `optim.py`, `session.py`)**：互不交叉耦合，各自单向依赖 `model.py` / `controller.py` / `config.py`。

---

### 1.2 外部适配器

设置 `SOKU_AI_PYTHON_DIR` 指向包含 `soku_ai` 子目录的路径。请自行提供兼容实现及其游戏知识表。采集需要 `protocol`、`wire_cache`、`game_knowledge`、`object_triggers` 等接口，特征和标签使用 `features_v13` 与动作表。部分实机路径还使用 `env`、`predict_v13`。请以各入口的延迟导入为准，缺失适配器时无法直接采集真实对局。

网战确认帧还要求 `protocol` 支持 `ExtNet`、`ConfirmedFrame`、`ConfirmedHistory`、`EXT_NET`、`EXT_CONFIRMED`、`CONFIRMED_KIND` 与 `CONFIRMED_HEAD`。请使用兼容版本。桥接未提供确认快照时，实机端仍可走延迟观测。对象序列尾段由本项目的 [wire_ext.py](../suika_vnext/data/wire_ext.py) 解码，无需改动参考包。

### 1.3 录像清单

`scripts/build_vnext_manifest.py` 接受 JSONL。每行提供 `id`、`sha256`、`relpath`、`p1_id`、`p2_id`、`ratings` 两侧评分。`names` 是双方昵称列表，`set`、`source`、`startedAt` 可用于分组。使用相对于录像目录的路径，先检查实际文件存在，并用稳定的匿名代号代替玩家昵称。相同录像去重，同组对局应归于同一分区。

### 1.4 传输与存储

游戏端为 x86，Python 和 AVX2 推理库为 x64，不能混装。扩展包通过 `0x10` 追加对象序列号。旧流无该字段时按未知处理。`shard_io.py` 用 PyArrow 和 Zstd 保存分片。换小局清短期缓存，换对手清全量状态，分块切分点本身不触发重置。

## 2. 契约式设计（Design by Contract）数据与张量接口规范

### 2.1 模型 15 键输入契约（`LIVE_INPUT_KEYS`）

在线单步推理（`LiveAgentSession.step_frame`）接受前导维度为 `[1, ...]`（或无 batch 维 `[...]` 自动补齐）的字典。离线序列训练（`forward_sequence` / `compute_bc_loss`）接受前导维度为 `[B, T, ...]` 的字典：

| 键名 (`key`) | 序列形状 `[B, T, ...]` | 单步形状 `[B, ...]` | `dtype` | 坐标系 / 语义与硬前置条件（Preconditions） |
| :--- | :--- | :--- | :--- | :--- |
| `self` | `[B, T, 168]` | `[B, 168]` | `float32` | 己方状态。列 `48..55` (`keyhold0..7`) 在数据源与模型入口双重掩零防因果混淆 |
| `opp` | `[B, T, 169]` | `[B, 169]` | `float32` | 对手公平延迟观测状态（已永久剔除旧 13D `habit`。若传入旧 182D 自动切除 `168..180` 列） |
| `rel` | `[B, T, 34]` | `[B, 34]` | `float32` | 纯敌我本体几何与红蓝框边到边距离（已永久剔除旧 32D 四扇区 `radar`） |
| `card` | `[B, T, 108]` | `[B, 108]` | `float32` | 手牌槽位、灵力消耗、卡组剩余统计特征 |
| `weather` | `[B, T, 41]` | `[B, 41]` | `float32` | 天气连续倒计时与机制特征（同时进入 `DualFiLM` 与 `Query 448D`） |
| `ids` | `[B, T, 4]` | `[B, 4]` | `int64` | `[self_char_id, opp_char_id, self_act_idx, opp_act_idx]` |
| `card_idx` | `[B, T, 10]` | `[B, 10]` | `int64` | 手牌与卡槽离散卡 ID 嵌入索引 |
| `weather_ids` | `[B, T, 2]` | `[B, 2]` | `int64` | `[active_weather_id, displayed_weather_id]`（晴天基准 `WEATHER_NONE_ID = 22`） |
| `obj_e` | `[B, T, 24, 56]` | `[B, 24, 56]` | `float32` | 敌方威胁实体池（过滤装饰特效。无框前摇火球按欧氏距离排序） |
| `obj_e_act` | `[B, T, 24]` | `[B, 24]` | `int64` | 敌方实体动作离散嵌入索引 |
| `obj_e_mask` | `[B, T, 24]` | `[B, 24]` | `bool` | `True` 表示槽位有效。全 `False` 空场时保证零梯度奇点、零假能量 |
| `obj_b` | `[B, T, 24, 56]` | `[B, 24, 56]` | `float32` | 己方子弹/火男 + 敌我可破坏人偶/要石战术支援池（100% 零特效） |
| `obj_b_act` | `[B, T, 24]` | `[B, 24]` | `int64` | 战术支援池实体动作离散嵌入索引 |
| `obj_b_mask` | `[B, T, 24]` | `[B, 24]` | `bool` | `True` 表示槽位有效 |
| `extra` | `[B, T, 96]` | `[B, 96]` | `float32` | **自我朝向（Ego）** 时序附加向量：`0..31` 基础已执行键/延迟元数据 + `32..95` (`4×16D`) 在途队列 |

> **坐标系铁律**：`MacroExecutorVNext.tick(...)` 输出的 `(kx, ky, buttons_mask)` 与 `LiveAgentSession.inflight_pend_world(K)` 存储的在途槽位均为 **世界坐标（World: `kx ∈ {-1:左, 0:中, +1:右}`, `ky ∈ {-1:上, 0:中, +1:下}`）**。传入 `assemble_vnext(..., pend_world=...)` 时由当前帧朝向 `face` 动态投射为 **自我朝向（Ego `0..8`: `4=后, 5=中, 6=前`）** 写入 `extra[32..95]`，确保对手跳背逆向（Cross-Up）翻面时在途按键语义不颠倒。

---

### 2.2 双层时序记忆状态机契约（`LiveStateVNext`）

`LiveStateVNext` 包含三项状态：
1. `rglru_h: Tensor [B, 256]`（`float32`）：对数分布时间常数 $\tau \in [19.5\text{f}, 4000\text{f}]$（`0.3s ~ 67s`）的跨小局连续物理凸组合记忆。
2. `kv_cache: Tuple[k_ring, v_ring, valid, step_idx]`：局部 `64` 帧（`1.07s`）精确连段/受身帧差环形缓存（`k_ring/v_ring: [B, 4, 64, 64]`，`valid: [B, 64] bool`，`step_idx: [B] int64`）。
3. `key_keep_tail: Optional[Tensor [B, 4]]`（`bool`）：**仅训练期 Stateful TBPTT 使用**，跨 chunk 传递末尾 4 个物理按键的马尔可夫连续遮罩状态，保证 chunk 切分边界 `0.00%` 跨帧回看泄漏。

| 生命周期事件 | 在线 `LiveAgentSession` 调用 | 离线 `forward_sequence` 掩码参数 | `rglru_h` (对手习惯记忆) | `64f kv_cache` & 宏队列 |
| :--- | :--- | :--- | :---: | :---: |
| **普通物理帧推进 (60fps)** | `session.step_frame(...)` | 掩码为 `False` | 正常更新 | 正常追加环形槽并 `step_idx += 1` |
| **同一对手跨小局 (Round 1→2→3)** | `session.reset_round()` | `round_reset_mask[:, t] = True` | **保留（继承上局记忆）** | **清零重置（防上局残影污染）** |
| **换新对手 / 新大局开场** | `session.reset_match()` | `reset_mask[:, t] = True` | **清零重置** | **清零重置** |

---

### 2.3 生产二进制分片契约（`SVNXZST1` `.vnext.zst`）

- **存储路径**：`data/shards/{train,val}/{00..ff}/<match_id>.vnext.zst`（按 `md5(match_id)[:2]` 均匀散列至 256 桶，防 NTFS 单目录元数据瓶颈）。
- **二进制格式**：`8B` 魔数 `b"SVNXZST1"` + `4B uint32 LE` JSON Header 长度 + UTF-8 JSON Header（含各数组 `shape/dtype/offset/nbytes` 与 `meta` 阶段准入视角/命名玩家权重）+ PyArrow C++ Zstd (`level=3`) 压缩连续字节块。
- **无损精简不变量**：
  1. 弹道撞击辅助标签 `bullet` 必须在裁剪特效前的**完整原始流**上先行计算；
  2. 随后 `prune_vfx_objects_in_block` 剔除 100% 纯装饰粒子（实测剪除 `62.52%` 对象行），保证在任意联机延迟 `K ∈ [0..4]` 下组装出的 `obj_e` / `obj_b` 与未裁剪原始流 **误差 `< 5e-4`** 且模型侧 `is_tactical_object_token` 拒绝数为 **`0`**；
  3. 距离小局结束不足窗口的辅助标签统一填边界哨兵 `-1`（或 `risk_ok=False / hp60_ok=False`），由 `losses.py` 严格屏蔽。

---

### 2.4 Semi-MDP 闭环执行时序契约（`LiveAgentSession.step_frame`）

每一物理帧 $t$（周期 `16.67 ms`）严格按以下固定顺序执行，**绝不允许打乱顺序或在忙帧短路第 2 步**：

```text
Frame t 物理观测到达
  │
  ├─► [Step 1] 公平视角 6 触发器反射打断检查:
  │     reflex = should_interrupt_vnext(prev_view, cur_view, side)
  │     executor.maybe_interrupt(reflex)   # 若触发且处于可打断 hold 尾拍，立即清空剩余队列使 is_busy 变 False
  │
  ├─► [Step 2] 【无条件必跑】推进空间主干 + Griffin 双层时序记忆:
  │     core_t, state_{t+1} = net.step_features(x_t, state_t)
  │     (若 record_ppo=True: 同步计算脱离计算图的 V(s_t) = net.value(st_t, h_temp=core_t))
  │
  └─► [Step 3] 条件分支发键:
        ├── 若 not executor.is_busy (决策帧, ~18%~32% 物理帧):
        │     1. c_btn = executor.active_charge_button(action_id, sequence, pose, K)  # 纯引擎真值，0 计时器
        │     2. (iy, dy, by, tr, hy) = net.sample_action(core_t, charge_lock_btn=c_btn, ...)
        │     3. (若 record_ppo=True: lp, ent = net.evaluate_actions(core_t, ..., charge_lock_btn=c_btn))
        │     4. (kx, ky, btn_mask) = executor.tick(iy, dy, b_mask, tr, hy, face=face)
        │
        └── 若 executor.is_busy (宏锁定续拍帧, ~68%~82% 物理帧):
              1. 跳过全部 5 个动作头 (0 额外采样开销，且第 2 步记忆已精确推进!)
              2. (kx, ky, btn_mask) = executor.tick(0, 0, 0, 0, 0, face=face)
        │
        └─► 追加 (kx, ky, btn_mask) 至 _inflight_world_q 并发往游戏引擎 (将在第 t + K + 1 帧生效)
```

---

## 3. BC 与 PPO 的实现契约

BC 用人工录像恢复每个决策的标签，PPO 从采样轨迹恢复行为策略概率。两条路径必须在同一帧上解释相同的动作。

### 3.1 两阶段课程 BC 训练器规范（`scripts/train_bc.py`）
1. **主数据流必须采用整场按序 Stateful TBPTT**（`suika_vnext.data.build_match_tbptt_stream`）：
   - `seq_len = 256`（`burnin_steps = 0`），按对局真实时间轴从第 0 帧推进到末帧；
   - 每个 `B` 槽位维护持久 `LiveStateVNext`：新对局第一块传 `state_init=None`，后续块必须传入上一块 `forward_sequence(..., return_state=True)` 返回的 `st["next_state"]`（内含 `rglru_h`、`kv_cache` 与 **`key_keep_tail`**）！
   - 严禁仅使用无状态随机短切片从头训练，否则 `RG-LRU` 的 `4,000` 帧慢通道永远学不到跨小局对手习惯，且每小局前 64 帧开场立回会被 `burnin` 丢弃。
2. **两阶段课程与玩家封顶权重**：
   - **Stage 1（广谱基础）**：`stage=1`（全量有评分 `suika_elo >= 1700` 视角，非对称内战仅训高分侧），使用分片 `meta["s1_player_weights"]` 加权样本损失；
   - **Stage 2（顶尖精调）**：加载 Stage 1 权重，切为 `stage=2`（双方 `elo >= 1900` 强强对话视角）+ `meta["s2_player_weights"]`，学习率降至 `1e-4 -> 1e-5` 余弦退火。
3. **优化器与混合精度**：
   - 统一调用 `opt = build_adamw(net, lr=3e-4, weight_decay=1e-4)`（内部已强制断言模型参数为 FP32 主权重，并将全部 `nn.Embedding` / Norm / Bias / `*_empty` 设为 `weight_decay=0.0`）；
   - 前向置于 `torch.autocast("cuda", dtype=torch.bfloat16)`，反向后执行 `torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)`。

### 3.2 在线 PPO + PFSP 联赛规范（`scripts/train_ppo.py` & 实机脚本）
1. **统一采样语义**：Python 参考路径使用 `LiveAgentSession`，C++ 采样器按相同顺序推进状态、判定打断并写回输入。
   - `use_autocast_bf16=False` 保证在线收集的 `old_log_prob` 为精确 FP32，与 Learner 端第 0 步重算的 `new_log_prob` 比值严格等于 `1.000000`（无 BF16 舍入引起的虚假 PPO 裁剪）。
2. **Semi-MDP 优势与策略梯度对齐**：
   - **Actor PPO Surrogate + KL 锚定损失（相对于冻结的 Stage-2 BC 锚点模型 $\pi_{\text{BC}}$）**：**仅在 `res.decision_made == True` 的决策帧上计算**（忙帧没有发出新动作决策，绝不可在忙帧重复计算伪动作梯度！），且 Learner 调用 `net.evaluate_actions(..., charge_lock_btn=recorded_charge_lock_btn)` 时必须传入采样当时记录的 `res.charge_lock_btn`！
   - **Critic 的 HL-Gauss 分布价值损失**：`net.critic.loss(v_logits, target_returns)` 使用 `[-5.0, +5.0]` 上的 81 个桶。记录超出值域的目标比例，避免把饱和误当作收敛。
3. **优化器阻尼**：`build_actor_and_critic_optimizers` 分别创建优化器。默认 Actor 学习率 `3e-5`，底层感知与 DualFiLM 使用 `0.2x` 倍率。Critic 独立更新，避免价值梯度反向改变 Actor。
