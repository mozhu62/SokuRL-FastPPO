# 模型架构、93 维动作空间与高延迟执行系统详解

本文档详细说明 `SokuRL-FastPPO` 的核心神经网络结构、动作级决策抽象、纯 C++ AVX2 推理加速与高延迟前馈执行机制。

---

## 一、动作级抽象：为什么不做 60fps 原始按键，而做 93 维 Keyframe Action？

在《东方非想天则》中，直接让神经网络每帧输出 8 个原始按键（上下左右 + A/B/C/D）面临严重的探索灾难：搓一个 `236B` 或 `623C` 需要连续 3–5 帧精确的方向+按键时序，随机探索几乎不可能稳定搓出。

本项目在 `packages/soku_ppo/soku_ppo/action_level/` 中基于对 `th123.exe 1.10a` 的反汇编逆向（详见 `docs/reverse_engineering/`），构建了完整的**动作级决策抽象层**：

1. **93 维语义动作空间（`configs/reimu_noncard_manifest.json`）**
   - 覆盖博丽灵梦（`#0`）非符卡全套动作：移动、跳/高跳、地面/空中冲刺、自由飞行、站防/蹲防、近/远 `A`、`6A/2A/3A/DA`、`jA/j6A/j2A/j8A`、地面与空中 `B/C` 射击、以及 `236 / 214 / 421 / 623` 四槽 B/C 必杀技。
2. **三段式原生门控与执行管线**
   - **`DecisionGate`（决策门控）**：只在真实可取消/可操作的关键帧（Keyframe）触发模型推理，其余硬直帧跳过决策，极大降低策略方差并减少 ~70% 冗余推理。
   - **`LegalActionResolver` / `fast_resolver.py`（合法动作掩码）**：根据角色当前动作 ID、帧数、地面/空中状态、灵力值、剩余冲刺/飞行次数、技能槽安装状态实时生成 93 维布尔合法掩码（实机校验 0 失配）。
   - **`BufferedActionExecutor` / `NetplayOpenLoopExecutor`（指令执行器）**：将高层语义动作展开为符合 `th123 1.10a` 原生 15 帧指令缓冲（`native_command_parser`）的精确逐帧按键序列，实机执行确认率 **98.9%–99.3%**。

---

## 二、核心神经网络：`CharAwareKeyframeActorCritic`（TCN-128 + FiLM）

定义于 `fast_engine/char_aware_model.py`（依赖 `packages/soku_ppo/soku_ppo/action_ppo/keyframe_model.py` 与 `packages/soku_iql/soku_iql/bc_core/`），单文件权重仅 **12.2 MB**。

```mermaid
flowchart LR
    subgraph Inputs["多模态帧序列输入 (最近 128 帧)"]
        S["双方角色状态 + 弹幕对象<br/>+ 动作 ID 嵌入 (128f)"]
        R["资源状态<br/>(HP / 灵力 / 天气 / 位置)"]
        M["93维合法动作掩码"]
        C["对手角色 ID (0..19, 20=Universal)"]
    end

    S --> TCN["因果扩张 TCN-128<br/>(多尺度空洞卷积提取时序特征)"]
    R --> RE["Resource Encoder"]
    TCN --> FUSE["特征融合 Trunk (Hidden H)"]
    RE --> FUSE

    C --> EMB["OpponentCharEmbedding<br/>(21 slots -> γ, β)"]
    EMB -->|"FiLM: h' = (1 + γ) ⊙ h + β"| FILM["FiLM 角色条件调制层"]
    FUSE --> FILM

    FILM --> ACT["Masked Policy Head (93 logits)"]
    M --> ACT
    FILM --> VAL["Value Head V(s, c)"]
```

### 关键设计细节

1. **零扰动热启动（Identity Initialization）**
   - 从无角色条件的 BC / `v2` 权重升级到 FiLM 结构时，将 FiLM 映射层初始化为 $\gamma = 0, \beta = 0$，使得初始状态严格满足：
     $$h' = (1 + \gamma) \odot h + \beta = h$$
   - 这保证了加载旧底座权重时**第 0 步行为 100% 数值等价**，不会破坏已有策略，随后在线 PPO 只需数次更新就能分化出各角色专属特征调制。
2. **21 槽角色注册表与通用回退槽 (`#20`)**
   - `fast_engine/char_registry.py` 映射《非想天则》全部 20 名角色（`0..19`），并保留 **`#20` 通用槽（`UNKNOWN / UNIVERSAL`）**。
   - 训练时对对手角色 ID 实施一定比例的 Dropout（随机置为 `#20`），迫使通用槽学到跨角色泛化策略；在实机推理面对未专训角色时，可无缝切换至 `#20` 槽位。

---

## 三、纯 C++ AVX2 零 Torch 推理引擎（`SokuFastInfer.dll`）

为了在高速训练时彻底消灭 Python GIL 与 PyTorch 小 Batch 调度开销，我们将整个 `CharAwareKeyframeActorCritic` 的前向计算用纯 C++17 + **AVX2 FMA 内联指令**重写于 `fast_engine/cpp/SokuFastInfer/SokuFastInfer.cpp`：

- **权重打包 (`fast_engine/pack_infer_weights.py`)**：将 PyTorch checkpoint 中的 Embedding、TCN 卷积核、Linear 层、LayerNorm 与 FiLM 参数按 32 字节对齐导出为扁平二进制文件，直接映射到 CPU L3 缓存（12 MB，在 9800X3D 的 96 MB 3D V-Cache 中完全常驻）。
- **数值精度验证**：打包脚本内置端到端前向对比自检，确保 C++ AVX2 输出与 PyTorch FP32 输出最大误差在浮点容差内。
- **性能实测**：单次决策耗时仅 **`0.40 ms`**（配合 `SokuFastObs.dll` 观测提取 `0.013 ms/帧`），10 个并行无 Torch Worker 即可将原生 `th123.exe` 推到 **2,395 FPS**。

---

## 四、高延迟前馈开环执行器（`fast_engine/netplay_executor.py`）

在带有输入延迟（`D = 2..6f`）与回滚（Rollback）的对战环境中，传统闭环执行器会每发一个方向键就等游戏状态回显，导致必杀技耗时膨胀到 `29f–60f`，超过 `th123 1.10a` 仅 **15 帧**的指令解析窗口。

`NetplayOpenLoopExecutor` + `OnlineDelayEstimator` 解决了这一难题：

1. **前馈指令序列发射**：检测到目标指令（如 `236B`、`421B`、`623C`、`66`、`j66`）后，直接按预设紧凑帧表在连续帧写入输入，不等待中间帧回显；
2. **回滚感知与窗口保护**：识别 `1..15f` 的真回滚与跨局帧号回绕（Rematch wraparound），避免指令序列被回滚误打断，也不因局间静默卡住按键；
3. **在线延迟估计（`OnlineDelayEstimator`）**：通过追踪按键写入帧到游戏内存状态响应帧的时间差，实时估计有效输入延迟 `D`（单测在 `D = 0, 2, 4, 6f` 上误差 `0.0f`）。

### 单元测试验证结果（`fast_engine/tests/test_netplay_high_delay.py`）

| 测试场景 | 旧闭环执行器 (`BufferedActionExecutor`) | 新前馈执行器 (`NetplayOpenLoopExecutor`) |
| :--- | :---: | :---: |
| `D = 4f` 必杀 (`236B / 421B / 623C`) | `29f` | **`12f`** |
| `D = 4f` 冲刺 (`66 / j66`) | `21f` | **`8f`** |
| `D = 4f` 高低防切换 | `5f` | **`1f`** |
| `D = 4f` + `+2f` 回滚跳变 | 中断失败 | **成功执行** |
| `D = 6f` 必杀 / 冲刺 | 60f 卡死失败 (`>15f` 窗口) | **100% 成功 (`14f` 必杀 / `10f` 冲刺)** |
