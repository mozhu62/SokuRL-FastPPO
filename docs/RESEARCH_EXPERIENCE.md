# 《东方非想天则》强化学习格斗 AI 完整研究经验与踩坑总结

这份文档浓缩了我们从零开始，历经 **行为克隆（BC）→ 离线保守 Q 学习（CQL）→ 隐式 Q 学习（IQL）→ 动作级在线 PPO → 原生 2,400 FPS 无渲染 C++ AVX2 引擎 → 角色条件化 FiLM 联赛 → 真人对3实战检验** 的全部研究经验、硬核数据和踩坑复盘。

---

## 一、阶段演进全景：每条路线真正走到了哪里？

| 阶段 | 核心方法 | 实测上限 | 核心收获 | 遇到的硬天花板 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1: BC** | 人类录像模仿学习（TCN-128 Keyframe） | 约对1 ~ 对1+ | 跑通 93 维动作空间与实机执行器（确认率 >98%），具备基本出招轮廓 | 严格受限于数据集水平，无反制/纠错能力，面对 OOD 局面极易发呆或乱挥 |
| **Stage 2: CQL / IQL** | 纯离线 RL（支撑集内重加权模仿） | 约对1+ ~ 对2 | 相对 BC 有一定稳定性提升，收敛稳、不依赖高速模拟器 | 数学本质是 **in-sample 重加权**，永远无法试错发明数据里稀缺的“对策”；`argmax` 确定性推理极易被人类读穿 |
| **Stage 3: 60fps 在线 PPO** | 2 窗口实时 60fps 在线交互 | 吞吐严重卡死（~120 FPS） | 验证在线 PPO 可在实机环境中超越 BC | 样本吞吐太慢，被迫用小 batch + 超高 epoch，导致过拟合单局噪声并破坏 BC 肌肉记忆 |
| **Stage 4: 原生高速引擎 + 联赛 PPO (`v2`)** | 无渲染锁步 DLL + C++ AVX2 推理 + GPU BF16 训练 | **2,398 FPS (~40×实时)**；超反应神 AI 100 场 **45%** | 彻底打破吞吐瓶颈；对魔理沙/妖梦达 **90%** | 缺少对手角色条件化：面对灵梦 EX1 与蕾米莉亚 **0/40 全败**（跨角色梯度互相抵消） |
| **Stage 5: FiLM 角色感知联赛 (`v3` / `v4`)** | TCN-128 + 按对手角色 ID 调制的 FiLM 层 | 超反应神 AI 100 场 **76%**（`#20` 通用槽 **84%**）；脚本萃香 **30/30 (100%)** | 验证轻量 FiLM 能有效化解多角色梯度冲突，且支持单角色热微调（30 updates 刷穿脚本萃香） | **真人检验打脸**：30/30 赢脚本萃香的 `v4`，被人类对3萃香轻松 **0:2** 连杀两把 |

---

## 二、最值钱的 7 条血泪教训（避坑清单）

### 教训 1：纯离线 IQL + `argmax` 推理在格斗游戏里有理论天花板
- **IQL 不能创造对策**：`min(exp(β(Q-V)), clip) * CE` 只能挑出离线数据里原本就高频出现、平均血差略高的动作，不会像人类进训练场那样尝试“擦弹穿弹反抓”这种高风险高回报对策。
- **确定性 `argmax` 会把猜拳变成送人头**：格斗游戏立回和择点的纳什均衡是**混合策略**（例如 55% 蹲防 / 45% 抢招）。`argmax` 会把 55%/45% 坍缩成 100% 固定出招，人类高手两波就能看穿触发条件。

### 教训 2：没有高速仿真吞吐，在线 RL 根本转不起来
- 在 60fps 原生游戏下，2 窗口总吞吐只有 ~120 FPS，收集几万帧需要数十分钟，逼得训练脚本不得不设小 rollout + 高 epoch，直接毁掉策略稳定性。
- **解法**：与其去手写一个物理/判定不准的假模拟器（Sim2Real 鸿沟巨大），不如**直接把原生 `th123.exe` 做无渲染去帧率锁加速** + **纯 C++ AVX2 Worker**。详见 [FAST_ENGINE_GUIDE.md](FAST_ENGINE_GUIDE.md)。

### 教训 3：打脚本刷出 100% 胜率 ≠ 具备实战强度（最大陷阱！）
- 2011 年的 `th123_ai` 很多经典脚本（魔理沙、灵梦等）内部甚至带有**人为写死的反应延迟彩蛋**（例如 `after_guard_count`、随机 `wait()`），我们用 `unlock_godai_super_reaction.py` 解除这些延迟后，脚本强度确实上了一档，但本质上仍是规则树。
- 一旦 PPO 找到规则树的弱点，胜率冲到 100% 后**策略梯度直接归零**——模型不仅不再学习防反、擦弹和民工连，反而会为了“更快偷死脚本”把 BC 里原本的防御习惯全洗没！完整实证见 [HUMAN_VS_AI_AUTOPSY.md](HUMAN_VS_AI_AUTOPSY.md)。

### 教训 4：无对手条件化的共享网络必然发生跨角色/跨风格梯度冲突
- 社区项目 `NoFumoNoWork/SokuRL` 的梯度审计与我们的 `v2 → v3` 对比实验共同证实：不同角色/风格的最优立回截然不同，同一套固定权重同时去适应多个对手时，梯度方向往往呈负相关。
- 加入轻量 **FiLM（Opponent Character ID → scale `γ` & shift `β`）** 后，参数量几乎不变（12.0 MB → 12.2 MB），100 场超反应神 AI 胜率却直接从 **45% 跃升至 76%–84%**。

### 教训 5：低层按键逐帧执行器在延迟环境下会彻底失效
- 在 0 帧本地环境工作良好的逐帧状态机（`BufferedActionExecutor`），一旦放到 `D = 4–6f` 输入延迟或回滚（Rollback）环境下，因为需要等待上一帧动作反馈才发下一帧指令，会导致 `236B`、`623C` 耗时暴涨至 29–60 帧，直接超过游戏原生 15 帧指令缓冲窗口（`COMMAND_WINDOW = 15`）而完全放不出招。
- 必须改为**前馈开环指令发射（`NetplayOpenLoopExecutor`）** + **在线有效延迟估计（`OnlineDelayEstimator`）**，不再傻等回显即可按精确帧序列发完必杀和冲刺。

### 教训 6：观测“弹幕半盲”直接导致 AI 不会插弹（擦弹）与立回
- 当前架构里双方弹幕对象每侧仅截断为最多 **3 个**，且缺少 `SokuLib` 暴露的关键底层标志：**`attackFlags.grazable`（可擦性）**、**判定框尺寸**、**解析最近撞击时间（TTCA）**与 **`grazeTimer`**。
- 在同屏 6–20+ 弹幕的《非想天则》实战里，模型看不清“哪些能 66/飞行擦过去反打、哪些不可擦必须防御”，立回上限天然受限。

### 教训 7：缺乏 KL 锚定高水平 BC 与奖励塑形，PPO 容易学成“畸形蹭血怪”
- 稀疏的“纯血差 + 胜负”奖励在对抗弱脚本时，极易诱导模型用高空挥风险、低连段转化的畸形招式磨血（如 `v4_suika` 场均摸到真人 15 次却只打 519–717 均伤，且 15,000 帧仅防 1 次）。
- 必须结合：**高水平 BC 先验的 KL 正则锚定**（防止防御与基本功退化）+ **单次起手连段转化激励** + **高危必杀/空挥被确反惩罚**。

---

## 三、面向“对3 → 对4”实战强度的五大前沿破局方向

结合 2024–2026 年格斗 RL 前沿（`vladfi1/slippi-ai`、`Faynt`、`Shūkai`、`FightLadder`、`WSRL`、`PPO-MMD`）与《非想天则》社区最新开源成果（`SokuRL`、`soku-replay-lab`、`CraftOldWang/SokuAI`），我们认为真正能突破脚本天花板、走向人类高手水平的路线由以下五块拼图组成：

```mermaid
flowchart LR
    A["高分段人类 REP<br/>(对3-对4 + 玩家本人录像)"] --> B["Stage 1: 弹幕实体注意力 BC<br/>(16-32对象 + grazable/TTCA + 符卡)"]
    B --> C["Stage 2: 真人克隆陪练池<br/>(神经网络对手取代弱智脚本)"]
    C --> D["Stage 3A: Savestate 切片 GRPO<br/>(NativeCheckpoint 自动进训练场练对策)"]
    C --> E["Stage 3B: 微联赛 PPO-MMD + KL锚定<br/>(Main + Exploiter + PFSP 抗剥削)"]
    D --> E
    E --> F["Stage 4: 跨回合慢速对手编码器<br/>(LIAM + InfoNCE 局内读习惯切对策)"]
```

1. **用“真人克隆神经网络陪练”彻底替换 2011 规则脚本**
   - 直接拿大量高段位人类录像（或开发者本人上千份主角色录像）做 BC，训练出具备真实人类立回、抓硬直、弹幕压制习惯的**神经陪练对手**，接入 2,000+ FPS 高速引擎作为主训练池。只有陪练足够像真高手，PPO 才被迫长出真防御与真立回。
2. **观测与动作空间升级：弹幕实体注意力 + 补全蓄力/飞行/符卡**
   - 从 `SokuLib` 补齐 16–32 个活跃弹幕对象，加入 `grazable`、命中属性（中/下/不可防/破灵）、判定框宽高与解析 **TTCA（最近接近时间）**，用轻量 **Set Transformer / Ego Cross-Attention** 替代 3 对象池化。
   - 将动作空间从 93 维扩展覆盖**蓄力破防（`CHARGE`）、连续自由飞行控距、受身/结界与切卡/符卡系统**。
3. **高危回放切片 + `NativeCheckpoint` 确定性存档 GRPO（“自动进训练场”）**
   - 借鉴 `duyingg/soku-replay-lab` 的战斗堆内存快照（`<32 MB`），把 AI 被人类打爆的残局（弹幕封路、版边残灵防破、倒地起身择）存为快照题库；
   - 从同一帧并行采样 $G = 4\sim 8$ 条 2–4 秒短 rollout，直接用组内相对优势（GRPO）优化局部最优解，避开长局高方差 Critic 估算难题。
4. **微联赛 PPO-MMD + 专职 Exploiter + WSRL 热身**
   - 从高段位 BC 启动后先冻结 Actor 热身 Critic（WSRL 原则），防止初期梯度毁掉肌肉记忆；
   - 维持 **1 个 Main + 1 个零 KL 约束的专职 Exploiter（专门挖漏洞打穿 Main，胜率超 70% 即冻结进 PFSP 池）**，配合慢速 EMA 磁铁策略（PPO-MMD）收敛到难以被人类读穿的混合策略分布。
5. **双时间尺度“读人”架构（快策略 60fps + 慢编码器 1–4Hz）**
   - 快路径（TCN/Attention）负责确认、擦弹与微操；慢路径（跨回合不重置的小 GRU/Transformer）在整场 BO3/FT5 中用 **LIAM + InfoNCE** 实时总结对手打法潜向量 $z_t$，通过已验证有效的 **FiLM** 调制快策略，实现“第一局摸清对手习惯，第二局切换对策”。

---

## 参考论文与社区开源索引

- **格斗 RL 前沿**：
  - *slippi-ai*: [github.com/vladfi1/slippi-ai](https://github.com/vladfi1/slippi-ai)
  - *Faynt: Scaling and Optimizing Policies for Competitive Melee* (Oct 2026): [arXiv:2610.02144](https://arxiv.org/abs/2610.02144)
  - *Shūkai: Advancing DRL Agents in Commercial Fighting Games* (ICML 2024): [arXiv:2406.01103](https://arxiv.org/abs/2406.01103)
  - *FightLadder: A Benchmark for Competitive Multi-Agent RL* (ICML 2024): [arXiv:2406.02081](https://arxiv.org/abs/2406.02081)
- **核心算法论文**：
  - *IQL* ([arXiv:2110.06169](https://arxiv.org/abs/2110.06169)) | *Cal-QL* ([arXiv:2303.05479](https://arxiv.org/abs/2303.05479)) | *WSRL* ([arXiv:2412.07762](https://arxiv.org/abs/2412.07762)) | *MMD* ([arXiv:2206.05825](https://arxiv.org/abs/2206.05825)) | *piKL* ([arXiv:2112.07544](https://arxiv.org/abs/2112.07544)) | *LIAM* ([arXiv:2111.05327](https://arxiv.org/abs/2111.05327)) | *Set Transformer* ([arXiv:1810.00825](https://arxiv.org/abs/1810.00825))
- **《东方非想天则》开源生态**：
  - *SokuRL*: [github.com/NoFumoNoWork/SokuRL](https://github.com/NoFumoNoWork/SokuRL)
  - *soku-replay-lab*: [github.com/duyingg/soku-replay-lab](https://github.com/duyingg/soku-replay-lab)
  - *CraftOldWang/SokuAI*: [github.com/CraftOldWang/SokuAI](https://github.com/CraftOldWang/SokuAI)
  - *SokuLib*: [github.com/SokuDev/SokuLib](https://github.com/SokuDev/SokuLib)
