# Suika V-Next 在线 PPO 与种群自博弈训练架构文档

本文档说明 `SokuRL-FastPPO` 在完成行为克隆（Behavior Cloning, BC）预训练之后，如何通过 **在线近端策略优化（PPO）** 与 **种群自博弈（Population Self-Play，参考 AlphaStar *Nature* 2019 的单机简化实现）** 训练萃香内战（Suika vs Suika）智能体。

---

## 萃香战术对象与 V13 对手兼容

桥接端默认沿用原协议。训练、回放采集及双 AI 观战显式传入 `SOKU_BRIDGE_EXT_SEQ=1`。普通 GUI 可在桥接配置的 `[bridge]` 下设置 `ext_seq=1`，仅在接收端支持扩展时开启。kind 6 有对象时设置 `EXT_OBJ_SEQ=0x10`，在所有变长框和网络字段之后追加 `sent[0]+sent[1]` 个小端 u16，先 1P 再 2P。原 48 字节 ExtObj 不变。普通扩展和 kind 7 内嵌扩展都只按 `0x10` 读取序列，`0x08` 独立表示截断。`0x18` 解码后保留截断状态和分侧序列。旧分片缺列读成 int16 的 -1，旧包仅按无歧义签名回退，801 仅识别第 13–30 帧。被旧裁剪删除的对象须重新采集。

`data/suika_objects.py` 为实时、离线、裁剪共用的唯一规则表。只处理角色 9 的活跃无框对象。

| 类型 | action.sequence | 表示 |
|---|---|---|
| 等待触发 | 801.0、812.0、813.0、818.0、818.3 | 分别按 30、9、40、40、40 帧计时。dormant 保留，达到阈值再 armed。 |
| 等待释放 | 815.7、815.8、815.9 | owner，dormant，ETA 为 0，不预判松键。 |
| 持续源与控制场 | 810.0、810.4、813.1、818.1、855.5、823.0 | armed。823.0 为 opponent，其余为 nothing。 |

控制场的 `act_p_hit=1` 表示确定存在战术影响。对方对象进 obj_e，己方进 obj_b。取敌方延迟帧时序列与对象同帧同索引。无框和有框的 `cy_rel` 统一相对脚底 my。无框物体到身体中心 (mx, my+60) 的距离用于排序、接近速度和 ETA。零距离时 ETA 为 0，否则仅在接近速度大于 1 时计算到达帧数，其余取 999。池排序优先使用已有距离，缺失时用脚底坐标换算。已出框行保留原值。模型继续使用 56 维、每池 24 槽和原 AVX2 权重布局。

YidharV13SuikaRival 优先使用预测器声明的长按帧数，默认回退 1/2/3/4。仅在预测器声明 air_frame_control 时按同一延迟视图调用空连判据。未声明该开关的兼容版仍不启用。升级后盲测请与旧口径分开报告。

## 1. 模块划分与职责

在线强化学习代码统一位于 Layer 3（`suika_vnext/rl/`）与 Layer 4（`scripts/`），不向底层模型或离线数据模块反向渗透：

| 文件路径 | 核心职责 |
| :--- | :--- |
| `suika_vnext/rl/headless_env.py` | 无头 `th123.exe` 双人锁步（Lockstep）对战环境封装。复用 `data/workers/worker0..15`，管理端口、文件锁、Windows JobObject 进程回收、双侧 `2..4` 帧公平观测延迟与实时特征组装。 |
| `suika_vnext/cpp/VNextFastInfer.cpp` / `suika_vnext/fast_infer.py` | 纯 C++ AVX2+FMA3 零配置流式推理引擎（`VNextFastInfer.dll`，`10.46 MB` 权重放共享内存常驻 x64 CPU L3 缓存，单核 `0.13–0.15 ms/帧`，与 PyTorch `step_features` + `evaluate_actions` 误差 `< 4e-6`）与零 Torch ctypes 封装。 |
| `suika_vnext/rl/mp_env.py` | 零 PyTorch 多进程 SharedMemory 环境与自主采样池（`SubprocSuikaMirrorEnv`）。默认开启 `use_cpp_rollout=True`：每个 0-Torch 子进程直接加载 `VNextFastInfer.dll` 并发跑完一整轮 `1024` 帧轨迹并写入零拷贝 rollout SharedMemory（零每帧 IPC、零 TorchScript 重编译、`W=16` 端对端达 `~4,900 FPS`）。同时也保留逐帧 ping-pong 模式以兼容 `yidhar_v13` 外部盲测与无 DLL 回退。 |
| `suika_vnext/rl/decks.py` | 萃香 20 卡组配置工具。内置 12 套天梯/比赛常用卡组，支持按比例随机替换 4 个必杀槽位的异种必杀卡（卡号 `100..111`），在开局前原子写入独立 worker 的 `.pf` 档案。 |
| `suika_vnext/rl/rewards.py` | 对局事件检测与**严格零和奖励函数**（任意时刻 `1P 奖励 + 2P 奖励 == 0`）。 |
| `suika_vnext/rl/ppo_loss.py` | PPO 核心数学计算：分段广义优势估计（GAE）、`HL-Gauss` 分布价值损失、Clipped Surrogate 策略损失、相对于冻结 BC 模型的正向 KL 散度、以及基于目标熵的自适应熵系数。 |
| `suika_vnext/rl/ppo_trainer.py` | 单学习器采样与更新调度器。默认通过 `mp_env.py` 向 `W` 个 0-Torch 子进程派发纯 C++ AVX2 `VNextFastInfer.dll` 自主采样（整轮 `1024` 帧零每帧 IPC、零拷贝 SharedMemory 汇总），并保留 PyTorch/ThreadPool 回退路径以兼容 `yidhar_v13` 外部盲测与纯 mock 单测。 |
| `suika_vnext/rl/league.py` | 单机三角色调度、角色续训、正式对阵记录和精确对称 Nash 求解。 |
| `suika_vnext/rl/population.py` | 继承链、课程切换、支持集补赛选择、按固定顺序处理并列。 |
| `suika_vnext/rl/evaluation.py` | C++、PyTorch 与外部盲测共用的换边配对、截断、异常和行为统计。 |
| `scripts/train_ppo.py` | 单智能体 PPO 命令行启动脚本。 |
| `scripts/run_suika_league.py` | 种群自博弈联赛命令行启动脚本（默认无限代运行，自动断点续训，`STOP` 文件优雅停止。默认关闭同步阻塞式外部盲测，改由 `blind_exam_watcher.py` 并行执行）。 |
| `scripts/league_supervisor.py` | 无人值守守护进程：联赛进程崩溃自动重启、心跳超时判定卡死并强杀重启、1 小时内崩溃过多则停止并留下 `SUPERVISOR_GAVE_UP`。 |
| `scripts/blind_exam_watcher.py` | 独立异步外部盲测守护进程：使用物理隔离的低优先级 `worker16..17`（端口 `17336..17337`，纯 CPU 2T + C++ AVX2），默认每 5 代（`g00, g05, ...`）在后台并发对 `yidhar_b88_suika` 打对称 BO3，结果写入 `blind_exam_log.jsonl` 与 `blind_exam_summary.json`，**零阻塞主训练**。 |

```mermaid
flowchart LR
    subgraph Env["0-Torch 多进程自主采样 (x64 CPU L3 缓存)"]
        W0["th123.exe worker 0..15<br/>锁步 PvP (端口 17320+i)"]
        FB["LiveFeatureBuilderVNext<br/>零漂移 6.88x 加速 + 2..4帧对称延迟"]
        CPP["VNextFastInfer.dll (纯 C++ AVX2)<br/>10.46MB L3 共享权重 / 每帧更新记忆"]
        W0 --> FB --> CPP --> W0
    end

    subgraph Learner["PPO 参数更新 (GPU)"]
        BUF["零拷贝 Rollout SharedMemory<br/>[N_chunks, 64, ...] + 块首隐状态"]
        CRIT["1. 更新 HL-Gauss 价值网络<br/>并重算最新 GAE 优势"]
        ACT["2. 更新策略网络<br/>PPO 裁剪目标 + BC 正向 KL + 自适应熵"]
        ANC["冻结 S4 对四 BC 先验模型"]
        BUF --> CRIT --> ACT
        ANC --> ACT
    end

    subgraph League["种群自博弈管理 (league.py)"]
        POOL["对手池 pool.json<br/>BC先验 + 历史 Main + Exploiter"]
        NASH["胜率矩阵 & 纳什均衡评估<br/>选出 CHAMPION_SUIKA_MIRROR.pt"]
        POOL --> NASH
    end

    CPP -->|1024帧整轮写回| BUF
    ACT -->|打包10.46MB权重写SHM| CPP
    ACT -->|保存阶段快照| POOL
    POOL -->|PFSP 按胜率抽样陪练| CPP
```

---

## 2. 在线环境与采样流程

1. **复用已有无头锁步环境**：
   - 每个环境槽位绑定独立的 `worker<id>` 目录与独立本地 TCP 端口（`17320 + id`），设置 `SOKU_BRIDGE_MATCH_MODE=selfplay` 与 `SOKU_BRIDGE_RL_LOCKSTEP=1`。
   - 游戏进程在无渲染、无音频、跳过贴图解码与 Logo 的模式下运行：每模拟 1 个物理帧就停在同步屏障处，等待 Python 端同时发回 1P 和 2P 的按键指令后再推进下一帧；GPU 更新参数期间，游戏进程原地挂起等待（最长 300 秒），不会超时断开。
2. **更新边界保持对局**
   - 每隔 `rollout_steps`（默认 1024 帧）更新权重，继续当前对局。真实胜负、外部时间上限及环境异常分开处理，详见第 4 节。阶段切换和独立评估重置对局。
   - 这保证了模型能完整经历开局立回、中盘攒卡/符卡交换、残血博弈以及第 2、第 3 小局的跨局适应。
3. **1P / 2P 左右对称采样**：
   - 自博弈槽位（Self-Play）：同一个 `th123.exe` 里 1P（左侧）和 2P（右侧）都由当前正在训练的策略控制，一条对局同时产出 1P 和 2P 两条训练轨迹（2 倍采样效率，且天然 50% 1P / 50% 2P）。
   - 对手池陪练槽位（Pool Rival）：学习器控制一侧，冻结的历史对手控制另一侧。每打完一场完整 BO3，学习器自动翻转 `1P <-> 2P` 座位并重新抽取下一场的对手与双方卡组，消除左右站位偏置。
4. **观测延迟一致性**：
   - 双方统一采用与离线 BC 训练和实机对战一致的 **`2..4` 帧对称随机游走观测延迟**（不对陪练侧额外人为加大延迟，避免把对手推入训练分布外导致学习器学到只在“迟钝对手”身上生效的假套路）。
5. **独立重开对局与崩溃容错**：
   - **默认纯 C++ 多进程自主采样（`use_cpp_rollout=True`）**：每个 0-Torch 子进程独立跑完本轮 `1024` 帧。单个 worker 打完一场 BO3 重开 `th123.exe` 时（冷启动约 1.5–2 秒），**完全不阻塞其余 worker 继续跑帧**，重开后直接接续完成自己的 1024 帧（正常无 `pad` 帧）。仅在该轮末汇总进入 GPU 更新时需等待最慢的 worker 完成。
   - **PyTorch 回退路径（`use_cpp_rollout=False`）**：一场 BO3 打完后由后台线程异步重开，重启中的槽位暂填 `pad` 帧（`active_frame = False`、无奖励、GAE 截断），下一真实帧必为新 BO3 首帧（记忆清零）。
   - **单局崩溃容错**：单个游戏进程崩溃或通信超时后，该场对局作废（不计入胜率矩阵），在崩溃帧写入 `pad` 并截断 GAE，该槽位立刻重开（指数退避最多重试 5 次），训练继续。仅当单次更新内崩溃超过 `4 × worker 数` 次时才主动退出，交给守护进程重启。
6. **限制同时上场的历史对手数量**：
   - 每隔 8 次更新（约一场 BO3 的长度）按 PFSP 权重**独立抽取 2 次**对手，这段时间内新开的对局从这 2 个里等概率选。数学上每个对手被选中的边际概率仍严格等于 PFSP 权重，同时把常驻共享内存的对手权重控制在 2 份（每份 `10.46 MB`，与学习器和锚点合计远小于 参考处理器的共享 L3 缓存），也避免 PyTorch 回退路径下多模型逐帧调度线性降速。

---

## 3. 宏动作执行与循环记忆对齐（Semi-MDP）

`SuikaPolicyVNext` 输出的是三路分层动作（普通按键、必杀搓招宏如 `236B`、前冲/后撤宏 `66/44`，末尾均带 `1..4` 帧保持时长）。因此大约 70% 的物理帧处于“宏指令正在执行中（`executor.is_busy == True`）”的状态。

为了保证在线强化学习与离线序列训练完全等价，采样与训练严格遵守两条规则：

1. **记忆每帧必推，动作仅在空闲帧采样**：
   - 在每一个 60fps 物理帧（无论宏执行器忙或闲），都必须调用 `step_features` 更新 `RG-LRU` 长期记忆和 `64` 帧滑动窗口注意力缓存。
   - 只有当上一条宏发完（或被受击/近身反射触发器合法打断）、`not executor.is_busy` 时，才记为一个**有效决策帧（`active_decision = True`）**，运行动作输出头采样新动作并记录当时的对数概率 `old_log_prob` 与引擎蓄力状态 `charge_lock_btn`。
2. **两级跨局记忆重置**：
   - **同一场 BO3 进入下一小局（Round 1 → Round 2 → Round 3）**：只清空 `64` 帧局部注意力缓存与按键队列，**保留 `RG-LRU` 隐状态**（保留上一小局观察到的对手卡组与习惯）。
   - **开启新一场 BO3（换了新对手或新卡组）**：通过 `reset_mask = True` 同时清零 `RG-LRU` 与 `64` 帧注意力缓存。

训练时将连续轨迹切成长度为 `64` 帧的序列块（Chunk），并在每个块开头附上采样当时精确记录的隐状态 `init_state`，在 FP32 精度下保证第 0 步重算的新旧策略概率比严格等于 `1.00000`（实测对数概率误差 `< 1e-5`）。

---

## 4. 严格零和奖励函数与价值估计

### 4.1 奖励函数（`rewards.py`）

格斗游戏是标准的双人零和博弈。为了避免手写花哨奖励（如按连击数加分、重复招式扣分、拉开距离扣分等）诱导 AI 刷分或破坏正常连段与立回，默认奖励配置 `zero_sum_v1` **只包含四项严格反对称的胜负与资源差**，满足每一帧 $r_{\text{1P}, t} + r_{\text{2P}, t} \equiv 0$：

$$r_t = 1.50 \cdot \Delta \text{RoundWin}_t + 0.50 \cdot \Delta \text{MatchWin}_t + 1.00 \cdot \frac{\text{HP}_{\text{dealt}, t} - \text{HP}_{\text{taken}, t}}{10000} + 0.05 \cdot \big(\Delta \text{Orb}_{\text{opp}, t} - \Delta \text{Orb}_{\text{self}, t}\big)$$

- **小局胜负（`±1.50`）与大局胜负（`±0.50`）**：终局主目标。
- **净血量变化**按实际伤害差计算。外部上限不发放小局或整场胜败奖励，边界同帧发生真实 KO 时按游戏规则记分。
- **碎灵珠差**：用相邻帧的最大灵力下降估计碎珠数，双方差值每颗计 `0.05`。直接看当前灵力会把正常消耗误当作碎珠。
- 保留 81 桶价值头与原目标裁剪。策略是否偏好拖延需要独立测量，不能从未折现的奖励总量直接推断。

### 4.2 分布价值网络与预热（Critic & GAE）

1. **梯度隔离的 `HL-Gauss` 价值网络**：价值头使用 `[-5.0, +5.0]` 上的 81 桶高斯直方图交叉熵损失（Imani & White 2018；Farebrother et al. 2024），输入特征对策略主干做 `.detach()`，防止早期价值误差梯度破坏已学好的视觉/几何特征层。
2. 每物理帧使用 `--gamma 0.999 --gae-lambda 0.97`，按 60 FPS 折现半衰期约 11.55 秒。Main 从 BC 起步或 PPO 断点改变 gamma 时默认先做 `--critic-warmup-updates 3` 次仅 Critic 更新。新起步的陪练默认预热 2 次。相同配置续训读取剩余预热次数。
3. 真实小局终止（`terminated`）切断自举和 GAE 递推。外部限时（`truncated`）只切断递推。重开前保留末观测和循环状态，用该末态的价值给该帧加上一次 `gamma * V(final)`，重开首帧绝不参与。环境异常（`voided`）作废比赛，失败转移填充并屏蔽。跨小局仍保留 RG-LRU。
4. C++ 路径仅在发生截断时回传稀疏末态快照，PyTorch 路径在重开前提取末态特征。Critic 更新前后都重新计算截断处的价值。正常采样尾帧自举与截断互斥。训练上限仍为 9600 帧。

---

## 5. 策略损失函数（PPO + BC 正向 KL 约束 + 自适应熵）

> **PPO 期间关闭动态 `0.55` 硬阶跃蓄力锁（`enable_charge_hysteresis = False`）**：`0.55` 迟滞锁仅用于离线 BC 实机防随机提前松键。在 PPO 中动态硬阶跃会让蓄力帧在跨越 `0.55` 边界时产生 `-29.2` 的 `log_prob` 跳变（单帧 `k3 = 19.0` 触发虚假早停与 Forward KL 尖刺）。关闭后策略分布 $\pi_\theta(a \mid s)$ 对参数 100% 连续可微，`play_live.py` 与 `blind_exam_watcher.py` 也会自动识别 PPO 权重保持与训练完全同分布。

策略网络仅在有效决策帧（`active_decision == True`）上最小化以下目标：

$$\mathcal{L}_{\text{actor}}(\theta) = \mathcal{L}_{\text{PPO-clip}}(\theta) + \beta_{\text{KL}} \, D_{\text{KL}}\big(\pi_{\text{BC}}(\cdot \mid s) \,\|\, \pi_\theta(\cdot \mid s)\big) - \alpha \, \mathcal{H}\big(\pi_\theta(\cdot \mid s)\big)$$

1. **PPO 裁剪代理损失 $\mathcal{L}_{\text{PPO-clip}}$**：标准裁剪系数 $\epsilon = 0.20$，配合近似 KL（`k3` 估计器）超限早停保护，防止单次更新步幅过大。底层感知 Stem 与 `DualFiLM` 使用 `0.2x` 低学习率阻尼。
2. **相对于 BC 先验的正向 KL 散度（Forward KL）**：
   - 借鉴 AlphaStar，使用 **正向 KL** $D_{\text{KL}}(\pi_{\text{BC}} \,\|\, \pi_\theta) = \sum_a \pi_{\text{BC}}(a \mid s) \log \frac{\pi_{\text{BC}}(a \mid s)}{\pi_\theta(a \mid s)}$ 而非采样单点的反向 KL。
   - 意图、普通方向、按键和必杀派生按冻结 BC 的条件概率边缘化。即使本次策略没有按符卡键，对应分支也能收到 BC 提供的梯度。hold 则只在当次实现的规范化末拍上计算条件 KL，没有枚举所有可能的按键组合。
3. **自适应熵正则系数 $\alpha$**：参考 SAC（Haarnoja et al. 2018）的对偶更新，自动微调 $\alpha$ 使策略熵维持在初始 BC 策略熵的给定比例（默认 `0.78`）附近，防止自博弈后期策略过度坍缩成单一固定套路。

---

### 5.1 物理帧、决策帧和截断的手算检查

设 $z_t$ 表示规则终局，$u_t$ 表示外部截断。两者互斥，同帧已有真实终局时以规则为准。$s_{t+1}^{*}$ 指重开前的实际后继状态。价值自举与递推分别使用以下掩码。

$$\delta_t=r_t+\gamma(1-z_t)V(s_{t+1}^{*})-V(s_t)$$

$$A_t=\delta_t+\gamma\lambda(1-z_t)(1-u_t)A_{t+1}.$$

`ppo_loss.py` 在截断处把 $\gamma V(s_{t+1}^{*})$ 加入本步奖励，再将常规后继项和下一帧优势同时清零。举例，$r_t=0.1$、$V_t=0.4$、$V_{final}=0.6$、$\gamma=0.999$，则截断步 $A_t=0.2994$。同样的奖励若来自真实终局，$A_t=-0.3$。两种情况下都不能接入新局首帧的优势。

连续三个物理帧只下了一次指令时，价值函数仍看见三个状态，首帧才有该指令的 log-prob。优势在有效决策帧上统一标准化。将忙帧也纳入策略损失会重复计算同一条指令，尤其会放大长宏的权重。

### 5.2 两种 KL 的含义

在有效决策帧上令 $\ell_t=\log\pi_\theta(a_t|s_t)-\log\pi_{old}(a_t|s_t)$，实现先将它限在 $[-20,20]$ 再算 $\rho_t=\exp(\ell_t)$。取负号使目标可由最小化优化器更新。

$$L_{clip}=-\mathbb E_t\min\left(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right).$$

若优势为正，过度提高已采动作的概率不再带来额外收益。若优势为负，过度压低该概率也会被裁剪。步幅监控量 $k_3=\mathbb E_t[\rho_t-1-\ell_t]$ 比较采样策略与更新后的策略。启用早停时，小批次超过目标的 2.5 倍可在该批更新前中止，轮均值超过 1.5 倍会停止后续轮次。

固定 BC 的正向 KL 约束的是另一件事。令 $P$ 表示冻结 BC，$Q$ 表示当前策略，$D_x$ 表示给定前缀后对应分布的 $D_{KL}(P_x\|Q_x)$，$\mathcal S=\{1,2,3,4,8\}$。实现中逐决策帧加总

$$D_i+P(i=0)\left[D_d+\sum_dP(d\mid0)\sum_jD_{b_j\mid d}\right]+\sum_{k\in\mathcal S}P(i=k)D_{trig\mid k}+D_{hold\mid c_{obs}}.$$

其中 $c_{obs}$ 是实际记录动作的规范末拍。逐个按键的 Bernoulli KL 可直接相加，因为在给定方向后各位独立建模。hold 使用实际前缀，所以最后一项是条件 KL。要精确求整棵树的分布 KL，还需按 BC 的所有末拍概率再求一次期望。

### 5.3 熵控与首步诊断

熵目标首次由固定 BC 的有效决策批次校准为 $H_*=\max(0.20,0.78\bar H_{BC})$。对偶变量更新为 $\log\alpha\leftarrow\mathrm{clip}(\log\alpha-\eta(\bar H-H_*),\log\alpha_{min},\log\alpha_{max})$。当策略熵偏低，下一步熵奖励变大。

- 首步概率不一致时先检查状态、朝向、合法性掩码和浮点精度，暂时不要通过放大裁剪范围掩盖问题。
- 首步正确但更新过大时，检查每块的有效决策数、优势分布、学习率和 $k_3$。
- 价值误差先于策略失稳时，检查截断末态、预热和价值分桶边缘的命中率。仅看平均胜率无法定位这些问题。

## 6. 单机种群自博弈训练流程（`league.py`）

### 6.1 单卡三角色

每代先训练 Main，再训练一个陪练。默认 16 个 Worker，每次更新采集 16 × 1024 个环境帧。两阶段各有 150 万环境帧预算，按整批取整。自博弈双侧学习帧单独计数。

| 角色 | 调度与来源 | 采样与入池 |
|---|---|---|
| Main | 每代继承自身，初代默认 BC | 自博弈约 30%，固定 BC 总配额约 5%，其余为平方 PFSP。没有其他可选对手时回退到 BC。KL 系数 0.06。 |
| Main Exploiter（ME） | 奇数代从 BC 重置，当前阶段被中断时续训自身 | 主攻当代 Main。胜率 ≤10% 进入历史方差课程，保留 25% 探针。恢复至 ≥20% 且已有有效阶段评估不再低于退出线时退出。 |
| League Exploiter（LE） | 偶数代，首次从 BC 起步。阶段结束后按代号和种子确定下次 75% 继承自身、25% 回到 BC | 对全部冻结成员用 `linear_capped` 采样，BC 不再附加固定配额。阶段评估与独立复评使用同一组最多 4 名对手。 |

两种陪练的 KL 系数均为 0.015。禁止从 Main 初始化任何陪练。保留 `exp_gXX` 作为兼容 ID，用检查点和日志的 role 字段区分 ME 与 LE。重置只在阶段交接时生效。崩溃或正常续训不重新抽签。 默认排班为 `1:1`。设置 `--exploiter-schedule 3:1` 时，代数除以 4 余 3 的槽位为 ME，其他为 LE。续训优先使用断点里已经开始的角色。

### 6.2 候选、复评与先验

- 每约 30 万环境帧及阶段末保存候选。只计完整换边对，筛选、毕业和入池均要求有效 BO3 场数 ≥ `max(2, scheduled // 2)`。按胜率、胜场数、平均血量差依次择优，保存至 `generations/gen_XX/exp_gXX_best.pt`。独立复评默认重新抽取 8 对、16 场。复评同一最佳快照时复用已持久化结果。
- LE 面板为最新 Main 留位，优先选取正 Nash 权重最高的非锚点成员，按代号循环补齐。全池不足 4 名时才允许锚点补位。名单随断点保存，配对尽量均分，默认 4 名对手各打 2 对。
- ME 提前毕业要求阶段评估和独立复评均达到胜率 ≥70%、单侧 95% Wilson 下界 >50%。达到训练预算后，ME 和 LE 均可凭复评总胜率 ≥35% 入池。LE 另可凭对至少一个非锚点对手独立打满至少 16 场（默认 `--le-specialty-min-matches 16`）、完整换边且无截断和异常、胜场不少于负场入池。该判定只影响冻结快照，LE 仍然独立保存最后的学习状态并按原概率决定下次是否重置。
- `live_pfsp` 是训练期短期胜率估计。样本不足时沿实际角色继承链向前查找对同一对手的直接战绩，找不到时回退 0.5。自身对自身固定为 0.5。不做胜率传递相乘。LE 最新权重和入池最佳权重使用不同的先验身份。估算值和阶段筛选结果都不能写入正式矩阵。

### 6.3 评估与冠军

- 联赛评估与盲测使用 `--eval-round-frames 18000`。只接受一方获得两小局胜利的完整 BO3。截断或异常时原座位、原卡组最多补赛两次。任一座位未完成时整对不计入胜率、Wilson 或正式矩阵。零有效比赛时胜率字段 0 只作占位。
- `attempts` 含重试，`trunc_rate = truncated / attempts`。另记 `voided`、`incomplete_pairs`、每次结果及总尝试帧数。行为字段按候选和对手归一，记录有效战斗帧的方向与按键掩码、版边帧（x ≤ 80 或 ≥ 1200）、无伤害总帧和最长连续帧、KO 数。输入按持续物理帧统计，不等同独立决策次数。
- 可用 `--diagnostic-ckpt <只读候选路径>` 挂接死防基准。单独记录 `defense_diagnostic`，不占训练对局配额、不入池、不进入 Nash。
- 正式矩阵只收冻结对阵。每代 Main 评估时按 `--nash-pair-budget`（默认 2 组）迭代补齐缺失对阵，先补暂列第一 Main 与现任冠军，再补两者对支持集高权重成员的空缺，最后补支持集内部，每组后重新求解。按原始 `M @ p` 最高分的 1e-6 范围确定并列，依次优先正 Nash 权重、现任合格冠军、较新代次和确定性 ID。只有 Main 可当选。 挑战者必须与现任冠军交手过，并覆盖支持集中权重最高的另外两名对手（不足两名时全部覆盖）。缺项保留现任冠军，不改变 Nash 分布。
- 新口径不会自动修正历史截断误判。升级前应保留旧矩阵和基线，单独复核存在不完整 BO3 的历史对阵。
---

### 6.4 胜率估计、采样与选冠分开验证

一次冻结评测有 $w$ 胜、$l$ 负，令 $n=w+l$、$d=0.99^n$。`payoff.py` 对这一对的旧统计量更新 $W_{ij}\leftarrow dW_{ij}+w$、$W_{ji}\leftarrow dW_{ji}+l$、$G_{ij}=G_{ji}\leftarrow dG_{ij}+n$。默认平滑后 $M_{ij}=(W_{ij}+0.5)/(G_{ij}+1)$。对角线始终为 0.5。检查是否交手要读 $G$，因为没有交手与实测打平都可能得到 0.5。

Main 的历史池采样使用 $q_j\propto(1-\hat p_j)^2+10^{-4}$，LE 使用 $q_j\propto1-\min(\hat p_j,0.85)+10^{-4}$。这里的 $\hat p$ 可以使用训练期先验。若对两个对手的估计胜率分别为 0.8 和 0.2，Main 给后者的相对权重约为前者的 16 倍。固定 BC 和自博弈另行分配配额。

令 $A=M-0.5$，则 $A^\top=-A$。对称零和博弈的均衡混合 $p$ 满足 $Ap\leq 0$、$p\geq 0$、$\sum p_i=1$。实现将矩阵整体平移为 $B=M+0.5$，求解

$$\max_{x\geq 0}\mathbf1^\top x\quad\text{满足}\quad Bx\leq\mathbf1,\qquad p=x/(\mathbf1^\top x).$$

将候选成绩按 $Mp$ 比较。石头、剪刀、布等权循环中三者都得 0.5，最高期望分不能唯一指定冠军。还需依据支持集、现任和实测缺项执行发布规则。补赛未完成就记录缺项，不能把平滑先验登记成实测胜负。

## 7. 无人值守运行（断点续训 + 守护进程）

| 机制 | 做法 |
|---|---|
| 断点续训 | 默认每 10 次更新及阶段结束分别写入 `active_learner/{main,main_exploiter,league_exploiter}_resume.pt`。包含网络、AdamW、熵控、角色步数、采样随机状态和重置记录。`league_state.json` 保存角色、继承和代际进度。各文件单独原子替换。v2 途中断点沿原角色恢复，旧陪练映射至 ME。 |
| 优雅停止 | 在输出目录创建 `STOP` 文件：联赛在下一次更新前存档退出（返回码 0），守护进程看到 `STOP` 也不再重启。 |
| 崩溃自动重启 | `league_supervisor.py` 发现联赛进程非 0 退出，等 30 秒后重启；1 小时内崩溃超过 6 次则写 `SUPERVISOR_GAVE_UP` 并停止（说明有系统性问题，需要人看）。 |
| 卡死检测 | 联赛每几秒写一次 `heartbeat.txt`。超过 15 分钟没更新，守护进程强杀并重启。无头 `th123.exe` 挂在 Job Object 上，会随联赛进程一起被系统回收。 |
| 单个游戏崩溃 | 不会让训练退出，见第 2 节第 5 条。 |
| 实机默认权重 | `champion` 依次查找正式冠军、最新冻结 Main 和校准 BC。`--ckpt` 可显式传入可信权重路径。 |

---

## 8. 常用启动命令

```powershell
# 1. 守护进程和联赛。按本机资源调整 worker 数。
python -B scripts\league_supervisor.py `
    --out runs\league_suika_mirror_v1 -- --workers 16 --rollout-steps 1024

# 2. 独立异步外部盲测（与主训练并行运行，使用隔离 worker16..17 / 端口 17336..17337，每 5 代考 8 场对称 BO3）
python -B scripts\blind_exam_watcher.py `
    --out runs\league_suika_mirror_v1 --every-gens 5 --pairs 4

# 3. 停止（主训练与独立盲测进程都会在检测到 STOP 后优雅退出）
New-Item runs\league_suika_mirror_v1\STOP -ItemType File

# 4. 确认旧进程全部退出且已移除 STOP 后再续训。下面是较低并发的替代设置。
python -B scripts\league_supervisor.py `
    --out runs\league_suika_mirror_v1 -- --workers 4 --qos gaming

# 5. 实机对战（自动优先加载最新联赛冠军 CHAMPION_SUIKA_MIRROR.pt，可用 --ckpt 手动覆盖）
python -B scripts\play_live.py

# 6. 冒烟测试（1 代极小预算）
python -B scripts\run_suika_league.py --smoke --out runs\league_smoke
```

盲测指定 `--pairs 8` 即 16 场。可重复添加 `--benchmark ID KIND CKPT`，按顺序复用相同隔离 Worker。可选 `--skill-variant-mix-prob`、`--delay-range 4 2`、`--k-delay 0`。默认跨代固定卡组抽样种子。同一输出目录按候选和基准 ID 去重，改变条件时请使用不同基准 ID。

---

## 9. 训练日志耗时字段与方案 A+ 性能优化

每次 PPO 更新在 `league_log.jsonl` 中记录：

| 字段 | 含义 |
|---|---|
| `collect_s` | 本次采样总耗时（含全 worker 并行等待与零拷贝 SHM 组装） |
| `collect_infer_s` | 采样期间花在纯 C++ AVX2 模型推理上的时间（各 worker 平均值） |
| `collect_env_s` | 采样期间花在游戏步进 + 特征构建上的时间（各 worker 平均值） |
| `collect_respawns` / `collect_pad_frames` | 本次更新内重开对局的次数，以及异常崩溃产生的填充帧数 |
| `collect_env_crashes` / `env_crashes_total` | 本次 / 累计游戏崩溃次数 |
| `update_s` | GPU 梯度更新耗时（Critic + Actor，`W=16` 下约 `1.4s`） |
| `env_frames` / `env_fps` | 本次更新推进的游戏帧总数（`rollout_steps × workers`）及其墙钟吞吐 |

当前默认启用的 **方案 A+** 端对端优化（均通过 FP32 `init_lp_diff < 1e-4` 严检，不改变模型结构与 PPO 算法）：
- **纯 C++ AVX2+FMA3 零分配流式推理（`VNextFastInfer.dll`，`use_cpp_rollout=True`）**：16 个 0-Torch 子进程直接读取 L3 共享内存中的 `10.46 MB` POD 权重自主跑完一整轮 `1024` 帧（单核推理 `0.13–0.15 ms/帧`，误差 `< 4e-6`），每轮仅 16 次 IPC 替代原 16,384 次，同时跳过每轮更新后的 TorchScript 重编译（`update_s` 降至 `1.4s`）。
- **零漂移 `LiveFeatureBuilderVNext` 热点加速**：O(1) 预建查表、`GEO.fighter_box_features_one` 与纯标量特征组装，601 帧真实活跃战斗实测 **`6.88×` 提速**且 15 路张量最大绝对误差 **`0.000e+00`**。
- **非实战死帧跳过动作头 & 仅在真实活跃战斗帧训练**：KO 慢动作/胜利动画帧标为 `active_battle = False`，只推时序隐状态、不跑动作头、不污染 Critic/Actor 与 `explained_var`；`anchor_net` 隐状态推进时同步复用 `anchor_core`，省掉第二遍锚点前向。
- **回退路径保留**：当评估外部 `yidhar_v13` 盲测模型、无 DLL 环境或 mock 单测时，自动回退至 PyTorch 路径（含融合 `sample_action_with_log_prob` 与 CPU TorchScript `optimize_for_inference`），保证功能与数值完全一致。

一次历史基准测试使用真实无头客户端、1024 帧 rollout 和最多 16 路并发。表中的端到端数字用于比较实现路径，请用本机重新测量。

| 阶段 | 配置 | Learner FPS | Env FPS | `collect_s` (inf / env) | `update_s` | `init_lp_diff` |
|---|---|---:|---:|---:|---:|---:|
| 旧版 ThreadPool（卡 GIL） | `W=12 cpu 4T` | `300` | `225` | `52.3s` (`16.7 / 35.6`) | `2.0s` | `1e-5` |
| 0-Torch 多进程 + PyTorch CPU | `W=16 cpu 2T` | `661` | `504` | `30.1s` (`23.0 / 6.6`) | `2.4s` | `2e-5` |
| 0-Torch 多进程 + PyTorch GPU | `W=16 cuda` | `~930` | `~710` | `20.8s` (`14.7 / 5.7`) | `2.3s` | `1e-5` |
| 纯 C++ AVX2（未改特征） | `W=16 C++` | `3,285` | `2,503` | `5.15s` (`0.52 / 4.17`) | `1.40s` | `3e-5` |
| **方案 A+（纯 C++ AVX2 + 零漂移特征加速）** | **`W=16 C++`** | **`4,631 – 5,000`** | **`3,528 – 3,891`** | **`2.8 – 3.2s`** (`0.5 / 1.7–2.2`) | **`1.4 – 1.5s`** | **`1e-5`** |
