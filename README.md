# SokuRL-FastPPO

> **《东方非想天则》（Touhou Hisoutensoku / `th123 1.10a`）高速强化学习研究框架、C++ AVX2 无渲染训练引擎、角色条件化 FiLM 模型与完整实战复盘开源仓库**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![C++17 / AVX2](https://img.shields.io/badge/C%2B%2B17-AVX2%20%7C%20Lockstep-00599C.svg)](fast_engine/cpp/)
[![Game: th123 1.10a](https://img.shields.io/badge/Target-th123%201.10a-red.svg)](THIRD_PARTY_NOTICES.md)

本项目完整开源了我们在《东方非想天则》格斗 AI 研究中积累的**工程架构、底层逆向成果、高速 C++ 训练引擎、93 维动作级模型、浏览器实时推理控制台、4 个可用预训练模型权重**，以及**最宝贵的反面教训与真人对战逐帧尸检报告**。

不同于只报喜不报忧的“Demo 仓库”，我们在这里既开源**能把原生 `th123.exe` 推到 2,397 FPS（~40× 实时）并 100% 击败超反应神 AI 的工程系统**，也毫无保留地公开**该系统在人类“对3”玩家面前 0:2 惨败的 15,107 帧逐帧数据剖析**——希望帮后来的格斗 RL 研究者少走弯路，直接站在更高的起点冲刺真正的人类高手级（对3–对4）格斗 AI。

---

## 核心亮点（Highlights）

1. **原生无渲染锁步高速引擎（最高 2,397 FPS，~40× 实时）**
   - 不修改磁盘上的 `th123.exe` 本体，通过运行时内存 Hook（`SokuFastTrain.dll`）跳过 D3D9 渲染与 60fps 帧率锁，结合纯 C++ 共享内存特征提取（`SokuFastObs.dll`，**0.013 ms/帧**）与纯 C++ **AVX2** TCN-128 推理引擎（`SokuFastInfer.dll`，**0.40 ms/决策**）。
   - 在 Ryzen 7 9800X3D + RX 9070 XT (ROCm/CUDA BF16) 上实测：5 窗口 **1,572 FPS**（315 FPS/窗），10 窗口 **2,395 FPS**，15 窗口 **2,398 FPS**，执行器校验 0 失配。
2. **基于 `th123 1.10a` 反汇编的 93 维 Keyframe 动作抽象**
   - 完整保留 `docs/reverse_engineering/` 中对 `th123.exe 1.10a` 输入解析、取消窗口、蓄力、飞行、灵力门控、受身机制的 x86 汇编级逆向笔记。
   - 通过 `DecisionGate` + `LegalActionResolver` + `BufferedActionExecutor` 实现动作级决策，实机指令确认成功率 **98.9%–99.3%**。
3. **对手角色感知 FiLM 架构（解决跨角色梯度冲突）**
   - 针对传统单一网络在多对手联赛中出现的跨角色策略冲突，提出 `CharAwareKeyframeActorCritic`：在因果扩张 **TCN-128** 主干上注入按对手角色 ID（`0..19` + `#20` 通用槽）调制的 **FiLM (Feature-wise Linear Modulation)** 层，零拷贝热切角色上下文。
   - 在 100 场解除反应延迟的超反应神 AI 评估中，BO3 胜率从无 FiLM 的 **45.0% (`v2`)** 飙升至 **76.0% (`v3`)**（通用槽 `#20` 25 场达 **84.0%**），其中魔理沙/妖梦 **100%**、咲夜 **95%**、灵梦 EX1 **85%**。
4. **高延迟前馈开环执行器（Netplay Open-Loop Executor）**
   - 解决传统逐帧状态机在高延迟（`D = 4–6f`）与回滚（Rollback）环境下指令超时丢招问题：在 `netplay_executor.py` 中实现 `NetplayOpenLoopExecutor` + `OnlineDelayEstimator`，经原生 15 帧指令解析器单测验证：
     - `D = 4f` 下 `236B / 421B / 623C` 耗时从 `29f` 降至 **`12f`**，冲刺从 `21f` 降至 **`8f`**，高低防切换从 `5f` 降至 **`1f`**；
     - `D = 6f` 下旧执行器 60 帧卡死失败，新执行器 **100% 成功**（延迟估计误差 `0.0f`）。
5. **一体化浏览器 Web 控制台（支持 1P/2P 自动识别与权重热切换）**
   - `fast_engine/soku_web_panel.py` + `soku_web_panel.html` 提供零门槛本地网页控制台：一键切换 4 个模型权重、实时显示帧延迟/合法动作/角色状态、支持本地 `VS COM` 与 `VS PLAYER`（1P/2P 四层自动侧别锁定），使用只读 `CleanGameBridge` 避免干扰游戏状态。
6. **硬核科研复盘：为什么“100% 暴打脚本神 AI”仍会被对3人类轻松 2:0？**
   - 详见 [docs/HUMAN_VS_AI_AUTOPSY.md](docs/HUMAN_VS_AI_AUTOPSY.md) 与 [docs/RESEARCH_EXPERIENCE.md](docs/RESEARCH_EXPERIENCE.md)，用 15,107 帧实战数据完整揭露脚本 RL 的天花板、防御退化、裸 `623` 恶习与连段转化缺陷，并给出下一步真正通往对3–对4的破局路线图。

---

## 系统架构总览

```mermaid
flowchart TB
    subgraph Game["原生 th123.exe 1.10a (1~15 并行实例)"]
        G1["SokuFastTrain.dll<br/>无渲染 / 去帧率锁 / 锁步同步"]
        G2["Bridge DLL (PpoControl / OpponentControl)<br/>只读帧共享内存 + 双边输入注入"]
    end

    subgraph FastCPP["零 Torch C++ 加速层 (Worker 进程)"]
        C1["SokuFastObs.dll<br/>共享内存 -> 标准化观测 + 93维合法掩码 (0.013ms/f)"]
        C2["SokuFastInfer.dll (AVX2)<br/>L3共享 12MB 权重 TCN-128 + FiLM 推理 (0.40ms/dec)"]
    end

    subgraph Learner["Python GPU 训练 / 推理层"]
        L1["league_ppo_cpp_gpu.py / train_v4_suika.py<br/>ROCm / CUDA BF16 PPO-Clip 更新 -> 热刷新权重"]
        L2["soku_web_panel.py + netplay_executor.py<br/>实时推理 / 高延迟前馈执行 / 浏览器控制台"]
    end

    G1 <--> C1
    C1 --> C2
    C2 -->|93维动作 + 执行器| G2
    C2 -->|Rollout 轨迹| L1
    L1 -.->|打包二进制权重| C2
    G2 <--> L2
```

---

## 仓库目录结构

```text
SokuRL-FastPPO/
├── README.md                          # 项目总览与快速上手
├── LICENSE                            # MIT 开源协议
├── THIRD_PARTY_NOTICES.md             # 版权声明、公平竞技声明与社区致谢
├── requirements.txt                   # Python 依赖与本地包可编辑安装
├── checkpoints/                       # 4 个开箱即用的预训练模型 (~48 MB) + 模型卡
│   ├── README.md
│   ├── best_pretrained.pt             # Keyframe TCN-128 BC 底座 (12.0 MB)
│   ├── best_ppo_league_v2.pt          # 多对手联赛 PPO v2 (12.0 MB)
│   ├── best_ppo_league_v3.pt          # FiLM 角色感知超反应联赛 PPO v3 (12.2 MB)
│   └── best_ppo_suika_v4.pt           # FiLM #9 萃香专项 PPO v4 (12.2 MB)
├── fast_engine/                       # 核心高速训练、FiLM 模型、实时推理与 Web 控制台
│   ├── char_aware_model.py            # TCN-128 + FiLM 对手角色条件化网络
│   ├── char_registry.py               # 20 角色 ID 注册表
│   ├── fast_resolver.py               # 高速合法动作解析器
│   ├── pack_infer_weights.py          # PyTorch -> C++ AVX2 二进制权重导出器
│   ├── netplay_executor.py            # 高延迟前馈开环执行器 + 在线延迟估计器
│   ├── soku_web_panel.py              # 一体化本地浏览器控制台后端
│   ├── soku_web_panel.html            # Web 控制台前端页面
│   ├── play_live_ppo.py               # 命令行实机推理入口
│   ├── league_ppo_cpp_gpu.py          # 2,000+ FPS C++ AVX2 + GPU 联赛 PPO 训练主程序
│   ├── train_v4_suika.py              # 单角色专项 PPO 训练脚本 (FiLM #9 萃香)
│   ├── fast_ppo_godai.py              # 单对手高速 PPO 训练脚本
│   ├── unlock_godai_super_reaction.py # 离线 AI 脚本延迟解锁工具（仅用于离线压测）
│   ├── verify_unlocked_godai.py       # 多角色批量无渲染评测脚本
│   ├── cpp/                           # 原生 C++17 加速模块源码与编译脚本
│   │   ├── SokuFastTrain/             # 无渲染锁步加速 DLL 源码
│   │   ├── SokuFastObs/               # 共享内存特征提取 DLL 源码
│   │   └── SokuFastInfer/             # 纯 C++ AVX2 TCN-128 + FiLM 推理 DLL 源码
│   └── tests/                         # 自动化单元测试（高延迟执行 / 换边与连战逻辑）
├── bridge/                            # th123 帧采集与输入控制 C++ Bridge 源码
├── packages/                          # 核心 Python 依赖库 (pip install -e)
│   ├── soku_ai/                       # 基础观测、对象编码、帧流与数据结构
│   ├── soku_iql/                      # BC Core (TCN-128/256, Resources) 与 IQL 模块
│   ├── soku_ppo/                      # 93 维动作级机制、掩码约束、原生指令解析器与 PPO
│   └── soku_cql/                      # 二进制回放与初始状态工具
├── configs/                           # 动作清单 (reimu_noncard_manifest.json) 与训练配置
└── docs/                              # 系统性研究文档与逆向资料
    ├── RESEARCH_EXPERIENCE.md         # 完整研究经验总结：从 BC/CQL/IQL 到高速 PPO 与破局方向
    ├── ARCHITECTURE.md                # 模型架构、93维动作空间、C++ AVX2 推理与高延迟执行详解
    ├── FAST_ENGINE_GUIDE.md           # 2,400 FPS 无渲染引擎原理、构建与训练指南
    ├── HUMAN_VS_AI_AUTOPSY.md         # v4_suika 对阵人类对3萃香 0:2 逐帧尸检报告
    ├── soku_ppo_docs/                 # 灵梦内部动作表、飞行控制、离线预训练等历史技术文档
    └── reverse_engineering/           # th123 1.10a 原始反汇编笔记与取消表审计数据
```

---

## 核心实验数据汇总

### 1. 高速无渲染引擎吞吐（Ryzen 7 9800X3D，C++ AVX2 零 Torch Worker）

| 并行窗口数 | 总游戏帧率 (FPS) | 单窗口 FPS | 相对实时倍率 | 特征提取 (`SokuFastObs`) | C++ AVX2 推理 (`SokuFastInfer`) | 解析器校验失配 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5 窗 | **1,571.8** | 314.8 | 26.2× | 0.0131 ms/f | 0.404 ms/决策 | **0 / 2,000** |
| 10 窗 | **2,394.8** | 239.9 | **39.9×** | 0.0181 ms/f | 0.548 ms/决策 | 0 |
| 15 窗 | **2,397.9** | 160.2 | **40.0×** | 0.0230 ms/f | 0.665 ms/决策 | 0 |

### 2. 100 场超反应神 AI 基准对比（`v2` 无 FiLM vs `v3` FiLM 角色感知）

评测条件：每角色 20 场 BO3（共 100 场），Greedy 推理，对手为解除人工反应延迟后的 `th123_ai` 脚本，`missed_terminals = 0`。

| 模型 | 总 BO3 胜率 | 总小局胜率 | 魔理沙 | 妖梦 | 咲夜 | 灵梦 EX1 | 蕾米莉亚 | 场均输出 / 承伤 | 执行成功率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2` (无 FiLM)** | 45.0% (45/100) | 44.7% | 90% | 90% | 45% | **0%** | **0%** | 15,683 / 17,800 | 98.9% |
| **`v3` (FiLM 专槽)** | **76.0%** (76/100) | **74.5%** | **100%** | **100%** | **95%** | **85%** | 0% | **18,936 / 12,074** | **99.3%** |
| **`v3` (`#20` 通用槽, 25场)** | **84.0%** (21/25) | **79.6%** | **100%** | **100%** | **100%** | **100%** | **20%** | **20,434 / 13,033** | **99.3%** |

### 3. 诚实的真人对战检验：`v4_suika` 对阵人类“对3”萃香

- 对 3 种满速脚本萃香（15 场 BO3）：**100% 胜率（30/30 小局）**，场均输出 20,126 vs 承伤 6,113。
- 对人类“对3”萃香玩家（本地 `VS PLAYER` 两场）：**0:2 完败两场**。逐帧尸检（15,107 帧）揭示四大硬伤：
  1. 两场总共只进过 **1 次防御**（Match 1 为 0 次）；
  2. 第二场 **50% 的失血起手**来自 461–643px 中远距离裸放 `623` 升天脚撞弹幕；
  3. 擦弹率低至 **0.15%**，核心针弹 `5B` 两场总共仅按 **1 次**；
  4. 摸到人类 **30 次**（多于人类摸到它的 18 次），但场均起手仅 **519–717 伤**（零连段转化 + 缺符卡系统）。

> 这组对比数据正是本项目最有价值的科研结论之一：**高脚本胜率 ≠ 实战强度；脚本陪练天花板会直接锁死 RL 策略上限并洗坏防御基本功。** 详见 [docs/HUMAN_VS_AI_AUTOPSY.md](docs/HUMAN_VS_AI_AUTOPSY.md)。

---

## 快速上手（Quickstart）

### 1. 环境准备（Windows 10/11 + Python 3.10+）

```bash
git clone https://github.com/mozhu62/SokuRL-FastPPO.git
cd SokuRL-FastPPO

# 建议创建虚拟环境（支持 CUDA / AMD ROCm / CPU）
pip install -r requirements.txt
```

### 2. 运行离线单元测试（无需启动游戏）

```bash
# 验证高延迟 (0~6f) 前馈执行器与在线延迟估计器
python fast_engine/tests/test_netplay_high_delay.py

# 验证 1P/2P 侧别锁定、连战重开与 Web 控制台核心逻辑
python fast_engine/tests/test_rematch_and_side.py
```

### 3. 启动本地 Web 控制台进行离线实战/观战

> 需自备合法的《东方非想天则》`th123 1.10a` 客户端，按 [docs/FAST_ENGINE_GUIDE.md](docs/FAST_ENGINE_GUIDE.md) 编译 `SokuFastObs.dll`、`SokuFastInfer.dll` 与帧共享桥接模块（`bridge/`）。

```bash
# 指定你的游戏路径（可选，也可在网页界面设置）
set SOKU_GAME_EXE=C:\path\to\th123\th123.exe
python fast_engine/soku_web_panel.py
```

启动后浏览器访问 `http://127.0.0.1:12380`，即可选择 `checkpoints/` 下任意预训练模型，在本地 `VS COM` 或 `VS PLAYER`（支持 AI 作为 1P 或 2P 与你对战）实时体验与观测。

### 4. 编译 C++ 高速引擎并开展训练

详见 [docs/FAST_ENGINE_GUIDE.md](docs/FAST_ENGINE_GUIDE.md)，包含：
- `SokuFastTrain.dll`（32 位 MSVC Win32，依赖 `SokuLib` 头文件）
- `SokuFastObs.dll` 与 `SokuFastInfer.dll`（64 位 MSVC `/arch:AVX2`）
- 启动多窗口高速 PPO / FiLM 联赛训练的完整命令。

---

## 推荐阅读顺序

1. **[研究经验全景总结 (`docs/RESEARCH_EXPERIENCE.md`)](docs/RESEARCH_EXPERIENCE.md)** — 从 BC → CQL → IQL → Keyframe PPO → 2,400 FPS 引擎 → FiLM 联赛的完整心路历程、踩坑记录与面向“对4”的五大前沿破局方向。
2. **[真人对战 15,107 帧逐帧尸检 (`docs/HUMAN_VS_AI_AUTOPSY.md`)](docs/HUMAN_VS_AI_AUTOPSY.md)** — 为什么 30/30 赢脚本仍打不过对3人类，以及如何量化诊断格斗 AI 漏洞。
3. **[模型架构与执行系统详解 (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — 93 维 Keyframe 动作空间、TCN-128 + FiLM 网络设计、C++ AVX2 推理打包、高延迟开环执行器原理。
4. **[2,400 FPS 高速引擎构建指南 (`docs/FAST_ENGINE_GUIDE.md`)](docs/FAST_ENGINE_GUIDE.md)** — 无渲染锁步原理、DLL 编译与训练调优。
5. **[`th123 1.10a` 原生机制逆向资料 (`docs/reverse_engineering/`)](docs/reverse_engineering/)** — 输入入口、取消链、飞行与蓄力的底层汇编研究。

---

## 声明与协议

- 本项目采用 **[MIT License](LICENSE)** 开源。
- 本仓库**不包含**任何《东方非想天则》游戏本体、版权素材、第三方 AI 脚本或私人玩家录像。
- 本项目仅供**强化学习学术研究与离线本地对战测试**，请严格遵守联机社区规则，切勿在禁止自动化的公共大厅使用。详情见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
