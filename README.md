<div align="center">

# SokuRL-FastPPO · Suika-Griffin-v1

**面向《东方非想天则》60 fps 实时格斗对抗的三阶段强化学习训练系统与低延迟实机推理引擎**

[![License: MIT-NC-1.0](https://img.shields.io/badge/License-MIT--NC--1.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB.svg)](requirements.txt)
[![Architecture](https://img.shields.io/badge/Backbone-Griffin%20RG--LRU%20%2B%2064f%20RoPE-6f42c1.svg)](docs/ARCHITECTURE_MASTER_PLAN.md)
[![Inference](https://img.shields.io/badge/C%2B%2B20%20AVX2%2FFMA-0.2~0.3%20ms%2Fframe-2ea44f.svg)](suika_vnext/cpp/VNextFastInfer.cpp)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64%20%2F%20Win32%20Bridge-0078D6.svg)](docs/SOFTWARE_ARCHITECTURE.md)

[核心成果](#-核心成果与实测指标) · [系统架构](#-系统架构) · [快速验证](#-快速开始与离线验证) · [三阶段训练](#-三阶段训练流水线) · [实机网战与反应帧](#-实机对战确认帧倒带与反应帧) · [工程复盘](docs/PROJECT_RETROSPECTIVE.md) · [许可证](#-许可协议与合规说明)

</div>

> [!IMPORTANT]
> **许可限制**：本项目采用作者自定义 [**MIT-NC-1.0**](LICENSE) 协议，仅限非商业个人学习、科研与教学，**严格禁止任何商业用途，且禁止 Anthropic / Claude 系列模型、代理与服务访问、使用或训练**。请在使用前完整阅读 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
>
> **历史版本**：寻找旧版灵梦 `Keyframe-93 / FiLM` 架构请切换至 [`legacy-v1`](https://github.com/mozhu62/SokuRL-FastPPO/tree/legacy-v1) 分支（提交 `fec64dd`）。

---

## 项目定位

**SokuRL-FastPPO (`Suika-Griffin-v1`)** 是一套面向 60 fps 实时格斗游戏（《东方非想天则》/ Touhou Hisoutensoku 1.10a）的端到端强化学习工程框架。本仓库完整公开从**人类录像行为克隆（Stage 1）**、**人类锚定 PPO 种群联赛（Stage 2）**、**独立对照实验与机器自博弈进化（Stage 3）**，到 **C++ AVX2 实时推理、giuroll 确认帧回滚倒带、可调人类反应帧控制与本地 Web 控制台**的全链路源码与工程复盘。

本仓库坚持**知识与代码轻量化开源原则**：不附带模型权重、游戏本体、玩家录像、预编译运行库或第三方协议包；无游戏环境即可直接审阅架构并运行合成数据回归测试。

---

## 核心成果与实测指标

萃香（Suika）三阶段主线已于 `main_r17` 完成阶段性收官停机，累计训练 **2.51 亿环境帧 / 13,250 次 PPO 更新 / 89 模型对手池**。结合跨代复评与实机表现，综合旗舰版本为 **`main_r13`**。

### 1. 训练规模与系统吞吐

| 维度 | 实测指标 | 说明 |
|---|---|---|
| **在线推理参数量** | `2.61M`（总参数 `3.15M`） | RG-LRU 跨小局记忆 + 64 帧 RoPE 局部注意力 + 双 24 槽战术对象池 |
| **单卡采样吞吐** | **`3,000 ~ 4,100 env FPS`** | 16 路零 Torch 共享内存 Worker + 原生 C++ AVX2 推理 |
| **实机单帧推理耗时** | **`0.2 ~ 0.3 ms` (p50)** | 60 Hz 实机稳定零掉帧，宏保持帧仍全量推进时序状态 |
| **累计训练量** | **`2.51 亿帧` / `13,250` 更新** | Stage 2 `g00..g53`（1.90 亿帧）→ Stage 3 `r00..r17`（续训至 2.51 亿帧） |
| **网战回滚稳定性** | **99.9% 确认帧 / 0 掉帧** | 实机 `giuroll` 对局单场稳定承接 100+ 次回滚，无卡飞与内存泄漏 |
| **真人实战大厅水平** | **对 5 以上水准** | 实机网战大厅中获高段位实战玩家评价为对 5 以上强度 |

### 2. 外部盲测与跨代基准（对称换边完整 BO3）

外部盲测采用 4 对换边（8 场 BO3，小局上限 16 胜）；内部跨代复评采用 8 对换边（16 场 BO3）。仅计入完整无截断配对，血差从候选视角按整场均值统计。

| 候选模型 | 对手 | 战绩（BO3 / 小局） | 场均血差 | 评估结论 |
|---|---|---:|---:|---|
| `main_r00` | 外部盲测 `yidhar_b88` | `8:0` / `16:0` | `+15,095` | Stage 3 起点即实现外部基准零封 |
| `main_r05` | 外部盲测 `yidhar_b88` | `8:0` / `16:0` | `+14,807` | 持续保持全胜与零截断 |
| `main_r10` | 外部盲测 `yidhar_b88` | `8:0` / `16:0` | **`+15,658`** | 外部盲测压制血差峰值，该基准已达饱和 |
| **`main_r13`** | Stage 2 冠军 `main_g49` | **`16:0`** / `32:2` | **`+11,117`** | 对人类锚定阶段冠军实现代际碾压 |
| **`main_r13`** | 历史强模型 `main_g33` | **`16:0`** | **`+12,090`** | 验证稀疏矩阵回退选冠问题（详见复盘第 5 节） |
| **`main_r13`** | 高防御版本 `main_r12` | **`9:7`** / `23:20` | `+1,881` | 攻防比 `B/F = 1.00`，正面击穿高防御龟壳打法 |

> [!NOTE]
> 关于大规模稀疏矩阵下自动 Nash 选冠失真、Exploiter 后期算力空转以及 `main_r13` 成为最终综合旗舰的完整数据论证，请参阅 [工程经验复盘（`docs/PROJECT_RETROSPECTIVE.md`）](docs/PROJECT_RETROSPECTIVE.md)。

---

## 系统架构

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                   东方非想天则 1.10a (60 Hz 物理引擎)                       │
│  [无头加速采样: 16x Worker + vnext_soku_null]  │  [实机/网战: giuroll 回调] │
└──────────────────────┬─────────────────────────┴─────────────┬─────────────┘
                       │ TCP 二进制流 (Kind 2 / 6 / 7 + 0x10 序列尾段)
                       ▼                                       ▼
┌────────────────────────────────────────┐   ┌───────────────────────────────┐
│   vnext_soku_bridge.dll (Win32 C++20)  │   │  48 槽零分配确认帧环 & 停顿锁  │
│   · 5 级优先对象预算 (ext_budget.hpp)  │   │  · addRollbackCb 实时回滚追踪  │
│   · 0x10 对象序列号防无框母弹漏检       │   │  · stallLatch 防卡顿丢租约     │
└──────────────────────┬─────────────────┘   └───────────────┬───────────────┘
                       └──────────────────┬──────────────────┘
                                          ▼
┌────────────────────────────────────────────────────────────────────────────┐
│             单源实时控制与特征闭环 (Online / Offline 位级对齐)              │
│  · LiveFeatureBuilderVNext: 自/敌/相对几何/手牌/天气/双24槽无特效战术对象池  │
│  · MacroExecutorVNext + 6 触发反射打断: 忙帧必推记忆，lp_diff < 1e-4       │
│  · Rollback 16 帧状态环 (显式重算全恢复 / 静默回滚清记忆与飞行 214 保护)    │
│  · 人类反应帧 (0~30f): 仅延对手全量视觉与反射，特征外推钳位 ≤ 9f 防 OOD     │
└──────────────────────┬─────────────────────────────────┬───────────────────┘
                       │ 共享内存整段轨迹 (Zero-Torch)   │ 单帧推理 (0.2~0.3ms)
                       ▼                                 ▼
┌────────────────────────────────────────┐   ┌───────────────────────────────┐
│        三阶段强化学习训练平台           │   │  VNextFastInfer.dll (AVX2/FMA)│
│  · Stage 1: 两阶段 BC 课程 + S4 校准   │   │  · 无 PyTorch 依赖原生前向     │
│  · Stage 2: 人类锚定 PPO + PFSP 联赛   │   │  · 完整支持 RG-LRU/KV 状态快照 │
│  · Stage 3: P2/P3/P4 对照 + r 系列进化 │   │  · 自动兼容 PyTorch CPU 回退   │
└────────────────────────────────────────┘   └───────────────────────────────┘
```

### 核心工程设计

- **长短双尺度时序记忆（Griffin-v1）**：`RG-LRU` 跨小局保留对手习惯与节奏记忆，64 帧 `RoPE` 局部滑窗注意力刻画帧级立回与弹幕轨迹；小局切换仅清短期缓存，整场切换清空全状态。
- **单源 Semi-MDP 闭环**：普通移动/飞行、必杀前缀、双击冲刺统一归并至带 `hold` 的动作树；离线标签提取与在线推理共用同一套零依赖状态机与反射打断判定，每个有效模拟帧强制推进记忆。
- **无框母弹观测与对象预算**：通过桥接 `EXT_OBJ_SEQ=0x10` 附带同序对象序列号，配合角色战术规则与无框欧氏距离回退，消除萃香 C 弹等初生无判定框弹幕的观测盲区。
- **解耦的三教师控制**：支持独立配置对战锚点（Anchor）、主/副前向 KL 教师（BC 与已验收里程碑权重）以及首次熵参考模型，配合梯度余弦探针与战斗诊断指标（长飞净伤、高费符卡就绪/宣言漏斗）严格防退化。

---

## 快速开始与离线验证

环境要求：**Windows x64**、**Python 3.11 ～ 3.13**，以及与本机设备匹配的 **PyTorch**。以下命令均在仓库根目录的 PowerShell 中执行。

### 1. 安装依赖并运行全量回归测试

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 离线单元测试（无外部 soku_ai / DLL / PyArrow 时自动跳过对应可选用例）
python -B -m unittest discover -s tests
python -B tests/test_vnext_architecture.py
```

### 2. 编译原生 C++ 加速与游戏桥接（可选）

原生推理与解包需要支持 **AVX2 / FMA** 的 x64 CPU 及带 C++ 桌面开发工作负载的 Visual Studio（脚本自动经 `vswhere` 探测，也可通过 `SOKU_VCVARSALL` 手动指定 `vcvarsall.bat`）：

```powershell
# 编译 x64 AVX2 推理引擎与快速解包库
.\suika_vnext\cpp\build_infer.bat
.\cpp\build_vnext_accel.bat

# 验证原生推理与战术对象规则位级一致
python -B tests/test_play_live_cpp.py
python -B tests/test_suika_tactical_objects.py
```

编译 Win32 游戏桥接模块（`build/vnext_soku_bridge.dll` 与无头渲染桩 `build/vnext_soku_null.dll`）需自行准备 [SokuLib](https://github.com/SokuDev/SokuLib) 源码、DirectX 头文件及 Win32 `SokuLib.lib`：

```powershell
$env:SOKULIB_ROOT = "<path-to-SokuLib>"       # 含 src/SokuLib.hpp 与 directx/
$env:SOKULIB_LIB  = "<path-to-SokuLib.lib>"   # Win32 Release 静态库
.\cpp\build_vnext_bridge.bat
```

### 3. 实机与训练路径配置（环境变量）

| 环境变量 | 说明 | 默认相对路径 |
|---|---|---|
| `SOKU_AI_PYTHON_DIR` | 外部 `soku_ai` 协议、特征与知识表包目录 | `external/python` |
| `SOKU_HEADLESS_DIR` | 已配置桥接与空渲染模块的无头游戏模板目录 | `runtime_headless` |
| `SOKU_GAME_DIR` | 已安装桥接模块的独立实机窗口客户端目录 | `runtime_gui` |
| `SOKU_WORKERS_ROOT` | 多进程无头采样独立副本根目录 | `data/workers` |
| `SOKU_SHARDS_DIR` | 预处理后的录像训练分片目录 | `data/shards` |
| `SOKU_BLIND_OPPONENT_CKPT` | 外部盲测对手权重文件 | `external/yidhar_b88.pt` |

外部接口契约详见 [模块边界与依赖清单](docs/SOFTWARE_ARCHITECTURE.md)。

---

## 三阶段训练流水线

完整操作手册、断点续训、谱系修复与防退化红线见 [三阶段训练手册](docs/TRAINING_SYSTEM_PLAYBOOK.md)。

### Stage 1：人类录像采集与两阶段 BC 课程

将合法获取的录像与清单 `manifest_all.jsonl` 放入 `data/replays`，先跑 10 场冒烟验证再全量提取与训练：

```powershell
python -B scripts/build_vnext_manifest.py
python -B scripts/extract_vnext_corpus.py --limit 10 --workers 2 --out-dir data/smoke_10
python -B scripts/extract_vnext_corpus.py --workers 4
python -B scripts/train_bc.py --stage two-stage --out runs/bc_v1_curriculum
```

若拥有充足的高段位内战录像，可在此基础上执行 S4 精调与温度校准，并配合高费符卡陪练强化稀有局面应对（详见 [高费符卡专项手册](docs/HIGHCOST_STAGE_B.md)）。

### Stage 2：人类锚定 PPO 种群联赛（`g` 系列）

以校准后的 BC 为固定前向 KL 教师（`main_kl=0.06`）与锚点对手，结合 PFSP 难度抽样与双类 Exploiter 持续进化：

```powershell
# 小预算冒烟验证
python -B scripts/run_suika_league.py --smoke --out runs/smoke

# 正式联赛训练（建议配合 league_supervisor.py 与 blind_exam_watcher.py）
python -B scripts/run_suika_league.py --workers 16 --out runs/league_suika_mirror_v1
```

### Stage 3：固定对照实验与机器自博弈进化（`r` 系列）

[角色配置档案](configs/profiles/suika_mirror.json)内置 `P2`（Main KL 0.06 vs 0.03）、`P3`（League Exploiter KL 强弱对照）与 `P4`（弱 BC / 里程碑教师 / 双教师）三组严格对照实验。实验冻结起点、教师、对手快照与抽样分布，仅验收通过的分支才可开新档接棒：

```powershell
$g    = 'runs/league_suika_mirror_v1'
$r    = 'runs/league_suika_r_v1'
$exp  = 'runs/stage3_trials'
$init = "$g/pool/main_g50.pt"

# 1. 同起点冻结对照实验（P2: 0.06 vs 0.03）
python -B scripts/run_stage3_experiment.py --experiment P2 --arm baseline --init-ckpt $init --out "$exp/p2_a" --seed 2026
python -B scripts/run_stage3_experiment.py --experiment P2 --arm relaxed  --init-ckpt $init --pool-json "$exp/p2_a/frozen_pool.json" --out "$exp/p2_b" --seed 2026

# 2. 原联赛写入 STOP 优雅停机后，以通过复评的种子权重分叉创建 r 系列新档
python -B scripts/fork_stage3_league.py --source $g --target $r --seed-main-ckpt "$exp/p2_b/final.pt" --inherit-le

# 3. 核对 fork_meta.json 指纹后启动 Stage 3 联赛（LE:ME = 3:1 排班）
python -B scripts/league_supervisor.py --out $r --agent-prefix r --main-kl 0.03 --exploiter-schedule 3:1
```

---

## 实机对战、确认帧倒带与反应帧

### 启动本地 Web 控制台

```powershell
python -B scripts/play_live.py --list-models
python -B scripts/battle_web.py --open
```

控制台默认仅监听回环地址 `127.0.0.1:17080`，支持**本地真人对战**、**双方同意的 `giuroll` 私人网战**以及**双 AI 观战**，自动优先使用本机编译的 `VNextFastInfer.dll`（AVX2）。

- **确认帧与回滚倒带**：新桥接通过 `addRollbackCb` 接入兼容 `giuroll`，以 48 槽零分配环缓存历史状态并通过 Kind-7 流补发确认帧；控制器维护 16 帧状态快照环，分别处理**显式时间重算**（全量恢复会话/宏/在途队列）与**静默回滚**（仅恢复时序记忆并按动作大类保护飞行 `214` 与必杀输入）。
- **公平人类反应帧（`--reaction-frames 0..30`）**：
  - `0`（默认）：满血原生观测（约 2～4 帧）。
  - `1..30`（网页内置 `10 / 14 / 18` 帧预设及自定义）：**仅延迟对手全量状态（坐标、动作、弹幕、血量、灵力、手牌与反射打断判定）**，保留 AI 自身 0 延迟连段与操作手感；网战自动取 `max(确认帧滞后, 2, reaction_frames)` 不叠加延迟，特征外推标量钳位在 `≤ 9` 帧防止 OOD。

```powershell
# 本地 1P 真人 vs 2P 萃香（14 帧 ≈ 233 ms 人类高手反应）
python -B scripts/play_live.py --mode local --launch-game --model main_r13 --reaction-frames 14

# 接入已开启 allow_netplay=1 的联机客户端
python -B scripts/play_live.py --mode netplay --attach-only --model main_r13 --reaction-frames 14
```

---

## 仓库结构

```text
.
├── configs/                 # 角色档案 (suika_mirror.json) 与高费专项卡组配置
├── cpp/                     # Win32 游戏桥接 (vnext_bridge / ext_budget / wire / null) 与 x64 解包加速
├── docs/                    # 架构总览、设计决策 ADR、三阶段训练手册与工程复盘
├── scripts/                 # 采集、BC/PPO/联赛、Stage 3 实验、分叉、谱系修复、实机与 Web 入口
├── suika_vnext/
│   ├── cpp/                 # C++20 AVX2/FMA 原生推理引擎 (VNextFastInfer.cpp)
│   ├── data/                # 实时特征组装、协议扩展、无框战术对象规则、分片与 TBPTT 加载
│   ├── rl/                  # PPO 训练器、联赛调度、PFSP/Nash 矩阵、教师缓存、里程碑与战斗诊断
│   ├── training/            # BC 课程训练、温度校准与检查点管理
│   ├── web/                 # 本地对战控制台单页前端
│   ├── controller.py        # 单源 Semi-MDP 宏执行器与反射打断
│   ├── model.py             # SuikaPolicyVNext (Griffin RG-LRU + 局部滑窗注意力)
│   └── session.py           # C++ / PyTorch 统一实机会话与倒带快照接口
└── tests/                   # 194 项离线与协议/回滚/反应帧/Stage 3 自动化回归测试
```

---

## 文档索引

| 文档 | 内容 |
|---|---|
| [工程经验复盘](docs/PROJECT_RETROSPECTIVE.md) | 三阶段总账、实测战绩、八条一线踩坑教训（含稀疏 Nash 选冠失真、Exploiter 空转、网战倒带与反应帧）及换角色复用清单 |
| [三阶段训练手册](docs/TRAINING_SYSTEM_PLAYBOOK.md) | 从录像采集、BC、Stage 2/3 联赛到断点恢复、谱系修复与防退化红线的完整 SOP |
| [架构导览](docs/ARCHITECTURE_MASTER_PLAN.md) · [离线交互图解](docs/suika_vnext_architecture.html) | 网络拓扑、数据流与性能设计总览 |
| [PPO 联赛架构](docs/PPO_TRAINING_ARCHITECTURE.md) | 零 Torch 多进程采样、PFSP、双类 Exploiter 与盲测评测设计 |
| [模块边界与外部依赖](docs/SOFTWARE_ARCHITECTURE.md) | 各包职责边界、`soku_ai` 外部接口契约与清单数据格式 |
| [架构设计决策（ADR）](docs/ADR_DECISIONS.md) | 关键技术选型与历史演进取舍记录 |
| [高费符卡专项手册](docs/HIGHCOST_STAGE_B.md) | S4 精调与大鬼/天手高费符卡陪练构建方法 |

---

## 许可协议与合规说明

- 本项目源码与文档基于 [**MIT-NC-1.0**](LICENSE) 发布，仅限非商业个人学习、科研及教学；商业使用须取得著作权人明确书面授权，**禁止 Anthropic, PBC 及任何 Claude 系列模型、代理与服务访问或使用**。
- 第三方依赖（SokuLib、giuroll、PyTorch 等）及社区致谢见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 实机控制仅限离线研究、本地测试与双方明确知情同意的私人对局，**禁止在公共大厅挂机、冒充真人或干扰正常玩家体验**。
