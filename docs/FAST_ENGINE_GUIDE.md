# 2,400 FPS 原生无渲染高速引擎与构建指南

本文档介绍如何在**不修改磁盘上的 `th123.exe` 本体**的前提下，通过运行时内存 Hook + 纯 C++ AVX2 共享内存架构，将原生《东方非想天则》推进到 **2,000–2,400 FPS（~40× 实时）** 进行多进程在线 PPO / 联赛训练。

---

## 一、核心加速原理（四层解耦）

| 模块 | 源码位置 | 位数 | 核心职责 | 性能指标 |
| :--- | :--- | :---: | :--- | :--- |
| **`SokuFastTrain.dll`** | `fast_engine/cpp/SokuFastTrain/SokuFastTrain.cpp` | Win32 (x86) | 运行时 Hook 游戏渲染与帧率锁（跳过 D3D9 画面提交与 60fps Sleep）、支持多实例隔离、提供帧级锁步（Lockstep）与快速重开 | 单窗最高 **315 FPS** |
| **Bridge DLLs (`PpoControl` / `OpponentControl`)** | `bridge/` | Win32 (x86) | 将 `th123` 战斗内存映射为低延迟共享内存，并接收双边（1P/2P）精准按键注入 | 零磁盘 I/O |
| **`SokuFastObs.dll`** | `fast_engine/cpp/SokuFastObs/SokuFastObs.cpp` | x64 | 直接从共享内存读取游戏帧，纯 C++ 完成特征归一化、相对坐标变换与 93 维动作掩码构建 | **0.013 ms / 帧** |
| **`SokuFastInfer.dll`** | `fast_engine/cpp/SokuFastInfer/SokuFastInfer.cpp` | x64 (AVX2) | 纯 C++ AVX2 实现 TCN-128 + FiLM 前向推理；多 Worker 进程共享同一份 12 MB L3 缓存权重 | **0.40 ms / 决策** |

### 为什么不直接用 Python + PyTorch 多进程采样？
早期纯 Python 多进程架构在 10 窗口下，80%+ 的 CPU 时间消耗在 Python 对象解包、特征拼接与 PyTorch 小 Batch（Batch=1）Kernel 调度上，GPU 占用极低。
将 **Obs + Infer 全部下沉为 C++ DLL（Worker 进程完全不 import PyTorch！）** 后，主进程独占 GPU（ROCm / CUDA BF16）只负责大 Batch PPO 反向传播更新，整体采样吞吐提升一个数量级。

---

## 二、编译环境与构建步骤

### 前置依赖（Windows 10/11）
1. **Visual Studio 2022**（安装“使用 C++ 的桌面开发”工作负载，含 `x86` 与 `x64` MSVC 工具链）
2. **CMake 3.20+**
3. **SokuLib**（仅编译 `SokuFastTrain.dll` 与 `bridge/` 需要）：从 [SokuDev/SokuLib](https://github.com/SokuDev/SokuLib) 克隆至本地目录，并设置环境变量 `SOKULIB_DIR`（或在 `CMakeLists.txt` 中指向你的 `SokuLib` 路径）
4. **Python 3.10+** 与 PyTorch（支持 NVIDIA CUDA 或 AMD ROCm）

### 1. 编译 `SokuFastObs.dll`（x64）
打开 **x64 Native Tools Command Prompt for VS 2022**，在仓库根目录执行：
```bat
cd fast_engine\cpp\SokuFastObs
build_obs.bat
```
将输出 `fast_engine\SokuFastObs.dll`。

### 2. 编译 `SokuFastInfer.dll`（x64 AVX2）
在同一个 x64 Developer Command Prompt 中执行：
```bat
cd fast_engine\cpp\SokuFastInfer
build_infer.bat
```
将输出 `fast_engine\SokuFastInfer.dll`。

### 3. 编译 `SokuFastTrain.dll`（Win32 / x86）
```bat
cd fast_engine\cpp\SokuFastTrain
cmake -B build-win32 -A Win32 -DSOKULIB_DIR=C:\path\to\SokuLib
cmake --build build-win32 --config Release
```
将生成的 `SokuFastTrain.dll` 与 `mod.json` 放入你的训练专用游戏副本（请勿放在日常游玩的客户端目录中，避免影响正常游玩）。

### 4. 编译帧桥接 DLL（`bridge/`，Win32 / x86）
参考 `bridge/CMakeLists.txt` 与 `bridge/build.bat` 编译 `SokuDataBridge` / `PpoControl` / `OpponentControl` 模块。

---

## 三、环境变量与路径配置（便携运行）

开源版已将本地绝对路径改为可配置的环境变量（同时保留合理默认值，相对路径优先指向仓库内的 `checkpoints/` 与 `fast_engine/`）：

| 环境变量 | 说明 | 示例 |
| :--- | :--- | :--- |
| `SOKU_GAME_EXE` | 用于本地实战/观战的 `th123.exe` 路径 | `C:\Games\th123\th123.exe` |
| `SOKU_FAST_GAME_DIR` | 加载了 `SokuFastTrain.dll` 的训练专用游戏目录 | `C:\FXTZ_FAST_GAME` |
| `SOKU_GODAI_PACK_DIR` | （可选）自备离线 `th123_ai` 锁步评测脚本目录 | `C:\path\to\godai_pack` |
| `SOKU_PANEL_PORT` | Web 控制台监听端口（默认 `12380`） | `12380` |

---

## 四、运行推理控制台与训练脚本

### 1. 启动 Web 控制台（需先完成上面第 1、2 步编译 `SokuFastObs.dll` 与 `SokuFastInfer.dll`）
```bat
set SOKU_GAME_EXE=C:\path\to\th123\th123.exe
python fast_engine\soku_web_panel.py
```
打开浏览器 `http://127.0.0.1:12380`。

### 2. 启动高速 FiLM 联赛 PPO 训练（需已编译 C++ DLL 与训练游戏副本）
```bat
set SOKU_FAST_GAME_DIR=C:\FXTZ_FAST_GAME
python fast_engine\league_ppo_cpp_gpu.py --help
```

### 3. 启动单角色专项训练（以 `v4_suika` FiLM `#9` 为例）
```bat
set SOKU_FAST_GAME_DIR=C:\FXTZ_FAST_GAME
python fast_engine\train_v4_suika.py
```

---

## 五、Windows 远程/无头运行重要提示

- **DirectX 9 交互会话限制**：在 Windows 上，通过 SSH（Session 0 服务会话）直接启动 `th123.exe` 会因为缺少交互式桌面导致 D3D9 初始化失败并卡在 Frame 0。如果需要在远程 Windows 主机上无人值守跑训练，请通过 Windows 计划任务（`schtasks /Create ... /IT`）在当前登录用户的交互式桌面（Session 1）拉起训练脚本。
- **多开窗口数建议**：在 8 核 CPU（如 Ryzen 7 9800X3D）上，**8–10 个并行实例**已接近吞吐甜点（~2,395 FPS）；继续增至 15 实例总帧率基本持平，但单窗口延迟上升。
