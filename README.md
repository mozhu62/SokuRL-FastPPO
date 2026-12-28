# SokuRL-FastPPO · Suika-Griffin-v1

**[MIT-NC-1.0](LICENSE) 自定义非商业许可，禁止 Anthropic / Claude 使用。** 仅供个人学习、非商业科研及教学。商业使用须取得书面授权。请先阅读许可全文和[第三方说明](THIRD_PARTY_NOTICES.md)。

**找旧版灵梦 Keyframe-93 / FiLM？** 请切换到 [legacy-v1 分支](https://github.com/mozhu62/SokuRL-FastPPO/tree/legacy-v1)，对应提交 `fec64dd`。旧版保留当时的许可。

这里是《东方非想天则》萃香 AI 的学习版源码。你可以从录像训练行为克隆模型，再让它在固定人类策略约束下参加 PPO 联赛。第三阶段仍在研发，暂未公开。

本版不附带模型权重、游戏文件、玩家录像、编译好的运行库或外部协议包。没有游戏也能读模型、运行合成数据测试。采集录像、实机训练和对战需要另备游戏和适配器。

## 从一帧看到一场

1. **感知**　游戏每秒推进 60 帧。己方、对手、手牌和双方弹幕经独立编码，忙于执行动作时仍更新观察。
2. **记忆**　RG-LRU 保留跨小局的对手信息，带 RoPE 的局部注意力处理最近 64 帧。换小局清短期缓存，换对手清整场状态。
3. **操作**　普通输入（含飞行）、必杀和双击冲刺共用一棵带 hold 的动作树。控制器将方向、按键和持续时长还原为逐帧输入。
4. **训练**　先用两段 BC 课程学习人类录像并校准动作分布，再通过固定 BC 的 Forward KL、自适应熵和 PPO 改进策略。联赛以 PFSP 采样，用实测矩阵和对称 Nash 选择冠军。
5. **评测**　固定双方卡组、换边打完整 BO3。外部盲测单独统计。高费符卡陪练用于检查天手和大鬼的应对。

[架构导览](docs/ARCHITECTURE_MASTER_PLAN.md) · [离线图解](docs/suika_vnext_architecture.html) · [模块边界](docs/SOFTWARE_ARCHITECTURE.md) · [设计取舍](docs/ADR_DECISIONS.md)

## 先跑模型测试

建议 Windows x64、Python 3.11～3.13。请先装与本机设备匹配的 PyTorch。下面的 PowerShell 命令都在仓库根目录执行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests
python -B tests/test_vnext_architecture.py
```

无需手建输出目录。未编译推理 DLL 时只跳过依赖它的用例。未安装 PyArrow 时跳过分片读写测试。架构脚本还会检查本机是否具备实录训练与验证分片。原生推理需要支持 AVX2 和 FMA 的 x64 CPU 和带 C++ 工作负载的 Visual Studio。下列批处理自动查找 MSVC，也可将 `SOKU_VCVARSALL` 指向 `vcvarsall.bat`。

```powershell
.\suika_vnext\cpp\build_infer.bat
.\cpp\build_vnext_accel.bat
python -B tests/test_play_live_cpp.py
python -B tests/test_suika_tactical_objects.py
```

## 准备实机依赖

| 环境变量 | 用途 | 缺省位置 |
|---|---|---|
| `SOKU_AI_PYTHON_DIR` | 包含 `soku_ai` 的 Python 目录 | `external/python` |
| `SOKU_HEADLESS_DIR` | 已配置加载器、角色档案和桥接模块的无头游戏模板 | `runtime_headless` |
| `SOKU_GAME_DIR` | 已安装桥接模块的独立窗口客户端 | `runtime_gui` |
| `SOKU_WORKERS_ROOT` | 独立采样副本 | `data/workers` |
| `SOKU_SHARDS_DIR` | 录像分片 | `data/shards` |
| `SOKU_BLIND_OPPONENT_CKPT` | 自备的兼容外部盲测权重 | `external/yidhar_b88.pt` |

`soku_ai` 需提供协议、输入执行、特征和知识表接口，详见[依赖清单](docs/SOFTWARE_ARCHITECTURE.md)。它不在 requirements.txt 中。游戏桥还需自行提供 SokuLib 与 DirectX 头文件。将 `SOKULIB_ROOT` 指向含 `src` 和 `directx` 的目录，将 `SOKULIB_LIB` 指向 Win32 版 `SokuLib.lib`，运行 `.\cpp\build_vnext_bridge.bat`。窗口客户端使用 `build/vnext_soku_bridge.dll`，空渲染模块只用于无头采样。

## 第一阶段　从录像学操作

将获准使用的录像与清单 `manifest_all.jsonl` 放入 `data/replays`。清单每行一条 JSON，字段见[数据说明](docs/SOFTWARE_ARCHITECTURE.md)。先用少量录像验证采集，再批量生成分片。

```powershell
python -B scripts/build_vnext_manifest.py
python -B scripts/extract_vnext_corpus.py --limit 10 --workers 2 --out-dir data/smoke_10
python -B scripts/extract_vnext_corpus.py --workers 4
python -B scripts/train_bc.py --stage two-stage --out runs/bc_v1_curriculum
```

常规课程在 `runs/bc_v1_curriculum/stage2` 生成校准权重。若有足够的高水平内战样本，可以在此基础上做可选 S4 精调，见[高费陪练](docs/HIGHCOST_STAGE_B.md)。

## 第二阶段　固定人类锚点的 PPO 联赛

先确认无头客户端可正常启动且对应 worker 空闲。默认使用已校准的 BC，也可以显式指定 `--anchor`。先跑小预算验证，使用不同输出目录保存正式实验。

```powershell
python -B scripts/run_suika_league.py --smoke --out runs/smoke
python -B scripts/run_suika_league.py --workers 4 --out runs/league_suika_mirror_v1
```

[联赛手册](docs/PPO_TRAINING_ARCHITECTURE.md) 包含暂停、续训、评分与盲测方法。不要让采集器和训练器共用正在运行的 worker。

## 本地对战

```powershell
python -B scripts/play_live.py --list-models
python -B scripts/battle_web.py --open
```

网页默认仅监听本机 `127.0.0.1:17080`。支持本地真人对战、双方同意的私人联机和双 AI 观战。可选 `champion`、`latest`、`main_g00`、`exp_g00`、`bc`、已注册专项陪练或可信本地权重。窗口推理优先使用本机编译的 C++ AVX2 后端。

请使用独立客户端并备份卡组。禁止在公众房间挂机或冒充真人。
