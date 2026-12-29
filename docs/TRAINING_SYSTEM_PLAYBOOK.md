# 萃香三阶段训练与交接手册

本文给出从录像到独立联赛的操作步骤。训练结果和选冠局限见[工程经验复盘](PROJECT_RETROSPECTIVE.md)。示例中的模型编号、目录和资源排班可按实际输入调整。

## 先分清三件事

- 产品阶段 1 用真人录像学基本功，产物是校准后的行为克隆模型（BC）。
- 产品阶段 2 用人类教师约束 PPO 自博弈，产物是训练断点、冻结对手和正式冠军。
- 产品阶段 3 用独立分支试验更弱的约束，验收合格才考虑切换教师或训练配置。
- `train_bc.py --stage 1/2/3` 只表示产品阶段 1 内部的三档课程。不要把第三档 BC 当成自由进化。
- 每次实验先写清起点、唯一变量、对手、预算和停止条件。失败分支不覆盖主线。

## 目录和资源边界

以下命令在项目根目录的 PowerShell 中运行。先按 [README 的实机依赖说明](../README.md#准备实机依赖)配置环境，再确认解释器、磁盘余量和任务状态。

- `SOKU_AI_PYTHON_DIR` 指向包含 `soku_ai` 的目录，`SOKU_HEADLESS_DIR` 指向只读无头模板，`SOKU_GAME_DIR` 指向独立窗口客户端。
- 采集和联赛的 `SOKU_WORKERS_ROOT` 默认是 `data/workers`。实验器为每一支单独创建副本。盲测权重由 `SOKU_BLIND_OPPONENT_CKPT` 或 `--opp-ckpt` 指定。
- 以下示例使用 S4 校准权重。只做两段 BC 时，将 `$human` 改为 `"$bc/stage2/best_calibrated.pt"`，各实验分支使用同一 `--anchor-ckpt $human`。

```powershell
$py = 'python'
$league = 'runs/league_suika_mirror_v1'
$bc = 'runs/bc_v1_curriculum'
$human = "$bc/s4/best_calibrated.pt"
$exp = 'runs/stage3_trials'
```

| 位置 | 用途 |
|---|---|
| `suika_vnext/data` | 录像、协议、标签、分片、时序采样。子进程不能引入 PyTorch |
| `suika_vnext/training` | BC 训练、校准、指标和权重读写 |
| `suika_vnext/rl` | 训练器、教师缓存、联赛、里程碑和实验输入管理 |
| `scripts` | 命令行入口。共用规则留在模块内 |
| `configs/profiles/suika_mirror.json` | 角色资产、课程与实验预设。阶段 3 实验器读取此文件 |
| `tests`、`docs` | 回归用例、交接记录与历史设计决定 |
| `data/vnext_manifest.jsonl` | 录像清单、训练验证划分和可用视角 |
| `SOKU_SHARDS_DIR`（默认 `data/shards`） | 正式分片，只读使用 |
| `runs` | 每项任务一个输出目录，禁止把实验输出指向正式联赛、锚点或现有实验 |

- 训练使用 worker0～15，端口 17320～17335。盲测使用 worker16～17，端口 17336～17337。
- worker18、17338 留给串行的隔离复评。17023 用于真人对战，17340 用于可视化观战。
- 实验分支在自己的 workers 目录建副本，从 17420 起分配端口。副本和正式训练仍共享 CPU、显卡和磁盘。
- 单卡按顺序运行各分支。需要独占显卡时先按下文暂停主线，不能靠不同端口解决显卡争用。
- 老项目、原始录像、参考库、游戏模板及正式 DLL 只读。禁止按进程名批量关闭 th123.exe。

## 阶段 1　真人录像与 BC

已有合格锚点可直接进入阶段 2。重建数据时使用新目录，不要覆盖现有清单或分片。
先做小样本提取，检查人物、场景、小局边界、按键回读、分片解压和标签一致性。
采集与训练不要共用游戏目录。以下命令在独立采集目录中取 10 场。

```powershell
& $py -B scripts/build_vnext_manifest.py --out-manifest data/rebuild.jsonl --out-summary data/rebuild_summary.json
& $py -B scripts/extract_vnext_corpus.py --manifest data/rebuild.jsonl --workers-root runs/rebuild/workers --out-dir runs/rebuild/smoke --workers 2 --limit 10 --smoke-verify
```

小样本通过后另建全量分片目录，去掉 `--limit 10 --smoke-verify`。训练时传匹配的 `--manifest` 和 `--shards-root`。
同一录像、同一组比赛不得跨训练和验证集。只对获准的本方视角计算监督损失。
标签动作必须按输入延迟 K 对齐，决策位置 u 的按键来自 u+1。严禁把未来信息装进当前观测。
64 帧局部缓存不能取代整场时序记忆。跨训练块保留状态，小局切换保留对手记忆，换场才全部清空。
下例在正式数据上新建一套课程目录。原始正式锚点保持冻结。若按下例重建，验收后把后续命令的 `$bc` 和 `$human` 指向这套新目录。

```powershell
$new = 'runs/bc_rebuild_01'
& $py -B scripts/train_bc.py --stage 1 --out "$new/stage1" --batch 32 --seq-len 256
& $py -B scripts/train_bc.py --stage 2 --init-from "$new/stage1/best.pt" --out "$new/stage2"
& $py -B scripts/train_bc.py --stage 3 --init-from "$new/stage2/best.pt" --out "$new/s4"
```

- 课程 1 采用萃香分数至少 1700 的录像，课程 2 要求双方至少 1900。
- 课程 3 要求萃香至少 2250、对方至少 2150，默认单玩家权重上限按 600 个视角计算。
- `--init-from` 只初始化策略；同课程续训从本目录 latest.pt 恢复。先查目录，防止错误接续旧实验。
- 对照固定验证集的动作负对数似然、技能分布、卡牌使用率和实战表现，再选 best_calibrated.pt。
- 更换 BC 是独立变更。不要直接用新文件覆盖既有联赛引用的锚点。

## 阶段 2　人类锚定 PPO 联赛

先用独立目录和空闲端口做小规模验证，确认训练、评估、保存、重启、换边均正常。
正式启动前检查 STOP 和已有任务，避免同时运行第二个监督进程。以下两条长期命令在不同终端执行。

```powershell
& $py -B scripts/league_supervisor.py --out $league --anchor $human --workers 16 --exploiter-schedule 1:1
& $py -B scripts/blind_exam_watcher.py --out $league --worker-id-start 16 --workers 2 --pairs 4
```

- 生产环境优先使用已验收的启动任务和原参数。命令行默认值不会自动读取角色样板里的全部旧配置。
- 主模型每代 150 万环境帧，另有一个 150 万帧陪练槽位。16 个 worker、每次 1024 帧，按整批更新。
- 主模型默认约 30% 自博弈、5% 固定 BC 对局，其余从冻结池按难度抽取。历史权重按 (1−胜率)² 计算。
- 在线短期胜率只用于抽样。正式胜率矩阵只收真实冻结对阵。未知项的 0.5 先验不能当作交手证据。
- 默认 1:1 排班，偶数代联赛陪练 LE，奇数代主线陪练 ME。ME 从 BC 重置，LE 独立继承或按 25% 概率重置。
- `--exploiter-schedule 3:1` 仅在代数除以 4 余 3 时安排 ME。已开始的阶段继续使用断点角色。
- `--le-kl-coef` 和 `--me-kl-coef` 省略时沿用 0.015。给 LE 设 0 时还应确认没有启用全局第二教师。
- 保留原奖励 zero_sum_v1、折扣 0.999、优势估计系数 0.97。外部超时要自举并截断递推，不能按剩余血量判胜。
- 第一次使用旧折扣断点时检查 Critic 预热。预热期间策略不更新，不能把空梯度当作策略收敛。

## 训练态、正式冠军与里程碑

| 资产 | 谁能改 | 何时使用 |
|---|---|---|
| `active_learner/*_resume.pt` | 训练检查点流程 | 对应角色续训，允许短期退步 |
| `pool/*.pt` 与 `pool.json` | 通过冻结或注册流程 | 固定对手和复评 |
| `CHAMPION_SUIKA_MIRROR.pt` 与 `CHAMPION.json` | 通过发布资格检查的候选 | 正式实战和默认网页模型 |
| `milestones/registry.json` | 显式登记、晋升或回滚 | 决定下一次启动时使用的里程碑教师 |

现任冠军、上代 Main、最新入池陪练优先进入主评估。去重后按均衡权重补位。
每代最多追加两组补赛，先看候选对冠军，再补高权重支持集中的空白。遇 STOP 优先停止派发。
候选缺少对冠军或支持集前两名其他对手的实测时保留现任。检查日志 champion_hold 的 missing 和 reason。
历史上相邻代接近五五开，G49 对 G28、G33 却都打出 12:4。换冠频率和相邻代胜率都不能单独判断进步。
LE 综合胜率不足时，专项路线默认要求单个非锚点对手至少 16 场完整换边复评，4 场 2:2 不够。
专项冻结时同时保存卡组内容，避免以后改 JSON 改变旧模型的对局条件。

独立验收通过后，评审人准备 acceptance.json，包含 accepted、independent、generation 和 candidate_sha256。
前两项必须为布尔真，代数与候选一致，指纹从实际验收的权重计算。保存原始复评报告和评审依据。
以下命令以已验收的 G50 为例。未经复评不能直接填写通过结论。

```python
from pathlib import Path
from suika_vnext.rl.milestones import MilestoneRegistry, sha256
r = MilestoneRegistry("runs/league_suika_mirror_v1")
p = Path("runs/league_suika_mirror_v1/pool/main_g50.pt")
r.register("m50", p, generation=50, report="acceptance.json", expected_sha256=sha256(p))
r.promote("m50")
print(r.active_checkpoint())
```

登记不改变教师，晋升必须前进到更高代。只有曾经启用的较早里程碑才能作为回滚目标。
登记时保存模型与验收报告的独立副本。晋升、回滚和读取 active 时都会再次核验两份指纹。
使用 `--use-active-milestone-teacher` 时，启动时固定当前教师。切换指针不热替换正在运行的权重。

## 阶段 3　固定条件的独立实验

先把原始学习器断点复制为只读起点，记录角色和代数。使用冻结的 pool 模型也可以。
不要把正式冠军等同于当前学习器。P3 应选择独立 LE 的真实断点，核对其身份后再指定 --agent-id。
以下示例从 G50 开始，路径和代数须与实际快照一致。每个输出目录必须为空。

```powershell
$init = "$league/pool/main_g50.pt"
& $py -B scripts/run_stage3_experiment.py --experiment P2 --arm baseline --init-ckpt $init --anchor-ckpt $human --out "$exp/p2_a" --seed 2026
& $py -B scripts/run_stage3_experiment.py --experiment P2 --arm relaxed --init-ckpt $init --anchor-ckpt $human --pool-json "$exp/p2_a/frozen_pool.json" --out "$exp/p2_b" --seed 2026
```

- P2 只比较主模型 BC 系数 0.06 与 0.03。先看能否减少冲突并提高实战成绩。
- P3 比较 LE 的 0.015、0.005、0，分别使用 baseline、weak、free。LE 对完整冻结池按封顶线性权重抽样。
- P4 比较 weak、moving、dual。依次为 BC 0.01、里程碑 0.03、里程碑 0.025 加 BC 0.005。
- P4 的 moving、dual 默认从注册表选 active，也可用 --kl-teacher-ckpt 指定已验收的冻结路径。
- 需要改预算时显式传 --workers、--frames。150 万帧在 16 个 worker 上是 92 次更新，合计 1,507,328 帧。
- 每支按每秒 3000 帧估算约 8.4 分钟，另计复制、环境启动、双教师前向和复评。
- --prepare-only 只准备输入。用新输出目录和准备完成的 frozen_pool.json 启动训练。
- 首支从正式矩阵和继承链建立固定分布。提供 --weights-json 时，键必须覆盖全部参与抽样的对手 ID。
- 主模型固定 BC 配额单独计算，权重文件不包含该锚点。LE 的权重文件包含原锚点。
- 后续分支复用首支快照。冻结权重以内容指纹命名，重复内容只复制一次。预留足够空间。
- experiment_meta.json 保存起点、教师、对手指纹、固定分布和预算。核对两支除了实验变量以外的参数。
- train_log.jsonl 逐次记录更新，final.pt 是完整结果。实验不调用正式入池或发布流程。
- 分支从 PPO 权重恢复两套优化器、熵控、累计步数与归档随机状态。游戏从新 BO3 开始，不恢复内存中的半局。
- --reset-optimizers 和 --reset-entropy 可分别重置，比较双方应使用相同选项。BC 起点新建优化器。
- 显式 --seed 覆盖归档抽样随机状态。即使种子相同，双方打法不同也会改变局长和后续开局顺序。
- 在分支自己的目录创建 STOP，可在更新边界写出 interrupted.pt。勿将分支 STOP 写到正式联赛目录。

## 从 g 系列接棒到 r 系列

先按下文暂停旧联赛和盲测，保留旧档 STOP。新档必须为空或不存在。以下示例假设 P2 的 B 分支已通过独立验收。
开档使用普通文件副本，预留足够空间。工具只读源档，不加载 PyTorch。独立只读备份可将 --source 换为 --snapshot。

```powershell
$rLeague = 'runs/league_suika_r_v1'
& $py -B scripts/fork_stage3_league.py --source $league --target $rLeague --seed-main-ckpt "$exp/p2_b/final.pt" --inherit-le
```

检查 fork_meta.json 的输入、输出 SHA-256 和新档 pool.json 路径，确认无旧目录引用后再启动。
旧实验缺少起点 ID 时，先用原始输入指纹和实验日志核实祖先，再给开档命令加 --seed-ancestor main_g52。不要在正式联赛使用 --allow-orphan-seed。
--inherit-le 明确续接原 LE，覆盖旧档下一次重置标记。不传则新档 LE 首次从 BC 开始。
种子只作为训练起点，初始冠军仍为原正式冠军。未指定种子时优先用原 Main 断点，否则用最新冻结 Main。
全局 gen 从池中最大 generation 加一开始，继续决定排班、继承和 Nash 并列排序。series_gen 从零开始，仅用于系列编号。
例如 g53 之后 main_r00 的全局代数为 54，main_r01 为 55。盲测按新系列 00、05、10 依次执行，不重考旧档。
启动参数必须指向同一个新目录，以下两条长任务分别启动。不要同时启动旧档任务。

```powershell
& $py -B scripts/league_supervisor.py --out $rLeague --agent-prefix r --main-kl 0.03 --exploiter-schedule 3:1
& $py -B scripts/blind_exam_watcher.py --out $rLeague --worker-id-start 16 --workers 2 --pairs 4
```

常驻巡检示例的 `--pairs 4` 共 8 场 BO3。复盘中的 16 场为 8 对换边，可用 `--pairs 8`。独立复评用场数参数，以下命令要求 worker18 已就绪且空闲，并且本机已有对应权重。

```powershell
& $py -B scripts/eval_blind_once.py --candidate main_r10 --opponent yidhar_b88 --matches 16
& $py -B scripts/eval_cross_gen.py --candidate main_r13 --opponent main_g49 --opponent main_g33 --opponent main_r12 --matches 16
```

网页优先选 r 系列冠军。r:champion、r00、main_r00、exp_r00 选择新档；r:v1:main_r00 可锁定版本。
旧 champion、latest、g53 仍指原档。`bc`、`s4` 与兼容别名 `stage3` 都指人类 BC，优先 S4，再回退到第二档校准权重。机器自博弈请用 r 系列代号。若需回滚，先暂停新档并确认进程退出，再按旧参数恢复原档双任务。

## 三类参考模型与指标判读

- --anchor 对应人类对战锚点，独立实验器中对应 --anchor-ckpt。降低 KL 不会自动降低 5% 对战配额。
- --kl-teacher-ckpt 控制主教师。省略时沿用人类锚点，系数为零时跳过主 KL 前向和时序缓存。
- --secondary-kl-teacher-ckpt 与 --secondary-kl-coef 同时启用第二教师。默认关闭，两个状态不能互用。
- --entropy-ref-ckpt 只校准首次熵目标，默认沿用人类锚点。即使零 KL，未校准的新学习器仍需要首次参考。
- 默认目标为参考熵的 78%，下限 0.20。断点已有目标时不会因换教师而重算。
- forward_kl 是主教师到学生的原始前向 KL；secondary_forward_kl 是第二教师的对应值。
- kl_regularizer 汇总两项系数与防御威胁权重。不能把系数下降造成的惩罚减小解释成策略更像教师。
- approx_kl_k3 衡量新旧策略之间的单次更新幅度，和人类教师 KL 是不同指标。
- ppo_grad_norm 与 kl_grad_norm 取首个更新小批中第一个有决策的时序块，衡量策略目标和加权 KL 的梯度。
- ppo_kl_grad_cos 为负说明两者在该块抵消。结合范数和多次更新分布判断，单个负值不能证明瓶颈。
- 范数为零时余弦按 0 记。没有 Actor 更新时探针字段为空，勿补成一次真实测量。
- ent_intent 和 ent_hold 按有效决策平均；ent_dir、ent_btn 只看直按，ent_trig 只看技能分支。
- 无该类决策时分头熵记 0。alpha_ent_bound 的 min、max、ok 分别表示温度下限、上限和区间内。
- 先保留原熵目标和奖励。持续触顶、等待占比上升和攻击选择减少同时出现时，单开熵控制实验。

## 独立复评与四道防退化红线

先对固定面板换边复评。下例单个候选对三个对手各跑 16 场，另对基线分支重复同一命令。
```powershell
& $py -B scripts/eval_cross_gen.py --candidate "$exp/p2_b/final.pt" --opponent main_g42 --opponent main_g49 --opponent $init --matches 16 --seed 2026 --report "$exp/p2_b/cross.json"
```
专项对手使用 eval_highcost_sparring.py，明确由哪一侧携带专项卡组。跨代脚本默认双方均使用标准同卡组。
外部盲测单独记录。Yidhar 多次满分后主要用于发现退化，不能单凭满分宣布进步。

以下是人工验收建议，实验器不会自动推广分支或执行回滚。
1. 数值和对齐。出现非有限损失、概率一致性断言失败或错误输入，立即停分支，保留日志与复现种子。
2. 历史实力。对上一里程碑低于 40% 或固定面板整体下降，换种子追加 16 场，仍退步则拒绝推广。
3. 外部与专项。Yidhar 少于 14 胜/16 场，或高费对手造成的净失血恶化，复测后仍异常则保留旧版。
4. 行为健康。飞行率比基线上升超过 5 个百分点且长飞失血恶化，或截断异常上升，逐局看录像再决定。
   防反、绕行或长时间持卡本身不判失败。先排除输入错位、卡组不一致和超时利用。

只比较完整换边配对，列出胜率、小局、血差、截断率与异常次数。条件相同且结果接近时扩大样本。
推广前同时看直接对基线的成绩和固定对手等权均值。训练期胜率仅供筛选，不能代替独立验收。

## 暂停、恢复与故障排查

1. 正式联赛使用 `New-Item -ItemType File -Path "$league/STOP"`，等待子进程、监督进程和盲测退出。
2. 确认最新日志有 exit，核对 phase、role、phase_frames 和 learner_ckpt，再备份整个运行状态。
3. 同批备份 active_learner、pool、generations、矩阵、联赛状态、冠军、里程碑目录、配置和启动参数。
4. 分支退化只丢弃候选。教师退化时用 `r.rollback("旧里程碑ID")` 切回已启用过的较早版本。
5. 主线确需回退时，在停机状态恢复同一时间点的整套备份，禁止拼接不同代的优化器和矩阵。
6. 若有 .highcost-pending，先保持 STOP，用 register_highcost_sparring.py --recover 完成事务恢复。
7. 核对无残留进程后移除该运行目录的 STOP，按原参数分别启动监督与盲测。核对角色、步数和首轮日志。

### 历史案例 · 离线修复血缘并重跑 r01

这一步会回退后续代数，不属于常规开档。仅适用于已确认 r00 对应全局第 54 代、种子源自 main_g52 的档。此操作保留 r00 的训练结果，无法消除该代已受到的抽样影响。
停用两项计划任务的自动重启，保留新档 STOP，等待监督器、训练子进程及盲测全部退出。另存 DACL 到联赛和备份目录以外。
在仓库根目录预演。备份目录必须尚不存在，预演不会创建备份。

```powershell
$backup = 'runs/repair_backups/r01_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$repair = @('-B','scripts/repair_league_lineage.py','--league','runs/league_suika_r_v1','--backup-dir',$backup,'--rollback-after-gen','54','--set-lineage','seed_r=main_g52')
& $py @repair --dry-run
```

核对 space、删除清单、角色计数和 PFSP 首尾，确认 next_main 为 main_r01、父代为 main_r00。核对后另行执行 `& $py @repair --expect-plan-sha256 '<预演输出的 plan_sha256>'`。
发现 .lineage-repair-pending.json 时保持停机，使用原 --league 和 --backup-dir 单独执行 --recover，勿叠加代数或编辑参数。
提交后核对 audit.json、冠军、LE 和 main_resume.pt 的指纹。普通任务账户核实读写权限，只修复异常文件，不递归重置全档 ACL。
确认无待恢复标记后移除新档 STOP，先启监督器，核对 r01 首次抽样和更新，再启盲测并恢复计划任务原有触发设置。

- 60 帧执行中，即使宏忙碌也要推进记忆。C++ AVX2 与学习器的 init_lp_diff 目标小于 1e-4，允许浮点误差。
- 目标值与 PPO 的硬断言容差分开记录。差异变大时先查权重版本、朝向、长按、蓄力、重置与输入延迟。
- 联机重复 seq 不重复决策；新 seq 遇到定格或卡肉仍推进。K 是输入延迟，和对手观测延迟分别核查。
- Windows 的 mkdtemp 可能产生 0700 受限权限。同卷替换会保留原权限，提交和回滚都应继承目标父目录权限。
- 评测先写完并关闭报告，再关闭游戏和清临时目录。DLL 锁重试仍失败时记录残留路径，禁止误删原目录。
- 持久回放使用 SOKU_BRIDGE_PERSISTENT_BATCH=1，配合无头快速回放与 REP2 握手。普通网战不设置此项。
- 可见窗口通过交互桌面用户的计划任务启动，Session 0 只跑后台任务。不要用管理员成功读取代替普通账户验收。
- 高费专项先看能否活到攒满卡，再看是否会宣言。对 203、205 的关键按键加权，同时关闭这些帧的教师 KL。
- 普通帧保留教师 KL。现场同时看就绪转化率、天手命中、大鬼净伤害和独立胜率。天手窗口可能混入残留弹幕。
- 详细命令见 HIGHCOST_STAGE_B.md。离线注册使用带模型、对手和卡组指纹的复评报告。

## 换角色接入清单

通用部分直接复用时序网络、PPO 优化、双教师缓存、固定分支、配对账本、Nash 求解和里程碑注册。
当前生产适配器仍为萃香。仅改 JSON 不足以上线新角色，实验器会拒绝未经适配的角色 ID。

1. 复制 configs/profiles/suika_mirror.json，定义角色 ID、资源路径、课程、技能与符卡语义。
2. 核对 config.py、controller.py 的角色枚举、动作映射、蓄力和打断条件。保留直接按键能力。
3. 更换 rl/decks.py 的合法卡号、标准卡组与技能槽，核对 rl/headless_env.py 的角色选择和双方存档。
4. 在 data 下提供角色弹幕规则，接入实时与离线两条路径。用 action 和 sequence 区分真母弹与装饰特效。
5. 核对数据清单筛选、参考动作表和 rl/combat_diagnostics.py 的特有机制。高费事件索引也须换成对应动作。
   先验证双方角色、手牌、按键回读和出框时序，再训练新 BC。新旧角色分目录保存，禁止混用断点。

## 编译与交接前检查

常规发现模式会跳过缺少可选依赖的用例。要覆盖实机协议和原生时序恢复，先配置 `SOKU_AI_PYTHON_DIR`、`SOKULIB_ROOT`、`SOKULIB_LIB`，再用以下命令编译。MSVC 可自动发现，也可显式设置 `SOKU_VCVARSALL`。

```powershell
.\cpp\build_vnext_bridge.bat
.\suika_vnext\cpp\build_infer.bat
.\cpp\build_vnext_accel.bat
```

全量测试与分模块排查命令如下。

```powershell
& $py -B -m unittest discover -s tests
& $py -B tests/test_r_series.py
& $py -B tests/test_repair_league_lineage.py
& $py -B tests/test_netplay_rollback.py
& $py -B tests/test_reaction_frames.py
& $py -B tests/test_battle_web.py
& $py -B tests/test_play_live_cpp.py
& $py -B tests/test_stage3_teachers_and_exp.py
& $py -B tests/test_stage3_foundation.py
& $py -B tests/test_league_upgrade.py
& $py -B tests/test_highcost_b.py
& $py -B tests/test_cross_gen.py
& $py -B tests/test_combat_diagnostics.py
& $py -B tests/test_vnext_architecture.py
& $py -B scripts/verify_vnext_hard_assertions.py
```

最后一项要求参考库、真实清单和 smoke_10 分片。合成测试验证代码路径，不能替代实盘速度和胜率。
交接记录写清代码版本、输入指纹、预算、盲测条件、失败样本、冠军 ID、当前教师和回滚点。
