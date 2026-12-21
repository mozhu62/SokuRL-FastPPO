# 灵梦非卡牌 AgentAction Universe v1

当前源码定义 **85 个控制意图，固定 ID 0–84**。本次按用户要求排除符卡；其他卡牌使用、换卡也不在此版本内。当前已装备技能的 236/214/421/623 指令仍保留。

这是非卡牌范围的协议版本，不宣称已冻结包含卡牌的全部玩法。ID 只能尾部追加；修改 Graph 不改变 ID。完整逐动作的 14 项说明见 [动作清单](reimu_agent_action_table.md)，机器可读清单见 [manifest](../configs/reimu_noncard_manifest.json)。表由 `scripts/build_noncard_universe.py` 生成。

## 三层定义与稳定编号

`AgentAction → Executor → RawKey/Joint144 传输 → 游戏 → GameAction 回读`。

AgentAction 是主动控制意图；GameAction 是只读游戏状态；Joint144 仅保留为底层输入编码。模型输出与 GameAction、Joint144 编号没有等同关系。

| ID | 内容 |
| --- | --- |
| 0–21 | WAIT、行走、蹲伏、跳跃、高跳、冲刺、八向飞翔 |
| 22–38 | 普通技，包含四个独立 A 链选择、6A/3A 的蓄力意图 |
| 39–47 | 地面及空中普通射击 |
| 48–55 | 四个当前技能槽的 B/C 指令 |
| 56–57 | 保持、结束飞翔 |
| 58–60 | 站防、蹲防、空防意图 |
| 61–65 | 地面前/后/原地起身，空中前/后受身 |
| 66–71 | 地面 1/2/4/6 结界，空中后/前结界 |
| 72–80 | 5B/6B/5C/JB/J2B/JC/J2C/236B/236C 开始蓄力 |
| 81–82 | KEEP_CHARGE、RELEASE_CHARGE |
| 83–84 | 623 ALT1 的 B/C 追加输入；窗口 UNKNOWN，当前禁用 |

0–55 的 ID 保留；CHARGE_6A/CHARGE_3A 改为策略控制释放。2026-10-06 的观测进一步恢复为 TCN256 完整状态与弹幕历史并保留事件 GRU，**不能直接续训旧 56 维或 85 维 GRU-only 权重**。新版本内部的续训允许更新 Graph，动作/观测合同及学习参数仍需一致。各次运行保存 Graph 哈希和对应快照。

5A 由距离决定近 A / 远 A，预期 `{300,301}`，不虚构可直接指定近远的命令。5AA/5AAA/5AAAA 各自只输入一次 A，没有整条连段宏。236 等技能按当前装备动态解析 GameAction；421 部分空地共用 ID，不能统一套用空中 `+2`。

## 持续操作

- 飞翔：八个 FLY 既用于启动也用于改向；KEEP_FLY 保留执行器已确认的按键，STOP_FLY 在实时允许结束时松键。无需再增加不含方向的 CHANGE_FLY_DIRECTION。
- 蓄力：CHARGE_* 负责进入并保持攻击键；KEEP_CHARGE 延续，RELEASE_CHARGE 由策略决定松键。WAIT 在蓄力/飞翔上下文中保持输入。进入蓄力 GameAction 不等于蓄满；6A/3A 的破防帧证据单独记录，不拿它证明所有射击/技能均已蓄满。
- 防御：采用独立 Guard Intent，尽管方向可能与后退相同。按键回执只证明姿态输入已送达，不能保证对方攻击到来、方向判定正确或发生实际格挡。下一次合法决策可以改变姿态。
- 受身：方向加 D 保持至目标恢复状态；原地起身用中立等待。已登记移动起身后，松键不能撤销游戏内部方向选择。没有虚构空中原地受身动作。
- 追加技：每次只发同 B/C 的一个追加输入，不做多段宏。同一 GameAction 内的阶段变化需要额外核验；未可靠限定窗口前保持 UNKNOWN。

当前蓄力保持/释放采用执行器已确认的持键上下文。它证明输入意图持续存在，**尚不能精确证明每种射击/技能在哪一帧已经自动出手、该帧松键是否仍改变蓄力结果**。本版本不把这些控制回执计作蓄满招式成功；这也是后续实机最小验收需要关注的限制。

## Graph、实时 Mask 与 Gate

[Graph](../configs/reimu_noncard_graph.json) 合并既有取消关系与新增系统操作，共 1,679 条目标边。边数包含 UNKNOWN/禁止边，不能解释为 1,679 条已验证合法取消。

运行时依次检查角色/场景、地空、装备、资源、当前 GameAction 与条件边、实时锁与旗标。UNKNOWN/CONFLICT 默认屏蔽。经过实测的 buffer profile 还须匹配完整状态和 Executor 指纹；`bufferTimer > 0` 本身不放行动作。

DecisionGate 复用最终 Mask；无合法候选或输入事务未完成时不调用策略。存在受身、结界、持续控制或取消选择时才允许新决策，并提供 WAIT。Executor 不判定取消路线，只执行和核验已经被 Mask 放行的命令。

InputDebug v2 新增同帧 `untech / realLimit / kdAnimationFinished / isBELocked / effectiveWeather / airborneMechanics / gpShort`，保留五类输入解析状态。v2 使用独立映射，不改变现有 PPO v3 主状态 ABI。客户端仍能读取 v1，缺字段时 Resolver 保守屏蔽受身/结界；**新版训练入口要求 v2，避免静默缺失系统动作**。

系统条件对应本地 1.10a 原生分支：地面结界 `0x487990`、空中结界 `0x487AB0`、角色输入入口 `0x4AE670`、空受身 `0x463890`、倒地起身选择 `0x4852A0`。记录见 `research/native_universe.asm` 与 `research/native_tech_windows.asm`。地址不是可任意用于其他游戏版本的接口。

## 模型、训练与审计

2026-10-06 观测合同升级为 `reimu_noncard_frames256_objects_v2`：当前及前 255 帧的双方角色状态、实际输入、天气/技能和双方各最近 3 个对象，进入 128 通道 TCN256。对象特征包括相对位置/速度、动作/阶段、动作帧、方向、hitstop、hit_count、数据有效位及攻击框存在性，经集合编码后进入逐帧历史。明确恢复防御/擦弹 flag，缺帧用 mask 标记。

同时保留双方各 12 个 `(GameAction, actionBlock, age)` 事件的 64 维共享 GRU；与当前完整特征及 TCN 输出拼接，经过 256→128 MLP 后输出 85 维 Actor 和标量 Critic。模型只在 Gate 开启时执行，但历史逐帧记录。轨迹共享帧快照，训练按微批次展开。本版不兼容旧 GRU-only 权重；本轮未编译、测试或启动训练。

训练从随机初始化开始，不导入 BC/IQL/Joint144 模型。Rollout 保存 `obs/action/reward/next_obs/mask/terminated/delta_frames`，GAE 使用按实际游戏帧折扣的 gamma 和 lambda。奖励仅为造成伤害、受到伤害和回合胜负，不奖励指定连段。

两个窗口各自采样 1P，共享当前模型和优化器；self-play 的 2P 使用本实验当前/历史策略副本。CPU 模式由游戏控制 2P，默认不启动神 AI。两窗口轨迹按各自边界切断 GAE，再合并更新。

审计区分：

| 字段/结果 | 含义 |
| --- | --- |
| command_recognized | 指令解析器观察到对应输入组合 |
| input_acknowledged | 按键状态与游戏回读一致 |
| game_action_matched | 观察到预期 GameAction；持续操作可能没有新转换 |
| game_action_transitioned | 观察到新动作/新实例/阶段变化，不能仅凭相同 ID 声称发生转换 |
| INPUT_ACK_CONTROL_INTENT | 防御/保持/释放的输入意图已确认，不等于招式成功 |
| CHARGE_START_AND_INPUT_ACK | 蓄力起手与持键确认，不等于蓄满 |
| MASK_ALLOWED_BUT_NOT_EXECUTED | 输入完成且满足解析证据，但未执行；排除已识别的受击、回合变化等中断 |

可视化界面按实验自己的动作合同展示覆盖率、概率、Mask、解析回执、输入意图成功数、目标状态匹配与新转换。旧实验不会被误画成 85 维。

## 当前验收边界

2026-10-05 已编译、备份并部署两份 InputDebug v2 DLL。双窗口 CPU 从零训练已通过完整对局与一次 PPO 更新 smoke，并已继续更新。该 smoke 证明基本训练链路可运行，不代表全部 85 个意图逐项验收；历史 56 动作成功率仍不能沿用。

SKILL_FOLLOWUP_B/C 的精确窗口仍 UNKNOWN；新系统动作、射击/技能蓄力释放和各新增意图的独立实机成功率尚待统计；2026-10-05 双窗口 GRU 的完整对局及 PPO update smoke 已通过，但这不是 2026-10-06 TCN256 弹幕版本的验收结果。旧 DLL 不提供 v2 时训练入口仍会明确报错。

后续操作见 [新版训练说明](noncard_action_training.md)。离线 smoke 程序已经同步到动态动作维度，仅在实际运行后才会生成报告；真实完整对局与 update 由 `--smoke-only` 验收。两种报告不可互相替代。

## 资料

- [灵梦普通技](https://w.atwiki.jp/hisou_reimu/pages/34.html)：普通技与射击的输入及蓄力区别。
- [灵梦技能](https://w.atwiki.jp/hisou_reimu/pages/35.html)：当前槽装备、蓄力与追加输入。
- [系统操作](https://w.atwiki.jp/hisoutensoku/pages/14.html)：防御、结界等系统机制。
- [受身系统](https://wikiwiki.jp/chirno123/info/system)：地面/空中受身选择。
- `tools/SokuLib-dev/src/Action.hpp / Player.hpp / FrameData.hpp` 与 `tools/th123-ai/motion.txt / skill.txt`：内部状态与字段映射；映射文件不单独证明取消边。

2026-10-05 运行审计发现并修正资源门槛：原生 0x4878C0 与普通 B/C 分支要求至少 200 灵力；此前只检查大于 0 会放行部分必定失败的技能/射击。证据为 research/native_spirit_gate.asm。飞翔不套用这个门槛。
