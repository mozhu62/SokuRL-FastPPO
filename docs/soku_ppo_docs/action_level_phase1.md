# 灵梦 Action-level 第一阶段原型

本阶段独立于 PPO 网络和训练循环。动作空间为 56 个 AgentAction；GameAction 是游戏回读状态，RawKeyState 是底层按键，三者不共用枚举。不向游戏写入 action ID。

## 模块入口

| 模块 | 实现 | 职责 |
|---|---|---|
| AgentAction | `soku_ppo/action_level/actions.py`、`catalog.py` | 稳定语义索引、按装备解析预期 GameAction |
| DecisionGate | `soku_ppo/action_level/gate.py` | Executor 忙或没有受支持的合法选择时禁止新决策 |
| LegalActionResolver | `soku_ppo/action_level/resolver.py` | 地空、接触、实时取消标志、源/目标锁、装备、资源及取消图 |
| AgentActionExecutor | `soku_ppo/action_level/executor.py` | 按键序列、逐帧回读确认、松键、超时和中断 |
| ActionController | `soku_ppo/action_level/controller.py` | 在同一快照执行 Gate → Mask → Executor |
| LiveSession | `soku_ppo/action_level/live.py` | 已有 Joint144 桥接、同帧游戏/资源/输入解析快照 |
| InputDebug / PatternLockReader | `input_debug.py`、`patterns.py` | 输入解析器、只读加载后的招式锁表 |
| 实机驱动 | `scripts/test_action_executor.py` | 独立语义动作测试和场景准备；不加载模型 |
| 汇总 | `scripts/summarize_action_executor.py` | 每动作成功率、解析率、转换延迟及失败场景 |

代码路径相对于 `soku_ppo/`。运行命令以下均相对于仓库根目录。

```powershell
& 'C:/ProgramData/Miniconda3/envs/yolo/python.exe' soku_ppo/scripts/test_action_executor.py --pid <游戏PID> --repetitions 3 --output soku_ppo/outputs/action_level/core.json
```

进入本地对战，1P 灵梦、2P 妖梦；驱动接管双方输入，2P 作为防御夹具。检测到其他活跃 2P 控制器时拒绝接管。结束后释放通道。对局结束会停止，不把没有执行的请求计入成功率。

```powershell
# 单项、空中普通技以及冲刺攻击会自动配置前置动作。
& 'C:/ProgramData/Miniconda3/envs/yolo/python.exe' soku_ppo/scripts/test_action_executor.py --pid <游戏PID> --actions CHARGE_6A JA DA --repetitions 3 --output soku_ppo/outputs/action_level/selected.json
# 在空中测试当前装备支持的技能。
& 'C:/ProgramData/Miniconda3/envs/yolo/python.exe' soku_ppo/scripts/test_action_executor.py --pid <游戏PID> --air --actions 236B 214B 421B --repetitions 3 --output soku_ppo/outputs/action_level/air_skills.json
```

5AA、5AAA、5AAAA 始终是独立请求，只有测试场景按顺序执行前置动作。Executor 不包含 AAAA 宏，也不判断取消路线。

## 验收语义与实机修正

- 输入桥仅写原始按键，按住计数由游戏推进。原桥提前递增计数会令第一次按下成为 2，造成指令解析失败。
- 同一游戏帧的重复快照不会推进输入序列；丢帧会中断并松键，不追赶补发虚假的历史输入。
- 瞬时操作要求预期动作回读和松键确认；持续行走、蹲、飞行保持输入，后续 WAIT/方向选择结束或改变它。WAIT 验证松键，不要求固定 GameAction，因此其 GameAction 匹配率不适用。
- `cancellable` 仅表示当前窗口，不能证明所有招式都合法。打击派生还需接触和取消图，普通取消还比较源 actionLock 与目标实时 moveLock；A 链走独立源动作规则。
- 高跳飞行中实际 moveLock=9/actionLock=1，不能要求二者始终为零。空中自由动作还要求实时 cancellable，起跳准备段仍被禁止。
- 蓄力 6A/3A 与普通版共享 GameAction 302/304。`chargedAttack` 起手就可能为真，最终验收额外要求实际攻击帧 `AttackFlags.guardCrush`，再松键。实测本批从请求到蓄力确认分别为 32/39 游戏帧；这些是测量值，不是驱动硬编码时序。
- `frames_to_transition` 是首次进入预期 GameAction 的延迟，蓄力完成另记 `frames_to_charge_confirmed`，不能混为一项。
- 每条请求记录源状态、源动作帧、装备、按键轨迹、预期/实际动作、输入解析器快照和执行结果。指令已识别而动作未转换，与根本未识别分别报告。

## 结果文件和适用边界

`outputs/action_level/phase1_final_report.json` 保存逐动作请求数、成功数、匹配率、延迟、解析率、失败原因及原始证据；同名 `.md` 给出 56 个动作的简表。场景准备失败与 Executor 实际请求分别计数。`invalidated_records` 保留旧蓄力误判记录，但不纳入有效分母。旧 `coverage_air_v1.json` 记录过严 Mask 的诊断失败，由修正后的 `coverage_air_v2.json` 复验；历史文件不删除。

最终实机样本覆盖 56/56 种 AgentAction，共 360 次有效请求，360 次成功；有指令解析位的 44 次请求均识别成功。每种动作的次数、成功率、平均 GameAction 转换帧数见 JSON `actions`。其中 WAIT 属于松键操作，不定义固定预期 GameAction。蓄力 6A/3A 各 3/3，实际蓄力攻击确认分别平均 32/39 帧。原定十组场景在当前版本均完成 3/3，另有行走停止、飞行换向停止、当前装备支持的空中技能各完成 3/3。两次“对局结束”发生在请求前，留在 `scenarios` 中，未计入 Executor 成功率。当前装备 236 为 ALT1，其他槽为默认；样本含两个朝向，但不代表全动作在双朝向各重复 3 次。

当前装备和上述测试夹具中，**仍无法可靠执行的 AgentAction：无**。第一阶段的“已判合法请求能否稳定转入预期 GameAction”已按每项至少 3 次通过。这个结论只针对已验证的起手与派生；不表示任意实战状态下的 Mask 都已完成校准。

目前只是已采样场景的执行验收，3 次成功不能证明全部战斗状态中的可靠性。仍未全面验证或未开放的范围：

- 所有技能换装组合、天气交互、左右朝向与全部取消边的笛卡尔组合；技能编号映射不等于已逐装备实测。
- 先行输入窗口：`bufferTimer` 和 command buffer 已回读，但不能单凭它们宣称任意后续招式合法；未经校准的先行窗口默认关闭。
- 受身、结界和符卡/系统卡不在当前 56 维动作空间；相关状态暂不请求新的高层动作。
- 攻击中派生技能、苍天技能互取消、技能后的高跳取消等未校准路线保守关闭。`cancellable` 加 actionLock 足以辅助验证窗口，却不足以单独证明具体技能取消边。当前取消图不是完整灵梦取消表。
- 连续飞行转向/结束的完整运动轨迹、受击中断和网络/采样异常的全部实机场景尚不能仅凭中立起手结果认证。

因此“56 个动作有执行样本”和“完整 Mask 在所有实战状态正确”是两个不同验收项。接入 PPO 之前应保留上述边界，不把本报告宣传为完整战斗控制验收。
