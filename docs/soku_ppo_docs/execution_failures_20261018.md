# 40,000 步 IQL 实战执行异常排查

原始记录：`outputs/action_level/keyframe_iql_v7_inference/battle_40000_20261018_090352/transition_audit.jsonl`。
本次只分析已有记录、修改代码并编译，没有额外启动训练或实战。

## 空中轻射转重射未发动

第二回合第 667 帧请求 JC。当时 J2B 在第 1 段，collision=0；第 668 帧仍为 0。
第 669 帧真实回读确认 C 已按下，并在该帧末记录到 collision=1；随后并未进入 JC。
所以不能描述为“整段都没有命中”，也不能从帧末接触倒推此前的输入阶段已经有接触。

原生 `0x4B0CA2..0x4B0CCA` 在空中 C 分支排除 collision=0/3，之外还检查取消标志和锁。
旧图 J2B→JC 只标 contact=ANY，确实缺少这个条件。Resolver 已在实测配置放行前补齐检查；
当前 Graph 的 17 条相关射击派生边已改成 NATIVE_ATTACK_CONTACT，并同步更新基础图生成器。
这个缺口已经确认；补齐后能否稳定转换，以及是否还有输入阶段限制，仍待实机复验。

## 持续后退误成地面后撤

第 1225 帧请求 WALK_BACKWARD，日志始终要求保持屏幕向右（角色面向左）。
第 1226 帧游戏实际回读方向为 0，第 1227 帧又为新按下的向右，movementCombination=1，
进入 GameAction 201（地面后撤）。之前报告将它写成“后空冲”不准确，现予以纠正。

桥接原有 read() 在 seqlock 碰到写者、连续三次读不到稳定值时返回 false，apply() 随即松键。
这是一条能够制造该现象的代码路径，但旧 DLL 没有记录竞争计数，不能声称已证实该次一定走了此分支。
现改为仅在读取竞争时延续最后一份完整且未超过原有 1 秒心跳期限的命令。
明确停用、稳定的非法命令、超时及离开战斗仍会释放。Executor 对持续方向意外触发冲刺立即失败并松键，
不再额外等待约 30 帧收招后才报告失败。该次松键的上游根因仍需修复后回读佐证。

## 214C 实际发动 421C

第 1255 帧请求 214C，输入开始前已有长时间后方向历史。第 1265 帧解析位为 `0x4040`，
表示同时识别 214C 和 421C；实际动作 541 对应当前装备的 421C，目标 521 是 214C。
原生灵梦输入分支 `0x4AED0E` 的 421C 优先于 `0x4AF261` 的 214C，因此仅记录目标指令 recognized 不够。

原生 `0x4870D7..0x487194` 对基础技能使用最近 15 帧匹配。新增 command_history 模块，
在旧方向可能组成优先技能时，按真实历史计算最少回中帧，再输入新技能。
此条旧日志计算得到回中 8 帧，普通无歧义请求仍为 1 帧。
Resolver 准备时长、空中落地预估和 Executor 使用同一计算，执行器不自行判断战术取消合法性。

## 后续记录与状态

BC、IQL 推理与 Action PPO 共用这些控制模块。
所有 FAILED/TIMEOUT 请求增加 diagnosis，并写入 `execution_failures.jsonl`；汇总包含原因分类。
不认识的异常归入 NEEDS_INVESTIGATION，不自动视为已解决；正常受击中断保留原 INTERRUPTED 记录。
新增模块已纳入离线审计源码指纹，旧审计报告不能直接用于修改后的规则开始新训练；原 40,000 步权重不变。

Python 编译通过，SokuDataBridge Win32 Release 编译通过。
新 DLL 暂存于 `outputs/action_level/execution_diagnostics_20261018/SokuDataBridge.dll`，尚未替换游戏当前加载的旧 DLL；
部署需在游戏关闭后备份替换并重启，下一次实战测试应先完成该步骤。
以上修复均未完成修复后的实机复验，不宣称已达到 100% 执行成功率。

结构化证据：`outputs/action_level/execution_diagnostics_20261018/diagnosis.json`。
原生分支反汇编：`research/native_execution_failures_20261018.asm`。
