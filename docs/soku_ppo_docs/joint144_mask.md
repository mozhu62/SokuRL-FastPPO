# PPO Joint144 实战动作遮罩

## 原因

PPO 的 `masked_distribution` 已把非法动作概率置零，温度探索和均匀探索也只在 mask 为真的动作中采样；此前 `DecisionRules.action_mask()` 对当前使用的 Joint144 按键模式始终返回 144 个真值。因此 `exploration_uniform_mix: 0.01` 仍有概率抽到同帧 A+B/C、受击硬直中攻击、灵力耗尽时新启动 B/C 等无效输入。

## 实际可读取的证据

1. 现有 DLL 帧队列提供 `action`、`frameDataAvailable`、`frameFlags`、`currentSpirit`、`direction` 和按键回读；扩展战斗帧提供 `airDashCount`。没有修改 DLL 布局。
2. 项目附带的 SokuLib `Action.hpp` 明确定义了 50～166 的受击、防御动作和 300 起的攻击动作；`FrameData.hpp` 定义 `airborne`、`cancellable`、`guarding`、`highJumpCancellable` 位。见 [SokuLib Action.hpp](https://github.com/SokuDev/SokuLib/blob/master/src/Action.hpp)、[SokuLib FrameData.hpp](https://github.com/SokuDev/SokuLib/blob/master/src/FrameData.hpp) 和 [SokuLib Player.hpp](https://github.com/SokuDev/SokuLib/blob/master/src/Player.hpp)。
3. `Joint144` 是每帧方向与 A/D/B/C 持键组合，不是 144 个独立招式；当前动作中的已按住按钮可能是在维持蓄力或飞行。因此 mask 只禁止确知无意义的新按键，保留当前持键。
4. 灵梦取消关系参考[博丽灵梦攻略 Wiki 的非则通常技](https://w.atwiki.jp/hisou_reimu/pages/34.html)和[灵梦动作 ID／取消栏](https://wikiwiki.jp/hi12/%E9%9D%9E%E6%83%B3%E5%A4%A9%E5%89%87-%E5%8D%9A%E9%BA%97%E9%9C%8A%E5%A4%A2)。这些资料给出了 AAAA 只能符卡取消、3A／DA 只能必杀技以上取消、6A 可接射击等角色例外。

## 规则

`joint_action_mask.py` 对每个候选输入依次检查：

| 条件 | 屏蔽范围 |
| --- | --- |
| 同帧按两个或三个攻击键 | A、B、C 的任意多键组合；D 可与单个攻击键并存 |
| 受击或防御硬直 | 保留松键、中立、后与下后方向，屏蔽新攻击和冲刺输入 |
| 灵力为零 | 屏蔽新按下的 B/C；已经按住的键可继续保持 |
| 空中行动次数用完且有可信扩展数据 | 屏蔽新按下的 D；已按住的 D 可继续保持 |
| 攻击中没有 `cancellable` 帧标志 | 屏蔽新按下的 A/B/C；保持已经按下的键 |
| 攻击中有 `cancellable` 帧标志 | 再按 `reimu_cancel_rules.py` 的当前招式 ID 和目标按键／相对方向筛选；蓄力 6A／3A、AAAA、DA、DB／DC 等不放行普通技或射击 |
| 攻击中没有 `highJumpCancellable` 帧标志 | 屏蔽新按下的 D；保持已经按下的 D |

帧属性不可用或扩展战斗数据缺失时，不猜测相应的取消或空中次数限制；仍使用同帧按键组合和确定的灵力约束。始终保留中立动作，避免空 mask。灵梦表已覆盖常用 A 连段、地面／空中方向打击和 B→C 射击链。`cancellable` 为真仅表示候选窗口，不能替代这张表。特殊技需要识别完整的 236／623 等方向历史，符卡又不是 Joint144 的 A/B/C 动作；当前表对这些未能识别的取消不放行新普通攻击键。这会保守地漏掉部分真实必杀技指令，不能称为游戏引擎级的完整合法动作查询。

## 与训练一致

实时采样会把 mask 写入每条观测；PPO 更新、`old_log_prob` 的重放、熵、KL 和合法动作概率统计继续使用同一条轨迹中的 mask。正式确定性评估现在也按相同 mask 取 argmax；BC 教师热身仍复现原始无 mask 的 Joint144 输出，只训练价值头。`DECISION_RULE_VERSION` 已递增，旧版轨迹不能混入新规则更新，评估协议哈希也包含版本。

按项目要求未编译、未运行测试或实机对战。实际每类动作的可执行性、被屏蔽比例和策略收益还需观察游戏回读及已有的 `legal_action_count`、动作确认率诊断；不能仅凭规则推断胜率或推理速度变化。
