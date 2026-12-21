# 自由动作选择（decision_mode: free）

## 变化

- 以前：`DecisionGate` 每帧调用 `LegalActionResolver` 为 93 个动作逐一算合法性，只在"至少一个动作可执行"的窗口里开闸，
  再用这个 mask 去采样。策略看到的是被裁剪后的分布。
- 现在：`decision_mode: free` 时 Gate 不算 mask，`FreeActionMask` 让 93 个动作全部可选；决策点变成"输入队列空闲"的每一帧。
  动作能不能做出来交给执行器和游戏回读判定。

## 输入队列（保序，不变）

上一条命令没有走完，下一条不会被接受：

- `command_busy`：所有输入阶段发完并且松键回读确认之前，Gate 不开；
- `input_recovery_active`：方向历史尚未确认清空时不开（防止误触发双击）；
- `awaiting_buffer_transition`：本次已确认的原生命令缓存还没落地时不开。

动作是否真的出现由回读判定；如果下一帧决策之前还没出现，记 `FAILED`（"输入已完成但下一合法窗口前未进入预期动作"）。

## 无法编码的动作

例：空中 421 没有空中版本（`expected_actions` 为空）。

以前 `executor.start` 会抛 `ValueError`，整局中断；现在记 `record.unencodable=True`，一个按键都不发，
两帧内以 `FAILED` 结束，输入队列立刻回到空闲。

## 回退与指纹

- `decision_mode: graph` 恢复旧的图裁剪行为。
- 图文件仍会被加载：只用于 `graph_hash`、训练 revision 指纹和离线数据集审计（`require_audit`），不再参与在线动作选择。

## 诊断

- `free_choice`（`Diagnostics`）：模型选中的动作在旧图下是否可执行，以及被否掉的原因。用来量化"删掉图之后模型多选了多少原来不可能的动作"。
- `mean_mask_size` 会恒等于动作总数 93；`graph_exclusions` 不再增长。
