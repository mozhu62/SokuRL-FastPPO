# 本机 PPO 训练工作台

这次更新保留 Baseline v2 网络、59 个动作、当前奖励与探索参数，新增浏览器界面、同批学习诊断、模块冻结、独立实验和手动实战评估。旧 checkpoint 不需要迁移网络权重；旧日志没有的新指标显示“未记录”。

## 首次准备与启动

本次没有运行编译、测试、游戏或实验。前端交付的是源码与依赖锁文件，**需要使用者完成一次前端构建**。需要 Node.js 20.19+ 或 22.12+。

在 soku_ppo 目录中执行（Windows CMD / PowerShell）：

```text
python -m pip install -r requirements.txt
cd web
npm ci
npm run build
cd ..
python scripts/run.py --ui web --config configs/cpu_reimu.yaml --resume outputs/cpu_reimu_high_entropy_v1/last.pt
```

将最后一行模型路径换成实际要续训的 PPO checkpoint。浏览器打开终端输出的完整链接，地址为 `http://127.0.0.1:8766/#token=...`。令牌只存当前浏览器会话，不要分享链接。页面不会自行开始训练，需要点击“继续”。

恢复原 Tkinter 界面：

```text
python scripts/run.py --ui tk --config configs/cpu_reimu.yaml --resume outputs/cpu_reimu_high_entropy_v1/last.pt
```

`--headless` 优先于 `--ui`，原无界面控制方式保留。此次不需要重新编译 DLL。浏览器断开不会停止训练；F10 暂停控制，终端 Ctrl+C 停止并保存。点击同机浏览器可能使游戏失焦，继续时切回游戏窗口；不绕过原有失焦松键保护。

前端由 Python 服务直接提供，无 CDN、无公网部署、无额外开发服务器。`web` 内的开发命令只用于前端开发；实际联机界面使用上述构建后的同源地址。

## 六个模块怎么用

1. **总览**：伤害差是主指标；胜率为辅助。曲线分清逐局与滑动均值、配置阶段和不完整局。训练表现不冒充固定模型评估。
2. **战斗与策略链**：完整动作表、奖励事件、决策时间轴、实际动作 ID、原始 GAE、归一化优势与概率变化。选中奖励的 GAE 贡献仅表示固定价值预测时的线性传播，不是伤害因果证明。旧记录缺少连招边界时不伪造招式链成功率。
3. **学习诊断**：同一批固定目标上的更新前/后 MSE、MAE、EV、目标与预测的尺度、均值基准、模块梯度和权重变化。下一批更新前的质量才是对新采样数据的观察，不是独立测试集。
4. **实验室**：暂停后在独立副本上重复拟合最近的配对批次。默认仅 Critic 头 10 epoch；可设置预设与自定义冻结。实验不改正式模型，也不增加正式更新计数。
5. **实战评估**：选择兼容模型，填写真实 CPU 难度，设置完整小局数。任务等当前更新及小局结束，保存原模型，丢弃剩余未提交样本后切换；结束或取消后恢复原模型/优化器/采样 RNG，并保持暂停。中途取消只产生不完整评估，不参与最佳模型排名。
6. **参数与记录**：运行值与编辑值并排展示。先解锁，再修改，暂停并确认应用。锁定/解锁单独保存；修改不会随输入框自动生效。

评估排名使用平均伤害差优先、胜率次之，仅在 CPU 标签、角色、动作执行、规则、协议和评估局数一致时比较。新排名文件为 `workbench/best_damage_v1.pt` 与配套 JSON，原 `best.pt` 不覆盖。它只是有限实战样本下的当前记录，不是统计上保证更强。

## 冻结与额外价值更新

新增 PPO 配置（省略时兼容旧行为）：

```yaml
ppo:
  training_preset: legacy
  frozen_modules: []
  critic_extra_epochs: 0
```

| 预设 | 实际更新模块 |
| --- | --- |
| legacy | 按旧 critic_only_updates / freeze_encoder_updates 规则 |
| joint | 七个模块正常联合训练，不叠加旧预热 |
| critic_only | 仅 Critic 头，策略与共享主干全部冻结 |
| heads_only | 仅 Actor / Critic 两个输出头 |
| custom | 除 frozen_modules 外的模块 |

模块名：`current_encoder`、`object_encoder`、`fusion`、`gru`、`memory_fusion`、`actor`、`critic`。

固定策略期间禁止改温度、均匀混合和动作遮罩规则。仅冻结 `actor` 不固定共享表示，不能称为固定策略。若有效策略样本不足，仅允许价值学习；用户同时冻结 Critic 时拒绝更新，而不是偷偷解冻。

`critic_extra_epochs` 为 0～50，在普通 PPO epoch 后额外优化价值头，共享主干和 Actor 在额外阶段冻结，回报目标不重算。即使 Actor 因 KL 提前停止，也仍可进行这一阶段。自定义冻结 Critic 时不能开启额外 Critic 更新。

每个冻结模块都记录 `*_frozen` 与 `*_parameter_delta_l2`。冻结参数清除梯度；Adam 状态从副本加载，避免 CPU 张量共享影响正式模型。

## 指标口径

- `critic_before_*`：采样时保存的 V 对本批固定 GAE return 的误差；不是重新训练后的结果。
- `critic_after_*`：更新后按相同轨迹、有效 mask、记忆边界整批回放的误差。
- `critic_baseline_mse`：目标回报的总体方差，即所有样本猜该批均值的 MSE。
- `critic_after_baseline_mse_ratio`：更新后 MSE / 均值基准。接近 1 表示仍接近平均猜测；小于 1 才优于该基准。
- 常数目标时 EV 和基准比值为 null，界面显示未记录/不适用，CSV 数值长表不伪造零值。
- `value_loss`：优化过程中各 minibatch 的平均半 MSE，仍保留原有 value_coef，不改变旧损失系数。
- `collection_seconds`：从上一批提交至本批开始的墙钟时间，可能包含暂停；`optimization_seconds` 排除额外的逐 epoch 实验诊断时间。
- `initial_save_seconds` 包含打包、轨迹/实验缓存保存；`diagnostic_seconds` 为模型诊断；`commit_save_seconds` 包含模型验证、提交和追踪写盘。
- 有效决策/秒使用本会话接受样本数除以实际采样阶段时长，不把实验和评估时长当训练吞吐。
- 原始策略熵、温度变换后的熵及最终采样熵分别保留；表中“同批前后概率”与实时概率、动作使用频率分列。

EV < 0.1 与误差接近均值基准是可追溯的提示线，不是自动判定网络失败的标准。没有以 Loss 下降为依据的综合“训练良好”评分。

## 文件与接口

```text
outputs/<实验>/
  last.pt                         正式模型，行为保持
  workbench/latest_batch.pt        最近配对的更新前模型、优化器、轨迹（原子替换）
  workbench/configs/<阶段>.json    运行配置和修改差异
  workbench/best_damage_v1.pt      新的实战排名，不覆盖旧 best.pt
  experiments/<编号>/source.pt    独立实验使用的原始配对数据
  experiments/<编号>/report.json  对照结果及每个 epoch 诊断
  experiments/<编号>/model.pt     实验成功后可导出的模型
  eval_/<会话>/evaluation.json    固定模型评估结果与条件
```

暂停/取消实验保留已写出的报告和来源包；取消与失败不会生成正式可提交模型。历史数据缺匹配模型时只能浏览，不能拿当前模型代替原采样模型。

API 均要求本次会话 Bearer 令牌：`GET /api/status`、`/api/config`、`/api/history`、`/api/actions`、`/api/files`、`/api/records/{id}`、`/api/traces/{id}`、`/api/trace-events/{id}`、`/api/experiment`。文件按登记 ID 访问，不能提交任意文件路径。

控制采用 `POST /api/commands`，参数为 `{id, name, value}`；通过 `GET /api/commands/{id}` 查询 queued / waiting_boundary / running / completed / failed / cancelled。相同请求 ID 在会话内不重复执行。WebSocket `/api/stream` 通过子协议携带令牌，每秒最多 5 次摘要；历史图表每秒刷新，文件和追踪分页后台加载。

远程学习器新增 `training_control_version=1` 双向校验。Windows 和 Linux 两端都要同步本次 Python 代码并重启学习器；版本不符拒绝结果，不静默忽略冻结选项。

在线训练继续支持远程学习器。独立固定批次实验当前在工作台本机执行，设备按 `learner.device` 解析，报告记录 `execution` 和 `device`；不会把实验悄悄发给远程服务器，也不会与在线更新同时执行。

## 尚未执行的人工验收清单

- 相同非恒定预测/目标应得 MSE=0、EV=1；常数目标 EV 不适用。
- 固定策略实验中六个策略相关模块权重变化为零，采样动作概率变化应仅在数值精度范围内。
- 独立实验取消/失败不改变正式 last.pt、优化器和更新计数。
- KL 早停后额外 Critic 阶段仍可执行，且不改变共享/Actor 权重。
- 评估前后正式模型、优化器和采样 RNG 一致；评估样本不进入训练。
- 暂停、缺帧、终局不跨段传播 GAE；修改奖励/规则不复用旧批次。
- 旧日志缺字段、浏览器重连、重复命令、非法文件 ID、跨来源请求得到明确反馈。
- 1366×768 与 1024×768：顶部控制可见，表格局部滚动，图表与时间轴可缩放。

本次仅源码核对与生成 npm 锁文件；没有执行上述验收、前端编译或训练实验。不将源码实现描述成已通过实机验证。
