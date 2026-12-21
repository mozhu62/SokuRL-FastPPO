# 当前架构的服务器 BC 实验

以下记录为首次 v2 实验。飞翔修正后的独立从零重训见 [flight_control_v3.md](flight_control_v3.md)，旧实验不覆盖。

2026-10-11：按用户要求，从随机权重训练行为克隆，不继承 IQL 参数。配置为 [offline_reimu_bc_server.yaml](../configs/offline_reimu_bc_server.yaml)，入口为 `soku_ppo.action_ppo.offline_bc_train`。Windows 入口会拒绝训练。

服务器工程：`/mnt/fastdata1/rltest/SOKU_ACTION_BC`；独立输出：`outputs/reimu_youmu_bc_v2_20000`。目标 20000 次优化器更新，batch=32，Adam 学习率 0.0001，BF16 前向，纯交叉熵，无类别权重、奖励、优势加权或 Q/V。

复用当前 `AgentActorCritic`：256 帧 TCN、双方弹幕编码、双方最近 12 次动作事件 GRU、85 维非卡牌语义动作输出。Critic 冻结。模型架构和运行时 Graph/Executor 未改动。

数据只读复用灵梦对妖梦的人类回放及原固定 5440/310 分片划分；原版和镜像回放不跨集合。采用 `graph_candidate_v2` 标签，修正输入开始时空地上下文变化和已知静态路线冲突。v2 只证明有静态候选路线，不宣称恢复了缺失的实时 Gate、接触或输入缓存。全部 85 类参加监督分类，离线分类 mask 不冒充实时动作合法性。

与此前 IQL 20000 步比较时，需要注明 IQL 使用 v1 标签且还做奖励转移筛选；这次 BC 使用 v2 的动作标签，没有奖励筛选，因此不是只改变损失函数的严格对照实验。

每 500 步对固定八个隔离回放的 512 个标签验证，记录 NLL、准确率、Top5、宏平均准确率、逐动作准确率和预测频次，并保存验证 NLL 最好的 `best_pretrained.pt`。`pretrained.pt` 是最新步数，`last_offline.pt` 含优化器及 RNG。固定验证子集不是整个验证集，更不是实战胜率。最后应再使用独立回放子集检查泛化。

启动和续训：

```bash
cd /mnt/fastdata1/rltest/SOKU_ACTION_BC
PYTHONPATH=$PWD:/mnt/fastdata1/rltest/SOKU_AI_IQL \
  /home/aiewi/anaconda3/envs/tianyu/bin/python -u -B \
  -m soku_ppo.action_ppo.offline_bc_train \
  --config configs/offline_reimu_bc_server.yaml
```

续训追加 `--resume`。创建输出目录中的 `STOP` 可保存后退出；禁止覆盖 IQL 实验。

训练后将 Actor 包下载到本机独立目录，使用 `scripts/evaluate_action_iql.py` 加载 BC 包。该入口虽然保留 IQL 文件名，但接受 `action_bc_offline_v1`，实际只推理，不创建优化器，不更新权重。实战依旧由 DecisionGate → ActionMask → AgentActionExecutor 控制，1P 灵梦对 CPU 妖梦。

判断是否接近人类操作应同时查看动作分布、取消链、持续移动/防御选择、实际 GameAction 转移及未执行原因；仅凭观感不能单独排除标签转换、实时 Mask 和执行器的问题。
