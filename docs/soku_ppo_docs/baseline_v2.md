# PPO Baseline v2：网络结构交付

网络版本：`soku_ppo_baseline_v2`。输入版本：`suika_ppo_compact_v4`。

2026-09-06：观测和主干维度保持不变，Actor输出扩为59项；旧45项权重可按ID保留迁移。当前奖励取实际加载的配置，不再由本页历史课程说明决定。需要PPO v3 DLL，见 [动作规则升级说明](suika_rules_and_sources.md)。

网络结构已交付，后续的训练接入代码也已完成，见 [训练启动说明](training_baseline_v2.md)。未执行训练、编译或自动测试，不能把代码接入等同于实机验证通过。网络重构未修改游戏命令、执行器、输入遮罩业务规则或 DLL；旧模型文件未覆盖。当前奖励另按用户要求改为仅主动接近对手。

## 1. 实际网络

`B` 为批次大小，`N` 为每侧对象槽数，默认最多 64；`T` 为输入序列长度。以下为默认维度。

| 模块 | 实际层次 | 单步输出 |
| --- | --- | --- |
| 人物状态类别嵌入 | 双方 action 各 32，双方 block 各 8，weather 8 | `[B,88]` |
| CurrentStateEncoder | 18 基础数值 + 10 战术数值 + 88 嵌入；Linear 116→256，LN，SiLU，Linear 256→256，LN，SiLU | `[B,256]` |
| 单对象嵌入 | 8 数值 + action 32 + block 8 | `[B,N,48]` |
| ObjectSetEncoder 的共享 MLP | Linear 48→64，LN，SiLU，Linear 64→64，LN，SiLU | `[B,N,64]` |
| 每侧对象池化 | Masked Mean 64 与 Masked Max 64 拼接 | 每侧 `[B,128]` |
| FusionEncoder | 三路拼接 512；Linear 512→256，LN，SiLU，Linear 256→256，LN，SiLU | `[B,256]` |
| RecurrentCore | 唯一一个 GRUCell，input 256，hidden 128 | `[B,128]` |
| MemoryFusion | 当前局面 256 与新 hidden 128 拼接；Linear 384→256，LN，SiLU | `[B,256]` |
| ActorHead | Linear 256→128，SiLU，Linear 128→59 | raw logits `[B,59]` |
| CriticHead | Linear 256→128，SiLU，Linear 128→1 | V(s) `[B,1]` |

所有编码、融合和 GRU 都由 Actor/Critic 共用；仅最后两条输出头不同。Critic 的公共调用返回值为 `[B]`，方便沿用现有接口；`return_debug=True` 保留未压缩的 `[B,1]`。

Actor 末层没有激活，也没有额外温度缩放。传入 `action_mask` 后，非法动作 logits 置为负无穷，再创建 Categorical，概率严格为 0；全非法 mask 显式报错。独立网络调用不传 mask 时视为所有动作合法，实际游戏调用仍需外部提供合法性 mask。命令仍是现有 45 个完整动作，不是 45 个 Q 值。

## 2. 当前输入与对象共享

人物与战术字段保持此次重构前的精简版本；只移除整个显式 History 输入，不重新增加判定框、按键序列或奖励内部跟踪字段。

- 18 个基础数值：双方位置 X/Y、速度 X/Y、朝向、灵力、动作经过帧；relative_x/y；双方 HP。
- 10 个战术数值：双方防御状态、双方擦弹状态、敌方弹幕攻击框存在性、双方受击状态、双方离地状态、held_action_age。
- 5 个类别：双方 action、双方 action_block、生效天气。人物的 action 表在双方之间共享，block 同理。
- 每侧对象：8 数值（相对位置 X/Y、相对速度 X/Y、朝向、动作经过帧、对象 hitstop、hit_count）+ 2 类别（action、action_block）+ 对象 mask。
- GRU 上一步 hidden 通过独立参数传入，不是新加的人工游戏字段。

对象的所有槽位、双方对象共用同一个 `object_encoder.network`。不会 Flatten 整个对象列表，也没有按数组槽位划分权重。

默认 `object_embedding_mode: separate`：己方和敌方对象的 action/block 嵌入分开，但后面的 MLP 仍共享。依据是本地 SokuLib 使用角色关联的 patternMap/对象列表：`GameObject.hpp` 的 GameInfo、`Player.cpp` 的 patternMap 初始化和 createObject、`IFileReader.hpp` 的 readPattern(characterName, ...)；不能由一个整数 ID 推断跨角色对象必然同义。这是保守的命名空间处理，不是已经证明每一个同号对象都不同。当前范围固定为萃香对灵梦。

`shared` 可作为后续消融选项。它也不会与人物状态的嵌入表合并。

对象 mask 在进入 MLP 前清除 padding 内容，池化时再次排除 padding。无有效对象（包括 N=0）时分支直接输出全零 128 维；不会把负无穷送到融合层。

## 3. 删除的旧模块

- 显式 32 帧 History 数值、类别及其 mask 网络输入。
- TCN 历史编码器和 DQN 编码主干复用。
- `tactical_adapter`、`combat_adapter` 两路战术残差。
- GRU 输出线性投影后与局面直接相加的 `memory_adapter`。
- 额外 temperature scaling，以及旧 Q/Advantage 输出头到 Actor 的硬迁移。
- 旧 `compact_encoder.py` 文件。

没有增加 Attention、Transformer、GNN、LSTM、卷积、Dropout、BatchNorm、额外威胁/连招/判定框编码器。

## 4. 实际参数量

| 模块 | 参数量 |
| --- | ---: |
| CurrentStateEncoder（含人物嵌入） | 166,752 |
| ObjectSetEncoder（含双方对象嵌入） | 146,976 |
| FusionEncoder | 198,144 |
| 单层 GRU | 148,224 |
| MemoryFusion | 99,072 |
| ActorHead | 38,701 |
| CriticHead | 33,025 |
| 新 PPO 合计 | **830,894** |
| 重构前当前 PPO 合计 | **1,191,502** |

减少 360,608，约 30.3%。这是实际构建模型后统计的参数数量，不是前向速度测试。旧 PPO 数量不等于源 DQN 数量；`basemode1.pt` 源 DQN 去掉共享表别名后的参数量为 986,872。

## 5. 初始化和迁移

新 Linear 统一正交初始化，隐藏层 gain=sqrt(2)，Actor 末层 gain=0.01，Critic 末层 gain=1，bias=0。GRU 输入矩阵按 gate 使用 Xavier，循环矩阵按 gate 正交，bias=0。LayerNorm 权重=1、bias=0；新嵌入 normal(std=0.02)，padding 行=0。

已对配置中的 `basemode1.pt` 做只读加载/参数检查，没有生成或覆盖训练 checkpoint。实际可继承三张嵌入表：

| 源 | 新位置 | 形状 |
| --- | --- | --- |
| embeddings.action.embedding.weight | current_encoder.action.embedding.weight | 2050×32 |
| embeddings.block.embedding.weight | current_encoder.block.embedding.weight | 514×8 |
| embeddings.weather.embedding.weight | current_encoder.weather.embedding.weight | 34×8 |

词表多出的两行分别用于 unknown 和 padding。对象改为分侧命名空间，未硬复制旧的混合共享对象表。

其余主干、对象 MLP、GRU、融合层、Actor、Critic 全部重新初始化。因此**不会保留旧模型已经学会的战斗策略**；本阶段交付的是新网络，不是旧强度模型的无损换壳。

`model_transfer.py` 显式输出 loaded、skipped_shape、skipped_semantics、newly_initialized。组装完整新 state_dict 后严格加载，没有静默 strict=False。

新版 spec 保存完整 model_config、网络/输入/词表版本、字段顺序、num_actions、GRU 维度和命令清单。改变尺寸必须新建模型，不能直接按原优化器无损续训。

## 6. 网络调用接口

```python
# 单个决策：hidden 按 [B,H] 保存，reset 是 [B] 布尔张量。
distribution, value, next_hidden = model.forward_step(obs, hidden, episode_start=reset)

# 网络序列接口；不等于训练采样与优化流程已经联调完成。
distribution, values = model.forward_sequence(
    sequence_obs, initial_hidden, valid, loss_mask, episode_starts)

# 获取实际中间特征、形状、范数、raw logits、未 squeeze 的 Critic 输出。
distribution, value, next_hidden, debug = model.forward_step(obs, hidden, return_debug=True)
```

序列布局为 `[B,T,...]`。网络内部按时间顺序推进单个 GRUCell；padding 不推进 hidden；episode_starts 在读取当前观测前清零旧 hidden；loss_mask 为 false 的前导步骤只重建 hidden 并切断该前导路径的反传。训练端已对接最多 64 决策、最多 16 决策 burn-in、loss mask 与优化器更新，详见训练说明。

`parameter_counts()` 提供分模块参数量；`module_groups()` 提供唯一的模块分组，便于后续记录梯度。`return_debug=False` 不打印逐步日志。

下面是 B=2 的**预期接口形状示例，不是已执行的前向结果**：

```text
current_feature         [2,256]
self_object_feature     [2,128]
opponent_object_feature [2,128]
battle_feature          [2,256]
gru_hidden              [2,128]
final_feature           [2,256]
raw_logits              [2,45]
critic_value            [2,1]
```

## 7. 文件与验证范围

本阶段网络相关文件：

- `soku_ppo/network_config.py`：集中默认维度、版本和初始化说明。
- `soku_ppo/baseline_modules.py`：独立编码、融合、GRU、Actor/Critic 模块。
- `soku_ppo/models.py`：完整单步/序列网络、reset、debug 接口。
- `soku_ppo/input_schema.py`、`compact_observation.py`：无 History 的输入清单与当前观测适配。
- `soku_ppo/policy_masking.py`：非法概率严格为零和异常检查。
- `soku_ppo/model_transfer.py`、`checkpoint.py`：明确迁移和严格版本加载。
- `soku_ppo/config.py`、`configs/cpu_reimu.yaml`：model 配置入口。
- `scripts/inspect_baseline.py`：不连接游戏的只读结构检查，默认不做前向。
- `tests/test_baseline_network.py`：13 项网络结构测试。

测试涵盖：单步形状；序列与逐步一致；0/1/64 对象；padding 垃圾值隔离；对象顺序不变性；动作 mask；hidden reset；记忆改变输出；全模块梯度与有限反传；burn-in/padding 反传隔离；禁止重复时序模块；尺寸配置消融。

**测试执行结果：未执行。编译与实机联调：未执行。** 已完成的检查仅包括源码检查、模型实例化及参数/迁移清单统计。后续允许测试时可从 soku_ppo 目录运行：

```text
python -B -m unittest discover -s tests -p test_baseline_network.py -v
python -B scripts/inspect_baseline.py --debug-forward
```

后续已接通 `runtime.py`、`rollout.py`、`trainer.py`、`training_setup.py`、诊断记录和远程学习器格式；增加训练接入回归用例但未执行。静态源码解析通过不代表游戏控制、反向传播或续训已实际验证。
