# Pretrained Model Checkpoints (`checkpoints/`)

本目录包含 4 个精选可用权重（均为博丽灵梦 `#0`、93 维 Keyframe 动作空间、单文件约 12 MB），可直接通过 `fast_engine/soku_web_panel.py` 或 `fast_engine/play_live_ppo.py` 加载推理。

## 模型总览与实测基准

| 权重文件 | 大小 | 架构 | 训练阶段 | 超反应神 AI 基准胜率 | 特点与适用场景 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`best_pretrained.pt`** | 12.0 MB | TCN-128 (无 FiLM) | 人类录像 Keyframe BC | 约对1–对2水平 | 动作风格最接近真人基础习惯；适合作为新 PPO / League / GRPO 实验的干净底座 |
| **`best_ppo_league_v2.pt`** | 12.0 MB | TCN-128 (无 FiLM) | 多对手联赛 PPO (v2) | 100 场 BO3 **45.0%** (45/100) | 对魔理沙/妖梦 90%，但因缺少角色条件化，面对灵梦 EX1 与蕾米莉亚 0%（跨角色梯度冲突样本） |
| **`best_ppo_league_v3.pt`** | 12.2 MB | **TCN-128 + FiLM** | 超反应神 AI 联赛 PPO (v3) | 100 场 BO3 **76.0%** / 通用槽 `#20` **84.0%** | **综合最强推荐模型**。引入对手角色 ID FiLM 调制后，妖梦/魔理沙 100%、咲夜 95%、灵梦 EX1 85% |
| **`best_ppo_suika_v4.pt`** | 12.2 MB | **TCN-128 + FiLM** | 萃香 `#9` 专项强化 PPO (v4) | 15 场脚本萃香 BO3 **100%** (30/30 局) | 对 3 变体脚本萃香 30/30 全胜且空挥降 83%；同时作为 [人类对3萃香复盘剖析](../docs/HUMAN_VS_AI_AUTOPSY.md) 的对照实验权重 |

## FiLM 角色条件槽说明（`v3` / `v4`）

`best_ppo_league_v3.pt` 与 `best_ppo_suika_v4.pt` 使用 `CharAwareKeyframeActorCritic`（定义见 `fast_engine/char_aware_model.py`），内部包含 21 个对手角色槽（`0..19` 为游戏角色 ID，`20` 为通用槽 `UNKNOWN / UNIVERSAL`）：

- **`v3` 已专训槽位**：`#0 灵梦`、`#1 魔理沙`、`#2 咲夜`、`#5 妖梦`、`#6 蕾米莉亚`、`#20 通用槽`
- **`v4` 已专训槽位**：在 `v3` 基础上新增 **`#9 伊吹萃香`** 专项强化
- 面对未专训角色（如帕秋莉、爱丽丝、幽幽子等）时，模型会自动回退或可手动指定 **`#20 通用槽`**

## 诚实的实战能力边界

> **重要提示**：上述 `76%–100%` 胜率均为面对**解除人工反应延迟的 2011 年 `th123_ai` 脚本（神 AI）**测得，**不代表对真人的同等胜率**。
>
> 在本地对抗对3人类萃香玩家的实战中，`best_ppo_suika_v4.pt` 暴露出防御退化、中远距离裸放 `623` 升天脚、缺乏 `5B/6B` 针弹立回与低连段转化等典型“脚本过拟合”问题。完整逐帧数据请阅读 [docs/HUMAN_VS_AI_AUTOPSY.md](../docs/HUMAN_VS_AI_AUTOPSY.md)。
