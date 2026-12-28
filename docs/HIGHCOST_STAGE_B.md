# 高费符卡专项陪练

目标是让联赛经常遇到能攒卡并实际开出天手（203）和大鬼（205）的对手。先检查候选能否活到满费，再看它是否会出牌。统计时把持有、费用就绪、宣言和命中分开。

## 数据与起点

先完成普通 BC 课程。若清单中有足够的高水平内战，可选用 S4 子集继续精调。以下用 PowerShell 变量传入 BC 子集编号 3，它只表示录像筛选档。

```powershell
$subset = 3
python -B scripts/train_bc.py --stage $subset --init-from runs/bc_v1_curriculum/stage2/best.pt --out runs/bc_v1_curriculum/s4
python -B scripts/build_highcost_index.py
python -B scripts/finetune_highcost_seed.py --steps 1000
```

事件索引涵盖费用增长、持卡等待、宣言和后续操作。保留预热帧并隔离验证集。如果普通 BC 经常在满费前输掉小局，可以选择能稳定攒卡的冻结策略，用 `wakeup_highcost_sparring.py` 加重宣言和切卡窗口的监督。该脚本只用于独立专项微调。

## 独立训练与验收

`configs/high_cost_decks.json` 中每套 20 张，同卡至多 4 张。也可使用每行一套、空格或逗号分隔的文本。以下例子假设已生成对应的冻结模型，实际使用时请替换代号。专项训练前必须暂停主联赛与盲测并保留 STOP。无论从哪个模型初始化，前向 KL 均以固定人类 BC 为参照。

```powershell
python -B scripts/train_highcost_ppo.py --init runs/sparring_highcost_v1/bc_seed/best.pt --anchor bc --opponents main_g03 main_g04 --frames 500000 --out runs/specialist
python -B scripts/eval_highcost_sparring.py --candidate runs/specialist/final.pt --main main_g02 --matches 16 --report runs/review.json
```

复评使用空闲的 worker18。优先选择训练时未见过的冻结对手，另用相同卡组和种子测试未经专项训练的起点。比较 4/5 费达标率、两张卡的宣言率、天手命中及伤害、大鬼期间净血差、BO3 和分边胜率。

## 冻结注册

通过人工验收后，暂停联赛及盲测并保留 STOP，备份整个输出目录。用以下命令预演。

```powershell
python -B scripts/register_highcost_sparring.py --rival-id exp_highcost_v1 --checkpoint runs/specialist/final.pt --eval-json runs/review.json --dry-run
```

检查候选、卡组和对手指纹、换边结果和有效场数。确认无误后才移除预演参数提交。新对手使用冻结卡组，Main 沿用标准池。若注册被中断，保留 STOP，按注册脚本的 `--recover` 恢复，再检查清单。
