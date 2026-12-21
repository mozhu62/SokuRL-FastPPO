"""读取训练日志与优化器回执，报告初始策略是否超出固定动作基线。"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from soku_ppo.action_level.actions import ACTION_ORDER
from soku_ppo.action_level.catalog import SPECS
from .offline_data import MISSING


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    root=args.output.resolve()
    status=json.loads((root/"status.json").read_text(encoding="utf-8"))
    if status["state"] not in ("completed","stopped"):
        raise RuntimeError("先等待训练保存并退出，避免把未完成快照当作最终报告")
    package=torch.load(root/"last_iql.pt",map_location="cpu",weights_only=True)
    if package["steps"]!=status["steps"]:
        raise RuntimeError("最终状态与检查点步数不一致，先检查保存结果")
    records=[json.loads(line) for line in (root/"training.jsonl").read_text(encoding="utf-8").splitlines() if line]
    evaluations=[row for row in records if row["type"] in ("validation","validation_baseline")]
    baseline=json.loads((root/"baseline.json").read_text(encoding="utf-8"))
    latest=evaluations[-1]
    observed=np.asarray([x["samples"] for x in latest["per_action"].values()],np.float64)/latest["samples"]
    entropy=float(-(observed*np.log(observed)).sum())
    def steps(key):
        return sorted({int(v["step"]) for v in package["optimizers"][key]["state"].values() if "step" in v})
    audit=json.loads((root/"dataset_audit.json").read_text(encoding="utf-8"))
    source=Path(package["config"]["source_config"])
    rewards=source.parent.parent/"soku_iql/dataset.py"
    unsupported=[a.value for a in ACTION_ORDER if SPECS[a].kind in
        ("charge","keep_charge","release_charge","keep_flight","stop_flight","followup")]
    skipped=sorted(set(a.value for a in ACTION_ORDER)-set(status["data_report"]["action_counts"]))
    summary=dict(state=status["state"],steps=package["steps"],actor_optimizer_steps=steps("actor"),
        q_optimizer_steps=steps("critic"),v_optimizer_steps=steps("value"),
        contract=package["contract"],parameter_count=sum(t.numel() for t in package["weights"].values()),
        unchanged_original_reward_config=hashlib.sha256(source.read_bytes()).hexdigest()==audit["reward_config_sha256"],
        unchanged_original_reward_code=hashlib.sha256(rewards.read_bytes()).hexdigest()==audit["original_reward_code_sha256"],
        reward=package["config"]["reward"],dataset_audit=audit,
        baseline={k:v for k,v in baseline.items() if k not in ("per_action","predictions")},
        final_validation=latest,validation_label_entropy=entropy,
        nll_gain_over_best_constant_distribution=entropy-latest["nll"],
        exceeds_majority_accuracy=latest["accuracy"]>latest["majority_baseline"],
        predicts_multiple_actions=len(latest["predictions"])>1,
        missing_labels_in_examined_shards=skipped,unsupported_label_kinds=unsupported,
        missing_runtime_features=MISSING,
        interpretation="验证只能证明这些隔离回放上的动作选择学习；无法证明实战胜率、实时取消或完整85动作掌握",
        validation_curve=[{k:r[k] for k in ("step","nll","accuracy","top5","macro_accuracy")} for r in evaluations])
    fresh=root/"fresh_validation.json"
    if fresh.exists():
        summary["fresh_validation"]=json.loads(fresh.read_text(encoding="utf-8"))
    (root/"training_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    concise={k:summary[k] for k in ("state","steps","actor_optimizer_steps","unchanged_original_reward_config",
        "unchanged_original_reward_code","exceeds_majority_accuracy","predicts_multiple_actions",
        "validation_label_entropy","nll_gain_over_best_constant_distribution")}
    concise["validation"]={k:latest[k] for k in ("samples","nll","accuracy","macro_accuracy","top5","covered_actions")}
    print(json.dumps(concise,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
