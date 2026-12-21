"""训练结束后，从未用于过程监控的隔离回放检查初始策略泛化。"""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .model import AgentActorCritic, observation_batch, contract
from .offline_iql_data import SemanticIQLStore


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    status=json.loads((output/"status.json").read_text(encoding="utf-8"))
    if status["state"]!="completed":
        raise RuntimeError("等待训练完成后再评估固定模型")
    package=torch.load(output/"pretrained.pt",map_location="cpu",weights_only=True)
    if package["contract"]!=contract():
        raise ValueError("模型合同不匹配")
    config=package["config"]
    device=torch.device(config["training"]["device"])
    torch.set_num_threads(config["training"]["cpu_threads"])
    torch.manual_seed(config["seed"])
    baseline=AgentActorCritic().to(device).eval()
    trained=AgentActorCritic().to(device).eval()
    trained.load_state_dict(package["weights"])
    store=SemanticIQLStore(config,4)
    identity=lambda n:Path(n).stem.removesuffix("__mirror")
    monitored=json.loads((output/"validation_replays.json").read_text(encoding="utf-8"))
    excluded={identity(n) for n in monitored}
    groups={}
    for name in sorted(store.split["validation"]):
        if identity(name) not in excluded:
            groups.setdefault(identity(name),name)
    names=np.random.default_rng(config["seed"]+903).choice(sorted(groups.values()),32,replace=False).tolist()
    from soku_ppo.action_level.actions import ACTION_ORDER
    counts=np.zeros(len(ACTION_ORDER),np.int64)
    hits=np.zeros_like(counts);predictions=Counter()
    total,loss,correct,initial_loss,initial_correct,top5=0,0.,0,0.,0,0
    with torch.inference_mode():
        for index,name in enumerate(names):
            rng=np.random.default_rng(np.random.SeedSequence([config["seed"],903,index]))
            source,_,raw=store.iql_batch(rng,32,"validation",[name])
            obs=observation_batch(source,device)
            target=torch.as_tensor(raw["action"],device=device)
            with torch.autocast(device.type,dtype=torch.float16,enabled=config["training"]["amp"]):
                logits=trained(obs)[0].float();random_logits=baseline(obs)[0].float()
            prediction=logits.argmax(-1)
            matches=(prediction==target).cpu().numpy()
            total+=len(target);correct+=int(matches.sum());initial_correct+=int((random_logits.argmax(-1)==target).sum())
            loss+=float(torch.nn.functional.cross_entropy(logits,target,reduction="sum"))
            initial_loss+=float(torch.nn.functional.cross_entropy(random_logits,target,reduction="sum"))
            top5+=int((logits.topk(5,-1).indices==target[:,None]).any(-1).sum())
            counts+=np.bincount(raw["action"],minlength=len(ACTION_ORDER))
            hits+=np.bincount(raw["action"][matches],minlength=len(ACTION_ORDER))
            predictions.update(ACTION_ORDER[i].value for i in prediction.cpu().tolist())
    result=dict(steps=package["steps"],samples=total,replays=len(names),replay_names=names,
        independent_of_training_and_monitor_replays=True,scope="fresh_subset_of_existing_validation_split",
        label_mode=store.label_mode,runtime_execution_certified=False,
        validation_basis="semantic_label_prediction_not_gate_mask_executor_reproduction",
        nll=loss/total,accuracy=correct/total,top5=top5/total,
        macro_accuracy=float((hits[counts>0]/counts[counts>0]).mean()),covered_actions=int((counts>0).sum()),
        majority_baseline=float(counts.max()/total),random_accuracy=initial_correct/total,random_nll=initial_loss/total,
        predictions=dict(predictions),
        per_action={a.value:dict(samples=int(counts[i]),accuracy=float(hits[i]/counts[i])) for i,a in enumerate(ACTION_ORDER) if counts[i]},
        limitation="不是全部310回放的评估，不是实机胜率或Executor成功率")
    (output/"fresh_validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("replay_names","per_action","predictions")},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
