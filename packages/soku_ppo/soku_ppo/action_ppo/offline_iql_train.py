"""仅在 Linux 服务器训练当前 85 语义动作的 IQL 初始策略。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
import psutil
import torch
import yaml
from soku_iql.config import IQL, REWARD, TRAINING, KEYFRAME_WEIGHTING
from .model import contract, observation_batch
from .offline_iql_data import SemanticIQLStore
from .offline_iql_model import SemanticLearner, KIND
from .json_io import write_json


def configure(path, label_mode=None):
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    source_path = Path(spec["existing_iql_config"]).resolve()
    source = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    cfg = dict(iql={**IQL,**source.get("iql",{})},reward={**REWARD,**source.get("reward",{})},
        training={**TRAINING,**source.get("training",{}),**spec["training"]},
        keyframe_weighting={**KEYFRAME_WEIGHTING,**source.get("keyframe_weighting",{})},
        seed=spec.get("seed",17), output=spec["output"], cache_shards=spec.get("cache_shards",24),
        source_config=str(source_path),source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest())
    cfg["data"] = dict(directory=str((source_path.parent.parent/source["data"]["directory"]).resolve()),
        split_file=str((source_path.parent.parent/source["data"]["split_file"]).resolve()),
        cache_gb=2.,vertical_positive_is_down=True,
        label_mode=label_mode or spec.get("label_mode", "graph_candidate_v2"))
    if cfg["data"]["label_mode"] == "graph_candidate_v2":
        from soku_ppo.action_level.graph import default_graph
        cfg["data"]["label_graph_sha256"] = default_graph().digest
    if cfg["iql"]["n_step"] != 1:
        raise ValueError("本语义适配器目前仅支持原配置 n_step=1，禁止静默修改算法")
    if source.get("actor_sampling",{}).get("enabled") or source.get("actor_weighting",{}).get("enabled"):
        raise ValueError("当前配置启用了旧按键类别筛选/加权，必须先实现语义版适配")
    return cfg


def save(output, learner, step, config, best):
    package = dict(kind=KIND,contract=contract(),weights=learner.networks.actor.state_dict(),
        steps=step,config=config,critic_trained=False,networks=learner.networks.state_dict(),
        optimizers={k:o.state_dict() for k,o in learner.optimizers.items()},
        scalers={k:s.state_dict() for k,s in learner.scalers.items()},best_nll=best,
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
    temporary = output/"last_iql.tmp"
    torch.save(package,temporary)
    temporary.replace(output/"last_iql.pt")
    actor = {k:v for k,v in package.items() if k not in ("networks","optimizers","scalers","cuda_rng","torch_rng")}
    torch.save(actor,output/"pretrained.tmp")
    (output/"pretrained.tmp").replace(output/"pretrained.pt")


@torch.inference_mode()
def validate(learner, store, config, names):
    from soku_ppo.action_level.actions import ACTION_ORDER
    learner.networks.actor.eval()
    total, nll, correct, top5 = 0, 0., 0, 0
    counts, hits = np.zeros(len(ACTION_ORDER),np.int64),np.zeros(len(ACTION_ORDER),np.int64)
    prediction_counts = np.zeros(len(ACTION_ORDER),np.int64)
    for batch in range(config["training"]["validation_batches"]):
        rng = np.random.default_rng(np.random.SeedSequence([config["seed"],0,1,batch]))
        source,_,raw = store.iql_batch(rng,config["training"]["batch_size"],"validation",names)
        y = torch.as_tensor(raw["action"],device=learner.device)
        logits = learner.forward(learner.networks.actor,observation_batch(source,learner.device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("验证 Actor 输出非有限")
        prediction = logits.argmax(-1)
        matches = (prediction==y).cpu().numpy()
        total += len(y)
        nll += float(torch.nn.functional.cross_entropy(logits,y,reduction="sum"))
        correct += int(matches.sum())
        top5 += int((logits.topk(5,-1).indices == y[:,None]).any(-1).sum())
        counts += np.bincount(raw["action"],minlength=len(ACTION_ORDER))
        hits += np.bincount(raw["action"][matches],minlength=len(ACTION_ORDER))
        prediction_counts += np.bincount(prediction.cpu().numpy(),minlength=len(ACTION_ORDER))
    return dict(samples=total,nll=nll/total,accuracy=correct/total,top5=top5/total,
        macro_accuracy=float((hits[counts>0]/counts[counts>0]).mean()),covered_actions=int((counts>0).sum()),
        majority_baseline=float(counts.max()/total),
        per_action={a.value:dict(samples=int(counts[i]),accuracy=float(hits[i]/counts[i])) for i,a in enumerate(ACTION_ORDER) if counts[i]},
        predictions={a.value:int(prediction_counts[i]) for i,a in enumerate(ACTION_ORDER) if prediction_counts[i]},
        scope="fixed_held_out_replay_labels_not_game_win_rate",
        label_mode=store.label_mode, runtime_execution_certified=False,
        validation_basis="semantic_label_prediction_not_gate_mask_executor_reproduction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--steps",type=int,help="本次目标总步数；只改变训练时长")
    parser.add_argument("--label-mode",choices=("observed_v1", "graph_candidate_v2"),
                        help="历史 v1 续训须明确保留原标签；新实验默认 v2")
    args = parser.parse_args()
    if os.name == "nt":
        raise RuntimeError("用户禁止在本机训练；本入口只允许 Linux 服务器")
    config = configure(args.config, args.label_mode)
    if args.steps is not None:
        if args.steps < 1:
            raise ValueError("目标总步数必须为正数")
        config["training"]["total_steps"] = args.steps
    output = Path(config["output"]).resolve(); output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock = (output/"training.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    last = output/"last_iql.pt"
    if last.exists() and not args.resume:
        raise ValueError("已有检查点；请显式 --resume，避免覆盖")
    (output/"STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM,lambda *_:(output/"STOP").touch())
    torch.set_num_threads(config["training"]["cpu_threads"])
    torch.manual_seed(config["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("服务器 CUDA 不可用，禁止退回本机或 CPU 训练")
    store = SemanticIQLStore(config,config["cache_shards"])
    learner = SemanticLearner(config)
    step,best = 0,float("inf")
    if args.resume:
        package=torch.load(last,map_location=learner.device,weights_only=True)
        if args.steps is None:
            config["training"]["total_steps"]=max(config["training"]["total_steps"],package["config"]["training"]["total_steps"])
        if config["training"]["total_steps"]<package["steps"]:
            raise ValueError("目标总步数不能小于已保存步数")
        # 延长训练时长不改变数据、奖励或算法合同，其余配置仍必须保持一致。
        from copy import deepcopy
        old,new=deepcopy(package["config"]),deepcopy(config)
        for candidate in (old, new):
            candidate["data"].setdefault("label_mode", "observed_v1")
        old["training"].pop("total_steps");new["training"].pop("total_steps")
        if package.get("kind")!=KIND or package.get("contract")!=contract() or old!=new:
            raise ValueError("IQL 续训合同或配置不一致；v1/v2 离线标签及 Graph 筛选合同不可静默混用")
        learner.networks.load_state_dict(package["networks"])
        for k,o in learner.optimizers.items(): o.load_state_dict(package["optimizers"][k])
        for k,s in learner.scalers.items(): s.load_state_dict(package["scalers"][k])
        step,best=package["steps"],package["best_nll"]
        torch.set_rng_state(package["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in package["cuda_rng"]])
    status=dict(state="preparing",pid=os.getpid(),process_created=psutil.Process().create_time(),
        steps=step,total_steps=config["training"]["total_steps"],algorithm=KIND,device=str(learner.device),
        initialization="iql_resume" if step else "random_current_architecture",
        actor_warmup_steps=config["iql"]["actor_warmup_steps"],reward=config["reward"],contract=contract())
    write_json(output/"run_config.json",config)
    write_json(output/"status.json",status)
    log=(output/"training.jsonl").open("a",encoding="utf-8",buffering=1)
    executor=ThreadPoolExecutor(max_workers=1)
    def record(row):
        row.update(time=time.time(),step=step)
        log.write(json.dumps(row,ensure_ascii=False)+"\n")
        print(json.dumps(row,ensure_ascii=False),flush=True)
    validation_names=sorted(np.random.default_rng(config["seed"]).choice(store.split["validation"],8,replace=False).tolist())
    write_json(output/"validation_replays.json",validation_names)
    def sample(s):
        # 短暂复用回放池减少重复解压；每 100 步换池，仍取自完整训练集。
        group=s//100
        names=np.random.default_rng(np.random.SeedSequence([config["seed"],group,7])).choice(store.split["train"],8,replace=False).tolist()
        rng=np.random.default_rng(np.random.SeedSequence([config["seed"],s,0]))
        return store.iql_batch(rng,config["training"]["batch_size"],names=names)
    try:
        if not step:
            baseline=validate(learner,store,config,validation_names)
            write_json(output/"baseline.json",baseline)
            record(dict(type="validation_baseline",**baseline))
            save(output,learner,step,config,best)
        status["state"]="training"
        pending=executor.submit(sample,step)
        while step<config["training"]["total_steps"] and not (output/"STOP").exists():
            started=time.perf_counter()
            source,successor,raw=pending.result()
            validate_now=(step+1)%config["training"]["validation_interval"]==0
            pending=executor.submit(sample,step+1) if not validate_now and step+1<config["training"]["total_steps"] else None
            source=observation_batch(source,learner.device)
            successor=observation_batch(successor,learner.device)
            metrics=learner.train_batch(source,successor,raw,step)
            step+=1
            if step%config["training"]["validation_interval"]==0:
                validation=validate(learner,store,config,validation_names)
                record(dict(type="validation",**validation))
                status["validation"]=validation
                if validation["nll"]<best and step>config["iql"]["actor_warmup_steps"]:
                    best=validation["nll"]
                    save(output,learner,step,config,best)
                    (output/"best_pretrained.pt").write_bytes((output/"pretrained.pt").read_bytes())
            if validate_now and step<config["training"]["total_steps"]:
                pending=executor.submit(sample,step)
            metrics["seconds"]=time.perf_counter()-started
            if step==1 or step%config["training"]["log_interval"]==0:
                record(dict(type="train",**metrics))
                status.update(steps=step,metrics=metrics,data_report=store.report())
                write_json(output/"status.json",status)
                write_json(output/"conversion_report.json",store.report())
            if step%config["training"]["save_interval"]==0:
                save(output,learner,step,config,best)
    except KeyboardInterrupt:
        status["state"]="stopped"
    except BaseException as error:
        status.update(state="failed",error=repr(error)); raise
    finally:
        executor.shutdown(wait=True,cancel_futures=True)
        if status["state"]!="failed":
            save(output,learner,step,config,best)
            status["state"]="completed" if step>=config["training"]["total_steps"] else "stopped"
        status.update(steps=step,data_report=store.report())
        write_json(output/"status.json",status)
        write_json(output/"conversion_report.json",store.report())
        log.close();lock.close()


if __name__ == "__main__":
    main()
