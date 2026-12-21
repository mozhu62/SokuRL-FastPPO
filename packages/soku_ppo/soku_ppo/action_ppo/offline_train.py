"""用 IQL 回放预训练当前 AgentAction 策略；监督目标不使用 PPO 比率或 GAE。"""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import psutil
import torch
import yaml
from .json_io import write_json
from .model import AgentActorCritic, observation_batch, contract
from .offline_data import OfflineReplayStore

ROOT = Path(__file__).resolve().parents[2]
KIND = "action_bc_offline_v1"


def save(path, model, optimizer, step, config):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(kind=KIND, contract=contract(), weights=model.state_dict(),
                    optimizer=optimizer.state_dict(), steps=step, config=config,
                    critic_trained=False, torch_rng=torch.get_rng_state()), temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/offline_reimu_bc.yaml")
    parser.add_argument("--auto-resume", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    resolve = lambda p: (ROOT / p).resolve() if not Path(p).is_absolute() else Path(p)
    output = resolve(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    prior = output / "last_offline.pt"
    if prior.exists() and not args.auto_resume:
        raise ValueError("离线实验已有检查点，请用 --auto-resume 或更换输出目录")
    status_path = output / "status.json"
    if status_path.exists():
        old = json.loads(status_path.read_text(encoding="utf-8"))
        try:
            p = psutil.Process(old.get("pid",0))
            if abs(p.create_time()-old.get("process_created",0)) < .01 and p.is_running():
                raise RuntimeError("本离线训练已运行，不能重复启动")
        except psutil.NoSuchProcess:
            pass
    (output / "STOP").unlink(missing_ok=True)
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前不可用")
    store = OfflineReplayStore(resolve(config["data"]), resolve(config["split_file"]), config["cache_shards"])
    model = AgentActorCritic().to(device)
    # 离线 CE 没有价值监督，明确冻结 Critic；转入 PPO 时重新初始化其输出头。
    for p in model.critic.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=config["learning_rate"])
    step = 0
    if prior.exists():
        package = torch.load(prior,map_location=device,weights_only=True)
        if package.get("kind") != KIND or package.get("contract") != contract() or package.get("config") != config:
            raise ValueError("离线续训合同或配置变化，需独立新目录")
        model.load_state_dict(package["weights"])
        optimizer.load_state_dict(package["optimizer"])
        step = package["steps"]
        torch.set_rng_state(package["torch_rng"].cpu())
    status = dict(state="training", pid=os.getpid(), process_created=psutil.Process().create_time(),
                  steps=step, total_steps=config["steps"], output=str(output), algorithm=KIND,
                  device=str(device), initialization="offline_resume" if step else "random_scratch",
                  critic_trained=False, missing_features=store.report()["missing_runtime_features"])
    write_json(output / "run_config.json",dict(config=config,contract=contract(), data_report=store.report()))
    write_json(status_path,status)
    save(prior,model,optimizer,step,config)
    log = (output / "training.jsonl").open("a",encoding="utf-8",buffering=1)
    print(f"离线训练：{output}；CUDA={device}；固定划分 {len(store.split['train'])}/{len(store.split['validation'])}；起始 step={step}",flush=True)
    try:
        while step < config["steps"] and not (output / "STOP").exists():
            started = time.perf_counter()
            rng = np.random.default_rng(np.random.SeedSequence([config["seed"],step,0]))
            observations, labels = store.batch(rng,config["batch_size"])
            target = torch.as_tensor(labels,device=device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits,_ = model(observation_batch(observations,device))
            loss = torch.nn.functional.cross_entropy(logits,target)
            if not torch.isfinite(loss):
                raise FloatingPointError("离线损失非有限，停止保存损坏权重")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()
            step += 1
            measured = dict(type="train",step=step,time=time.time(),loss=float(loss.item()),
                            accuracy=float((logits.argmax(-1)==target).float().mean().item()),
                            seconds=time.perf_counter()-started)
            if step == 1 or step % config["log_interval"] == 0:
                log.write(json.dumps(measured,ensure_ascii=False)+"\n")
                status.update(steps=step,metrics=measured,data_report=store.report())
                write_json(status_path,status)
                write_json(output / "conversion_report.json",store.report())
                print(json.dumps(measured,ensure_ascii=False),flush=True)
            if step % config["save_interval"] == 0:
                save(prior,model,optimizer,step,config)
                save(output / "pretrained.pt",model,optimizer,step,config)
            if step % config["validation_interval"] == 0:
                model.eval()
                losses, accuracies = [], []
                with torch.inference_mode():
                    for batch in range(config["validation_batches"]):
                        vrng=np.random.default_rng(np.random.SeedSequence([config["seed"],0,1,batch]))
                        observations, labels=store.batch(vrng,config["batch_size"],"validation")
                        target=torch.as_tensor(labels,device=device)
                        logits,_=model(observation_batch(observations,device))
                        losses.append(float(torch.nn.functional.cross_entropy(logits,target).item()))
                        accuracies.append(float((logits.argmax(-1)==target).float().mean().item()))
                result=dict(type="validation",step=step,time=time.time(),nll=float(np.mean(losses)),
                            accuracy=float(np.mean(accuracies)),samples=config["batch_size"]*len(losses))
                log.write(json.dumps(result)+"\n")
                status["validation"] = result
                write_json(status_path,status)
                print(json.dumps(result),flush=True)
    except KeyboardInterrupt:
        status["state"] = "stopped"
    except BaseException as error:
        status.update(state="failed",error=repr(error))
        raise
    finally:
        if status["state"] != "failed":
            save(prior,model,optimizer,step,config)
            save(output / "pretrained.pt",model,optimizer,step,config)
            status["state"] = "completed" if step >= config["steps"] else "stopped"
        status.update(steps=step,data_report=store.report())
        write_json(status_path,status)
        write_json(output / "conversion_report.json",store.report())
        log.close()


if __name__ == "__main__":
    main()
