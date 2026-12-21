"""只在服务器从零训练当前架构的行为克隆模型。"""
import argparse
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
import torch
import yaml
from .json_io import write_json
from .model import AgentActorCritic, contract
from .offline_bc_data import BehavioralReplayStore, validate
from .offline_bc_prefetch import BatchPrefetch

KIND = "action_bc_offline_v1"
PERFORMANCE_KEYS = {"cache_shards", "cache_gb", "compact_cache", "loader_workers", "prefetch_batches",
                    "loader_lookahead_pools", "cpu_threads"}


def training_config(config):
    return {key: value for key, value in config.items() if key not in PERFORMANCE_KEYS | {"steps"}}


def save(output, model, optimizer, step, config, best):
    weights = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    actor = dict(kind=KIND, contract=contract(), weights=weights, steps=step,
                 config=config, critic_trained=False, best_nll=best)
    package = dict(actor, optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all())
    torch.save(package, output / "last_offline.tmp")
    (output / "last_offline.tmp").replace(output / "last_offline.pt")
    torch.save(actor, output / "pretrained.tmp")
    (output / "pretrained.tmp").replace(output / "pretrained.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if os.name == "nt":
        raise RuntimeError("用户禁止在本机训练；BC 入口只允许 Linux 服务器")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    from soku_ppo.action_level.graph import default_graph
    config["label_graph_sha256"] = default_graph().digest
    if config["label_mode"] not in ("graph_candidate_v2", "flight_control_v3", "shot_control_v4"):
        raise ValueError("BC 必须明确指定已经审查的标签版本")
    if config["batch_size"] < 1 or config["steps"] < 1:
        raise ValueError("训练步数和批大小必须为正数")
    output = Path(config["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (output / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prior = output / "last_offline.pt"
    if prior.exists() and not args.resume:
        raise ValueError("已有检查点，拒绝覆盖；续训请显式 --resume")
    if args.resume and not prior.exists():
        raise ValueError("续训检查点不存在")
    (output / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (output / "STOP").touch())
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    device = torch.device(config["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("BC 需要服务器 CUDA，禁止退回本机或 CPU")
    if config["amp"] and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前服务器不支持配置要求的 BF16")
    store = BehavioralReplayStore(config["data"], config["split_file"], config["cache_shards"], config["label_mode"],
        flight_fraction=config.get("flight_fraction", 0.), compact_cache=config.get("compact_cache", False),
        shot_fraction=config.get("shot_fraction", 0.), charge_control_fraction=config.get("charge_control_fraction", 0.),
        cache_gb=config.get("cache_gb", 12.), loader_workers=config.get("loader_workers", 0))
    model = AgentActorCritic().to(device)
    # BC 只监督编码器和 Actor；价值头没有训练目标，明确冻结。
    model.critic.requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=config["learning_rate"])
    step, best = 0, float("inf")
    performance_changes = {}
    if args.resume:
        package = torch.load(prior, map_location=device, weights_only=True)
        old, new = deepcopy(package["config"]), deepcopy(config)
        performance_changes = {key: dict(previous=old.get(key), current=new.get(key))
                               for key in PERFORMANCE_KEYS if old.get(key) != new.get(key)}
        for key in PERFORMANCE_KEYS | {"steps"}:
            old.pop(key, None); new.pop(key, None)
        if package.get("kind") != KIND or package.get("contract") != contract() or old != new:
            raise ValueError("BC 续训配置或动作观测合同变化")
        if config["steps"] < package["steps"]:
            raise ValueError("目标步数小于已保存步数")
        model.load_state_dict(package["weights"])
        optimizer.load_state_dict(package["optimizer"])
        step, best = package["steps"], package["best_nll"]
        torch.set_rng_state(package["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in package["cuda_rng"]])
    status = dict(state="preparing", algorithm=KIND, pid=os.getpid(), steps=step,
        total_steps=config["steps"], device=str(device), initialization="random_current_architecture",
        resumed=bool(step), resumed_from_step=step,
        critic_trained=False, qv_created=False, reward_used=False, objective="unweighted_cross_entropy",
        contract=contract(), train_shards=len(store.split["train"]), validation_shards=len(store.split["validation"]),
        sampling_flight_fraction=config.get("flight_fraction", 0.),
        sampling_shot_fraction=config.get("shot_fraction", 0.),
        sampling_charge_control_fraction=config.get("charge_control_fraction", 0.))
    sources = {}
    for directory in (Path(__file__).parent, Path(__file__).parent.parent / "action_level"):
        for path in sorted(directory.glob("*.py")):
            sources[str(path.relative_to(Path(__file__).parent.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.resume:
        previous_run = output / "run_config.json"
        if previous_run.exists():
            previous_run.replace(output / f"run_config_before_resume_{step}_{time.time_ns()}.json")
        with (output / "resume_audit.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(dict(step=step, time=time.time(), performance_changes=performance_changes,
                optimizer_restored=True, rng_restored=True, objective_unchanged=True), ensure_ascii=False) + "\n")
    write_json(output / "run_config.json", dict(config=config, contract=contract(), sources=sources,
        parameter_count=sum(p.numel() for p in model.parameters()), objective="unweighted_cross_entropy"))
    write_json(output / "status.json", status)
    names = sorted(np.random.default_rng(config["seed"]).choice(store.split["validation"], 8, replace=False).tolist())
    write_json(output / "validation_replays.json", names)
    log = (output / "training.jsonl").open("a", encoding="utf-8", buffering=1)
    prefetch = None
    def record(row):
        row.update(step=step, time=time.time())
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
    @lru_cache(maxsize=16)
    def pool_names(group):
        return np.random.default_rng(np.random.SeedSequence([config["seed"], group, 7])).choice(
            store.split["train"], 8, replace=False).tolist()

    def sample(s):
        group = s // config["pool_steps"]
        for future in range(group, group + config.get("loader_lookahead_pools", 1) + 1):
            if future * config["pool_steps"] < config["steps"]:
                store.prime(pool_names(future))
        rng = np.random.default_rng(np.random.SeedSequence([config["seed"], s, 0]))
        return store.sample(rng, config["batch_size"], pool_names(group))

    def new_prefetch():
        return BatchPrefetch(sample, step, config["steps"], device, config.get("prefetch_batches", 4))

    speed_started, speed_step = time.perf_counter(), step
    try:
        store.prime(names)
        if not step:
            baseline = validate(model, store, config, names, device)
            write_json(output / "baseline.json", baseline)
            record(dict(type="validation_baseline", **baseline))
            save(output, model, optimizer, step, config, best)
        status["state"] = "training"
        prefetch = new_prefetch()
        while step < config["steps"] and not (output / "STOP").exists():
            started = time.perf_counter()
            prepared = prefetch.get()
            validating = (step + 1) % config["validation_interval"] == 0
            inputs, target = prepared.inputs, prepared.target
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config["amp"]):
                logits, _ = model(inputs)
                loss = torch.nn.functional.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("BC 训练损失非有限")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, config["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            step += 1
            metrics = dict(loss=float(loss.detach()), accuracy=float((logits.argmax(-1) == target).float().mean()),
                           grad_norm=float(norm), seconds=time.perf_counter() - started, **prepared.metrics)
            if validating:
                # 验证前停止批次预取，缓存计数和标签遍历不会与采样线程交叉修改。
                prefetch.close(); prefetch = None
                validation_started = time.perf_counter()
                result = validate(model, store, config, names, device)
                result["validation_seconds"] = time.perf_counter()-validation_started
                record(dict(type="validation", **result))
                status["validation"] = result
                if result["nll"] < best:
                    best = result["nll"]
                    save(output, model, optimizer, step, config, best)
                    (output / "best_pretrained.pt").write_bytes((output / "pretrained.pt").read_bytes())
                if step < config["steps"]:
                    prefetch = new_prefetch()
            if step == 1 or step % config["log_interval"] == 0:
                elapsed = time.perf_counter()-speed_started
                metrics.update(window_updates_per_second=(step-speed_step)/elapsed,
                    window_supervised_samples_per_second=(step-speed_step)*config["batch_size"]/elapsed)
                speed_started, speed_step = time.perf_counter(), step
                record(dict(type="train", **metrics))
                status.update(steps=step, metrics=metrics, data_report=store.report())
                write_json(output / "status.json", status)
                write_json(output / "conversion_report.json", store.report())
            if step % config["save_interval"] == 0:
                save(output, model, optimizer, step, config, best)
    except KeyboardInterrupt:
        status["state"] = "stopped"
    except BaseException as error:
        status.update(state="failed", error=repr(error))
        raise
    finally:
        if prefetch is not None:
            prefetch.close()
        store.close()
        if status["state"] != "failed":
            save(output, model, optimizer, step, config, best)
            status["state"] = "completed" if step >= config["steps"] else "stopped"
        status.update(steps=step, data_report=store.report())
        write_json(output / "status.json", status)
        write_json(output / "conversion_report.json", store.report())
        log.close()
        lock.close()


if __name__ == "__main__":
    main()
