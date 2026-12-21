"""BC 完成后在独立回放子集评估，并记录实际优化器更新与权重校验。"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .json_io import write_json
from .model import AgentActorCritic, contract
from .offline_bc_data import BehavioralReplayStore, validate
from .offline_bc_train import KIND, training_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    if status["state"] != "completed":
        raise RuntimeError("先等 BC 完成保存，再评估最终模型")
    package = torch.load(root / "last_offline.pt", map_location="cpu", weights_only=True)
    if package["kind"] != KIND or package["contract"] != contract() or package["steps"] != status["steps"]:
        raise ValueError("BC 检查点与最终状态或架构合同不一致")
    config = package["config"]
    torch.set_num_threads(config["cpu_threads"])
    device = torch.device(config["device"])
    if not torch.cuda.is_available():
        raise RuntimeError("独立验证仍在服务器 CUDA 执行")
    from soku_ppo.action_level.graph import default_graph
    if config["label_graph_sha256"] != default_graph().digest:
        raise ValueError("Graph 已变化，禁止静默改换验证标签")
    store = BehavioralReplayStore(config["data"], config["split_file"], config["cache_shards"], config["label_mode"],
        compact_cache=config.get("compact_cache", False), cache_gb=config.get("cache_gb", 12.),
        loader_workers=config.get("loader_workers", 0))
    used = set(json.loads((root / "validation_replays.json").read_text(encoding="utf-8")))
    available = sorted(set(store.split["validation"]) - used)
    names = sorted(np.random.default_rng(371).choice(available, 32, replace=False).tolist())
    write_json(root / "fresh_validation_replays.json", names)
    evaluation_config = dict(config, validation_batches=32)
    model = AgentActorCritic().to(device).eval()
    model.requires_grad_(False)
    results = {}
    for name in ("pretrained.pt", "best_pretrained.pt"):
        path = root / name
        actor = torch.load(path, map_location="cpu", weights_only=True)
        if actor["kind"] != KIND or actor["contract"] != contract() or training_config(actor["config"]) != training_config(config):
            raise ValueError("待验证 Actor 合同不匹配")
        if not all(torch.isfinite(value).all() for value in actor["weights"].values()):
            raise FloatingPointError("BC 权重非有限")
        model.load_state_dict(actor["weights"])
        results[name] = dict(steps=actor["steps"], sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            validation=validate(model, store, evaluation_config, names, device))
        print(json.dumps(dict(checkpoint=name, **results[name]), ensure_ascii=False), flush=True)
    records = [json.loads(line) for line in (root / "training.jsonl").read_text(encoding="utf-8").splitlines() if line]
    evaluations = [row for row in records if row["type"] in ("validation", "validation_baseline")]
    actual_steps = sorted({int(value["step"]) for value in package["optimizer"]["state"].values() if "step" in value})
    if actual_steps != [package["steps"]]:
        raise ValueError("BC 优化器实际更新次数与记录不一致")
    summary = dict(state="completed", steps=package["steps"], actor_optimizer_steps=actual_steps,
        initialization="random_current_architecture", objective="unweighted_cross_entropy",
        contract=contract(), qv_created=False, reward_used=False, critic_trained=False,
        data_report=store.report(), fixed_validation=evaluations[-1],
        validation_curve=[{key: row[key] for key in ("step", "nll", "accuracy", "top5", "macro_accuracy")} for row in evaluations],
        independent_validation=dict(replays=32, samples_per_checkpoint=1024, checkpoints=results),
        interpretation="分类验证不能单独证明真人操作风格或定位网络、标签、实时控制的责任")
    write_json(root / "fresh_validation.json", summary["independent_validation"])
    write_json(root / "training_summary.json", summary)
    (root / "READY_20000").write_text("BC finished and independent validation saved\n", encoding="utf-8")
    store.close()


if __name__ == "__main__":
    main()
