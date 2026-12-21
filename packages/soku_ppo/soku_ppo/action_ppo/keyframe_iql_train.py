"""服务器专用：由已验证 BC 初始化的 TCN256 语义动作 IQL。"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import torch
import yaml
from torch.nn import functional as F
from .json_io import write_json
from .frame_history import FRAME_HISTORY
from .keyframe_data import GraphAlignmentError
from .keyframe_labels import SCHEMA, IGNORE
from .keyframe_model import KeyframeActorCritic
from .keyframe_iql_data import KeyframeIQLPipeline
from .keyframe_iql_model import KIND, KeyframeIQL
from .keyframe_iql_prefetch import KeyframeIQLPrefetch
from .keyframe_iql_execution import restore_optimizer, resume_execution_changes, authorize_execution_migration
from .keyframe_preflight import require_audit
from .keyframe_performance import TrainingPerformance
from .keyframe_warmup import preload_replays
from soku_ppo.action_level.graph import ActionGraph


def training_sources():
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in
            Path(__file__).parent.glob("keyframe_iql_*.py")}


def source_actor(config):
    path = Path(config["initialize_bc"]).resolve()
    before = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != config["initialize_bc_sha256"]:
        raise ValueError("初始 BC SHA256 与配置不符，禁止换成其他实验")
    package = torch.load(path, map_location="cpu", weights_only=True)
    if package.get("kind") != "action_keyframe_bc_v7" or package.get("steps", 0) < 1:
        raise ValueError("只允许从已经训练的当前 v7 BC 初始化")
    normalization = json.loads(Path(config["normalization"]).read_text(encoding="utf-8"))
    if package.get("normalization") != normalization:
        raise ValueError("BC 和 IQL 归一化不一致")
    actor = KeyframeActorCritic(normalization)
    if package.get("contract") != actor.policy_contract():
        raise ValueError("BC 的动作、历史或网络合同与当前 IQL 不符")
    actor.load_state_dict(package["weights"], strict=True)
    if any(not torch.isfinite(parameter).all() for parameter in actor.parameters()):
        raise ValueError("初始 BC 参数包含非有限值")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("加载期间 BC 文件被修改")
    return actor, dict(path=str(path), sha256=digest, bc_steps=package["steps"],
        actor="exact_BC_weights", q_backbones="BC_backbone", q_heads="fresh",
        value_backbone="BC_backbone", value_head="fresh_zero", bc_critic_used=False)


@torch.inference_mode()
def validate(learner, store, config, device):
    learner.actor.eval()
    counts = Counter()
    histogram = torch.zeros(learner.actor.actor.out_features, device=device, dtype=torch.int64)
    totals = torch.zeros(5, device=device)
    queue = KeyframeIQLPrefetch(store, config, 0, device, validation=True)
    try:
        for _ in range(config["validation_batches"]):
            batch = queue.get()
            p = batch.payload
            logits = learner.forward(learner.actor, batch.observation, p["source_indices"].long())
            valid, keyframe = p["targets"] != IGNORE, p["keyframes"]
            losses = F.cross_entropy(logits.flatten(0, 1), p["targets"].flatten(),
                ignore_index=IGNORE, reduction="none").reshape_as(p["targets"])
            correct = logits.argmax(-1) == p["targets"]
            probabilities = logits.softmax(-1)
            entropy = -(probabilities*logits.log_softmax(-1)).sum(-1)
            totals += torch.stack(((losses*valid).sum(), (correct & valid).sum(),
                                    (correct & keyframe).sum(), (entropy*valid).sum(),
                                    (losses*keyframe).sum()))
            histogram += torch.bincount(logits.argmax(-1)[valid], minlength=len(histogram))
            counts.update(supervised_frames=batch.metrics["supervised_frames"],
                          keyframes=batch.metrics["keyframes"], td_frames=batch.metrics["td_frames"])
    finally:
        queue.close()
    loss, correct, key_correct, entropy, key_loss = totals.cpu().tolist()
    return dict(nll=loss/max(1, counts["supervised_frames"]),
        accuracy=correct/max(1, counts["supervised_frames"]),
        keyframe_accuracy=key_correct/max(1, counts["keyframes"]),
        keyframe_nll=key_loss/max(1, counts["keyframes"]),
        entropy=entropy/max(1, counts["supervised_frames"]),
        predicted_actions=dict(zip(learner.actor.policy_contract()["actions"], histogram.cpu().tolist())),
        **counts, strength_or_win_rate_measured=False)


def save_checkpoint(output, learner, config, source, step, samples, best, snapshot=False):
    actor = learner.actor
    package = dict(kind=KIND, contract=actor.policy_contract(), normalization=actor.normalization,
        weights={key: value.detach().cpu() for key, value in actor.state_dict().items()},
        config=config, initialization=source, steps=step, supervised_frames=samples,
        actor_updates=max(0, step-config["iql"]["actor_warmup_steps"]), best_nll=best,
        critic_trained=False, iql_value_is_separate=True)
    full = dict(package, networks={key: model.state_dict() for key, model in learner.modules.items()},
        optimizers={key: optimizer.state_dict() for key, optimizer in learner.optimizers.items()},
        rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(), iql_sources_sha256=training_sources())
    for name, value in (("last_offline", full), ("pretrained", package)):
        temporary = output/(name+".tmp")
        torch.save(value, temporary)
        temporary.replace(output/(name+".pt"))
    if snapshot:
        temporary = output/f"actor_{step}.tmp"
        torch.save(package, temporary)
        temporary.replace(output/f"actor_{step}.pt")


def run(learner, store, cfg, output, audit, source, resume=False, execution_migration=None, total_steps=None):
    device = learner.device
    step, samples, best = 0, 0, float("inf")
    resumed_from = None
    if resume:
        saved = torch.load(output/"last_offline.pt", map_location=device, weights_only=True)
        if saved.get("kind") != KIND or saved["contract"] != learner.actor.policy_contract():
            raise ValueError("IQL 续训网络合同不一致")
        changes = resume_execution_changes(saved["config"], cfg, total_steps=total_steps)
        if saved["initialization"] != source:
            raise ValueError("IQL 续训的 BC 来源不一致")
        if saved["steps"] >= cfg["steps"]:
            print(json.dumps(dict(state="completed", steps=saved["steps"],
                checkpoint_unchanged=True, message="实验已完成，不重复训练或覆写检查点"), ensure_ascii=False), flush=True)
            return
        migration = None
        if saved.get("iql_sources_sha256") != training_sources():
            migration = authorize_execution_migration(saved, training_sources(), output/"last_offline.pt", execution_migration)
        for key, model in learner.modules.items():
            model.load_state_dict(saved["networks"][key], strict=True)
        for key, optimizer in learner.optimizers.items():
            restore_optimizer(optimizer, saved["optimizers"][key], learner.execution["fused_optimizer"])
        step, samples, best = saved["steps"], saved["supervised_frames"], saved["best_nll"]
        resumed_from = step
        torch.set_rng_state(saved["rng_cpu"].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in saved["rng_cuda"]])
        del saved
        if migration:
            with (output/"execution_migration.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(migration)+"\n")
        with (output/"resume_audit.jsonl").open("a", encoding="utf-8") as stream:
            optimizer_steps = {}
            for key, optimizer in learner.optimizers.items():
                values = [state["step"].detach().to(device) for state in optimizer.state.values() if "step" in state]
                recorded = torch.stack(values).cpu().tolist() if values else []
                optimizer_steps[key] = dict(parameters_with_state=len(recorded),
                    min_step=min(recorded) if recorded else None, max_step=max(recorded) if recorded else None)
            stream.write(json.dumps(dict(step=step, target_steps=cfg["steps"], changes=changes,
                all_networks_restored=sorted(learner.modules), all_optimizers_restored=True,
                optimizer_steps=optimizer_steps, cpu_and_cuda_rng_restored=True))+"\n")
    sources = training_sources()
    write_json(output/"run_config.json", dict(config=cfg, contract=learner.actor.policy_contract(),
        initialization=source, iql_sources_sha256=sources, full_audit=audit,
        execution=learner.execution,
        graph_used_to_delete_labels=False, raw_keys_used_as_actor_targets=False,
        reward_source="existing_IQL_reward_equations", td_contract="discounted_real_frames_to_next_frozen_request_or_KO",
        uncertain_td="retain_label_with_BC_weight_one_no_QV_supervision",
        value_head="separate_from_BC_critic", selection_warning="validation_nll_is_not_win_rate"))
    status = dict(kind=KIND, state="initializing", steps=step, supervised_frames=samples,
        target_steps=cfg["steps"], resumed_from_steps=resumed_from,
        execution=learner.execution,
        initialization=source, local_training=False, actor_updates=max(0, step-cfg["iql"]["actor_warmup_steps"]))
    queue = None
    stopped = lambda: (output/"STOP").exists()
    log = (output/"training.jsonl").open("a", encoding="utf-8", buffering=1)
    speed = TrainingPerformance(step, samples)
    try:
        write_json(output/"status.json", status)
        if cfg["preload_replays"] and not stopped():
            def progress(data):
                status.update(state="preloading_replays", preload=data)
                write_json(output/"status.json", status)
                print(json.dumps(dict(type="preload", **data), ensure_ascii=False), flush=True)
            preload_replays(store, audit["frames"], progress, stopped)
        if not stopped():
            summary = Counter()
            for stats in store.seen.values():
                summary.update(stats.get("iql", {}))
            write_json(output/"transition_report.json", dict(counts=dict(summary),
                replays_seen=len(store.seen), total_replays=len(store.names), labels_deleted=False,
                excluded_td_labels_retained_for_bc=True, config=cfg["iql"], reward=cfg["reward"]))
            if step == 0:
                if learner.execution["compile_features"]:
                    status["state"] = "compiling_execution"
                    write_json(output/"status.json", status)
                baseline = validate(learner, store, cfg, device)
                status["bc_baseline_validation"] = baseline
                best = baseline["nll"]
                log.write(json.dumps(dict(type="BC_baseline", step=0, **baseline))+"\n")
                save_checkpoint(output, learner, cfg, source, step, samples, best)
            status["state"] = "compiling_execution" if learner.execution["compile_features"] else "training"
            write_json(output/"status.json", status)
            queue = KeyframeIQLPrefetch(store, cfg, step, device)
        speed = TrainingPerformance(step, samples)
        first_update = True
        while step < cfg["steps"] and not stopped():
            batch = queue.get()
            if batch.step != step:
                raise RuntimeError("IQL 预取步数与优化器步数不符")
            logging = step == 0 or (step+1) % cfg["log_interval"] == 0
            began, ended = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            began.record(torch.cuda.current_stream(device))
            update_started = time.perf_counter()
            metrics = learner.update(batch, step, logging)
            if first_update:
                status["first_update_wall_seconds"] = time.perf_counter()-update_started
                first_update = False
            ended.record(torch.cuda.current_stream(device))
            step += 1
            samples += batch.metrics["supervised_frames"]
            speed.append(batch, began, ended)
            if logging:
                status.update(state="training", steps=step, supervised_frames=samples, metrics=metrics,
                    actor_updates=max(0, step-cfg["iql"]["actor_warmup_steps"]),
                    performance=speed.publish(step, samples, device), data_report=store.report())
                write_json(output/"status.json", status)
                row = dict(type="train", time=time.time(), **status)
                log.write(json.dumps(row, ensure_ascii=False)+"\n")
                print(json.dumps(dict(type="train", step=step, **metrics, **status["performance"])), flush=True)
            if step % cfg["validation_interval"] == 0:
                queue.close()
                queue = None
                result = validate(learner, store, cfg, device)
                status["validation"] = result
                log.write(json.dumps(dict(type="validation", step=step, **result))+"\n")
                best = min(best, result["nll"])
                if step < cfg["steps"] and not stopped():
                    queue = KeyframeIQLPrefetch(store, cfg, step, device)
            if step % cfg["save_interval"] == 0:
                save_checkpoint(output, learner, cfg, source, step, samples, best, snapshot=True)
        status["state"] = "completed" if step >= cfg["steps"] else "stopped"
    except KeyboardInterrupt:
        status["state"] = "stopped"
    except BaseException as error:
        status.update(state="failed", error=repr(error))
        if isinstance(error, GraphAlignmentError):
            write_json(output/"pending_graph_alignment.json", error.report)
        raise
    finally:
        try:
            if queue is not None:
                queue.close()
        finally:
            if status["state"] in ("completed", "stopped"):
                save_checkpoint(output, learner, cfg, source, step, samples, best, snapshot=True)
            status.update(steps=step, supervised_frames=samples, data_report=store.report())
            write_json(output/"status.json", status)
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--total-steps", type=int, help="续训的总目标步数，仅允许显式延长，不重置已有更新")
    parser.add_argument("--execution-migration", type=Path,
        help="仅执行优化：显式提供绑定旧检查点、新旧源码和数值验收结果的迁移记录")
    args = parser.parse_args()
    if args.execution_migration and not args.resume:
        raise ValueError("--execution-migration 只用于旧检查点的 --resume")
    if args.total_steps is not None and (not args.resume or args.total_steps < 1):
        raise ValueError("--total-steps 只用于 --resume，且必须为正整数")
    if os.name == "nt":
        raise RuntimeError("用户禁止本机训练，请在 Linux CUDA 服务器运行")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.total_steps is not None:
        cfg["steps"] = args.total_steps
    if cfg["label_schema"] != SCHEMA or cfg["history"] != FRAME_HISTORY:
        raise ValueError(f"只允许当前 BC 的连续 {FRAME_HISTORY} 帧和原生动作关键帧合同")
    for key in ("steps", "batch_size", "sequence_length", "cpu_threads", "loader_workers",
                "prefetch_batches", "log_interval", "save_interval", "validation_interval", "validation_batches"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(key+" 必须为正整数")
    for key in ("gamma", "expectile", "target_tau"):
        if not 0 < cfg["iql"][key] < 1:
            raise ValueError("IQL "+key+" 必须位于 (0, 1)")
    if not 1 <= cfg["max_transition_frames"] <= 32767 or cfg["iql"]["actor_warmup_steps"] >= cfg["steps"]:
        raise ValueError("转移跨度或 Actor 预热配置不合理")
    for key in ("actor_lr", "critic_lr", "value_lr", "advantage_beta", "max_weight"):
        if not 0 < cfg["iql"][key] < float("inf"):
            raise ValueError("IQL "+key+" 必须为有限正数")
    if cfg["iql"]["max_weight"] < 1 or cfg["iql"]["actor_warmup_steps"] < 0:
        raise ValueError("IQL 优势权重上限和预热步数不合理")
    audit = require_audit(cfg, ActionGraph())
    output = Path(cfg["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (output/"training.lock").open("a")
    store = None
    previous = None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output/"last_offline.pt").exists() != args.resume:
            raise ValueError("新实验和续训目录状态不一致；已有实验使用 --resume")
        if not args.resume and (output/"run_config.json").exists():
            raise ValueError("目录已有启动记录，禁止覆盖；请检查失败原因后建立新目录")
        torch.set_num_threads(cfg["cpu_threads"])
        torch.manual_seed(cfg["seed"])
        device = torch.device(cfg["device"])
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("只允许服务器 CUDA，禁止回退 CPU")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        actor, source = source_actor(cfg)
        learner = KeyframeIQL(actor, cfg, device)
        store = KeyframeIQLPipeline(cfg["data"], cfg["split_file"], actor.normalization,
            cfg["cache_gb"], cfg["graph_audit"], cfg, workers=cfg["loader_workers"],
            max_pending=4*(cfg["prefetch_batches"]+cfg["loader_lookahead_batches"]+1))
        (output/"STOP").unlink(missing_ok=True)
        previous = signal.signal(signal.SIGTERM, lambda *_: (output/"STOP").touch())
        run(learner, store, cfg, output, audit, source, args.resume, args.execution_migration, args.total_steps)
    finally:
        try:
            if store is not None:
                store.close()
        finally:
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
            lock.close()


if __name__ == "__main__":
    main()
