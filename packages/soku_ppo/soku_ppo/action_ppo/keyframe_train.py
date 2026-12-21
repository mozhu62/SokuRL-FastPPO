"""服务器专用 BC：连续历史窗口上下文、多帧监督、原生动作切换关键帧加权。"""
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
from .json_io import write_json
from .frame_history import FRAME_HISTORY
from .keyframe_data import GraphAlignmentError
from .keyframe_model import KeyframeActorCritic
from .keyframe_labels import SCHEMA, IGNORE
from .keyframe_preflight import require_audit
from .keyframe_sampling import KeyframeReplayPipeline
from .keyframe_prefetch import KeyframeBatchPrefetch
from .keyframe_performance import TrainingPerformance, resume_performance_changes
from .keyframe_warmup import preload_replays
from soku_ppo.action_level.graph import ActionGraph

KIND = "action_keyframe_bc_v7"


def loss_and_metrics(logits, targets, weights, keyframes, *, include_metrics=True):
    losses = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(),
        ignore_index=IGNORE, reduction="none").reshape_as(targets)
    loss = (losses * weights).sum() / weights.sum().clamp_min(1)
    if not include_metrics:
        return loss, {}
    valid = targets != IGNORE
    correct = logits.argmax(-1) == targets
    # 日志/验证才读取分类统计，合并为一次设备同步；每步 loss 和梯度安全检查仍保留。
    values = torch.stack((valid.sum(), keyframes.sum(), (correct & valid).sum(),
                          (correct & keyframes).sum())).detach().cpu().tolist()
    return loss, dict(zip(("supervised_frames", "keyframes", "correct", "keyframe_correct"), values))


@torch.inference_mode()
def validate(model, store, cfg, device):
    model.eval()
    counts = Counter()
    nll = 0.
    prefetch = KeyframeBatchPrefetch(store, cfg, 0, device, validation=True)
    try:
        for index in range(cfg["validation_batches"]):
            batch = prefetch.get()
            if batch.step != index:
                raise RuntimeError("验证预取批次顺序不匹配")
            logits, _ = model(batch.observation, burn_in=FRAME_HISTORY-1, objects_are_supervised=True)
            loss, measured = loss_and_metrics(logits, batch.targets, batch.weights, batch.keyframes)
            counts.update(measured)
            nll += float(loss) * measured["supervised_frames"]
    finally:
        prefetch.close()
    return dict(nll=nll/max(1, counts["supervised_frames"]), **counts,
        accuracy=counts["correct"]/max(1, counts["supervised_frames"]),
        keyframe_accuracy=counts["keyframe_correct"]/max(1, counts["keyframes"]))


def _run(model, optimizer, params, store, cfg, device, output, preflight, step, samples, best,
         resume, performance_changes):
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path(__file__).parent.glob("keyframe_*.py")}
    if resume:
        previous = output / "run_config.json"
        if previous.exists():
            previous.replace(output / f"run_config_before_resume_{step}_{time.time_ns()}.json")
        with (output / "resume_audit.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(dict(step=step, time=time.time(), performance_changes=performance_changes,
                optimizer_restored=True, rng_restored=True, sampling_and_objective_unchanged=True),
                ensure_ascii=False)+"\n")
    write_json(output / "run_config.json", dict(config=cfg, contract=model.policy_contract(), sources=sources,
        parameter_count=sum(p.numel() for p in model.parameters()), initialization="resume" if resume else "random_scratch",
        graph_sha256=store.graph.digest, graph_alignment="stop_on_unresolved_source_routes",
        full_audit_processed=preflight["processed"], full_audit_issues=preflight["issues"],
        frozen_label_cache=preflight["label_cache"],
        previous_raw_keys_input=False, graph_used_to_delete_labels=False,
        objective="frame_CE_weighted_by_native_and_control_keyframes", critic_trained=False,
        pipeline="parallel_replays_grouped_gather_pinned_cuda_prefetch_v1"))
    status = dict(state="training", steps=step, supervised_frames=samples, kind=KIND,
        contract=model.policy_contract(), local_training=False)

    def save():
        actor = dict(kind=KIND, contract=model.policy_contract(), normalization=model.normalization,
            weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
            steps=step, supervised_frames=samples, best_nll=best, config=cfg, critic_trained=False)
        full = dict(actor, optimizer=optimizer.state_dict(), rng_cpu=torch.get_rng_state(),
                    rng_cuda=torch.cuda.get_rng_state_all())
        for name, data in (("last_offline", full), ("pretrained", actor)):
            temporary = output / (name + ".tmp")
            torch.save(data, temporary)
            temporary.replace(output / (name + ".pt"))

    log = (output / "training.jsonl").open("a", encoding="utf-8", buffering=1)
    prefetch = None
    speed = TrainingPerformance(step, samples)
    try:
        write_json(output / "status.json", status)
        if cfg.get("preload_replays", False) and step < cfg["steps"]:
            def publish_preload(data):
                status.update(state="preloading_replays", preload=data)
                write_json(output / "status.json", status)
                print(json.dumps(dict(type="preload", **data), ensure_ascii=False), flush=True)
            preload_replays(store, preflight["frames"], publish_preload, lambda: (output / "STOP").exists())
            status["state"] = "training"
            write_json(output / "status.json", status)
        # 吞吐从预热结束后计时；一次准备时间独立保留在 preload.seconds 中。
        speed = TrainingPerformance(step, samples)
        if step < cfg["steps"] and not (output / "STOP").exists():
            prefetch = KeyframeBatchPrefetch(store, cfg, step, device)
        while step < cfg["steps"] and not (output / "STOP").exists():
            started = time.perf_counter()
            batch = prefetch.get()
            if batch.step != step:
                raise RuntimeError("训练预取步数与优化器步数不匹配")
            logging = (step+1) % cfg["log_interval"] == 0 or step == 0
            compute_start = torch.cuda.Event(enable_timing=True)
            compute_end = torch.cuda.Event(enable_timing=True)
            compute_start.record(torch.cuda.current_stream(device))
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.get("amp", True)):
                logits, _ = model(batch.observation, burn_in=FRAME_HISTORY-1, objects_are_supervised=True)
                loss, measured = loss_and_metrics(logits, batch.targets, batch.weights, batch.keyframes,
                                                  include_metrics=logging)
            if not torch.isfinite(loss):
                raise FloatingPointError("BC loss 非有限，停止保存损坏模型")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            compute_end.record(torch.cuda.current_stream(device))
            step += 1
            samples += batch.metrics["supervised_frames"]
            speed.append(batch, compute_start, compute_end)
            if logging:
                performance = speed.publish(step, samples, device)
                status.update(steps=step, supervised_frames=samples, loss=float(loss.detach()),
                    grad_norm=float(grad), batch_seconds=time.perf_counter()-started, batch_metrics=measured,
                    performance=performance, data_report=store.report())
                write_json(output / "status.json", status)
                row = dict(type="train", time=time.time(), **status)
                log.write(json.dumps(row, ensure_ascii=False)+"\n")
                print(json.dumps(dict(type="train", step=step, loss=status["loss"],
                    **performance), ensure_ascii=False), flush=True)
            if step % cfg["validation_interval"] == 0:
                # 暂停训练预取后再访问同一 LRU；重建按 step 派生的队列不会改变续训抽样。
                prefetch.close()
                prefetch = None
                validation_started = time.perf_counter()
                result = validate(model, store, cfg, device)
                result["validation_seconds"] = time.perf_counter()-validation_started
                log.write(json.dumps(dict(type="validation", step=step, **result), ensure_ascii=False)+"\n")
                status["validation"] = result
                if result["nll"] < best:
                    best = result["nll"]
                    save()
                    (output / "best_pretrained.pt").write_bytes((output / "pretrained.pt").read_bytes())
                if step < cfg["steps"] and not (output / "STOP").exists():
                    prefetch = KeyframeBatchPrefetch(store, cfg, step, device)
            if step % cfg["save_interval"] == 0:
                save()
        status["state"] = "completed" if step >= cfg["steps"] else "stopped"
    except KeyboardInterrupt:
        status["state"] = "stopped"
    except BaseException as error:
        status.update(state="failed", error=repr(error))
        if isinstance(error, GraphAlignmentError):
            status["state"] = "data_alignment_required"
            write_json(output / "pending_graph_alignment.json", error.report)
        raise
    finally:
        # 清理失败也必须尝试落盘已完成的更新；不能因后台任务阻塞而丢掉最后模型。
        try:
            if prefetch is not None:
                prefetch.close()
        finally:
            if status["state"] in ("completed", "stopped"):
                save()
            status.update(steps=step, supervised_frames=samples, data_report=store.report())
            write_json(output / "status.json", status)
            write_json(output / "conversion_report.json", dict(replays=store.seen,
                graph_filtered_labels=False, label_schema=SCHEMA, runtime_execution_certified=False,
                data_report=store.report()))
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if os.name == "nt":
        raise RuntimeError("用户禁止本机训练；请在 Linux 服务器启动本入口")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg.get("label_schema") != SCHEMA or cfg.get("history") != FRAME_HISTORY:
        raise ValueError(f"只接受 {FRAME_HISTORY} 帧历史和 GameAction 切换标签合同")
    for key in ("steps", "batch_size", "sequence_length", "validation_batches", "validation_interval",
                "save_interval", "log_interval", "cpu_threads"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(key + " 必须为正整数")
    for key, default, lower in (("loader_workers", 4, 0), ("loader_lookahead_batches", 4, 0),
                                ("prefetch_batches", 3, 1)):
        if type(cfg.get(key, default)) is not int or cfg.get(key, default) < lower:
            raise ValueError(key + " 超出允许范围")
    if cfg.get("keyframe_weight", 1) < 1 or not 0 < cfg["cache_gb"] < float("inf"):
        raise ValueError("关键帧权重和缓存预算必须为正")
    if type(cfg.get("preload_replays", False)) is not bool:
        raise ValueError("preload_replays 必须是布尔值")
    preflight = require_audit(cfg, ActionGraph())
    output = Path(cfg["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (output / "training.lock").open("a")
    store = None
    previous_handler = None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint = output / "last_offline.pt"
        if checkpoint.exists() != args.resume:
            raise ValueError("已有实验必须 --resume；新实验不得伪装续训")
        normalization = json.loads(Path(cfg["normalization"]).read_text(encoding="utf-8"))
        torch.manual_seed(cfg["seed"])
        torch.set_num_threads(cfg["cpu_threads"])
        device = torch.device(cfg["device"])
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("只允许服务器 CUDA 训练，禁止回退 CPU")
        model = KeyframeActorCritic(normalization).to(device)
        model.critic.requires_grad_(False)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=cfg["learning_rate"], weight_decay=cfg.get("weight_decay", 0.0001))
        step, samples, best, changes = 0, 0, float("inf"), {}
        if args.resume:
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
            if saved.get("kind") != KIND or saved.get("contract") != model.policy_contract():
                raise ValueError("续训架构或关键帧合同变化")
            changes = resume_performance_changes(saved["config"], cfg)
            model.load_state_dict(saved["weights"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            step, samples, best = saved["steps"], saved["supervised_frames"], saved["best_nll"]
            torch.set_rng_state(saved["rng_cpu"].cpu())
            torch.cuda.set_rng_state_all([v.cpu() for v in saved["rng_cuda"]])
            del saved
        pending = 4 * (cfg.get("prefetch_batches", 3) + cfg.get("loader_lookahead_batches", 4) + 1)
        store = KeyframeReplayPipeline(cfg["data"], cfg["split_file"], normalization, cfg["cache_gb"],
            cfg["graph_audit"], workers=cfg.get("loader_workers", 4), max_pending=pending)
        (output / "STOP").unlink(missing_ok=True)
        previous_handler = signal.signal(signal.SIGTERM, lambda *_: (output / "STOP").touch())
        _run(model, optimizer, params, store, cfg, device, output, preflight, step, samples, best,
             args.resume, changes)
    finally:
        try:
            if store is not None:
                store.close()
        finally:
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)
            lock.close()


if __name__ == "__main__":
    main()
