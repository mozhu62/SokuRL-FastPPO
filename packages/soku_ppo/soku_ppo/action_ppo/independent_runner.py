"""独立游戏采样进程与服务器学习器之间的整场 PPO 协调。"""
import time

import torch

from .independent_collectors import IndependentCollectors
from .json_io import write_json
from .learner import Rollout
from .model import contract
from .opponents import ExternalOpponents
from .remote_learner import decode
from .rollout_codec import unpack_rows


def run_independent(pids, actor, learner, config, graph, output, status, revision, spec, args, rng=None):
    from .parallel_runner import wait_for_both, merged_rollout, save_parallel_checkpoint
    import json
    if spec.mode == "selfplay":
        raise ValueError("当前独立语义动作采样支持游戏 CPU 或神 AI，对手不会被本机策略覆盖")
    external = ExternalOpponents(spec, pids, output)
    collectors = None
    paused, rollouts = [False, False], [Rollout(), Rollout()]
    log = (output/"training.jsonl").open("a", encoding="utf-8", buffering=1)
    last_report, started = 0., time.monotonic()
    try:
        log.write(json.dumps(dict(type="run_start", pids=pids, opponent_mode=spec.mode,
            graph_hash=graph.digest, initialization=status["initialization"], sampling="independent_processes"))+"\n")
        print(f"独立采样：两个游戏进程 / {spec.label} / 本机 {config['sampling']['device']} 推理、服务器更新", flush=True)
        if not wait_for_both(pids, output, status, spec):
            return
        started = time.monotonic()
        # 配置绝对路径供 Windows spawn 子进程使用，检查点仍保留原始配置。
        worker_config = dict(config, graph=str(graph.path.resolve()))
        collectors = IndependentCollectors(pids, actor, worker_config, output, graph, revision, learner.updates, rng)
        ready = set()
        while (len(ready) < 2 or not collectors.gpu_ready) and not (output/"STOP").exists():
            for index, message in collectors.poll():
                if message["type"] == "ready":
                    ready.add(index)
                    snapshot = message["snapshot"]
                    print(json.dumps(dict(type="sampler_ready", **{key: snapshot[key] for key in
                        ("pid", "worker_pid", "sampling_backend", "sampling_device")}), ensure_ascii=False), flush=True)
            if time.monotonic()-started > 120:
                raise TimeoutError("独立 GPU 采样器初始化超时")
        if (output/"STOP").exists():
            return
        external.start()
        status.update(external_ai_handshake=external.handshake, sampling=dict(config["sampling"],
            backend=collectors.backend, mode="independent_processes",
            inference_pid=collectors.gpu_process.pid if collectors.gpu_process else None,
            worker_pids=[p.pid for p in collectors.children]), phase="sampling")
        collectors.resume(actor, learner.updates, changed=False)
        while not (output/"STOP").exists():
            external.check()
            for index, message in collectors.poll():
                if message["type"] != "batch":
                    continue
                if paused[index] or message["version"] != learner.updates:
                    raise ValueError("独立采样轨迹重复或策略版本不一致，拒绝更新")
                for row in unpack_rows(decode(message["rows"])):
                    rollouts[index].append(row)
                rollouts[index].cut()
                paused[index] = True
                log.write(json.dumps(dict(type="match_end", env=index,
                    matches=message["snapshot"]["matches"], rows=len(rollouts[index].rows)))+"\n")
            if all(paused):
                combined = merged_rollout(rollouts)
                verified = all(w.get("full_matches", 0) > 0 and w.get("input_receipts", 0) > 0
                    and w.get("audit_records", {}).get("0", w.get("audit_records", {}).get(0, 0)) > 0
                    for w in collectors.windows)
                verified &= spec.mode != "external_ai" or external.handshake
                threshold = config["ppo"]["rollout_decisions"] if status["smoke_passed"] else 2
                changed = False
                if verified and len(combined.rows) >= threshold:
                    torch.save(dict(contract=contract(actor), sampling_envs=2, rows=combined.rows), output/"last_rollout.pt")
                    status.update(state="training", phase="ppo_update", paused=paused,
                        windows=collectors.windows, rollout_samples=[len(r.rows) for r in rollouts])
                    write_json(output/"status.json", status)
                    began = time.perf_counter()
                    update = learner.update(combined)
                    update.update(time=time.time(), revision=revision, update_seconds=time.perf_counter()-began,
                        terminal_samples=sum(bool(r["terminated"]) for r in combined.rows),
                        reward_sum=sum(r["reward"] for r in combined.rows))
                    write_json(output/"actor_update.json", update)
                    status.update(last_update=update, smoke_passed=True, phase="sampling", updates=learner.updates)
                    save_parallel_checkpoint(output/"last.pt", actor, learner, config, graph.digest, revision, collectors.rng)
                    write_json(output/"smoke_report.json", dict(passed=True, sampling_envs=2,
                        action_dim=contract(actor)["action_dim"], model_format=contract(actor)["format"],
                        input_debug_version=2, opponent_mode=spec.mode, external_ai_handshake=external.handshake,
                        worker_pids=[p.pid for p in collectors.children], learner_location=config.get("learner", {}).get("mode", "local"),
                        rollout_samples=len(combined.rows), updates=learner.updates,
                        completed_full_matches=[w["full_matches"] for w in collectors.windows]))
                    log.write(json.dumps(dict(type="update", **update))+"\n")
                    print(json.dumps(update), flush=True)
                    rollouts, changed = [Rollout(), Rollout()], True
                    if args.smoke_only or (args.max_updates and learner.updates >= args.max_updates):
                        break
                if not (output/"STOP").exists():
                    collectors.resume(actor, learner.updates, changed)
                    paused = [False, False]
            if time.monotonic()-last_report > 3:
                status.update(state="training" if status["smoke_passed"] else "live_smoke", updates=learner.updates,
                    windows=collectors.windows, paused=list(paused),
                    matches=[w.get("matches", 0) for w in collectors.windows],
                    full_matches=[w.get("full_matches", 0) for w in collectors.windows],
                    rollout_samples=[len(r.rows)+(0 if paused[i] else w.get("rollout_samples", 0))
                                     for i,(r,w) in enumerate(zip(rollouts,collectors.windows))])
                write_json(output/"status.json", status)
                last_report = time.monotonic()
    except KeyboardInterrupt:
        status["state"] = "stopped"
    except BaseException as error:
        status.update(state="failed", error=repr(error))
        raise
    finally:
        external.close()
        if collectors:
            collectors.close()
            status["windows"] = collectors.windows
        if status["state"] != "failed":
            save_parallel_checkpoint(output/"last.pt", actor, learner, config, graph.digest, revision,
                                     collectors.rng if collectors else rng)
            status["state"] = "stopped"
        status["updates"] = learner.updates
        write_json(output/"status.json", status)
        log.close()
