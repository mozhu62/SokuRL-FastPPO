"""两个游戏窗口采样同一非卡牌 AgentAction 策略，按完整对局边界合并轨迹更新。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import time

import torch
import yaml
import psutil

from soku_ppo.action_level.graph import ActionGraph
from soku_ppo.game_instances import resolve_game_instances, save_instance_manifest
from .audit import Diagnostics, TransitionAudit
from .environment import DecisionEnvironment
from .outcomes import OutcomeRecorder, revision_manifest
from .offline_init import initialize_offline_actor
from .learner import Rollout
from .remote_learner import create_learner
from .model import contract
from .policy_factory import training_actor
from .opponents import OpponentSpec, ExternalOpponents, MODES
from .runner import ROOT, write_json
from .session import DualSession
from .pool import OpponentPool
from .resume import validate_resume, restore_training_state, record_resume, backup_before_reward_change
from soku_ppo.action_level.agent_actions import ACTION_DIM


def wait_for_both(pids, output, status, spec):
    from soku_ppo.frame_stream import FrameStream
    streams = [FrameStream(pid) for pid in pids]
    payloads = [None, None]
    last_report = 0.
    try:
        while not (output / "STOP").exists():
            for i, stream in enumerate(streams):
                frames, _ = stream.read(require_resources=False)
                if frames:
                    payloads[i] = frames[-1][1]
            status["windows"] = [
                {"pid": pid, "ready": bool(p and spec.accepts(p)),
                 "mode": int(p.battleMode) if p else None, "scene": int(p.sceneId) if p else None,
                 "submode": int(p.battleSubMode) if p else None,
                 "match_state": int(p.matchState) if p else None,
                 "in_battle": bool(p.inBattle) if p else None,
                 "waiting_reason": spec.waiting_reason(p),
                 "characters": [int(p.left.characterId), int(p.right.characterId)] if p else None}
                for pid, p in zip(pids, payloads)]
            if all(window["ready"] for window in status["windows"]):
                return True
            if time.monotonic() - last_report > 3:
                write_json(output / "status.json", status)
                last_report = time.monotonic()
            time.sleep(.05)
        return False
    finally:
        for stream in streams:
            stream.close()


def merged_rollout(per_window):
    combined = Rollout()
    # 每个窗口的时间轴独立，拼接前必须切断跨窗口的 GAE 递推。
    for rollout in per_window:
        rollout.cut()
        for row in rollout.rows:
            combined.append(row)
    return combined


def save_parallel_checkpoint(path, actor, learner, config, graph_hash, revision=None, sampling_rng=None):
    temporary = path.with_suffix(".tmp")
    torch.save({"contract": contract(actor), "sampling_envs": 2, "normalization": getattr(actor, "normalization", None), "weights": actor.state_dict(),
                "optimizer": learner.optimizer.state_dict(), "training_revision": revision, "initial_actor_provenance": getattr(actor,"initial_actor_provenance",None), "updates": learner.updates,
                "learner_state": learner.state_dict(),
                "config": config, "graph_hash": graph_hash, "rng": torch.get_rng_state(), "sampling_rng": sampling_rng}, temporary)
    temporary.replace(path)


def main(default_opponent=None):
    parser = argparse.ArgumentParser(description="双窗口灵梦非卡牌 Action PPO：共享模型，从零训练")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--pids", nargs=2, type=int, metavar=("PID_0", "PID_1"))
    target.add_argument("--game-roots", nargs=2, type=Path, metavar=("GAME_0", "GAME_1"))
    parser.add_argument("--launch-missing", action="store_true", help="仅在指定游戏目录缺少运行实例时启动窗口")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/reimu_noncard.yaml")
    parser.add_argument("--opponent", choices=MODES, default=default_opponent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path, help="仅接受本双窗口相同动作合同的实验的 last.pt")
    parser.add_argument("--allow-reward-change", action="store_true", help="显式修改续训奖励系数，备份旧检查点并重新采样")
    parser.add_argument("--init-offline", type=Path, help="新实验从当前语义动作离线 BC/IQL 初始化")
    parser.add_argument("--smoke-only", action="store_true", help="两个窗口均完成对局及一次 PPO 更新后退出")
    parser.add_argument("--max-updates", type=int, default=0)
    args = parser.parse_args()
    if args.launch_missing and not args.game_roots:
        parser.error("--launch-missing 需要 --game-roots")
    if args.max_updates < 0:
        parser.error("--max-updates 不能为负数")

    if args.resume and args.init_offline:
        parser.error("--resume 和 --init-offline 不能同时使用")
    if args.allow_reward_change and not args.resume:
        parser.error("--allow-reward-change 需要 --resume")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.opponent:
        config["opponent"] = dict(config.get("opponent", {}), mode=args.opponent)
    spec = OpponentSpec(config.get("opponent", {"mode": "cpu"}))
    output = (args.output or ROOT / "outputs/action_level" /
              (f"ppo_noncard_{spec.mode}_two_" + datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    if (output / "last.pt").exists() and not args.resume:
        parser.error("输出目录已有权重；从零训练请使用新目录")
    output.mkdir(parents=True, exist_ok=True)
    if args.game_roots:
        instances = resolve_game_instances(args.game_roots, launch_missing=args.launch_missing)
        pids = [row["game_pid"] for row in instances]
        save_instance_manifest(instances, output)
    else:
        pids = args.pids
        if any(pid <= 0 for pid in pids) or pids[0] == pids[1]:
            parser.error("必须提供两个不同的有效游戏 PID")
    torch.set_num_threads(config["torch_threads"])
    torch.set_num_interop_threads(1)
    from soku_ppo.replay_precision import configure_policy_precision
    configure_policy_precision()
    torch.manual_seed(config["seed"])
    graph_path = Path(config["graph"])
    if not graph_path.is_absolute():
        graph_path = ROOT / graph_path
    graph = ActionGraph(graph_path)
    actor = training_actor(config, args.resume or args.init_offline).cpu().eval()
    provenance = initialize_offline_actor(actor, args.init_offline) if args.init_offline else None
    initialization = "noncard_resume" if args.resume else provenance["kind"] if provenance else "random_scratch"
    learner = create_learner(actor, config, output)
    resume_changes = []
    reward_backup = None
    if args.resume:
        package = torch.load(args.resume, map_location="cpu", weights_only=True)
        resume_changes = validate_resume(package, contract(actor), config, args.resume, output, sampling_envs=2,
                                         allow_reward_change=args.allow_reward_change)
        reward_backup = backup_before_reward_change(args.resume, resume_changes)
        provenance = package.get("initial_actor_provenance")
        restore_training_state(actor, learner, package)
        record_resume(output, args.resume, learner.updates, resume_changes)

    actor.initial_actor_provenance = provenance
    write_json(output / "run_config.json", {"contract": contract(actor), "sampling_envs": 2,
               "config": config, "pids": pids, "graph_hash": graph.digest, "resume": str(args.resume) if args.resume else None,
               "resume_changes": resume_changes, "initial_actor_provenance": provenance})
    (output / "graph_snapshot.yaml").write_bytes(graph.path.read_bytes())
    (output / f"graph_{graph.digest}.json").write_bytes(graph.path.read_bytes())
    revision = revision_manifest(output, config, graph.digest)
    learner.producer_revision = revision
    recovered = learner.recover_pending_update() if args.resume and hasattr(learner, "recover_pending_update") else None
    if recovered:
        recovered.update(time=time.time(), revision=revision)
        save_parallel_checkpoint(output/"last.pt", actor, learner, config, graph.digest, revision,
                                 package.get("sampling_rng"))
        write_json(output/"actor_update.json", recovered)
        write_json(output/"pending_update_recovery.json", dict(status="recovered", update=learner.updates,
                   sampling_repeated=False, revision=revision))
        with (output/"training.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(dict(type="update", **recovered))+"\n")
    if reward_backup:
        # 权重和优化器照常续用，立即保存新配置，防止下次普通启动再次要求奖励迁移。
        save_parallel_checkpoint(output/"last.pt", actor, learner, config, graph.digest, revision,
                                 package.get("sampling_rng"))
        write_json(output/"reward_change.json", dict(checkpoint=str(args.resume), backup=str(reward_backup),
            updates=learner.updates, changes=[r for r in resume_changes if r["field"].startswith("reward.")],
            revision=revision, old_rollouts_reused=False, weights_and_optimizer="preserved"))
    pool = OpponentPool(output, actor, config["seed"]) if spec.mode == "selfplay" else None
    external = ExternalOpponents(spec, pids, output)
    status = {"state": "waiting_for_two_games", "updates": learner.updates,
              "smoke_passed": False, "initialization": initialization, "opponent_mode": spec.mode, "pids": pids,
              "training_revision": revision, "runtime_pid": os.getpid(), "runtime_create_time": psutil.Process().create_time(),
              "action_dim": ACTION_DIM,
              "learner_location": config.get("learner", {}).get("mode", "local"),
              "external_ai_handshake": False,
              "cpu_difficulty": {"requested": None, "verified": False, "set_by": "game_menu"} if spec.mode == "cpu" else None}
    if args.resume and (output / "smoke_report.json").exists():
        report = json.loads((output / "smoke_report.json").read_text(encoding="utf-8"))
        status["smoke_passed"] = bool(report.get("passed") and report.get("action_dim") == ACTION_DIM
                                      and report.get("input_debug_version") == 2
                                      and report.get("model_format") == contract(actor)["format"])
    if config.get("sampling", {}).get("mode") == "independent_processes":
        from .independent_runner import run_independent
        return run_independent(pids, actor, learner, config, graph, output, status, revision, spec, args,
                               package.get("sampling_rng") if args.resume else None)
    sessions, audits, metrics, envs = [], [], [], []
    outcomes = []
    rollouts = [Rollout(), Rollout()]
    seen_matches = [0, 0]
    paused = [False, False]
    last_fresh = [time.monotonic(), time.monotonic()]
    last_report = 0.
    log = (output / "training.jsonl").open("a", encoding="utf-8", buffering=1)
    try:
        log.write(json.dumps({"type": "run_start", "pids": pids, "opponent_mode": spec.mode, "graph_hash": graph.digest,
                              "initialization": initialization}, ensure_ascii=False) + "\n")
        print(f"等待两个窗口：{spec.label}；1P 灵梦，selfplay 时双方灵梦；PIDs={pids}", flush=True)
        if not wait_for_both(pids, output, status, spec):
            return
        external.start()
        status["external_ai_handshake"] = external.handshake
        for i, pid in enumerate(pids):
            session = DualSession(pid, config["restart"], spec)
            sessions.append(session)
            audit = TransitionAudit(output / f"env{i}")
            audits.append(audit)
            diagnostic = Diagnostics()
            metrics.append(diagnostic)
            opponent = pool.sample(actor)[0] if pool else None
            outcome = OutcomeRecorder(output, i, revision, spec.mode)
            outcomes.append(outcome)
            envs.append(DecisionEnvironment(session, actor, opponent, graph, audit, diagnostic,
                                            config["ppo"] | config["reward"], outcome,
                                            decision_mode=config.get("decision_mode", "free")))
        print(json.dumps({"output": str(output), "pids": pids, "model": contract(actor)["format"],
                          "initialization": initialization}, ensure_ascii=False), flush=True)
        last_fresh = [time.monotonic(), time.monotonic()]
        while not (output / "STOP").exists():
            external.check()
            for session in sessions:
                session.base.control.heartbeat = time.monotonic()
                if not session.base.control.ready():
                    raise KeyboardInterrupt("F10 已停止训练")
            for outcome in outcomes:
                outcome.update = learner.updates
            for i, env in enumerate(envs):
                if paused[i]:
                    continue
                try:
                    row, _, cut = env.tick(timeout=.005)
                except TimeoutError:
                    metrics[i].performance.poll_timeouts += 1
                    if time.monotonic() - last_fresh[i] > 30:
                        raise TimeoutError(f"窗口 {i}（PID {pids[i]}）30 秒未提供新鲜游戏状态")
                    continue
                last_fresh[i] = time.monotonic()
                if cut:
                    rollouts[i].cut()
                if row:
                    rollouts[i].append(row)
                if env.completed_matches > seen_matches[i]:
                    seen_matches[i] = env.completed_matches
                    paused[i] = True
                    sessions[i].release()
                    sessions[i].base.control.finish_menu_restart()
                    log.write(json.dumps({"type": "match_end", "env": i, "matches": seen_matches[i],
                                          "rows": len(rollouts[i].rows)}, ensure_ascii=False) + "\n")
            if all(paused):
                combined = merged_rollout(rollouts)
                ready = all(env.full_matches > 0 and audit.sides["0"] > 0 and session.input_receipts > 0
                            and (spec.mode != "selfplay" or (session.opponent_receipts > 0 and audit.sides["1"] > 0))
                            and (spec.mode != "external_ai" or external.handshake)
                            for env, audit, session in zip(envs, audits, sessions))
                threshold = 2 if not status["smoke_passed"] else config["ppo"]["rollout_decisions"]
                if ready and len(combined.rows) >= threshold:
                    torch.save({"contract": contract(actor), "sampling_envs": 2,
                                "rows": combined.rows}, output / "last_rollout.pt")
                    status.update(state="training", phase="ppo_update")
                    write_json(output / "status.json", status)
                    update_started = time.perf_counter()
                    update = learner.update(combined)
                    update.update(time=time.time(), revision=revision,
                                  terminal_samples=sum(bool(r["terminated"]) for r in combined.rows),
                                  reward_sum=sum(r["reward"] for r in combined.rows))
                    update["update_seconds"] = time.perf_counter() - update_started
                    write_json(output / "actor_update.json", update)
                    status["last_update"] = update
                    status["phase"] = "sampling"
                    if pool:
                        pool.save(actor, learner.updates)
                    save_parallel_checkpoint(output / "last.pt", actor, learner, config, graph.digest, revision)
                    log.write(json.dumps({"type": "update", **update}, ensure_ascii=False) + "\n")
                    first_verified_update = not status["smoke_passed"]
                    status["smoke_passed"] = True
                    if first_verified_update:
                        write_json(output / "smoke_report.json", {"passed": True, "sampling_envs": 2,
                                   "action_dim": ACTION_DIM, "mask_dim": ACTION_DIM, "opponent_mode": spec.mode,
                                   "model_format": contract(actor)["format"],
                                   "opponent_input_receipts": [s.opponent_receipts for s in sessions],
                                   "completed_full_matches": [env.full_matches for env in envs],
                                   "updates": learner.updates, "rollout_samples": len(combined.rows),
                                   "audit_records_by_window": [dict(audit.sides) for audit in audits],
                                   "input_receipts_by_window": [session.input_receipts for session in sessions],
                                   "cpu_difficulty": status["cpu_difficulty"],
                                   "input_debug_version": 2,
                                   "external_ai_handshake": external.handshake,
                                   "no_pretrained_weights": not (args.resume or provenance)})
                    rollouts = [Rollout(), Rollout()]
                    print(json.dumps(update), flush=True)
                    if args.smoke_only or (args.max_updates and learner.updates >= args.max_updates):
                        break
                paused = [False, False]
                if pool:
                    for env in envs:
                        env.opponent = pool.sample(actor)[0]
                last_fresh = [time.monotonic(), time.monotonic()]
            if time.monotonic() - last_report > 3:
                status.update(state="training" if status["smoke_passed"] else "live_smoke",
                              updates=learner.updates, matches=[env.completed_matches for env in envs],
                              full_matches=[env.full_matches for env in envs],
                              rollout_samples=[len(rollout.rows) for rollout in rollouts],
                              paused=paused, windows=[{"pid": pids[i], "dropped_frames": sessions[i].dropped,
                                   "input_receipts": sessions[i].input_receipts,
                                   "menu": sessions[i].menu_status(),
                                   "diagnostics": metrics[i].snapshot(audits[i])} for i in range(2)])
                write_json(output / "status.json", status)
                for audit in audits:
                    audit.flush_summary()
                last_report = time.monotonic()
    except KeyboardInterrupt:
        status["state"] = "stopped"
    except BaseException as error:
        status.update(state="failed", error=repr(error))
        raise
    finally:
        if len(envs) == 2:
            status.update(matches=[env.completed_matches for env in envs],
                          full_matches=[env.full_matches for env in envs],
                          rollout_samples=[len(rollout.rows) for rollout in rollouts], paused=paused)
            status["windows"] = [{"pid": pids[i], "dropped_frames": sessions[i].dropped,
                                  "input_receipts": sessions[i].input_receipts, "menu": sessions[i].menu_status(),
                                  "diagnostics": metrics[i].snapshot(audits[i])} for i in range(2)]
        for env in envs:
            if env.last_states:
                env.abandon(env.last_states, "采样器停止")
        for session in sessions:
            session.close()
        external.close()
        for audit in audits:
            audit.close()
        for outcome in outcomes:
            outcome.close()
        if status["state"] != "failed":
            save_parallel_checkpoint(output / "last.pt", actor, learner, config, graph.digest, revision)
            status["state"] = "stopped"
        status["updates"] = learner.updates
        write_json(output / "status.json", status)
        log.close()


if __name__ == "__main__":
    main()
