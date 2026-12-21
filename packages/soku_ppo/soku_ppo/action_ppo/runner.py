import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import torch
import yaml
from soku_ppo.action_level.graph import ActionGraph
from .audit import TransitionAudit, Diagnostics
from .environment import DecisionEnvironment
from .outcomes import OutcomeRecorder, revision_manifest
from .offline_init import initialize_offline_actor
from .learner import Learner, Rollout
from .remote_learner import create_learner
from .model import contract
from .policy_factory import training_actor
from soku_ppo.action_level.agent_actions import ACTION_DIM
from .pool import OpponentPool
from .opponents import MODES, OpponentSpec, ExternalOpponent
from .resume import validate_resume, restore_training_state, record_resume

ROOT = Path(__file__).resolve().parents[2]
from .json_io import write_json


def save_checkpoint(path, actor, learner, config, graph_hash, revision=None):
    temporary = path.with_suffix(".tmp")
    torch.save({"contract": contract(actor), "normalization": getattr(actor, "normalization", None), "weights": actor.state_dict(), "optimizer": learner.optimizer.state_dict(), "training_revision": revision, "initial_actor_provenance": getattr(actor,"initial_actor_provenance",None),
                "updates": learner.updates, "config": config, "graph_hash": graph_hash,
                "learner_state": learner.state_dict(),
                "rng": torch.get_rng_state()}, temporary)
    temporary.replace(path)


def wait_for_game(pid, output, status, spec):
    from soku_ppo.frame_stream import FrameStream
    stream = FrameStream(pid)
    last_report = 0.
    try:
        while not (output / "STOP").exists():
            frames, _ = stream.read(require_resources=False)
            if frames:
                p = frames[-1][1]
                if spec.accepts(p):
                    return True
                status.update(state="waiting_for_vs_com" if spec.mode == "cpu" else "waiting_for_vs_player",
                              mode=int(p.battleMode), submode=int(p.battleSubMode), scene=int(p.sceneId),
                              match_state=int(p.matchState), waiting_reason=spec.waiting_reason(p),
                              characters=[int(p.left.characterId), int(p.right.characterId)])
            if time.monotonic() - last_report > 3:
                write_json(output / "status.json", status)
                last_report = time.monotonic()
            time.sleep(.05)
        return False
    finally:
        stream.close()


def main():
    parser = argparse.ArgumentParser(description="灵梦非卡牌 AgentAction PPO：默认游戏 CPU，显式选择神 AI")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/reimu_noncard.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--opponent", choices=MODES, help="默认 cpu；external_ai 显式启动神 AI；selfplay 使用灵梦策略池")
    parser.add_argument("--ai-source", type=Path)
    parser.add_argument("--ai-exe", type=Path)
    parser.add_argument("--ai-script", help="神 AI 脚本相对 source 的路径")
    parser.add_argument("--ai-character", type=int, help="神 AI 脚本对应的 2P 角色 ID")
    parser.add_argument("--resume", type=Path, help="仅接受本实验自身的 相同动作/观测合同的 checkpoint")
    parser.add_argument("--init-offline", type=Path, help="新实验从当前语义动作离线 BC/IQL 初始化")
    parser.add_argument("--smoke-only", action="store_true", help="完成真实完整对局及一次更新后退出")
    parser.add_argument("--max-updates", type=int, default=0, help="0 表示持续训练；Ctrl+C、F10 或 STOP 文件停止")
    args = parser.parse_args()
    if args.resume and args.init_offline:
        parser.error("--resume 和 --init-offline 不能同时使用")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    opponent_config = config.setdefault("opponent", {"mode": "cpu"})
    if args.opponent:
        opponent_config["mode"] = args.opponent
    ai_overrides = {"source": args.ai_source, "exe": args.ai_exe, "script": args.ai_script, "character": args.ai_character}
    if any(value is not None for value in ai_overrides.values()):
        if opponent_config.get("mode", "cpu") != "external_ai":
            parser.error("--ai-* 参数需配合 --opponent external_ai；不能隐式启动神 AI")
        settings = opponent_config.setdefault("external_ai", {})
        settings.update({key: str(value) if isinstance(value, Path) else value
                         for key, value in ai_overrides.items() if value is not None})
    spec = OpponentSpec(opponent_config)
    output = (args.output or ROOT / "outputs/action_level" / ("ppo_noncard_" + datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    if (output / "last.pt").exists() and not args.resume:
        raise ValueError("输出目录已有权重；新实验必须使用新目录")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["torch_threads"])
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
    if args.resume:
        package = torch.load(args.resume, map_location="cpu", weights_only=True)
        resume_changes = validate_resume(package, contract(actor), config, args.resume, output, sampling_envs=1)
        provenance = package.get("initial_actor_provenance")
        restore_training_state(actor, learner, package)
        record_resume(output, args.resume, learner.updates, resume_changes)
    actor.initial_actor_provenance = provenance
    write_json(output / "run_config.json", {"contract": contract(actor), "config": config, "pid": args.pid,
               "graph_hash": graph.digest, "resume_changes": resume_changes, "initial_actor_provenance": provenance})
    (output / "graph_snapshot.yaml").write_bytes(graph.path.read_bytes())
    (output / f"graph_{graph.digest}.json").write_bytes(graph.path.read_bytes())
    revision = revision_manifest(output, config, graph.digest)
    pool = OpponentPool(output, actor, config["seed"]) if spec.mode == "selfplay" else None
    opponent, opponent_name = pool.sample(actor) if pool else (None, spec.label)
    external = ExternalOpponent(spec, args.pid, output)
    audit = TransitionAudit(output)
    metrics = Diagnostics()
    rollout = Rollout()
    session = env = None
    outcome = OutcomeRecorder(output, 0, revision, spec.mode)
    status = {"state": "starting", "updates": learner.updates, "smoke_passed": False, "initialization": initialization,
              "training_revision": revision, "opponent_mode": spec.mode, "opponent": opponent_name,
              "cpu_difficulty": {"requested": None, "verified": False, "set_by": "game_menu"} if spec.mode == "cpu" else None}
    log = (output / "training.jsonl").open("a", encoding="utf-8", buffering=1)
    last_status = 0.
    seen_matches = 0
    try:
        log.write(json.dumps({"type": "run_start", "opponent_mode": spec.mode, "opponent_config": opponent_config, "graph_hash": graph.digest,
                              "updates": learner.updates, "resume": str(args.resume) if args.resume else None}, ensure_ascii=False) + "\n")
        print(f"对手：{spec.label}；等待 {'VS COM（1P 灵梦）' if spec.mode == 'cpu' else 'VS PLAYER（角色须匹配配置）'}", flush=True)
        if not wait_for_game(args.pid, output, status, spec):
            return
        from .session import DualSession
        session = DualSession(args.pid, config["restart"], spec)
        external.start()
        env = DecisionEnvironment(session, actor, opponent, graph, audit, metrics, config["ppo"] | config["reward"],
                                  outcome, decision_mode=config.get("decision_mode", "free"))
        print(json.dumps({"output": str(output), "format": contract(actor)["format"], "initialization": initialization}, ensure_ascii=False), flush=True)
        while not (output / "STOP").exists():
            external.check()
            outcome.update = learner.updates
            row, terminal, cut = env.tick()
            if cut:
                rollout.cut()
            if row:
                rollout.append(row)
            # 第一份更新等完整对局通过；后续仅在回合边界更新，不让优化器暂停正在执行的 command。
            enough = len(rollout.rows) >= config["ppo"]["rollout_decisions"]
            opponent_ready = (spec.mode == "cpu" or (spec.mode == "external_ai" and external.handshake)
                              or (spec.mode == "selfplay" and session.opponent_receipts > 0 and audit.sides["1"] > 0))
            full_match_ready = (env.full_matches > 0 and audit.sides["0"] > 0
                                and session.input_receipts > 0 and opponent_ready)
            remote_update = config.get("learner", {}).get("mode") == "remote"
            update_boundary = env.completed_matches > seen_matches if remote_update else terminal
            if ((update_boundary and enough and status["smoke_passed"]) or
                    (full_match_ready and not status["smoke_passed"] and len(rollout.rows) >= 2)):
                session.release()
                rollout.cut()
                torch.save({"contract": contract(actor), "rows": rollout.rows}, output / "last_rollout.pt")
                update = learner.update(rollout)
                update.update(time=time.time(), revision=revision,
                              terminal_samples=sum(bool(r["terminated"]) for r in rollout.rows),
                              reward_sum=sum(r["reward"] for r in rollout.rows))
                write_json(output / "actor_update.json", update)
                status["last_update"] = update
                rollout = Rollout()
                if pool:
                    pool.save(actor, learner.updates)
                save_checkpoint(output / "last.pt", actor, learner, config, graph.digest, revision)
                status["smoke_passed"] = True
                write_json(output / "smoke_report.json", {
                    "model_format": contract(actor)["format"],
                    "passed": True, "actor_outputs": ACTION_DIM, "mask_dim": ACTION_DIM,
                    "decision_mode": env.decision_mode, "mask_enforced": env.decision_mode == "graph",
                    "completed_full_matches": env.full_matches, "updates": learner.updates,
                    "rollout_samples": update["samples"], "audit_records": sum(audit.results.values()),
                    "audit_records_by_side": dict(audit.sides), "opponent_input_receipts": session.opponent_receipts,
                    "opponent_mode": spec.mode, "external_ai_handshake": external.handshake,
                    "input_receipts": session.input_receipts,
                    "cpu_difficulty": status["cpu_difficulty"],
                    "command_lock": "input_transaction_only", "discount_unit": "game_frame",
                    "no_pretrained_weights": not (args.resume or provenance),
                    "limitations": "只验证训练控制链能完整跑通，不代表所有 Graph 边均实机可靠"})
                log.write(json.dumps({"type": "update", **update, **metrics.snapshot(audit)}) + "\n")
                print(json.dumps(update), flush=True)
                if args.smoke_only or (args.max_updates and learner.updates >= args.max_updates):
                    break
            if env.completed_matches != seen_matches:
                seen_matches = env.completed_matches
                if pool:
                    env.opponent, opponent_name = pool.sample(actor)
                log.write(json.dumps({"type": "opponent", "match": seen_matches, "opponent": opponent_name}) + "\n")
            if time.monotonic() - last_status > 3:
                status.update(state="training" if status["smoke_passed"] else "live_smoke", updates=learner.updates,
                    rounds=env.completed_rounds, matches=env.completed_matches, full_matches=env.full_matches,
                    rollout_samples=len(rollout.rows), opponent=opponent_name, dropped_frames=session.dropped,
                    game_frame=env.last_states[0].frame, diagnostics=metrics.snapshot(audit))
                write_json(output / "status.json", status)
                audit.flush_summary()
                last_status = time.monotonic()
    except KeyboardInterrupt:
        status["state"] = "stopped"
    except BaseException as error:
        status.update(state="failed", error=repr(error))
        raise
    finally:
        try:
            if env and env.last_states:
                env.abandon(env.last_states, "采样器停止")
        finally:
            try:
                external.close()
            finally:
                if session:
                    session.close()
        if status["state"] != "failed":
            save_checkpoint(output / "last.pt", actor, learner, config, graph.digest, revision)
            status["state"] = "stopped"
        status.update(updates=learner.updates, diagnostics=metrics.snapshot(audit))
        write_json(output / "status.json", status)
        audit.close()
        outcome.close()
        log.close()


if __name__ == "__main__":
    main()
