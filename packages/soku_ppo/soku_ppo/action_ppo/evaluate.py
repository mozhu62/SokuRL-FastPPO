"""只读离线策略实战入口，复用正式 Gate、Mask、Executor 和游戏回读。"""
import argparse
import gc
from datetime import datetime
import hashlib
from pathlib import Path
import time

import torch
import yaml

from soku_ppo.action_level.graph import ActionGraph
from soku_ppo.frame_stream import FrameStream
from .audit import Diagnostics, TransitionAudit
from .environment import DecisionEnvironment
from .json_io import write_json
from .model import AgentActorCritic, contract
from .evaluation_init import load_evaluation_policy
from .opponents import OpponentSpec, ExternalOpponent
from .outcomes import OutcomeRecorder, revision_manifest
from .session import DualSession

ROOT = Path(__file__).resolve().parents[2]


class EvaluationPolicy(AgentActorCritic):
    def __init__(self, selection):
        super().__init__()
        self.selection = selection

    @torch.inference_mode()
    def act(self, observation):
        distribution, _ = self.live_distribution(observation)
        action = (distribution.probs.argmax(-1) if self.selection == "greedy"
                  else distribution.sample())
        self.last_action_probabilities = distribution.probs[0].cpu().tolist()
        # 离线包里的 PPO 价值头没有训练；实战既不使用它评估实力，也不做更新。
        return (int(action.item()), float(distribution.log_prob(action).item()),
                0., float(distribution.entropy().item()))


class EvaluationOutcomes(OutcomeRecorder):
    def __init__(self, *args):
        super().__init__(*args)
        self.matches = []
        self.rounds = []

    def emit(self, kind, data):
        super().emit(kind, data)
        if kind == "match_end":
            self.matches.append(dict(data))
        elif kind == "round_end":
            self.rounds.append(dict(data))


def wait_for_opponent(pid, output, status, deadline, spec):
    stream = FrameStream(pid)
    try:
        while time.monotonic() < deadline and not (output / "STOP").exists():
            frames, _ = stream.read(require_resources=False)
            if frames:
                payload = frames[-1][1]
                if spec.accepts(payload):
                    return spec
                status.update(state="waiting_for_vs_com" if spec.mode == "cpu" else "waiting_for_vs_player",
                              waiting_reason=spec.waiting_reason(payload))
            write_json(output / "status.json", status)
            time.sleep(.1)
        return None
    finally:
        stream.close()


def main():
    parser = argparse.ArgumentParser(description="BC/IQL/PPO 固定权重实战；不训练、不保存新权重")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/reimu_noncard.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selection", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--matches", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--opponent", choices=("cpu", "external_ai"), default="cpu")
    parser.add_argument("--ai-source", type=Path)
    parser.add_argument("--ai-exe", type=Path)
    parser.add_argument("--ai-script", default="script/05_youmu_main.ai")
    parser.add_argument("--opponent-character", type=int, default=5,
                        help="对手角色：默认妖梦（5），游戏回读不匹配则拒绝接管")
    parser.add_argument("--capture-decisions", action="store_true",
                        help="只读保存真实 256 帧输入及原始 logits，用于离线定位策略问题")
    args = parser.parse_args()
    if args.matches <= 0 or args.seconds <= 0:
        parser.error("matches 和 seconds 必须大于零")
    if args.opponent == "external_ai" and (args.ai_source is None or args.ai_exe is None):
        parser.error("神 AI 测试必须提供 --ai-source 和 --ai-exe")
    output = (args.output or ROOT / "outputs/action_level" /
              ("inference_iql_" + datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("实战结果需要独立的空目录，不能覆盖训练实验")
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    opponent_config = dict(mode=args.opponent, character=args.opponent_character)
    if args.opponent == "external_ai":
        opponent_config["external_ai"] = dict(source=str(args.ai_source.resolve()),
            exe=str(args.ai_exe.resolve()), script=args.ai_script, character=args.opponent_character,
            profiles=config.get("opponent", {}).get("external_ai", {}).get("profiles"))
    spec = OpponentSpec(opponent_config)
    config["opponent"] = spec.config
    torch.set_num_threads(config["torch_threads"])
    torch.manual_seed(config["seed"])
    from soku_ppo.replay_precision import configure_policy_precision
    configure_policy_precision()
    policy, provenance = load_evaluation_policy(args.checkpoint, args.selection)
    if hasattr(policy, "decision_features") and not args.capture_decisions:
        from .keyframe_cpu import KeyframeCpuInference
        policy._live_accelerator = KeyframeCpuInference(policy)
    probe = None
    if args.capture_decisions:
        from .decision_probe import DecisionProbe
        probe = DecisionProbe(policy, output)
        policy = probe
    graph_path = Path(config["graph"])
    graph = ActionGraph(graph_path if graph_path.is_absolute() else ROOT / graph_path)
    actor_contract = policy.policy_contract() if hasattr(policy, "policy_contract") else contract()
    write_json(output / "run_config.json", dict(contract=actor_contract, config=config,
        pid=args.pid, mode="inference_only", selection=args.selection,
        initial_actor_provenance=provenance, optimizer_created=False, updates=0))
    revision = revision_manifest(output, config, graph.digest)
    audit, metrics = TransitionAudit(output), Diagnostics()
    outcomes = EvaluationOutcomes(output, 0, revision, spec.mode)
    external = ExternalOpponent(spec, args.pid, output)
    status = dict(state="starting", mode="inference_only", initialization=provenance["kind"],
        updates=0, optimizer_created=False, checkpoint=str(args.checkpoint.resolve()),
        selection=args.selection, opponent_mode=spec.mode, pid=args.pid,
        required_opponent_character=args.opponent_character,
        opponent_name="妖梦" if args.opponent_character == 5 else str(args.opponent_character))
    session = env = None
    started = time.monotonic()
    deadline = started + args.seconds
    reason = "duration_limit"
    last_publish = 0.
    gc_was_enabled = gc.isenabled()
    print(f"只推理实战：{output}；动作选择={args.selection}；最多 {args.matches} 场 / {args.seconds:g} 秒", flush=True)
    try:
        ready = wait_for_opponent(args.pid, output, status, deadline, spec)
        if ready is None:
            reason = "stopped" if (output / "STOP").exists() else "waiting_timeout"
            return
        status.pop("waiting_reason", None)
        # 神 AI 只绑定当前 PID 的 2P；CPU 默认路径不会创建神 AI 子进程。
        external.start()
        status["external_ai_handshake"] = external.handshake
        session = DualSession(args.pid, config["restart"], spec)
        env = DecisionEnvironment(session, policy, None, graph, audit, metrics,
                                  config["ppo"] | config["reward"], outcomes,
                                  decision_mode=config.get("decision_mode", "free"))
        # 与训练采样使用相同的 CPU 图和回收时机，避免比较时引入额外输入延迟。
        gc.collect()
        gc.disable()
        while time.monotonic() < deadline and not (output / "STOP").exists():
            external.check()
            # 只复用逐帧执行与审计，返回的训练 transition 立即丢弃，不建立 Rollout/Learner。
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                env.tick(timeout=min(5., max(.05, remaining)))
            except TimeoutError:
                # 到点收尾时剩余时间会缩到几十毫秒，此时读不到新帧属正常结束，不是故障。
                if time.monotonic() >= deadline:
                    reason = "duration_limit"
                    break
                raise
            if len(outcomes.matches) >= args.matches:
                reason = "match_limit"
                break
            if time.monotonic() - last_publish >= .5:
                status.update(state="evaluating", game_frame=env.last_states[0].frame,
                    rounds=len(outcomes.rounds), matches=len(outcomes.matches),
                    hp=[s.hp for s in env.last_states], scores=[s.score for s in env.last_states],
                    diagnostics=metrics.snapshot(audit), menu=session.menu_status())
                write_json(output / "status.json", status)
                last_publish = time.monotonic()
        if (output / "STOP").exists():
            reason = "stopped"
    except KeyboardInterrupt:
        reason = "interrupted"
    except BaseException as error:
        status.update(state="failed", error=repr(error))
        reason = "failed"
        raise
    finally:
        if gc_was_enabled:
            gc.enable()
        try:
            if env and env.last_states:
                env.abandon(env.last_states, "只推理实战结束")
        finally:
            try:
                if session:
                    session.release()
            finally:
                try:
                    external.close()
                finally:
                    if session:
                        session.close()
                    audit.close()
                    outcomes.close()
                    if probe:
                        status["decision_probe"] = probe.close()
        with args.checkpoint.open("rb") as stream:
            unchanged = hashlib.file_digest(stream, "sha256").hexdigest() == provenance["source_sha256"]
        report = dict(mode="inference_only", updates=0, optimizer_created=False,
            checkpoint_unchanged=unchanged, selection=args.selection, stop_reason=reason,
            opponent_mode=spec.mode, external_ai_handshake=external.handshake,
            required_opponent_character=args.opponent_character,
            duration_seconds=time.monotonic() - started, rounds=outcomes.rounds,
            matches=outcomes.matches, diagnostics=metrics.snapshot(audit),
            input_receipts=session.input_receipts if session else 0)
        write_json(output / "evaluation_report.json", report)
        status.update(state="failed" if reason == "failed" else "stopped",
                      stop_reason=reason, rounds=len(outcomes.rounds), matches=len(outcomes.matches),
                      diagnostics=report["diagnostics"], checkpoint_unchanged=unchanged)
        write_json(output / "status.json", status)
        print(f"实战结束：{reason}；报告：{output / 'evaluation_report.json'}", flush=True)


if __name__ == "__main__":
    main()
