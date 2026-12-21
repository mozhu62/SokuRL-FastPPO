"""木桩链路验证：复用真实采样/入库/学习器，仅收窄动作和奖励。"""
import copy
from dataclasses import replace

import torch

from . import checkpoint
from .bridge_control import BridgeControl
from .config import validate
from .decision_rules import input_signature
from .frame_capture import CapturedFrameStream
from .goal_metrics import REWARD_COEFFICIENTS
from .independent_inference import IndependentInference
from .joint_actions import controller_input
from .opponent_bridge import OpponentBridge
from .runtime import Runtime


def configure_dummy(config, output):
    config = copy.deepcopy(config)
    config["paths"]["output"] = str(output)
    config["environment"].update(opponent="dummy", battle_mode=3, battle_submode=1,
                                  cpu_difficulty_label="静止木桩：2P 无控制输入")
    config["actor"].update(inference_mode="independent")
    config["learner"]["mode"] = "local"
    config["ppo"].update(bc_warmup_matches=0, critic_only_updates=0, freeze_encoder_updates=0,
                        training_preset="joint", frozen_modules=[],
                        filter_redundant_hitstop=False, require_clean_rounds=False,
                        update_on_match_end=False, update_on_round_end=False, rollout_steps=256)
    for name in REWARD_COEFFICIENTS.values():
        config["rewards"][name] = 0.0
    config["rewards"]["damage_dealt"] = .001
    config["ppo_debug"] = {"enabled": True, "reward_overlay": False}
    validate(config)
    return config


class DummyRuntime(Runtime):
    detailed_status = False

    def __init__(self, config, source, pid, attack="b"):
        self.target_pid, self.env_id = pid, 0
        buttons = {"a": (0, 0, 1, 0, 0, 0), "b": (0, 0, 0, 1, 0, 0)}
        self.allowed_raw = [raw for raw in range(144)
                            if controller_input(raw) in ((0, 0, 0, 0, 0, 0), buttons[attack])]
        # 木桩是独立实验；仅继承权重，清空旧任务优化器/计数/固定状态探针。
        source_package = checkpoint.load(source, config)
        package = dict(source_package, config=copy.deepcopy(config), optimizer=None, learner_rng=None,
                       actor_rng=None, policy_version=0, updates=0, env_steps=0, game_frames=0,
                       bc_warmup_matches_completed=0, critic_warmup_until=0,
                       opponent={"kind": "dummy", "game_pid": pid, "attack": attack})
        package.pop("debug_policy_probe", None)
        super().__init__(config, initial_package=package)
        self.generator = torch.Generator(device="cpu").manual_seed(config["seed"])
        self.recorder.event("dummy_setup", source=str(source), allowed_actions=self.allowed_raw,
                            only_damage_reward=True, inherited_optimizer=False)

    def _create_control(self):
        # 即使神 AI 当前恰好不按键，也不能把它当作静止木桩。
        bridge = OpponentBridge(self.target_pid)
        try:
            state = bridge.snapshot()
            if state["sender_pid"] and state["heartbeat_age_ms"] < 2000:
                raise RuntimeError("木桩测试拒绝接入：此 PID 的神 AI 仍有心跳，请先停止神 AI")
        finally:
            bridge.close()
        return BridgeControl(self.config, self.target_pid)

    def _create_stream(self):
        return CapturedFrameStream(self.target_pid, self.live_diagnostics)

    def _create_inference(self, model):
        return IndependentInference(model, self.device,
                                    cuda_graph=bool(self.config["actor"].get("tcn_cuda_graph", True)),
                                    amp=bool(self.config["actor"].get("amp", False)),
                                    fused_single_frame=self.config["actor"].get("fused_single_frame", True))

    def _decision_observation(self, live):
        observation = dict(live.observation)
        observation["action_mask"] = torch.tensor(
            [raw in self.allowed_raw for raw in self.package["spec"]["action_ids"]], dtype=torch.bool)
        return replace(live, observation=observation)

    def _ingest(self, serial, payload):
        if payload.inBattle and int(payload.matchState) == 2:
            if not self._roles_valid(payload):
                raise RuntimeError("木桩测试只允许本地 VS PLAYER：1P 灵梦 / 2P 妖梦")
            if any(input_signature(payload.right)):
                raise RuntimeError("检测到 2P 控制输入，木桩不再静止；已停止测试，未伪造奖励")
        super()._ingest(serial, payload)

    def _decide(self, serial, payload):
        if self.future is not None:
            self.control.release_battle()
            return
        super()._decide(serial, payload)
