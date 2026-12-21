"""当前 144 动作架构的奖励、边界、目标函数及最小学习回归。"""
import copy
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT.parent / "soku_ai", ROOT.parent / "soku_iql"):
    sys.path.insert(0, str(directory))

import torch
from soku_ai.live.shared_state import StatePayload
from soku_ppo.config import load_config
from soku_ppo.rewards import RewardEngine, outcome_between
from soku_ppo.wrong_block_reward import wrong_block_started
from soku_ppo.rollout import advantages
from soku_ppo.ppo_objective import clipped_policy_terms
from soku_ppo.ppo_debug import check_buffer, report_update, action_label
from soku_ppo.policy_masking import normalize_policy_advantages
from soku_ppo.joint_actions import controller_input
from soku_ppo.sample_acceptance import classify_sample
from soku_ppo import checkpoint
from soku_ppo.input_schema import observation_shapes, observation_dtype
from soku_ppo.model_transfer import make_spec
from soku_ppo.models import ActorCritic
from soku_ppo.rollout import Rollout
from soku_ppo.config import config_hash, validate
from soku_ppo.segment_replay import forward_segments
from soku_ppo.trainer import update
from soku_ppo.parallel_rollout import merge_rollouts


def frames():
    before = StatePayload()
    before.gameProcessId = 1
    before.currentRound = 1
    before.inBattle = before.initialized = 1
    before.matchState = 2
    before.battleFrame = 100
    before.left.hp = before.right.hp = 10000
    before.left.currentSpirit = before.right.currentSpirit = 1000
    after = copy.deepcopy(before)
    after.battleFrame += 1
    return before, after


def toy_learning(updates=100):
    """固定观测的一步环境；与生产共用 GAE、优势归一化及 PPO-Clip 目标。"""
    torch.manual_seed(17)
    logits = torch.nn.Parameter(torch.zeros(2))
    value = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.Adam([logits, value], lr=.03, eps=1e-5)
    history = []
    for step in range(updates):
        with torch.no_grad():
            behavior = torch.distributions.Categorical(logits=logits)
            actions = behavior.sample((256,))
            old_log_prob = behavior.log_prob(actions).clone()
            rewards = actions.float() * 2 - 1
            data = dict(reward=rewards, value=value.expand(256).clone(), next_value=torch.zeros(256),
                        frames=torch.ones(256), terminated=torch.ones(256, dtype=torch.bool),
                        boundary=torch.ones(256, dtype=torch.bool), next_observation_valid=torch.zeros(256, dtype=torch.bool))
            advantage, returns = advantages(data, .999165, .95)
            advantage = normalize_policy_advantages(advantage, torch.ones(256, dtype=torch.bool))
        for _ in range(4):
            distribution = torch.distributions.Categorical(logits=logits)
            terms, _, _ = clipped_policy_terms(distribution.log_prob(actions) - old_log_prob, advantage, .2)
            loss = terms.mean() + .5 * .5 * (value - returns).square().mean() - .03 * distribution.entropy()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([logits, value], 1.0, error_if_nonfinite=True)
            optimizer.step()
        if step in (0, 9, 24, 49, 99):
            history.append((step + 1, float(logits.detach().softmax(-1)[1])))
    return history, float(logits.detach().softmax(-1)[1])


def real_fixture():
    torch.manual_seed(41)
    config = load_config(ROOT / "configs/cpu_reimu.yaml")
    config["ppo"].update(epochs=1, minibatch_size=8, recurrent_sequence_length=4, recurrent_burn_in=0,
                         critic_only_updates=0, bc_warmup_matches=0, freeze_encoder_updates=0)
    config["recording"]["reward_traces"] = False
    config["ppo_debug"]["enabled"] = True
    spec = make_spec({"data": {"max_objects_per_side": 3}}, {}, config)
    model = ActorCritic(spec)
    size = model.context_frames
    raw = {name: torch.zeros((size + 7, *shape), dtype=observation_dtype(name))
           for name, shape in observation_shapes(spec).items()}
    raw["state_continuous"][:, 0] = torch.linspace(.1, .9, size + 7)
    observations = {name: value[size-1:].clone() for name, value in raw.items()}
    observations["action_mask"] = torch.ones(8, 144, dtype=torch.bool)
    history = dict(format="raw_frames_v1", window=size, starts=torch.arange(8), segments=torch.zeros(8, dtype=torch.long),
                   observations={name: value for name, value in raw.items() if "_object_" not in name})
    return config, model, observations, history


class PpoAuditTests(unittest.TestCase):
    def test_segment_outputs_and_gradients_match_raw_windows(self):
        _, model, observations, history = real_fixture()
        selected = torch.tensor([[0, 2, 7]])
        obs = {name: value[selected] for name, value in observations.items()}
        distribution, values = forward_segments(model, obs, history, selected)
        actual = distribution.log_prob(torch.zeros((1, 3), dtype=torch.long)) + values
        actual.sum().backward()
        gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        reference = []
        for index in selected.flatten():
            raw = {name: value[index:index + model.context_frames][None] for name, value in history["observations"].items()}
            states = model.actor.state_features(raw)
            memory = model._pack(states[:, :-1], torch.ones(1, model.context_frames - 1, dtype=torch.bool))
            dist, value, _ = model.forward_step({name: val[index][None] for name, val in observations.items()}, memory)
            reference.append(dist.log_prob(torch.zeros(1, dtype=torch.long)) + value)
        reference = torch.cat(reference)[None]
        torch.testing.assert_close(actual, reference, rtol=2e-4, atol=2e-5)
        reference.sum().backward()
        for name, parameter in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(parameter.grad, gradients[name], rtol=2e-3, atol=2e-5, msg=name)

    def test_real_trainer_updates_and_persists_probe(self):
        config, model, observations, history = real_fixture()
        package = checkpoint.initial_package(model, config)
        rollout = Rollout()
        with torch.no_grad():
            for index in range(8):
                raw = {name: value[index:index+model.context_frames][None] for name, value in history["observations"].items()}
                states = model.actor.state_features(raw)
                memory = model._pack(states[:, :-1], torch.ones(1, model.context_frames-1, dtype=torch.bool))
                obs = {name: value[index] for name, value in observations.items()}
                distribution, value, _ = model.forward_step({name: value[None] for name, value in obs.items()}, memory)
                action = index % 2
                terminal = index == 7
                rollout.append(obs, action=action, log_prob=float(distribution.log_prob(torch.tensor([action]))),
                    value=float(value), reward=float(action * 2 - 1), next_value=0. if terminal else float(value),
                    frames=1, terminated=terminal, metadata={"reward_parts": {"synthetic": float(action*2-1)}},
                    next_observation=None if terminal else {name: value[index+1] for name, value in observations.items()},
                    policy_memory=memory[0])
        rollout.round_summaries.append(dict(round_number=1, outcome="win", complete=True, reward=0.,
                                            damage_dealt=0, damage_taken=0, frames=8))
        batch = rollout.export(policy_version=0, reward_hash=config_hash(config["rewards"]),
            action_ids=package["spec"]["action_ids"], execution_hash=config_hash(config["actions"]),
            policy_distribution=package["spec"]["policy_distribution"])
        batch["policy_memories"]["raw_frames"] = history
        other = copy.deepcopy(batch)
        other["data"]["reward"] += 100
        merged = merge_rollouts([copy.deepcopy(batch), other], [1001, 1002], 0)
        self.assertEqual([row["game_pid"] for row in merged["metadata"]], [1001]*8 + [1002]*8)
        self.assertTrue(bool(merged["data"]["boundary"][7]))
        single_adv, _ = advantages(batch["data"], .9992, .95)
        merged_adv, _ = advantages(merged["data"], .9992, .95)
        torch.testing.assert_close(single_adv, merged_adv[:8])
        result, metrics = update(package, batch, "cpu")
        self.assertGreater(metrics["policy_parameter_delta_l2"], 0)
        self.assertGreater(metrics["critic_grad_norm"], 0)
        self.assertEqual(result["updates"], 1)
        self.assertEqual(metrics["completed_rounds"], 1)
        self.assertIn("debug_policy_probe", result)
        self.assertIn("debug_statistics", metrics)
        capture = io.StringIO()
        with redirect_stdout(capture):
            report_update(result, metrics)
        message = json.loads(capture.getvalue().removeprefix("[PPO DEBUG] "))
        self.assertEqual(message["event"], "UPDATE_COMMITTED")
        self.assertAlmostEqual(sum(message["action_group_fractions"].values()), 1)
        with tempfile.TemporaryDirectory(prefix="soku-ppo-audit-") as directory:
            path = Path(directory) / "probe.pt"
            checkpoint.save(result, path)
            restored = checkpoint.load(path)
            torch.testing.assert_close(restored["debug_policy_probe"]["previous_probabilities"],
                                       result["debug_policy_probe"]["previous_probabilities"])
            self.assertEqual(restored["optimizer"]["param_groups"], result["optimizer"]["param_groups"])
        warm = copy.deepcopy(package)
        warm["config"]["ppo"]["bc_warmup_matches"] = 50
        with redirect_stdout(io.StringIO()):
            warmed, measured = update(warm, batch, "cpu")
        self.assertEqual(warmed["bc_warmup_matches_completed"], 1)
        self.assertEqual(measured["policy_parameter_delta_l2"], 0)
        self.assertGreater(measured["critic_parameter_delta_l2"], 0)
        print("REAL TRAINER", {key: metrics[key] for key in ("policy_parameter_delta_l2", "critic_grad_norm", "pre_update_log_prob_max_error")})

    def test_unconfirmed_terminal_propagates_to_previous_action(self):
        data = dict(reward=torch.tensor([0., -10.]), value=torch.zeros(2), next_value=torch.zeros(2),
                    frames=torch.ones(2), terminated=torch.tensor([False, True]),
                    boundary=torch.tensor([False, True]), next_observation_valid=torch.tensor([True, False]))
        advantage, returns = advantages(data, .9, .95)
        self.assertAlmostEqual(float(returns[0]), -8.55, places=5)
        self.assertEqual(float(returns[1]), -10.)
        self.assertLess(float(advantage[0]), 0)

    def test_debug_config_and_action_labels(self):
        config = load_config(ROOT / "configs/cpu_reimu.yaml")
        self.assertFalse(config["ppo_debug"]["enabled"])
        neutral = next(raw for raw in range(144) if controller_input(raw) == (0, 0, 0, 0, 0, 0))
        self.assertEqual(action_label(neutral), "中立/松键")
        config["ppo_debug"]["reward_overlay"] = True
        with self.assertRaises(ValueError):
            validate(config)

    def test_unconfirmed_ko_keeps_reward_but_disables_actor(self):
        pending = SimpleNamespace(collecting=True, frames=1, execution=None, post_send_observations=1,
                                  ack=False, policy_trainable=True)
        self.assertEqual(classify_sample(pending, True, True), (True, False))
        self.assertEqual(classify_sample(pending, False, True), (False, False))
        pending.post_send_observations = 0
        self.assertEqual(classify_sample(pending, True, True), (False, False))
        pending.ack = True
        self.assertEqual(classify_sample(pending, True, True), (True, True))

    def engine(self):
        return RewardEngine(load_config(ROOT / "configs/cpu_reimu.yaml")["rewards"], {})

    def test_damage_sign_terminal_and_reset(self):
        before, after = frames()
        after.right.hp -= 100
        after.left.hp -= 200
        parts = self.engine().between(before, after)
        self.assertAlmostEqual(parts["damage_dealt"], .1)
        self.assertAlmostEqual(parts["damage_taken"], -.2)
        after.right.hp = 0
        self.assertEqual(outcome_between(before, after), "win")
        self.assertEqual(self.engine().between(before, after, "win")["win"], 10)
        after.right.hp = 10000
        after.left.hp = 0
        self.assertEqual(outcome_between(before, after), "loss")
        self.assertEqual(self.engine().between(before, after, "loss")["loss"], -10)
        after.currentRound += 1
        self.assertEqual(self.engine().between(before, after)["damage_taken"], 0)

    def test_pressure_combo_and_hitstop_wrong_block(self):
        before, after = frames()
        after.right.frameDataAvailable = 1
        after.right.frameFlags = 1 << 11
        after.right.currentSpirit -= 200
        after.right.hp -= 100
        after.left.comboHits = 3
        parts = self.engine().between(before, after)
        self.assertEqual(parts["pressure"], .02)
        self.assertEqual(parts["combo_continue"], .1)
        before.left.action = after.left.action = 159
        before.left.actionFrameCount = after.left.actionFrameCount = 2
        before.left.hitstop, after.left.hitstop = 9, 8
        self.assertFalse(wrong_block_started(before.left, after.left))
        after.left.actionFrameCount = 0
        self.assertTrue(wrong_block_started(before.left, after.left))

    def test_buffer_discount_and_mismatch(self):
        pending = SimpleNamespace(reward_events=[dict(parts={"damage_dealt": 1.0}, discounted_reward=1.0),
                                                 dict(parts={"loss": -10.0}, discounted_reward=-9.0)])
        self.assertEqual(check_buffer(pending, -8)["raw_reward"], -9)
        with self.assertRaises(ValueError):
            check_buffer(pending, -9)

    def test_gae_terminal_and_truncation_isolation(self):
        data = dict(reward=torch.tensor([1., -10., 100.]), value=torch.tensor([2., 3., 0.]),
                    next_value=torch.tensor([3., 0., 5.]), frames=torch.tensor([2, 1, 1]),
                    terminated=torch.tensor([False, True, False]), boundary=torch.tensor([False, True, True]),
                    next_observation_valid=torch.tensor([True, False, True]))
        adv, ret = advantages(data, .9, .95)
        self.assertAlmostEqual(float(adv[1]), -13)
        self.assertAlmostEqual(float(adv[0]), 1 + .81 * 3 - 2 + .81 * .95 * -13, places=5)
        self.assertAlmostEqual(float(adv[2]), 104.5)
        torch.testing.assert_close(ret, adv + data["value"])

    def test_clip_both_advantage_signs(self):
        ratios = torch.tensor([1.5, .5, 1.5, .5])
        terms, _, _ = clipped_policy_terms(ratios.log(), torch.tensor([1., 1., -1., -1.]), .2)
        torch.testing.assert_close(terms, torch.tensor([-1.2, -.5, 1.5, .8]))

    def test_joint144_mapping_is_bijective(self):
        mapped = [controller_input(i) for i in range(144)]
        self.assertEqual(len(set(mapped)), 144)
        self.assertIn((0, 0, 0, 0, 0, 0), mapped)

    def test_toy_environment_learns_positive_action(self):
        history, probability = toy_learning()
        print("TOY PPO", history, "final P(+1)=", probability)
        self.assertGreater(probability, .95)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
