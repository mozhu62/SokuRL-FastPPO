from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT.parent / "soku_ai"))

from soku_ppo import checkpoint
from soku_ppo.config import config_hash, load_config
from soku_ppo.input_schema import observation_shapes
from soku_ppo.model_transfer import make_spec
from soku_ppo.models import ActorCritic, batch_observation
from soku_ppo.recurrent_batches import recurrent_batches
from soku_ppo.rollout import Rollout, advantages
from soku_ppo.policy_memory_store import select_memories
from soku_ppo.trainer import update
from soku_ppo.training_setup import OPTIMIZER_SCHEMA, prepare_optimizer


def small_package():
    config = load_config(PROJECT / "configs" / "cpu_reimu.yaml")
    config["model"].update(current_hidden_dim=32, object_hidden_dim=8, object_set_dim=16,
                           fusion_dim=32, gru_hidden_dim=16, policy_hidden_dim=16, value_hidden_dim=16)
    config["ppo"].update(rollout_steps=4, recurrent_sequence_length=3, recurrent_burn_in=1,
                         minibatch_size=8, epochs=1, critic_only_updates=0, freeze_encoder_updates=0)
    config["diagnostics"]["feature_norm_every_updates"] = 1
    spec = make_spec({"data": {"max_objects_per_side": 3}}, {}, config)
    return checkpoint.initial_package(ActorCritic(spec), config)


@torch.no_grad()
def collect_synthetic(package):
    """使用真实网络单步接口构造两条连续轨迹，完全不连接游戏或键盘。"""
    actor = ActorCritic(package["spec"]).eval()
    actor.load_state_dict(package["weights"], strict=True)
    observations = []
    for _ in range(8):
        obs = {}
        for name, shape in observation_shapes(package["spec"]).items():
            if name.endswith("_mask"):
                obs[name] = torch.ones(shape, dtype=torch.bool)
            elif "categorical" in name:
                obs[name] = torch.randint(0, 8, shape)
            else:
                obs[name] = torch.randn(shape)
        obs["action_mask"] = torch.arange(package["spec"]["num_actions"]) < 5
        observations.append(obs)
    rollout = Rollout()
    hidden = actor.initial_memory(1)
    for index, obs in enumerate(observations):
        start, terminal = index % 4 == 0, index % 4 == 3
        if start:
            hidden = actor.initial_memory(1)
        before = hidden.clone()
        distribution, value, hidden = actor.forward_step(
            batch_observation(obs, torch.device("cpu")), before,
            episode_start=torch.tensor([start]))
        next_obs = None if terminal else observations[index + 1]
        next_value = (0.0 if terminal else float(actor.forward_step(
            batch_observation(next_obs, torch.device("cpu")), hidden)[1].item()))
        action = int(distribution.sample().item())
        rollout.append(obs, action=action, log_prob=float(distribution.log_prob(torch.tensor([action])).item()),
                       value=float(value.item()), reward=0.01 * (index % 3 + 1), next_value=next_value,
                       frames=2, terminated=terminal, metadata={}, next_observation=next_obs,
                       policy_memory=before.squeeze(0), episode_start=start)
    return rollout.export(policy_version=package["policy_version"],
                          reward_hash=config_hash(package["config"]["rewards"]),
                          action_schema=package["spec"]["action_schema"], action_ids=package["spec"]["action_ids"],
                          execution_hash=config_hash(package["config"]["actions"]))


class TrainingIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(37)
        self.package = small_package()

    def test_continuous_update_and_gradient_metrics(self):
        original = copy.deepcopy(self.package["weights"])
        result, metrics = update(self.package, collect_synthetic(self.package), "cpu")
        self.assertEqual(result["updates"], 1)
        self.assertEqual(result["policy_version"], 1)
        self.assertEqual(result["optimizer_schema"], OPTIMIZER_SCHEMA)
        self.assertGreater(metrics["policy_parameter_delta_l2"], 0)
        self.assertEqual(metrics["optimized_unique_samples"], 8)
        self.assertEqual(len(metrics["action_histogram"]), 45)
        self.assertEqual(sum(row["count"] for row in metrics["action_histogram"]), 8)
        for name in ("current_encoder", "object_encoder", "fusion", "gru", "memory_fusion", "actor", "critic"):
            self.assertGreater(metrics[name + "_grad_norm"], 0)
        for value in result["weights"].values():
            self.assertTrue(torch.isfinite(value).all())
        for name in original:
            torch.testing.assert_close(original[name], self.package["weights"][name], rtol=0, atol=0)

    def test_value_warmup_does_not_change_policy(self):
        self.package["config"]["ppo"]["critic_only_updates"] = 1
        result, metrics = update(self.package, collect_synthetic(self.package), "cpu")
        self.assertEqual(metrics["critic_only"], 1)
        self.assertEqual(metrics["policy_parameter_delta_l2"], 0)
        self.assertGreater(metrics["critic_grad_norm"], 0)
        for name in result["weights"]:
            if not name.startswith("value_head."):
                torch.testing.assert_close(result["weights"][name], self.package["weights"][name], rtol=0, atol=0)

    def test_checkpoint_optimizer_resume(self):
        first, _ = update(self.package, collect_synthetic(self.package), "cpu")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            checkpoint.save(first, path)
            restored = checkpoint.load(path, first["config"])
            second, _ = update(restored, collect_synthetic(restored), "cpu")
        self.assertEqual(second["updates"], 2)
        self.assertEqual(second["policy_version"], 2)
        self.assertTrue(second["optimizer"]["state"])

    def test_old_version_and_malformed_hidden_are_rejected(self):
        batch = collect_synthetic(self.package)
        invalid = copy.deepcopy(batch)
        invalid["network_version"] = "old_network"
        with self.assertRaisesRegex(ValueError, "轨迹网络版本"):
            update(self.package, invalid, "cpu")
        invalid = copy.deepcopy(batch)
        invalid["policy_memories"] = select_memories(invalid["policy_memories"], torch.arange(8))[:, :-1]
        with self.assertRaisesRegex(ValueError, "策略历史"):
            update(self.package, invalid, "cpu")
        invalid = copy.deepcopy(batch)
        invalid["policy_memories"] = select_memories(invalid["policy_memories"], torch.arange(8))
        invalid["policy_memories"][4].fill_(1)
        with self.assertRaisesRegex(ValueError, "旧历史"):
            update(self.package, invalid, "cpu")

    def test_no_missing_or_duplicate_optimizer_parameters(self):
        model = ActorCritic(self.package["spec"])
        optimizer = prepare_optimizer(model, self.package, False)
        ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters()})

    def test_64_step_sequences_with_16_step_burnin(self):
        boundary = torch.zeros(140, dtype=torch.bool)
        boundary[69] = boundary[-1] = True
        used = torch.zeros(140, dtype=torch.long)
        batches = recurrent_batches(boundary, 64, 256, torch.Generator().manual_seed(0), 16)
        for batch in batches:
            self.assertLessEqual(batch.indices.numel(), 256)
            for indices, valid, mask in zip(batch.indices, batch.valid, batch.loss_mask):
                ordered = indices[valid]
                self.assertTrue(torch.equal(ordered[1:] - ordered[:-1], torch.ones(len(ordered) - 1, dtype=torch.long)))
                self.assertFalse(boundary[ordered[:-1]].any())
                self.assertLessEqual(int(mask.sum()), 64)
                self.assertLessEqual(int((valid & ~mask).sum()), 16)
            used[batch.indices[batch.loss_mask]] += 1
        self.assertTrue(torch.equal(used, torch.ones_like(used)))

    def test_truncation_bootstraps_but_termination_does_not(self):
        data = {"value": torch.zeros(2), "reward": torch.zeros(2), "next_value": torch.tensor([5.0, 5.0]),
                "frames": torch.ones(2, dtype=torch.long), "boundary": torch.ones(2, dtype=torch.bool),
                "terminated": torch.tensor([False, True])}
        advantage, returns = advantages(data, 0.9, 0.95)
        torch.testing.assert_close(advantage, torch.tensor([4.5, 0.0]))
        torch.testing.assert_close(returns, advantage)


if __name__ == "__main__":
    unittest.main()
