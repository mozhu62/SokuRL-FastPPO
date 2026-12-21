from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT.parent / "soku_ai"))

from soku_ppo.input_schema import observation_shapes
from soku_ppo.macro_actions import MACRO_DEFAULTS
from soku_ppo.model_transfer import make_spec
from soku_ppo.models import ActorCritic
from soku_ppo.network_config import model_config


def make_model(**overrides) -> ActorCritic:
    config = {"seed": 17, "model": model_config(overrides), "actions": {**MACRO_DEFAULTS, "mode": "macros"}}
    spec = make_spec({"data": {"max_objects_per_side": 64}}, {}, config)
    return ActorCritic(spec)


def observation(model, batch=2, steps=None, objects=64):
    leading = (batch,) if steps is None else (batch, steps)
    result = {}
    for name, shape in observation_shapes(model.spec).items():
        if "_object_" in name:
            shape = (objects, *shape[1:])
        if name.endswith("_mask"):
            result[name] = torch.ones((*leading, *shape), dtype=torch.bool)
        elif "categorical" in name:
            result[name] = torch.randint(0, 12, (*leading, *shape))
        else:
            result[name] = torch.randn((*leading, *shape))
    result["action_mask"] = torch.ones((*leading, model.spec["num_actions"]), dtype=torch.bool)
    return result


class BaselineNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(17)
        self.model = make_model()

    def test_single_batch_shapes(self):
        dist, value, hidden, debug = self.model.forward_step(observation(self.model), return_debug=True)
        self.assertEqual(dist.probs.shape, (2, 45))
        self.assertEqual(debug["raw_logits"].shape, (2, 45))
        self.assertEqual(debug["critic_value"].shape, (2, 1))
        self.assertEqual(value.shape, (2,))
        self.assertEqual(hidden.shape, (2, 128))

    def test_sequence_equals_repeated_steps(self):
        obs = observation(self.model, steps=4, objects=1)
        valid = torch.ones(2, 4, dtype=torch.bool)
        starts = torch.zeros_like(valid)
        starts[:, 2] = True
        initial = torch.randn(2, 128)
        dist, value, debug = self.model.forward_sequence(obs, initial, valid, episode_starts=starts, return_debug=True)
        hidden = initial
        for index in range(4):
            step_dist, step_value, hidden = self.model.forward_step(
                {key: tensor[:, index] for key, tensor in obs.items()}, hidden, starts[:, index])
            torch.testing.assert_close(dist.probs[:, index], step_dist.probs, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(value[:, index], step_value, atol=1e-5, rtol=1e-5)
        self.assertEqual(debug["critic_value"].shape, (2, 4, 1))
        self.assertEqual(debug["shapes"]["gru_hidden"], [2, 4, 128])

    def test_zero_objects_are_exactly_zero(self):
        for slots in (0, 64):
            with self.subTest(slots=slots):
                obs = observation(self.model, objects=slots)
                for side in ("self", "opponent"):
                    obs[f"{side}_object_mask"].zero_()
                dist, value, _, debug = self.model.forward_step(obs, return_debug=True)
                self.assertTrue(torch.isfinite(dist.probs).all() and torch.isfinite(value).all())
                for side in ("self", "opponent"):
                    self.assertEqual(int(debug["features"][f"{side}_object_feature"].count_nonzero()), 0)

    def test_one_and_64_objects(self):
        for count in (1, 64):
            with self.subTest(count=count):
                _, _, _, debug = self.model.forward_step(observation(self.model, objects=count), return_debug=True)
                for side in ("self", "opponent"):
                    feature = debug["features"][f"{side}_object_feature"]
                    self.assertEqual(feature.shape, (2, 128))
                    self.assertTrue(torch.isfinite(feature).all())

    def test_padding_contents_do_not_change_output(self):
        obs = observation(self.model)
        for side in ("self", "opponent"):
            obs[f"{side}_object_mask"][:, 1:] = False
        changed = copy.deepcopy(obs)
        for side in ("self", "opponent"):
            changed[f"{side}_object_numerical"][:, 1:] = float("nan")
            changed[f"{side}_object_numerical"][:, -1] = float("inf")
            changed[f"{side}_object_categorical"][:, 1:] = 999999
        expected = self.model.forward_step(obs)
        actual = self.model.forward_step(changed)
        torch.testing.assert_close(expected[0].probs, actual[0].probs, rtol=0, atol=0)
        torch.testing.assert_close(expected[1], actual[1], rtol=0, atol=0)

    def test_object_slot_permutation(self):
        obs = observation(self.model)
        changed = copy.deepcopy(obs)
        order = torch.randperm(64)
        for name in changed:
            if "_object_" in name:
                changed[name] = changed[name][:, order]
        torch.testing.assert_close(self.model(obs)[0].probs, self.model(changed)[0].probs)

    def test_action_mask_is_strict_and_empty_mask_raises(self):
        obs = observation(self.model, objects=1)
        obs["action_mask"][:, :20] = False
        dist, _ = self.model(obs)
        self.assertEqual(int(dist.probs[:, :20].count_nonzero()), 0)
        torch.testing.assert_close(dist.probs.sum(-1), torch.ones(2))
        obs["action_mask"].zero_()
        with self.assertRaisesRegex(ValueError, "至少允许一个动作"):
            self.model(obs)

    def test_hidden_reset(self):
        obs = observation(self.model, objects=1)
        hidden = torch.randn(2, 128)
        starts = torch.ones(2, dtype=torch.bool)
        self.assertEqual(int(self.model.recurrent.reset(hidden, starts).count_nonzero()), 0)
        reset = self.model.forward_step(obs, hidden, starts)
        fresh = self.model.forward_step(obs, self.model.initial_memory(2))
        torch.testing.assert_close(reset[0].probs, fresh[0].probs, rtol=0, atol=0)
        torch.testing.assert_close(reset[2], fresh[2], rtol=0, atol=0)

    def test_memory_changes_policy(self):
        obs = observation(self.model, objects=1)
        fresh = self.model.forward_step(obs)[0].probs
        remembered = self.model.forward_step(obs, torch.randn(2, 128))[0].probs
        self.assertGreater(float((fresh - remembered).abs().max()), 1e-7)

    def test_gradients_and_finite_backward(self):
        obs = observation(self.model, batch=4, objects=3)
        dist, value = self.model(obs)
        loss = -dist.log_prob(torch.tensor([0, 1, 2, 3])).mean() + (value - 2).square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, module in self.model.module_groups().items():
            gradients = [p.grad for p in module.parameters() if p.grad is not None]
            with self.subTest(module=name):
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0)

    def test_burn_in_and_padding_do_not_backpropagate(self):
        obs = observation(self.model, batch=1, steps=4, objects=1)
        obs["state_continuous"].requires_grad_(True)
        valid = torch.tensor([[True, True, True, False]])
        loss_mask = torch.tensor([[False, False, True, False]])
        _, value = self.model.forward_sequence(obs, self.model.initial_memory(1), valid, loss_mask)
        value[loss_mask].sum().backward()
        grad = obs["state_continuous"].grad
        self.assertEqual(int(grad[:, :2].count_nonzero()), 0)
        self.assertEqual(int(grad[:, 3:].count_nonzero()), 0)
        self.assertGreater(float(grad[:, 2].abs().sum()), 0)

    def test_no_duplicate_time_networks_or_dropout(self):
        self.assertEqual(sum(isinstance(m, nn.GRUCell) for m in self.model.modules()), 1)
        forbidden = (nn.Dropout, nn.BatchNorm1d, nn.Conv1d, nn.LSTM, nn.LSTMCell, nn.MultiheadAttention)
        self.assertFalse(any(isinstance(m, forbidden) for m in self.model.modules()))
        self.assertEqual(self.model.parameter_counts()["total"], 830894)
        parameters = [p for module in self.model.module_groups().values() for p in module.parameters()]
        self.assertEqual(len(parameters), len({id(p) for p in parameters}))

    def test_configurable_hidden_dimensions(self):
        model = make_model(gru_hidden_dim=64, fusion_dim=128)
        dist, _, hidden = model.forward_step(observation(model, objects=1))
        self.assertEqual(dist.probs.shape, (2, 45))
        self.assertEqual(hidden.shape, (2, 64))


if __name__ == "__main__":
    unittest.main()
