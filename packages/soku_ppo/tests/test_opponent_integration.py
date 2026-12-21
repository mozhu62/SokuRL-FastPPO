from __future__ import annotations

import copy
import ctypes
import json
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT.parent / "soku_ai"))

from soku_ppo.config import load_config, validate
from soku_ppo.policy_memory_store import select_memories
from soku_ppo.opponent_bridge import OpponentBridge
from soku_ppo.parallel_rollout import merge_rollouts
from soku_ppo.training_controls import POLICY_MODULES, frozen_names


class OpponentProtocolTests(unittest.TestCase):
    def setUp(self):
        # 用独立内存模拟协议布局，不接管真实游戏，不把模拟回执当实机证据。
        self.fields = [0] * 32
        self.fields[:8] = [0x534F5031, 1, 128, 1234, 10, 20, 0x110A, 2]
        self.fields[9:13] = [7, 5678, 9500, 1]
        self.fields[17:24] = [7, 5678, 1, 9500, 5, 3, 1]
        self.fields[24:] = [-2, 3, 1, 0, 0, 0, 1, 1]
        self.buffer = ctypes.create_string_buffer(128)
        self.bridge = OpponentBridge.__new__(OpponentBridge)
        self.bridge.pid = 1234
        self.bridge.address = ctypes.addressof(self.buffer)
        self.bridge.identity = tuple(self.fields[:8])
        self.bridge.api = SimpleNamespace(GetTickCount=lambda: 10000)
        self.write()

    def write(self):
        ctypes.memmove(self.bridge.address, struct.pack("<24I8i", *self.fields), 128)

    def test_identity_handshake_and_signed_readback(self):
        state = self.bridge.health(5678, handshake=True)
        self.assertEqual(state["actual_input"], [-2, 3, 1, 0, 0, 0, 1, 1])

    def test_expired_sender_and_dll(self):
        for field in (11, 20):
            with self.subTest(field=field):
                self.fields[field] = 8999
                self.write()
                with self.assertRaisesRegex(RuntimeError, "失联"):
                    self.bridge.health(5678)
                self.fields[field] = 9500

    def test_wrong_sender(self):
        with self.assertRaisesRegex(RuntimeError, "发送者不匹配"):
            self.bridge.health(9)

    def test_replay_and_cpu_rejected(self):
        for mode, submode in ((2, 0), (3, 0), (3, 2), (4, 0)):
            self.fields[22:24] = [mode, submode]
            self.write()
            with self.assertRaisesRegex(RuntimeError, "不兼容"):
                self.bridge.health(5678)

    def test_missing_ack_is_not_handshake(self):
        self.fields[17] = 0
        self.write()
        with self.assertRaisesRegex(RuntimeError, "握手"):
            self.bridge.health(5678, handshake=True)

    def test_identity_change_rejected(self):
        self.fields[4] += 1
        self.write()
        with self.assertRaisesRegex(RuntimeError, "身份"):
            self.bridge.snapshot()

    def test_incomplete_seqlock_rejected(self):
        for field in (8, 16):
            self.fields[field] = 1
            self.write()
            with self.assertRaisesRegex(RuntimeError, "不一致"):
                self.bridge.snapshot()
            self.fields[field] = 0

    def test_tick_wraparound(self):
        self.bridge.api.GetTickCount = lambda: 100
        self.fields[11] = self.fields[20] = 0xFFFFFFF0
        self.write()
        self.assertEqual(self.bridge.health(5678)["heartbeat_age_ms"], 116)

    def test_transient_writer_yields_then_recovers(self):
        for field in (8, 16):
            with self.subTest(field=field):
                self.fields[field] = 1
                self.write()

                def finish_write(_):
                    self.fields[field] = 2
                    self.write()

                with patch("soku_ppo.opponent_bridge.time.sleep", side_effect=finish_write):
                    state = self.bridge.health(5678)
                self.assertEqual(state["snapshot_retries"], 1)

    def test_health_reuses_validated_snapshot(self):
        state = self.bridge.snapshot()
        with patch.object(self.bridge, "snapshot", side_effect=AssertionError("重复读取")):
            self.assertIs(self.bridge.health(5678, state=state), state)


class ParallelIsolationTests(unittest.TestCase):
    def batch(self, value):
        names = ("policy_version", "reward_hash", "decision_rule_version", "input_schema", "network_version",
                 "ppo_observation_schema", "action_schema", "action_ids", "execution_hash", "policy_distribution")
        batch = {name: 1 for name in names}
        from soku_ppo.replay_precision import PRECISION_VERSION
        batch["numerical_precision"] = PRECISION_VERSION
        batch.update(data={"action": torch.tensor([0, 1]), "boundary": torch.tensor([False, False]),
                           "terminated": torch.tensor([False, False])},
                     observations={"x": torch.full((2, 1), value)}, next_observations={"x": torch.full((2, 1), value)},
                     policy_memories=torch.full((2, 3), value), metadata=[{"decision_id": "a"}, {"decision_id": "b"}])
        return batch

    def test_four_streams_keep_hidden_and_boundaries(self):
        result = merge_rollouts([self.batch(i) for i in range(4)], [11, 22, 33, 44], 1)
        self.assertEqual(result["data"]["boundary"].tolist(), [False, True] * 4)
        self.assertFalse(result["data"]["terminated"].any())
        self.assertEqual(select_memories(result["policy_memories"], torch.arange(8))[:, 0].tolist(),
                         [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(len({row["decision_id"] for row in result["metadata"]}), 8)

    def test_mixed_policy_rejected(self):
        batches = [self.batch(i) for i in range(4)]
        batches[2]["policy_version"] = 2
        with self.assertRaises(ValueError):
            merge_rollouts(batches, [11, 22, 33, 44], 1)

    def test_external_config_and_replay_rejection(self):
        config = load_config(PROJECT / "configs/cpu_reimu.yaml")
        config["environment"].update(opponent="external_ai", battle_mode=3, battle_submode=1)
        validate(config)
        config["environment"]["battle_submode"] = 2
        with self.assertRaises(ValueError):
            validate(config)

    def test_warmup_overrides_presets_without_mutating_config(self):
        for preset in ("joint", "heads_only", "custom", "legacy"):
            config = {"training_preset": preset, "frozen_modules": ["critic"], "freeze_encoder_updates": 0}
            original = copy.deepcopy(config)
            self.assertEqual(frozen_names(config, warmup=True), set(POLICY_MODULES))
            self.assertEqual(config, original)


class NativeEntryTests(unittest.TestCase):
    executable = PROJECT.parent / "tools/th123-ai/build-bridge/Release/th123_ai_bridge.exe"

    def setUp(self):
        if not self.executable.is_file():
            self.skipTest("神 AI 尚未编译")

    def run_ai(self, *args):
        return subprocess.run([str(self.executable), *args], capture_output=True, timeout=10)

    def test_capability_without_game(self):
        result = self.run_ai("--bridge-info")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["capability"], "SOKU_OPPONENT_BRIDGE_V1")

    def test_wrong_player_rejected_before_binding(self):
        result = self.run_ai("--pid", "4294967294", "--player", "1", "--input-backend", "bridge", "--script", "a.ai")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"requires", result.stderr)

    def test_missing_game_never_retargets(self):
        result = self.run_ai("--pid", "4294967294", "--player", "2", "--input-backend", "bridge", "--script", "a.ai")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"cannot open fixed game PID", result.stderr)


class CriticResumeTests(unittest.TestCase):
    def test_switch_warmup_keeps_policy_and_optimizer_then_resumes_joint(self):
        from test_training_integration import small_package, collect_synthetic
        from soku_ppo.trainer import update
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            package = small_package()
            package["config"]["ppo"]["training_preset"] = "joint"

            def batch(source):
                result = collect_synthetic(source)
                # 旧测试生成器用真实网络采样，但导出时漏传模型的分布契约。
                result["policy_distribution"] = copy.deepcopy(source["spec"]["policy_distribution"])
                return result

            initial, _ = update(package, batch(package), "cpu")
            before = copy.deepcopy(initial)
            initial["critic_warmup_until"] = initial["updates"] + 1
            warmed, metrics = update(initial, batch(initial), "cpu")
            self.assertTrue(metrics["policy_fixed"])
            self.assertIsNotNone(warmed["optimizer"])
            for group in before["optimizer"]["param_groups"]:
                if group["name"] == "critic":
                    continue
                for parameter in group["params"]:
                    for key, value in before["optimizer"]["state"].get(parameter, {}).items():
                        actual = warmed["optimizer"]["state"][parameter][key]
                        self.assertTrue(torch.equal(value, actual) if isinstance(value, torch.Tensor) else value == actual)
            for name, value in before["weights"].items():
                if not name.startswith("value_head."):
                    self.assertTrue(torch.equal(value, warmed["weights"][name]), name)
            after, metrics = update(warmed, batch(warmed), "cpu")
            self.assertFalse(metrics["policy_fixed"])
            self.assertEqual(after["updates"], before["updates"] + 2)
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
