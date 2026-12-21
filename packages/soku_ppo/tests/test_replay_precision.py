"""精度协议的配置与旧轨迹隔离回归；不依赖 CUDA 设备。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soku_ppo import replay_precision as precision


class PrecisionContractTests(unittest.TestCase):
    def test_modern_backend_sets_all_overrides(self):
        backend = SimpleNamespace(
            fp32_precision="tf32",
            cudnn=SimpleNamespace(fp32_precision="tf32", conv=SimpleNamespace(fp32_precision="tf32")),
            cuda=SimpleNamespace(matmul=SimpleNamespace(fp32_precision="tf32")))
        with patch.object(precision.torch, "backends", backend), patch.object(precision.torch, "is_autocast_enabled", return_value=False):
            precision.configure_policy_precision()
            precision.assert_policy_precision()
            self.assertEqual(backend.fp32_precision, "ieee")
            self.assertEqual(backend.cudnn.fp32_precision, "ieee")
            backend.cudnn.conv.fp32_precision = "tf32"
            with self.assertRaises(RuntimeError):
                precision.assert_policy_precision()

    def test_legacy_backend_disables_tf32(self):
        backend = SimpleNamespace(cudnn=SimpleNamespace(allow_tf32=True),
                                  cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)))
        with patch.object(precision.torch, "backends", backend), patch.object(precision.torch, "is_autocast_enabled", return_value=False):
            precision.configure_policy_precision()
            precision.assert_policy_precision()
            self.assertFalse(backend.cudnn.allow_tf32)
            self.assertFalse(backend.cuda.matmul.allow_tf32)

    def test_old_rollout_rejected_without_rewriting_log_prob(self):
        old = {"data": {"log_prob": [-1.23]}}
        with self.assertRaises(ValueError):
            precision.validate_rollout_precision(old)
        self.assertEqual(old["data"]["log_prob"], [-1.23])
        precision.validate_rollout_precision({"numerical_precision": precision.PRECISION_VERSION})

    def test_amp_rejected(self):
        with self.assertRaises(ValueError):
            precision.reject_policy_amp(True)
        precision.reject_policy_amp(False)


if __name__ == "__main__":
    unittest.main()
