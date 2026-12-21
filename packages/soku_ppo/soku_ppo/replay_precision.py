"""PPO 采样、Graph 捕获和梯度更新共用的数值精度协议。"""
import threading

import torch


_precision_lock = threading.RLock()
PRECISION_VERSION = "ppo_ieee_fp32_v1"


def configure_policy_precision():
    """在模型和 CUDA Graph 创建前调用；正常训练期间不临时切换后端。"""
    with _precision_lock:
        modern = hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cudnn.conv, "fp32_precision")
        if modern:
            # 新旧接口不能混用；子算子显式覆盖可能遗留的 TF32 设置。
            torch.backends.fp32_precision = "ieee"
            torch.backends.cudnn.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
            torch.backends.cuda.matmul.fp32_precision = "ieee"
        else:
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False


def assert_policy_precision():
    modern = hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cudnn.conv, "fp32_precision")
    if modern:
        valid = (torch.backends.cudnn.conv.fp32_precision == "ieee" and
                 torch.backends.cuda.matmul.fp32_precision == "ieee")
    else:
        valid = not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
    if not valid or torch.is_autocast_enabled():
        raise RuntimeError("PPO 精度协议被改变：采样与训练必须统一 IEEE FP32；请重启并重新采样")


def validate_rollout_precision(rollout):
    if rollout.get("numerical_precision") != PRECISION_VERSION:
        raise ValueError("轨迹缺少统一 FP32 精度标记或来自旧后端；保留检查点，重启 Worker 重新采样")


def reject_policy_amp(amp):
    if amp:
        raise ValueError("PPO 当前使用统一 IEEE FP32 精度协议，请设置 actor.amp=false")
