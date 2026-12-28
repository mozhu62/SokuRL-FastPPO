"""
Layer 3: Two-Stage Curriculum Stateful TBPTT Behavioral Cloning Engine for Suika V-Next.
"""
from __future__ import annotations

from .bc_trainer import (
    BCTrainConfig,
    batch_to_device,
    build_fixed_validation_stream,
    cosine_lr_at,
    resolve_device_and_bf16,
    run_bc_training,
    run_two_stage_curriculum,
)
from .calibration import (
    calibrate_policy_priors,
    solve_bernoulli_bias,
    solve_intent_shift,
)
from .checkpoint import (
    CKPT_ALGORITHM,
    CKPT_ARCH_VERSION,
    init_policy_weights_from_checkpoint,
    load_bc_checkpoint,
    restore_bc_resume_state,
    save_bc_checkpoint,
)
from .gpu_prefetch import AsyncGPUDoubleBufferPrefetcher, _torch_views_of_uint8_buffer
from .metrics import (
    BTN_CHANGE_IDX,
    BTN_SPELL_IDX,
    REL_IDX_V_ADY,
    REL_IDX_V_OPP_AIR,
    VERT_SCALE,
    average_precision,
    best_f1_threshold,
    evaluate_bc_validation,
    event_f1_score,
    roc_auc,
    vertical_slice_mask,
)

__all__ = [
    "BCTrainConfig",
    "cosine_lr_at",
    "resolve_device_and_bf16",
    "batch_to_device",
    "build_fixed_validation_stream",
    "run_bc_training",
    "run_two_stage_curriculum",
    "CKPT_ALGORITHM",
    "CKPT_ARCH_VERSION",
    "save_bc_checkpoint",
    "load_bc_checkpoint",
    "restore_bc_resume_state",
    "init_policy_weights_from_checkpoint",
    "AsyncGPUDoubleBufferPrefetcher",
    "_torch_views_of_uint8_buffer",
    "vertical_slice_mask",
    "roc_auc",
    "average_precision",
    "best_f1_threshold",
    "event_f1_score",
    "evaluate_bc_validation",
    "solve_bernoulli_bias",
    "solve_intent_shift",
    "calibrate_policy_priors",
]
