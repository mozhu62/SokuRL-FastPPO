"""Suika V-Next (Suika-Griffin-v1): Single-GPU 60fps Fighting Game AI Architecture."""
from __future__ import annotations

from typing import Any

from .config import (
    ALLOWED_OPPONENT_IDS,
    AUX_DIMS,
    AUX_WEIGHTS,
    BANNED_CHAR_IDS,
    DASH_INTENTS,
    DEFAULT_EXTRA_DIM,
    DEFAULT_GROUP_DIMS,
    DIR_OFFSETS,
    EGO_MIRROR_DIR_LUT,
    HOLD_DURATIONS,
    ID_TO_CHAR,
    INFLIGHT_SLOT_DIM,
    INTENT_CROSSUP_MIRROR_LUT,
    INVALID_INTENT,
    KEYHOLD_INDICES,
    LEGACY_EXTRA_DIM,
    LEGACY_OPP_WITH_HABIT_DIM,
    LEGACY_REL_WITH_RADAR_DIM,
    MAX_ENEMY_OBJS,
    MAX_INFLIGHT_SLOTS,
    MAX_OWN_OBJS,
    MOTION_FINAL_DIR,
    MOTION_SEQS,
    N_BTN,
    N_BULLET,
    N_DIR,
    N_HOLD,
    N_INTENT,
    N_TRIG,
    SKILL_INTENTS,
    SUIKA_CHAR_ID,
    WEATHER_NONE_ID,
    SuikaVNextConfig,
    is_chargeable_action,
    is_suika_charging_state,
)
from .controller import MacroExecutorVNext, ego_dir_from_world, should_interrupt_vnext

_FEATURE_EXPORTS = {
    "ego_to_world_dir",
    "encode_inflight_extra",
    "is_tactical_object_token",
    "partition_tactical_object_pools",
}
_MODEL_EXPORTS = {
    "LiveStateVNext",
    "SuikaPolicyVNext",
}
_LOSS_EXPORTS = {
    "compute_bc_loss",
    "hold_survival_nll",
}
_SESSION_EXPORTS = {
    "CppLiveAgentSession",
    "LIVE_INPUT_KEYS",
    "LiveAgentSession",
    "LiveStepVNext",
    "SessionTickResult",
    "TraceableLiveStepVNext",
}
_OPTIM_EXPORTS = {
    "DecoupledAdamW",
    "MuonAdamW",
    "build_adamw",
    "build_muon_adamw",
}
_TRAINING_EXPORTS = {
    "BCTrainConfig",
    "calibrate_policy_priors",
    "evaluate_bc_validation",
    "init_policy_weights_from_checkpoint",
    "load_bc_checkpoint",
    "restore_bc_resume_state",
    "run_bc_training",
    "run_two_stage_curriculum",
    "save_bc_checkpoint",
}


def __getattr__(name: str) -> Any:
    """Lazy-import PyTorch model/optimizer symbols so pure-NumPy data workers incur zero ROCm DLL commit."""
    if name in _FEATURE_EXPORTS:
        from . import features as _f

        return getattr(_f, name)
    if name in _MODEL_EXPORTS:
        from . import model as _m

        return getattr(_m, name)
    if name in _LOSS_EXPORTS:
        from . import losses as _l

        return getattr(_l, name)
    if name in _SESSION_EXPORTS:
        from . import session as _s

        return getattr(_s, name)
    if name in _OPTIM_EXPORTS:
        from . import optim as _o

        return getattr(_o, name)
    if name in _TRAINING_EXPORTS:
        from . import training as _tr

        return getattr(_tr, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SuikaVNextConfig",
    "SuikaPolicyVNext",
    "LiveStateVNext",
    "LiveAgentSession",
    "CppLiveAgentSession",
    "SessionTickResult",
    "LiveStepVNext",
    "TraceableLiveStepVNext",
    "MacroExecutorVNext",
    "should_interrupt_vnext",
    "ego_dir_from_world",
    "LIVE_INPUT_KEYS",
    "compute_bc_loss",
    "hold_survival_nll",
    "ego_to_world_dir",
    "encode_inflight_extra",
    "is_tactical_object_token",
    "partition_tactical_object_pools",
    "is_chargeable_action",
    "is_suika_charging_state",
    "DecoupledAdamW",
    "build_adamw",
    "MuonAdamW",
    "build_muon_adamw",
    "ALLOWED_OPPONENT_IDS",
    "BANNED_CHAR_IDS",
    "SUIKA_CHAR_ID",
    "ID_TO_CHAR",
    "DEFAULT_GROUP_DIMS",
    "DEFAULT_EXTRA_DIM",
    "LEGACY_EXTRA_DIM",
    "MAX_INFLIGHT_SLOTS",
    "INFLIGHT_SLOT_DIM",
    "INTENT_CROSSUP_MIRROR_LUT",
    "LEGACY_OPP_WITH_HABIT_DIM",
    "LEGACY_REL_WITH_RADAR_DIM",
    "MAX_ENEMY_OBJS",
    "MAX_OWN_OBJS",
    "KEYHOLD_INDICES",
    "N_INTENT",
    "N_DIR",
    "N_BTN",
    "N_TRIG",
    "N_HOLD",
    "INVALID_INTENT",
    "SKILL_INTENTS",
    "DASH_INTENTS",
    "HOLD_DURATIONS",
    "DIR_OFFSETS",
    "EGO_MIRROR_DIR_LUT",
    "MOTION_SEQS",
    "MOTION_FINAL_DIR",
    "AUX_DIMS",
    "AUX_WEIGHTS",
    "N_BULLET",
    "WEATHER_NONE_ID",
    "is_chargeable_action",
]
