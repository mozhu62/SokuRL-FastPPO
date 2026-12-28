"""
Layer 3 (`suika_vnext.rl`): Online PPO + Unattended Single-Machine Suika Mirror League
Subpackage for `SuikaPolicyVNext`.

Uses PEP 562 lazy attribute loading so 0-Torch environment worker subprocesses
(`suika_vnext.rl.headless_env`, `suika_vnext.rl.mp_env`, `suika_vnext.rl.decks`, `suika_vnext.rl.rewards`)
incur ZERO PyTorch / ROCm DLL imports (~40 MB RAM, <0.3s startup per worker process).
"""
from __future__ import annotations

from typing import Any

_DECKS_EXPORTS = {
    "PF_EXPECTED_SIZE",
    "SUIKA_PRO_DECKS",
    "draw_suika_deck",
    "set_worker_match_decks",
    "validate_deck_20",
    "write_profile_char_deck",
}
_HEADLESS_EXPORTS = {
    "DEFAULT_RL_BASE_PORT",
    "DEFAULT_WORKERS_ROOT",
    "HeadlessSuikaMirrorEnv",
    "MirrorStepOutcome",
    "SideObs",
    "YidharV13SuikaRival",
}
_MP_ENV_EXPORTS = {
    "SubprocSuikaMirrorEnv",
}
_REWARDS_EXPORTS = {
    "CombatFrameEvent",
    "SuikaCombatDetector",
    "SuikaMirrorReward",
    "is_active_battle_transition",
    "is_defense_threat_vnext",
    "is_true_round_start_vnext",
}
_PPO_LOSS_EXPORTS = {
    "ChunkedRolloutBatch",
    "DualAdaptiveEntropy",
    "compute_segmented_gae",
    "compute_tree_forward_kl",
    "ppo_update_chunks",
}
_PPO_TRAINER_EXPORTS = {
    "MatchAssignment",
    "PPOTrainConfig",
    "RivalSpec",
    "RolloutWorkerSlot",
    "SuikaMirrorPPOTrainer",
    "build_actor_and_critic_optimizers",
    "save_ppo_checkpoint",
}
_LEAGUE_EXPORTS = {
    "SuikaLeagueConfig",
    "SuikaMirrorLeagueCoordinator",
    "SymmetricPayoffMatrix",
    "pfsp_probs",
    "solve_symmetric_nash",
    "wilson_lower_bound",
}


def __getattr__(name: str) -> Any:
    if name in _DECKS_EXPORTS:
        from . import decks as _m
        return getattr(_m, name)
    if name in _HEADLESS_EXPORTS:
        from . import headless_env as _m
        return getattr(_m, name)
    if name in _MP_ENV_EXPORTS:
        from . import mp_env as _m
        return getattr(_m, name)
    if name in _REWARDS_EXPORTS:
        from . import rewards as _m
        return getattr(_m, name)
    if name in _PPO_LOSS_EXPORTS:
        from . import ppo_loss as _m
        return getattr(_m, name)
    if name in _PPO_TRAINER_EXPORTS:
        from . import ppo_trainer as _m
        return getattr(_m, name)
    if name in _LEAGUE_EXPORTS:
        from . import league as _m
        return getattr(_m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(
    _DECKS_EXPORTS
    | _HEADLESS_EXPORTS
    | _MP_ENV_EXPORTS
    | _REWARDS_EXPORTS
    | _PPO_LOSS_EXPORTS
    | _PPO_TRAINER_EXPORTS
    | _LEAGUE_EXPORTS
)
