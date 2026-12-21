from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import yaml

from .graze_estimation import GRAZE_DEFAULTS
from .decision_rules import DECISION_DEFAULTS
from .macro_actions import MACRO_DEFAULTS
from .network_config import model_config
from .reward_schema import REWARD_EVENT_VERSION
from .exploration import EXPLORATION_DEFAULTS, settings_from_ppo
from .training_controls import defaults as control_defaults, validate_controls

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def apply_compatibility_defaults(config: dict) -> None:
    """填充非网络兼容默认值；旧网络必须显式迁移，不再隐式拼接适配器。"""
    from .ppo_debug import defaults as debug_defaults
    debug_defaults(config)
    config.setdefault("actor", {})
    config["actor"].setdefault("inference_mode", "central")
    config["actor"].setdefault("inference_schedule", "fixed")
    config["actor"].setdefault("inference_hz", 60.0)
    config["actor"].setdefault("fused_single_frame", True)
    config["model"] = model_config(config.get("model"))
    config.setdefault("diagnostics", {}).setdefault("feature_norm_every_updates", 5)
    config.setdefault("recording", {}).setdefault("reward_traces", True)
    config["recording"].setdefault("live_reward_events", True)
    config.setdefault("environment", {}).setdefault("max_inference_lag_frames", 6)
    actions = config.setdefault("actions", {})
    # 旧检查点和旧配置中的站桩限制字段已废弃，续训时删除，避免重新启用。
    config.setdefault("ppo", {}).pop("limit_neutral_idle", None)
    config["ppo"].pop("neutral_idle_frames", None)
    for name, value in MACRO_DEFAULTS.items():
        actions.setdefault(name, value)
    ppo = config.setdefault("ppo", {})
    control_defaults(ppo)
    for name, value in EXPLORATION_DEFAULTS.items():
        ppo.setdefault(name, value)
    ppo.setdefault("update_on_match_end", False)
    ppo.setdefault("update_on_round_end", False)
    ppo.setdefault("require_clean_rounds", False)
    # 旧 YAML 中的 max_update_samples 仅保留兼容，已不用于丢弃样本。
    ppo.setdefault("max_update_samples", 0)
    ppo.setdefault("recurrent_sequence_length", 64)
    ppo.setdefault("recurrent_burn_in", 16)
    ppo.setdefault("reference_kl_coef", 0.0)
    ppo.setdefault("reference_kl_min_coef", 0.0)
    ppo.setdefault("reference_kl_decay_updates", 1)
    for name, value in DECISION_DEFAULTS.items():
        ppo.setdefault(name, value)
    rewards = config.setdefault("rewards", {})
    rewards.setdefault("melee_whiff", 0.0)
    # 旧体术课程直接迁移为同强度扣血奖励，删除失效开关，避免仅续训时变成全零奖励。
    legacy_melee = rewards.pop("melee_damage", 0.0)
    if legacy_melee > 0 and rewards.get("damage_dealt", 0.0) == 0:
        rewards["damage_dealt"] = legacy_melee
    rewards.setdefault("guard_success", 0.0)
    rewards.setdefault("wrong_block", 0.1)
    rewards.setdefault("pressure", 0.02)
    rewards.setdefault("combo_continue", 0.05)
    for name, value in GRAZE_DEFAULTS.items():
        rewards.setdefault(name, value)
    # 算法语义改变也必须改变奖励版本，避免沿用旧价值估计而不预热。
    rewards["event_detector_version"] = REWARD_EVENT_VERSION


def parse_epoch_count(value) -> int:
    """面板只接受整轮次数，避免小数被 int 静默截断。"""
    text = str(value).strip()
    if not text.isascii() or not text.isdigit() or not 1 <= int(text) <= 100:
        raise ValueError("同批训练轮数请输入 1～100 的整数")
    return int(text)


def validate(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("配置根节点必须是 YAML 映射")
    apply_compatibility_defaults(config)
    if config["actor"].get("amp", False):
        raise ValueError("PPO 采样与训练统一使用 IEEE FP32，请设置 actor.amp=false")
    if not isinstance(config["actor"]["fused_single_frame"], bool):
        raise ValueError("actor.fused_single_frame 必须是 true / false，不能写成字符串")
    if config["actor"]["inference_mode"] not in ("central", "independent"):
        raise ValueError("actor.inference_mode 必须是 central 或 independent")
    if config["actor"]["inference_schedule"] not in ("fixed", "dynamic"):
        raise ValueError("actor.inference_schedule 必须是 fixed 或 dynamic")
    inference_hz = float(config["actor"]["inference_hz"])
    if not math.isfinite(inference_hz) or not 0 < inference_hz <= 240:
        raise ValueError("actor.inference_hz 必须在 (0, 240] 范围内")
    validate_controls(config["ppo"])
    settings_from_ppo(config["ppo"])
    unknown_actions = set(config["actions"]) - set(MACRO_DEFAULTS)
    if unknown_actions:
        raise ValueError("未知命令执行参数：" + ", ".join(sorted(unknown_actions)))
    if config["actions"]["mode"] != "joint144":
        raise ValueError("actions.mode 必须为 joint144；宏指令输出已删除")
    if int(config["environment"]["action_repeat_frames"]) != 1:
        raise ValueError("Joint144 必须逐帧决策，environment.action_repeat_frames 只能为 1")
    for name in MACRO_DEFAULTS:
        if name == "mode":
            continue
        value = config["actions"][name]
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 240:
            raise ValueError(f"actions.{name} 必须为 1..240 的整数")
    if config["actions"]["phase_timeout_frames"] < max(config["actions"][name] for name in
                                                      ("direction_frames", "button_frames", "release_frames", "movement_frames")):
        raise ValueError("命令阶段超时不能短于阶段要求的保持帧数")
    if config["actions"]["max_macro_frames"] <= config["actions"]["phase_timeout_frames"]:
        raise ValueError("完整命令总超时必须大于单阶段超时")
    if config["actions"]["charge_frames"] + 2 * config["actions"]["release_frames"] >= config["actions"]["max_macro_frames"]:
        raise ValueError("蓄力保持和起止松键时间必须小于完整命令总时长")
    def positive(section: str, names: tuple[str, ...]) -> None:
        for name in names:
            value = float(config[section][name])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{section}.{name} 必须是有限正数")

    positive("ppo", ("rollout_steps", "epochs", "minibatch_size", "actor_lr", "encoder_lr", "critic_lr",
                     "max_grad_norm", "target_kl", "recurrent_sequence_length", "reference_kl_decay_updates",
                     "hitstop_buffer_guard_frames"))
    positive("actor", ("torch_threads",))
    batch_wait = float(config["actor"].get("dynamic_batch_wait_ms", 1.0))
    if not math.isfinite(batch_wait) or not 0 <= batch_wait <= 5:
        raise ValueError("actor.dynamic_batch_wait_ms 必须在 0..5 毫秒之间")
    obsolete = {"temperature", "memory_hidden_dim", "combat_hidden_dim"} & set(config["actor"])
    if obsolete:
        raise ValueError("Baseline 不再使用旧 actor 网络参数：" + ", ".join(sorted(obsolete)) + "；请使用新版配置的 model 段")
    positive("environment", ("action_repeat_frames", "max_action_frames", "max_input_ack_frames", "max_snapshot_age_ms", "stale_timeout_seconds", "max_round_frames", "poll_seconds"))
    positive("recording", ("save_every_steps", "raw_chunk_frames", "raw_queue_frames", "evaluation_rounds"))
    positive("rewards", ("graze_estimate_max_motion", "graze_estimate_cooldown_frames",
                         "graze_estimate_max_per_frame", "graze_estimate_forget_frames"))
    for name in ("gamma_per_frame", "gae_lambda", "clip_range"):
        if not 0 < float(config["ppo"][name]) <= 1:
            raise ValueError(f"ppo.{name} 必须在 (0, 1] 内")
    for name, value in config["rewards"].items():
        if not math.isfinite(float(value)):
            raise ValueError(f"rewards.{name} 不是有限数")
    integer_fields = {
        "ppo": ("rollout_steps", "epochs", "minibatch_size", "critic_only_updates", "freeze_encoder_updates", "bc_warmup_matches",
                "recurrent_sequence_length", "recurrent_burn_in", "reference_kl_decay_updates", "max_update_samples",
                "hitstop_buffer_guard_frames"),
        "actor": ("torch_threads",),
        "diagnostics": ("feature_norm_every_updates",),
        "environment": ("action_repeat_frames", "max_action_frames", "max_input_ack_frames", "max_round_frames", "max_inference_lag_frames"),
        "recording": ("save_every_steps", "raw_chunk_frames", "raw_queue_frames", "evaluation_rounds"),
        "rewards": ("graze_estimate_cooldown_frames", "graze_estimate_max_per_frame", "graze_estimate_forget_frames"),
    }
    for section, names in integer_fields.items():
        for name in names:
            value = config[section][name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value:
                raise ValueError(f"{section}.{name} 必须为整数")
    if config["diagnostics"]["feature_norm_every_updates"] < 1:
        raise ValueError("feature_norm_every_updates 必须至少为 1")
    if config["ppo"]["bc_warmup_matches"] < 0:
        raise ValueError("ppo.bc_warmup_matches 必须大于或等于 0")
    if config["environment"]["max_inference_lag_frames"] < 1:
        raise ValueError("max_inference_lag_frames 必须至少为 1")
    if not 0 <= config["ppo"]["recurrent_burn_in"] <= config["ppo"]["recurrent_sequence_length"]:
        raise ValueError("recurrent_burn_in 必须在 0..recurrent_sequence_length 之间")
    if config["ppo"]["minibatch_size"] < config["ppo"]["recurrent_sequence_length"] + config["ppo"]["recurrent_burn_in"]:
        raise ValueError("minibatch_size 必须容纳一条训练序列及其 burn-in 上下文")
    for section, names in {"recording": ("save_rollouts", "raw_frames", "live_reward_events"), "restart": ("enabled",),
                           "ppo": ("update_on_match_end", "update_on_round_end", "require_clean_rounds",
                                   "filter_redundant_hitstop")}.items():
        for name in names:
            if not isinstance(config[section][name], bool):
                raise ValueError(f"{section}.{name} 必须为 true / false，不能写成字符串")
    if not isinstance(config["environment"]["cpu_difficulty_label"], str):
        raise ValueError("CPU 难度标签必须是文字")
    if config["rewards"]["movement_scale"] <= 0:
        raise ValueError("movement_scale 必须大于零")
    if config["environment"]["player_side"] != "left":
        raise ValueError("当前 PPO 仅支持控制 1P（left）")
    if (config["environment"]["self_character"], config["environment"]["opponent_character"]) != (0, 5):
        raise ValueError("当前模型限定 1P 灵梦（0）对 2P 妖梦（5）")
    opponent = config["environment"].get("opponent", "cpu")
    if opponent not in ("cpu", "external_ai", "dummy"):
        raise ValueError("environment.opponent 只能是 cpu / external_ai / dummy")
    expected = (3, 1) if opponent in ("external_ai", "dummy") else (2, 0)
    if (config["environment"]["battle_mode"], config["environment"]["battle_submode"]) != expected:
        raise ValueError("CPU 仅允许 VS COM / PLAYING1；神 AI 仅允许本地 VS PLAYER / PLAYING2")
    if config["environment"]["action_repeat_frames"] > config["environment"]["max_action_frames"]:
        raise ValueError("动作保持帧数不能超过最大动作间隔")
    if config["learner"]["mode"] not in ("local", "remote"):
        raise ValueError("learner.mode 只能是 local 或 remote")
    if not 2 <= int(config["ppo"]["rollout_steps"]) <= 65536:
        raise ValueError("rollout_steps 必须在 2..65536 之间")
    for name in ("value_coef", "entropy_coef", "critic_only_updates", "freeze_encoder_updates",
                 "reference_kl_coef", "reference_kl_min_coef"):
        value = float(config["ppo"][name])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"ppo.{name} 必须是非负有限数")
    if config["ppo"]["reference_kl_min_coef"] > config["ppo"]["reference_kl_coef"]:
        raise ValueError("ppo.reference_kl_min_coef 不能大于 reference_kl_coef")
    if config["ppo"]["recurrent_sequence_length"] > config["ppo"]["rollout_steps"]:
        raise ValueError("ppo.recurrent_sequence_length 不能大于 rollout_steps")
    for name in ("attack_attempt", "melee_whiff", "attack_blocked", "guard_success", "wrong_block",
                 "hit_confirm", "damage_dealt", "damage_taken",
                 "pressure", "combo_continue", "graze_success", "graze_estimated", "graze_estimate_margin", "no_damage_per_frame", "win", "loss",
                 "approach", "retreat", "corner_hold"):
        if config["rewards"].get(name, 0) < 0:
            raise ValueError(f"rewards.{name} 填正系数，奖励引擎负责正负号")
    no_damage_after_frames = config["rewards"].get("no_damage_after_frames", 0)
    if (isinstance(no_damage_after_frames, bool) or
            not isinstance(no_damage_after_frames, (int, float)) or
            int(no_damage_after_frames) != no_damage_after_frames or
            no_damage_after_frames < 0):
        raise ValueError("rewards.no_damage_after_frames 必须为非负整数")
    if config["restart"]["enabled"] and not config["restart"]["rules"]:
        for name in ("hold_seconds", "interval_seconds", "timeout_seconds"):
            value = float(config["restart"][name])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"restart.{name} 必须为有限正数")
        max_presses = config["restart"]["max_presses"]
        if isinstance(max_presses, bool) or not isinstance(max_presses, (int, float)) or int(max_presses) != max_presses or max_presses <= 0:
            raise ValueError("restart.max_presses 必须为正整数")
        confirm_key = config["restart"]["confirm_key"]
        if not isinstance(confirm_key, (str, int)) or isinstance(confirm_key, str) and not confirm_key.strip():
            raise ValueError("restart.confirm_key 必须为有效按键名称")
    for rule in config["restart"]["rules"]:
        for name in ("scene_id", "match_state", "key"):
            if name not in rule:
                raise ValueError(f"菜单规则缺少 {name}")
        for name, default in (("hold_seconds", 0.08), ("interval_seconds", 1), ("max_presses", 3)):
            value = float(rule.get(name, default))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"菜单规则 {name} 必须为有限正数")


def load_config(path: str | Path = "configs/cpu_reimu.yaml") -> dict:
    with resolve_path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    validate(config)
    return copy.deepcopy(config)
