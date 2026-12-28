"""
Layer 3 (`suika_vnext.rl.ppo_trainer`): Autonomous Pure-C++ AVX2 Multi-Process Rollout +
GPU Recurrent PPO Trainer & Rolling Symmetric Paired `1P + 2P` BO3 Evaluator for `SuikaPolicyVNext`.

Directly reuses existing V-Next & Yidhar v13 engineering assets:
  1. Reuses the already-staged `data/workers/worker0..15` headless
     `th123.exe` + `vnext_soku_bridge.dll` + `vnext_soku_null.dll` runtime (`0` worker rebuild).
  2. Default fast path (`use_mp_env=True, use_cpp_rollout=True`): dispatches ONE autonomous `T_roll`
     rollout to `W` 0-Torch child processes running `VNextFastInfer.dll` (AVX2+FMA3, `10.46 MB`
     L3-shared weight SHM, zero per-frame IPC, zero-copy rollout SHM -> `~4,600-5,000 Learner FPS` at `W=16`),
     while retaining the PyTorch/ThreadPool fallback for `yidhar_v13` blind exams and mock-env unit tests.
  3. Exact FP32 `Epoch-0, Step-0` ratio `== 1.000000` (`|new_lp - old_lp| < 1e-4`).
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
import contextlib
from dataclasses import asdict, dataclass, field
import json
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .evaluation import Behavior, PairedResults
from .combat_diagnostics import CombatDiagnostics, merge_rollouts

from ..config import SuikaVNextConfig
from ..data.types import ensure_soku_ref_path
from ..fast_infer import VNextFastInferLib, is_cfg_compatible_with_fast_infer, pack_vnext_weights
from ..model import LiveStateVNext, SuikaPolicyVNext
from ..optim import DecoupledAdamW, build_adamw
from ..session import LIVE_INPUT_KEYS, LiveAgentSession, SessionTickResult, compile_step_features_jit
from ..training.checkpoint import (
    CKPT_ALGORITHM, CKPT_ALGORITHM_PPO,
    CKPT_ARCH_VERSION,
    load_bc_checkpoint,
)
from .decks import DeckPool, draw_suika_deck, load_deck_file, validate_pool
from .headless_env import (
    DEFAULT_RL_BASE_PORT,
    DEFAULT_WORKERS_ROOT,
    HeadlessSuikaMirrorEnv,
    SideObs,
    YidharV13SuikaRival,
)
from .mp_env import SubprocSuikaMirrorEnv
from .ppo_loss import (
    ChunkedRolloutBatch,
    DualAdaptiveEntropy,
    ppo_update_chunks,
)


@dataclass
class RivalSpec:
    """Descriptor for an opponent policy in `pool.json` or blind external benchmark."""

    rival_id: str
    ckpt_path: str
    kind: str = "vnext"         # "vnext" | "yidhar_v13"
    role: str = "main"          # "anchor" | "main" | "exploiter" | "external"
    generation: int = 0
    temperature: float = 1.0
    btn_temp: float = 1.0
    intent_temp: float = 1.0
    hold_temp: float = 1.0
    fixed_anchor: bool = False
    deck_pool: Optional[DeckPool] = None
    deck_config: Optional[str] = None
    skill_variant_mix_prob: float = 0.0

    def __post_init__(self):
        # 持久化具体卡组，配置文件日后被修改或移走也不改变冻结对手。
        if self.deck_config is not None:
            self.deck_config = str(self.deck_config)
        if self.deck_pool is not None:
            self.deck_pool = validate_pool(self.deck_pool)
        elif self.deck_config is not None:
            self.deck_pool = load_deck_file(self.deck_config)
        if not 0 <= self.skill_variant_mix_prob <= 1:
            raise ValueError("技能卡替换概率必须在 0 到 1 之间")

    def draw_eval_deck(self, rng):
        if self.deck_pool is None:
            return draw_suika_deck(rng, skill_variant_mix_prob=0.0)
        return draw_suika_deck(rng, deck_pool=self.deck_pool,
                               skill_variant_mix_prob=self.skill_variant_mix_prob)


@dataclass
class MatchAssignment:
    """Per-BO3 match assignment dispatched to a worker game slot."""

    mode: str = "selfplay"      # "selfplay" (learner plays BOTH 1P & 2P) | "pool_rival"
    learner_side: int = 0       # used when `mode == "pool_rival"` (`0` = 1P, `1` = 2P)
    rival: Optional[RivalSpec] = None
    p1_delay_range: Tuple[int, int] = (4, 2)
    p2_delay_range: Tuple[int, int] = (4, 2)
    k_delay: int = 0
    p1_deck: Optional[tuple[int, ...]] = None
    p2_deck: Optional[tuple[int, ...]] = None

    def deck_kwargs(self):
        return {k: v for k, v in (("p1_deck", self.p1_deck), ("p2_deck", self.p2_deck)) if v is not None}

    def worker_request(self):
        return dict(mode=self.mode, learner_side=int(self.learner_side),
                    p1_delay_range=tuple(self.p1_delay_range), p2_delay_range=tuple(self.p2_delay_range),
                    k_delay=int(self.k_delay), **self.deck_kwargs())


@dataclass
class PPOTrainConfig:
    """Configuration for Single-Learner Suika Mirror PPO (`SuikaMirrorPPOTrainer`)."""

    init_ckpt: str
    anchor_ckpt: str
    out_dir: str
    num_workers: int = 16
    workers_root: str = str(DEFAULT_WORKERS_ROOT)
    base_port: int = DEFAULT_RL_BASE_PORT
    rollout_steps: int = 1024
    chunk_len: int = 64
    actor_lr: float = 3e-5
    critic_lr: float = 3e-4
    film_stem_lr_mult: float = 0.20
    weight_decay: float = 1e-4
    clip_eps: float = 0.20
    kl_coef: float = 0.06
    kl_threat_scale: float = 1.0
    gamma: float = 0.999
    gae_lambda: float = 0.97
    critic_epochs: int = 4
    actor_epochs: int = 2
    minibatch_chunks: int = 32
    grad_clip: float = 0.50
    target_kl: float = 0.025
    critic_warmup_updates: int = 3
    init_alpha_ent: float = 0.005
    target_entropy_ratio: float = 0.78
    enable_charge_hysteresis: bool = False  # Disabled during PPO so `pi_theta(a|s)` is C-inf continuous (no 0.55 step-discontinuity k3 spikes!)
    charge_continue_threshold: float = 0.55
    selfplay_prob: float = 0.30
    anchor_prob: float = 0.05
    rival_human_delay_prob: float = 0.0
    rival_human_delay_range: Tuple[int, int] = (13, 10)
    native_delay_range: Tuple[int, int] = (4, 2)
    k_delay_choices: Tuple[int, ...] = (0, 1, 2)
    k_delay_probs: Tuple[float, ...] = (0.70, 0.15, 0.15)
    reward_profile: str = "zero_sum_v1"
    skill_variant_mix_prob: float = 0.20
    max_round_frames: int = 9600
    eval_round_frames: int = 18000
    qos: str = "max"
    device: str = "auto"
    rollout_device: str = "auto"  # 'auto' -> CPU TorchScript JIT-OPT w/ parallel rival threads (5-8x faster than WDDM GPU eager)
    use_rollout_jit: bool = True  # trace + optimize_for_inference for step_features (verified < 1e-4 parity)
    use_mp_env: bool = True       # 0-Torch multi-process SharedMemory env pool (eliminates GIL serialization across workers!)
    use_cpp_rollout: bool = True  # pure-C++ AVX2 VNextFastInfer.dll autonomous rollout inside 0-Torch workers (0 per-frame IPC!)
    rollout_cpu_threads: int = 0  # 0 -> auto (4T on >=12-thread CPUs in max QoS, else 2T)
    seed: int = 2026
    save_every: int = 10
    assert_step0_ratio_tol: float = 2e-3
    # --- Throughput / unattended-operation knobs (do not change the learning algorithm) ---
    max_concurrent_pool_rivals: int = 2   # distinct PFSP pool nets drawn per rotation (each costs 1 GPU call/frame)
    rival_rotate_updates: int = 8         # redraw the active PFSP subset every N updates (~1 BO3 length)
    env_boot_retries: int = 5             # th123 boot attempts (exponential back-off) before raising
    max_env_crashes_per_update: int = 0   # 0 -> 4 * num_workers; exceeding it raises (supervisor restarts)
    heartbeat_path: Optional[str] = None  # touched every ~256 frames for the external watchdog

    def validate(self) -> None:
        if not 0 <= self.kl_coef < float("inf"):
            raise ValueError("KL 系数必须为非负有限数")
        if self.chunk_len <= 0 or self.rollout_steps <= 0 or (self.rollout_steps % self.chunk_len) != 0:
            raise ValueError(
                f"rollout_steps ({self.rollout_steps}) must be a positive multiple of chunk_len ({self.chunk_len})"
            )
        if self.num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {self.num_workers}")
        if len(self.k_delay_choices) != len(self.k_delay_probs) or not self.k_delay_choices:
            raise ValueError("k_delay_choices and k_delay_probs must have matching non-zero length")


def build_actor_and_critic_optimizers(
    net: SuikaPolicyVNext,
    *,
    actor_lr: float,
    critic_lr: float,
    weight_decay: float = 1e-4,
    film_stem_lr_mult: float = 0.20,
) -> Tuple[DecoupledAdamW, DecoupledAdamW]:
    """Build strictly disjoint FP32-master `DecoupledAdamW` optimizers for Actor and `HLGaussCritic`."""
    for p in net.critic.parameters():
        p.requires_grad_(False)
    try:
        actor_opt = build_adamw(
            net,
            lr=float(actor_lr),
            weight_decay=float(weight_decay),
            film_stem_lr_mult=float(film_stem_lr_mult),
        )
    finally:
        for p in net.critic.parameters():
            p.requires_grad_(True)

    critic_opt = build_adamw(
        net.critic,
        lr=float(critic_lr),
        weight_decay=float(weight_decay),
        film_stem_lr_mult=1.0,
    )
    return actor_opt, critic_opt


def save_ppo_checkpoint(
    path: Path | str,
    net: SuikaPolicyVNext,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    entropy_ctrl: DualAdaptiveEntropy,
    *,
    step: int,
    frames_seen: int,
    source_val_nll: float,
    train_cfg: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically write a `suika_vnext_ppo` checkpoint directly loadable by `scripts/play_live.py`."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    for name, p in net.named_parameters():
        if p.dtype != torch.float32:
            raise TypeError(f"Refusing to save non-FP32 parameter {name!r} (dtype={p.dtype})")
        if not bool(torch.isfinite(p).all()):
            raise RuntimeError(f"Refusing to save non-finite parameter {name!r} at PPO step={step}!")

    payload: Dict[str, Any] = {
        "algorithm": CKPT_ALGORITHM_PPO,
        "arch_version": CKPT_ARCH_VERSION,
        "model_cfg": asdict(net.cfg),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "optimizer": actor_opt.state_dict(),
        "critic_optimizer": critic_opt.state_dict(),
        "entropy_ctrl": entropy_ctrl.state_dict(),
        "step": int(step),
        "stage": 4,
        "frames_seen": int(frames_seen),
        "best_val_nll": float(source_val_nll),
        "train_cfg": dict(train_cfg),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if extra:
        payload["extra"] = dict(extra)

    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst)
    return dst


class _StreamChunkAccumulator:
    """In-memory `[T_roll, ...]` collector for one persistent learner stream `(worker_id, stream_slot)`."""

    def __init__(self, worker_id: int, stream_slot: int, total_steps: int, chunk_len: int, cfg: SuikaVNextConfig) -> None:
        self.worker_id = int(worker_id)
        self.stream_slot = int(stream_slot)
        self.T = int(total_steps)
        self.C = int(chunk_len)
        self.K_c = self.T // self.C
        g = cfg.group_dims

        self.x: Dict[str, np.ndarray] = {
            "self": np.zeros((self.T, g["self"]), dtype=np.float32),
            "opp": np.zeros((self.T, g["opp"]), dtype=np.float32),
            "rel": np.zeros((self.T, g["rel"]), dtype=np.float32),
            "card": np.zeros((self.T, g["card"]), dtype=np.float32),
            "weather": np.zeros((self.T, g["weather"]), dtype=np.float32),
            "ids": np.zeros((self.T, 4), dtype=np.int64),
            "card_idx": np.zeros((self.T, 10), dtype=np.int64),
            "weather_ids": np.zeros((self.T, 2), dtype=np.int64),
            "obj_e": np.zeros((self.T, 24, g["obj"]), dtype=np.float32),
            "obj_e_act": np.zeros((self.T, 24), dtype=np.int64),
            "obj_e_mask": np.zeros((self.T, 24), dtype=np.bool_),
            "obj_b": np.zeros((self.T, 24, g["obj"]), dtype=np.float32),
            "obj_b_act": np.zeros((self.T, 24), dtype=np.int64),
            "obj_b_mask": np.zeros((self.T, 24), dtype=np.bool_),
            "extra": np.zeros((self.T, cfg.extra_dim), dtype=np.float32),
        }
        self.chunk_init_states: List[LiveStateVNext] = []
        self.reset_mask = np.zeros((self.T,), dtype=np.bool_)
        self.round_reset_mask = np.zeros((self.T,), dtype=np.bool_)
        self.round_done = np.zeros((self.T,), dtype=np.bool_)
        self.active_frame = np.zeros((self.T,), dtype=np.bool_)
        self.active_decision = np.zeros((self.T,), dtype=np.bool_)
        self.defense_threat = np.zeros((self.T,), dtype=np.bool_)
        self.rewards = np.zeros((self.T,), dtype=np.float32)
        self.intent = np.zeros((self.T,), dtype=np.int64)
        self.direction = np.zeros((self.T,), dtype=np.int64)
        self.buttons = np.zeros((self.T, 6), dtype=np.float32)
        self.trig = np.zeros((self.T,), dtype=np.int64)
        self.hold = np.zeros((self.T,), dtype=np.int64)
        self.charge_lock_btn = np.full((self.T,), -1, dtype=np.int64)
        self.old_log_prob = np.zeros((self.T,), dtype=np.float32)
        self.tail_bootstrap: float = 0.0
        self.trunc_features: list = []
        self.tail_st_det: Optional[Dict[str, torch.Tensor]] = None
        self.tail_core_det: Optional[torch.Tensor] = None

    def record_pre_step_chunk_state(self, t: int, session_state: LiveStateVNext) -> None:
        if (t % self.C) == 0:
            self.chunk_init_states.append(session_state.clone())

    def record_pad(self, t: int) -> None:
        """
        Placeholder frame for a slot whose game is (re)booting or just crashed. It carries no decision,
        no reward and no critic target (`active_frame = False`) and is a GAE cut (`round_done = True`).
        The next real frame of this stream always starts a new BO3 (`reset_mask = True`), so the recurrent
        state the update replays over these zero frames is wiped before any recorded decision is re-scored.
        """
        for k in LIVE_INPUT_KEYS:
            self.x[k][t] = 0
        self.reset_mask[t] = False
        self.round_reset_mask[t] = False
        self.active_frame[t] = False
        self.round_done[t] = True
        self.rewards[t] = 0.0
        self.defense_threat[t] = False
        self.active_decision[t] = False
        self.old_log_prob[t] = 0.0

    def record_step(
        self,
        t: int,
        obs: SideObs,
        tick: SessionTickResult,
        *,
        reward: float,
        round_done: bool,
    ) -> None:
        for k in LIVE_INPUT_KEYS:
            self.x[k][t] = obs.x_step[k][0]
        self.reset_mask[t] = bool(obs.is_new_match)
        self.round_reset_mask[t] = bool(obs.is_new_round and not obs.is_new_match)
        self.active_frame[t] = bool(obs.active_battle)
        self.round_done[t] = bool(round_done or (not obs.active_battle))
        self.rewards[t] = float(reward)
        self.defense_threat[t] = bool(obs.defense_threat)

        is_dec = bool(tick.decision_made and obs.active_battle)
        self.active_decision[t] = is_dec
        if is_dec:
            self.intent[t] = int(tick.intent)
            self.direction[t] = int(tick.direction)
            if tick.buttons_vec is not None:
                self.buttons[t] = tick.buttons_vec[0].detach().cpu().numpy()
            self.trig[t] = int(tick.trig)
            self.hold[t] = int(tick.hold_idx)
            self.charge_lock_btn[t] = int(tick.charge_lock_btn)
            if tick.log_prob is not None:
                self.old_log_prob[t] = float(tick.log_prob[0].item())


class _ShmRolloutAccumulator:
    """Zero-copy duck-typed adapter exposing a worker's rollout SharedMemory views to `_assemble_gpu_chunk_batch`."""

    def __init__(
        self,
        worker_id: int,
        stream_slot: int,
        total_steps: int,
        chunk_len: int,
        views: Dict[str, np.ndarray],
    ) -> None:
        self.worker_id = int(worker_id)
        self.stream_slot = int(stream_slot)
        self.T = int(total_steps)
        self.C = int(chunk_len)
        self.K_c = self.T // self.C
        self.x: Dict[str, np.ndarray] = {k: views[f"x_{k}"] for k in LIVE_INPUT_KEYS}
        ch = views["chunk_h"]
        ck = views["chunk_k"]
        cv = views["chunk_v"]
        cm = views["chunk_valid"]
        cs = views["chunk_step"]
        self.chunk_init_states: List[LiveStateVNext] = [
            LiveStateVNext(
                rglru_h=torch.from_numpy(ch[i : i + 1].copy()),
                kv_cache=(
                    torch.from_numpy(ck[i : i + 1].copy()),
                    torch.from_numpy(cv[i : i + 1].copy()),
                    torch.from_numpy(cm[i : i + 1].astype(np.bool_, copy=True)),
                    torch.from_numpy(cs[i : i + 1].copy()),
                ),
            )
            for i in range(self.K_c)
        ]
        self.reset_mask = views["reset_mask"]
        self.round_reset_mask = views["round_reset_mask"]
        self.round_done = views["round_done"]
        self.active_frame = views["active_frame"]
        self.active_decision = views["active_decision"]
        self.defense_threat = views["defense_threat"]
        self.rewards = views["rewards"]
        self.intent = views["intent"]
        self.direction = views["direction"]
        self.buttons = views["buttons"]
        self.trig = views["trig"]
        self.hold = views["hold"]
        self.charge_lock_btn = views["charge_lock_btn"]
        self.old_log_prob = views["old_log_prob"]
        self.tail_bootstrap: float = 0.0
        self.trunc_features: list = []
        self.tail_st_det: Optional[Dict[str, torch.Tensor]] = None
        self.tail_core_det: Optional[torch.Tensor] = None


@dataclass
class _GameSlotState:
    """Per-worker live BO3 state inside `SuikaMirrorPPOTrainer` (0 subprocess duplication)."""

    worker_id: int
    env: Any
    learner_sessions: Tuple[LiveAgentSession, LiveAgentSession]
    rival_sessions: List[Optional[Any]]
    cur_obs: Optional[Tuple[SideObs, SideObs]] = None
    cur_assignment: Optional[MatchAssignment] = None
    match_hp_dealt: List[int] = None  # type: ignore[assignment]
    matches_completed: int = 0
    cpp_match_active: bool = False
    pending_reset: Optional[Future] = None
    crashes: int = 0
    combat: CombatDiagnostics = field(default_factory=CombatDiagnostics)

    def __post_init__(self) -> None:
        if self.match_hp_dealt is None:
            self.match_hp_dealt = [0, 0]


RolloutWorkerSlot = _GameSlotState


@torch.no_grad()
def _advance_bc(net, states, keys, x_chunks, reset, round_reset):
    """输入按流优先排列。每次并行推进同一时段，不能把不同时间块当成独立对局。"""
    n, length = reset.shape
    streams = len(keys)
    chunks = n // streams
    for key in keys:
        if key not in states:
            states[key] = net.init_live_state(1, device=reset.device, dtype=torch.float32)
    start = [states[key] for key in keys]
    kv = None
    if start[0].kv_cache is not None:
        kv = tuple(torch.cat([s.kv_cache[i] for s in start]) for i in range(4))
    state = LiveStateVNext(rglru_h=torch.cat([s.rglru_h for s in start]), kv_cache=kv)
    inputs = {k:v.view(streams, chunks, length, *v.shape[2:]) for k,v in x_chunks.items()}
    initial, cores = [], []
    for j in range(chunks):
        initial.append(state.clone())
        core, _, _, out = net.forward_sequence(
            {k:v[:,j] for k,v in inputs.items()}, extra_dropout_p=0.,
            reset_mask=reset.view(streams,chunks,length)[:,j],
            round_reset_mask=round_reset.view(streams,chunks,length)[:,j],
            state_init=state, return_state=True)
        cores.append(core)
        state = out["next_state"]
    for i,key in enumerate(keys):
        cache = None if state.kv_cache is None else tuple(v[i:i+1].clone() for v in state.kv_cache)
        states[key] = LiveStateVNext(rglru_h=state.rglru_h[i:i+1].clone(), kv_cache=cache)
    cache = None
    if initial[0].kv_cache is not None:
        cache = tuple(torch.stack([s.kv_cache[i] for s in initial], dim=1).flatten(0,1) for i in range(4))
    init = LiveStateVNext(rglru_h=torch.stack([s.rglru_h for s in initial], dim=1).flatten(0,1),
                          kv_cache=cache)
    return torch.stack(cores, dim=1).reshape(n,length,-1), init


class SuikaMirrorPPOTrainer:
    """
    GPU-Batched Multi-Thread Online PPO Trainer reusing `data/workers/worker0..15`.

    All `num_workers` native `th123.exe` instances step concurrently via `ThreadPoolExecutor(num_workers)`,
    while all `SuikaPolicyVNext` forward passes batch onto `self.device` via
    `LiveAgentSession.step_frame_batch`.
    """

    def __init__(
        self,
        cfg: PPOTrainConfig,
        *,
        env_factory: Optional[Callable[[int], Any]] = None,
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        self.out_dir = Path(cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(int(cfg.seed))

        if cfg.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(cfg.device)
        if cfg.rollout_device == "auto":
            # CPU TorchScript optimize_for_inference + parallel multi-network dispatch avoids WDDM GPU
            # launch overhead (~5-8x faster rollout) while reserving 100% GPU VRAM for PPO chunk updates.
            self.rollout_device = torch.device("cpu")
        else:
            self.rollout_device = torch.device(cfg.rollout_device)
        if self.rollout_device.type == "cpu":
            n_thr = int(cfg.rollout_cpu_threads)
            if n_thr <= 0:
                n_cpus = os.cpu_count() or 8
                n_thr = 4 if (n_cpus >= 12 and cfg.qos != "gaming") else 2
            torch.set_num_threads(max(1, n_thr))
        self.gen = torch.Generator(device=self.rollout_device.type).manual_seed(int(cfg.seed) + 65537)
        self._rival_gens: List[torch.Generator] = [
            torch.Generator(device=self.rollout_device.type).manual_seed(int(cfg.seed) + 131071 + 997 * i)
            for i in range(8)
        ]

        init_pkg = load_bc_checkpoint(cfg.init_ckpt, map_location="cpu")
        anc_pkg = load_bc_checkpoint(cfg.anchor_ckpt, map_location="cpu")
        if anc_pkg["algorithm"] != CKPT_ALGORITHM:
            raise ValueError("--anchor 需要固定的人类 BC 权重，不能使用 PPO 断点")
        self.model_cfg = SuikaVNextConfig(**init_pkg["model_cfg"])
        self.source_val_nll = float(init_pkg.get("best_val_nll", 0.0))

        self.net = SuikaPolicyVNext(self.model_cfg).to(device=self.device, dtype=torch.float32).eval()
        self.net.load_state_dict(init_pkg["model"], strict=True)

        # Dedicated rollout mirror on `rollout_device` (shared if on the same device)
        if self.rollout_device == self.device:
            self.rollout_net = self.net
        else:
            self.rollout_net = SuikaPolicyVNext(self.model_cfg).to(device=self.rollout_device, dtype=torch.float32).eval()
            self.rollout_net.load_state_dict(init_pkg["model"], strict=True)
            for p in self.rollout_net.parameters():
                p.requires_grad_(False)

        # 采样和训练可在不同设备上进行，两端始终使用相同的冻结 BC 权重。
        self.anchor_net = SuikaPolicyVNext(self.model_cfg).to(self.rollout_device).eval()
        self.anchor_net.load_state_dict(anc_pkg["model"], strict=True)
        self.anchor_net.requires_grad_(False)
        self.rollout_anchor_net = self.anchor_net
        self._bc_net = self.anchor_net
        if self.device != self.rollout_device:
            from copy import deepcopy
            self._bc_net = deepcopy(self.anchor_net).to(self.device)

        self.actor_opt, self.critic_opt = build_actor_and_critic_optimizers(
            self.net,
            actor_lr=cfg.actor_lr,
            critic_lr=cfg.critic_lr,
            weight_decay=cfg.weight_decay,
            film_stem_lr_mult=cfg.film_stem_lr_mult,
        )
        self.entropy_ctrl = DualAdaptiveEntropy(
            init_alpha=cfg.init_alpha_ent,
            target_ratio_of_initial=cfg.target_entropy_ratio,
        )

        self.update_idx: int = 0
        self.frames_seen: int = 0
        self.warmup_remaining = int(cfg.critic_warmup_updates)

        self.anchor_spec = RivalSpec(
            rival_id="anchor_s4_bc",
            ckpt_path=str(Path(cfg.anchor_ckpt).resolve()),
            kind="vnext",
            role="anchor",
            generation=0,
            temperature=0.85,
            btn_temp=1.0,
            intent_temp=1.0,
            hold_temp=0.90,
            fixed_anchor=True,
        )
        self.rivals: List[RivalSpec] = [self.anchor_spec]
        self.rival_weights: List[float] = [1.0]
        self._rival_draws: List[RivalSpec] = []
        self._rival_draws_update: int = -(10**9)
        self._forced_probe_rival: Optional[RivalSpec] = None
        self._forced_probe_prob: float = 0.0
        self.total_env_crashes: int = 0
        self._last_heartbeat: float = 0.0

        self._anchor_states = {}
        self._vnext_rival_nets: "OrderedDict[Tuple[str, int, int], Tuple[SuikaPolicyVNext, Optional[Any]]]" = OrderedDict()
        self._yidhar_rivals: "OrderedDict[Tuple[str, int, int], YidharV13SuikaRival]" = OrderedDict()
        self._jit_by_net_id: Dict[int, Optional[Any]] = {}
        self._rollout_jit_fn: Optional[Any] = None
        self._rollout_anchor_jit_fn: Optional[Any] = None

        # Pure-C++ AVX2 worker rollout (`VNextFastInfer.dll` + L3-shared weight SharedMemories)
        self._cpp_lib: Optional[VNextFastInferLib] = None
        self._learner_w_shm: Optional[SharedMemory] = None
        self._learner_w_ver: int = 0
        self._rival_w_shms: "OrderedDict[Tuple[str, int, int], SharedMemory]" = OrderedDict()
        self._use_cpp_rollout: bool = False
        if (
            bool(cfg.use_cpp_rollout)
            and bool(cfg.use_mp_env)
            and (env_factory is None)
            and VNextFastInferLib.is_available()
            and is_cfg_compatible_with_fast_infer(self.model_cfg)
        ):
            self._cpp_lib = VNextFastInferLib.get()
            self._learner_w_shm = SharedMemory(create=True, size=self._cpp_lib.weights_size)
            self._learner_w_ver = 1
            pack_vnext_weights(
                self.net,
                self._learner_w_shm.buf,
                version=self._learner_w_ver,
                expected_size=self._cpp_lib.weights_size,
            )
            self._use_cpp_rollout = True
        elif cfg.use_rollout_jit:
            self._rollout_jit_fn = compile_step_features_jit(self.rollout_net, self.rollout_device)
            self._rollout_anchor_jit_fn = compile_step_features_jit(self.rollout_anchor_net, self.rollout_device)
            self._jit_by_net_id[id(self.rollout_anchor_net)] = self._rollout_anchor_jit_fn

        # Thread pools: `_pool` drives lockstep `th123.exe` sockets / async boots; `_infer_pool` runs CPU JIT nets in parallel
        self._pool = ThreadPoolExecutor(max_workers=int(cfg.num_workers), thread_name_prefix="suika_env")
        self._infer_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="suika_inf")
        use_subproc = bool(cfg.use_mp_env) and (env_factory is None) and (
            int(cfg.num_workers) >= 2 or self._use_cpp_rollout
        )

        def _make_env(wid: int) -> Any:
            if env_factory is not None:
                return env_factory(wid)
            cls = SubprocSuikaMirrorEnv if use_subproc else HeadlessSuikaMirrorEnv
            return cls(
                worker_id=wid,
                workers_root=cfg.workers_root,
                base_port=cfg.base_port,
                reward_profile=cfg.reward_profile,
                skill_variant_mix_prob=cfg.skill_variant_mix_prob,
                max_round_frames=cfg.max_round_frames,
                qos=cfg.qos,
                seed=cfg.seed,
            )

        # Spawn all 0-Torch worker subprocesses concurrently (~0.5s total instead of W * 0.3s!)
        envs_created = list(self._pool.map(_make_env, range(int(cfg.num_workers))))
        eff_cth = self._effective_charge_thresh()
        self._slots: List[_GameSlotState] = []
        for wid, env_w in enumerate(envs_created):
            ls0 = LiveAgentSession(
                self.rollout_net,
                device=self.rollout_device,
                greedy=False,
                temperature=1.0,
                btn_temp=1.0,
                intent_temp=1.0,
                hold_temp=1.0,
                charge_continue_threshold=eff_cth,
                in_place_cache=False,
                use_autocast_bf16=False,
            )
            ls1 = LiveAgentSession(
                self.rollout_net,
                device=self.rollout_device,
                greedy=False,
                temperature=1.0,
                btn_temp=1.0,
                intent_temp=1.0,
                hold_temp=1.0,
                charge_continue_threshold=eff_cth,
                in_place_cache=False,
                use_autocast_bf16=False,
            )
            self._slots.append(
                _GameSlotState(
                    worker_id=wid,
                    env=env_w,
                    learner_sessions=(ls0, ls1),
                    rival_sessions=[None, None],
                )
            )

    def _effective_charge_thresh(self) -> float:
        """Return `> 1.0` (disabled) when PPO charge hysteresis is off so policy log-probs are 100% smooth."""
        return float(self.cfg.charge_continue_threshold) if bool(self.cfg.enable_charge_hysteresis) else 2.0

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._drain_pending_resets()
        for sl in self._slots:
            sl.cur_obs = None  # release any SharedMemory buffer views before closing SHM!
            with contextlib.suppress(Exception):
                sl.env.close()
        self._slots.clear()
        with contextlib.suppress(Exception):
            self._pool.shutdown(wait=True)
        with contextlib.suppress(Exception):
            self._infer_pool.shutdown(wait=True)
        # Close weight SharedMemories AFTER all child workers have exited cleanly
        lshm = getattr(self, "_learner_w_shm", None)
        self._learner_w_shm = None
        if lshm is not None:
            with contextlib.suppress(Exception):
                lshm.close()
            with contextlib.suppress(Exception):
                lshm.unlink()
        rshms = getattr(self, "_rival_w_shms", None)
        if rshms is not None:
            while rshms:
                _, wshm = rshms.popitem(last=False)
                with contextlib.suppress(Exception):
                    wshm.close()
                with contextlib.suppress(Exception):
                    wshm.unlink()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _sync_rollout_net(self, *, recompile_jit: bool = True) -> None:
        if self._use_cpp_rollout and self._learner_w_shm is not None and self._cpp_lib is not None:
            self._learner_w_ver += 1
            pack_vnext_weights(
                self.net,
                self._learner_w_shm.buf,
                version=self._learner_w_ver,
                expected_size=self._cpp_lib.weights_size,
            )
            return
        if self.rollout_net is not self.net:
            self.rollout_net.load_state_dict(
                {k: v.detach().to(device=self.rollout_device) for k, v in self.net.state_dict().items()},
                strict=True,
            )
        if recompile_jit and self.cfg.use_rollout_jit:
            self._rollout_jit_fn = compile_step_features_jit(self.rollout_net, self.rollout_device)

    def _get_rival_weight_shm_name(self, ckpt_path: str) -> str:
        assert self._cpp_lib is not None
        rp = str(Path(ckpt_path).resolve())
        p = Path(rp)
        if p.is_file():
            st = p.stat()
            key = (rp, int(st.st_mtime_ns), int(st.st_size))
        else:
            key = (rp, 0, 0)
        if key in self._rival_w_shms:
            shm = self._rival_w_shms.pop(key)
            self._rival_w_shms[key] = shm
            return shm.name

        if rp == str(Path(self.cfg.anchor_ckpt).resolve()):
            src_net = self.anchor_net
        else:
            pkg = load_bc_checkpoint(p, map_location="cpu", expected_cfg=self.model_cfg)
            src_net = SuikaPolicyVNext(self.model_cfg).eval()
            src_net.load_state_dict(pkg["model"], strict=True)

        shm = SharedMemory(create=True, size=self._cpp_lib.weights_size)
        pack_vnext_weights(src_net, shm.buf, version=1, expected_size=self._cpp_lib.weights_size)
        self._rival_w_shms[key] = shm
        return shm.name

    def _trim_rival_weight_cache(self, protected: set[str]) -> None:
        # 只在所有采样回包已收齐或评估尚未派发时淘汰。跨轮对局用到的权重允许暂时超出上限。
        for key, evicted in list(self._rival_w_shms.items()):
            if len(self._rival_w_shms) <= 16:
                break
            if evicted.name in protected:
                continue
            del self._rival_w_shms[key]
            with contextlib.suppress(Exception):
                evicted.close()
            with contextlib.suppress(Exception):
                evicted.unlink()

    # ------------------------------------------------------------------
    # Unattended-operation helpers: heartbeat, async (re)boots with retry, crash accounting
    # ------------------------------------------------------------------
    def _heartbeat(self, force: bool = False) -> None:
        hp = self.cfg.heartbeat_path
        if not hp:
            return
        now = time.time()
        if not force and (now - self._last_heartbeat) < 5.0:
            return
        self._last_heartbeat = now
        with contextlib.suppress(OSError):
            Path(hp).write_text(f"{now:.3f}\n", encoding="utf-8")

    def _reset_env_with_retry(
        self,
        sl: _GameSlotState,
        asg: MatchAssignment,
        *,
        p1_deck: Optional[Sequence[int]] = None,
        p2_deck: Optional[Sequence[int]] = None,
        delay_override: Optional[Tuple[Tuple[int, int], Tuple[int, int], int]] = None,
        need_raw_frame: bool = False,
    ) -> Tuple[SideObs, SideObs]:
        """Boot a fresh BO3 on `sl.env`, retrying with exponential back-off; raises after `env_boot_retries`."""
        if delay_override is not None:
            d1, d2, kd = delay_override
        else:
            d1, d2, kd = asg.p1_delay_range, asg.p2_delay_range, asg.k_delay
        kw: Dict[str, Any] = {"p1_delay_range": d1, "p2_delay_range": d2, "k_delays": (kd, kd)}
        kw.update(asg.deck_kwargs())
        if asg.mode == "eval" and isinstance(sl.env, (SubprocSuikaMirrorEnv, HeadlessSuikaMirrorEnv)):
            kw["max_round_frames"] = self.cfg.eval_round_frames
        if p1_deck is not None:
            kw["p1_deck"] = p1_deck
        if p2_deck is not None:
            kw["p2_deck"] = p2_deck
        if isinstance(sl.env, SubprocSuikaMirrorEnv):
            kw["need_raw_frame"] = bool(
                need_raw_frame or (asg.mode == "pool_rival" and asg.rival is not None and asg.rival.kind == "yidhar_v13")
            )
        last_exc: Optional[BaseException] = None
        n_try = max(1, int(self.cfg.env_boot_retries))
        for attempt in range(n_try):
            try:
                return sl.env.reset(**kw)
            except Exception as exc:  # noqa: BLE001 - any boot failure is retried
                last_exc = exc
                print(
                    f"[ENV-BOOT-RETRY] worker{sl.worker_id} attempt {attempt + 1}/{n_try}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(min(30.0, 2.0 ** attempt))
        raise RuntimeError(f"worker{sl.worker_id} failed to boot th123 after {n_try} attempts") from last_exc

    def _submit_reset(self, sl: _GameSlotState, asg: MatchAssignment) -> None:
        """Start booting the next BO3 for `sl` in the background; the slot is padded until it is ready."""
        self._boot_slot_match(sl, asg)
        sl.cur_obs = None
        sl.pending_reset = self._pool.submit(self._reset_env_with_retry, sl, asg)

    def _poll_pending_reset(self, sl: _GameSlotState, *, block: bool = False) -> bool:
        """Return True when `sl` has a live game. Re-raises if all boot retries failed."""
        fut = sl.pending_reset
        if fut is None:
            return sl.cur_obs is not None
        if not block and not fut.done():
            return False
        sl.cur_obs = fut.result()
        sl.pending_reset = None
        return True

    def _drain_pending_resets(self) -> None:
        """Wait for every in-flight boot (results are discarded by the caller resetting `cur_obs`)."""
        for sl in self._slots:
            if sl.pending_reset is not None:
                with contextlib.suppress(Exception):
                    sl.pending_reset.result()
                sl.pending_reset = None

    def _refresh_rival_draws(self) -> None:
        """
        Draw `max_concurrent_pool_rivals` i.i.d. samples from the PFSP distribution; new matches pick one of
        these draws uniformly. The marginal opponent probability is therefore EXACTLY the PFSP weight, while
        the number of distinct pool networks in play (one batched GPU call per frame each) stays bounded.
        """
        non_anchor = [(r, w) for r, w in zip(self.rivals, self.rival_weights) if not r.fixed_anchor]
        if not non_anchor:
            self._rival_draws = []
        else:
            r_list = [rw[0] for rw in non_anchor]
            w_list = [rw[1] for rw in non_anchor]
            if sum(w_list) <= 0.0:
                w_list = [1.0] * len(r_list)
            k = max(1, int(self.cfg.max_concurrent_pool_rivals))
            self._rival_draws = self.rng.choices(r_list, weights=w_list, k=k)
        self._rival_draws_update = self.update_idx

    def _get_vnext_rival_net(self, ckpt_path: str) -> SuikaPolicyVNext:
        rp = str(Path(ckpt_path).resolve())
        if rp == str(Path(self.cfg.anchor_ckpt).resolve()):
            return self.rollout_anchor_net
        p = Path(rp)
        if p.is_file():
            st = p.stat()
            key = (rp, int(st.st_mtime_ns), int(st.st_size))
        else:
            key = (rp, 0, 0)
        if key in self._vnext_rival_nets:
            net_r, jit_r = self._vnext_rival_nets.pop(key)
            self._vnext_rival_nets[key] = (net_r, jit_r)
            self._jit_by_net_id[id(net_r)] = jit_r
            return net_r
        pkg = load_bc_checkpoint(p, map_location="cpu", expected_cfg=self.model_cfg)
        net_r = SuikaPolicyVNext(self.model_cfg).to(device=self.rollout_device, dtype=torch.float32).eval()
        net_r.load_state_dict(pkg["model"], strict=True)
        for param in net_r.parameters():
            param.requires_grad_(False)
        jit_r = compile_step_features_jit(net_r, self.rollout_device) if self.cfg.use_rollout_jit else None
        self._vnext_rival_nets[key] = (net_r, jit_r)
        self._jit_by_net_id[id(net_r)] = jit_r
        while len(self._vnext_rival_nets) > 8:
            _, (evicted_net, _) = self._vnext_rival_nets.popitem(last=False)
            self._jit_by_net_id.pop(id(evicted_net), None)
        return net_r

    def _make_rival_seat_controller(self, worker_id: int, side: int, spec: RivalSpec) -> Any:
        if spec.kind == "yidhar_v13":
            ykey = (str(Path(spec.ckpt_path).resolve()), int(worker_id), int(side))
            if ykey not in self._yidhar_rivals:
                self._yidhar_rivals[ykey] = YidharV13SuikaRival(
                    spec.ckpt_path, temperature=spec.temperature, greedy=False
                )
            ctrl = self._yidhar_rivals[ykey]
            ctrl.reset_match()
            return ctrl
        r_net = self._get_vnext_rival_net(spec.ckpt_path)
        return LiveAgentSession(
            r_net,
            device=self.rollout_device,
            greedy=False,
            temperature=float(spec.temperature),
            btn_temp=float(spec.btn_temp),
            intent_temp=float(spec.intent_temp),
            hold_temp=float(spec.hold_temp),
            charge_continue_threshold=(
                float(self.cfg.charge_continue_threshold) if spec.fixed_anchor else self._effective_charge_thresh()
            ),
            in_place_cache=False,
            use_autocast_bf16=False,
        )

    def reset_learner_to_checkpoint(
        self,
        ckpt_path: Path | str,
        *,
        kl_coef: Optional[float] = None,
        kl_threat_scale: Optional[float] = None,
        selfplay_prob: Optional[float] = None,
        anchor_prob: Optional[float] = None,
        rival_human_delay_prob: Optional[float] = None,
        reset_optimizers: bool = True,
        expected_role: Optional[str] = None,
    ) -> None:
        pkg = load_bc_checkpoint(ckpt_path, map_location="cpu", expected_cfg=self.model_cfg)
        extra = pkg.get("extra") or {}
        if expected_role is not None and pkg.get("algorithm") == CKPT_ALGORITHM_PPO:
            if extra.get("role") != expected_role:
                raise ValueError(f"checkpoint role {extra.get('role')} does not match {expected_role}")
        old_gamma = (pkg.get("train_cfg") or {}).get("gamma", 0.995)
        self.warmup_remaining = (int(self.cfg.critic_warmup_updates) if old_gamma != self.cfg.gamma
                                 else int(extra.get("warmup_remaining", 0)))
        if "sampling_rng" in extra:
            self.rng.setstate(extra["sampling_rng"])
            self.gen.set_state(extra["rollout_rng"])
            for rng, state in zip(self._rival_gens, extra["rival_rng"]):
                rng.set_state(state)
        self.net.load_state_dict(pkg["model"], strict=True)
        self._sync_rollout_net()
        self._drain_pending_resets()
        for sl in self._slots:
            sl.cur_obs = None
            sl.cur_assignment = None
            sl.cpp_match_active = False
            if isinstance(sl.env, SubprocSuikaMirrorEnv):
                sl.env.cpp_reset_session()
            for ls in sl.learner_sessions:
                ls._jit_step_fn = None
        self._forced_probe_rival = None
        self._forced_probe_prob = 0.0
        if kl_coef is not None:
            self.cfg.kl_coef = float(kl_coef)
        if kl_threat_scale is not None:
            self.cfg.kl_threat_scale = float(kl_threat_scale)
        if selfplay_prob is not None:
            self.cfg.selfplay_prob = float(selfplay_prob)
        if anchor_prob is not None:
            self.cfg.anchor_prob = float(anchor_prob)
        if rival_human_delay_prob is not None:
            self.cfg.rival_human_delay_prob = float(rival_human_delay_prob)

        if reset_optimizers:
            self.actor_opt, self.critic_opt = build_actor_and_critic_optimizers(
                self.net,
                actor_lr=self.cfg.actor_lr,
                critic_lr=self.cfg.critic_lr,
                weight_decay=self.cfg.weight_decay,
                film_stem_lr_mult=self.cfg.film_stem_lr_mult,
            )
            self.entropy_ctrl = DualAdaptiveEntropy(
                init_alpha=self.cfg.init_alpha_ent,
                target_ratio_of_initial=self.cfg.target_entropy_ratio,
            )
            if pkg.get("algorithm") == CKPT_ALGORITHM_PPO and "optimizer" in pkg and "critic_optimizer" in pkg:
                self.actor_opt.load_state_dict(pkg["optimizer"])
                self.critic_opt.load_state_dict(pkg["critic_optimizer"])
                if "entropy_ctrl" in pkg:
                    self.entropy_ctrl.load_state_dict(pkg["entropy_ctrl"])
        self._anchor_states.clear()

    def set_forced_probe_rival(self, rival: Optional[RivalSpec], probe_prob: float = 0.0) -> None:
        """
        Deterministically dedicate `round(n_pool_slots * probe_prob)` pool-rival worker slots to `rival`.
        Used during AlphaStar Exploiter low-win-rate curriculum so the Exploiter never loses contact with
        the target Main (zero curriculum deadlock) while remaining slots train on `PFSP("variance")` history.
        """
        self._forced_probe_rival = rival if (rival is not None and float(probe_prob) > 0.0) else None
        self._forced_probe_prob = float(probe_prob) if self._forced_probe_rival is not None else 0.0

    def set_opponent_distribution(self, rivals: Sequence[RivalSpec], weights: Sequence[float]) -> None:
        if not rivals or len(rivals) != len(weights):
            raise ValueError("rivals and weights must have equal non-zero length")
        tot = float(sum(max(0.0, float(w)) for w in weights))
        norm_w = [1.0 / len(rivals)] * len(rivals) if tot <= 0.0 else [max(0.0, float(w)) / tot for w in weights]
        self.rivals = list(rivals)
        self.rival_weights = norm_w
        self._refresh_rival_draws()

    def _sample_k_delay(self) -> int:
        return int(self.rng.choices(self.cfg.k_delay_choices, weights=self.cfg.k_delay_probs, k=1)[0])

    def _slot_target_mode(self, worker_id: int) -> str:
        W = len(self._slots)
        p_sp = float(self.cfg.selfplay_prob)
        if p_sp <= 0.0:
            n_sp = 0
        elif p_sp >= 1.0:
            n_sp = W
        elif W == 1:
            n_sp = 1 if p_sp >= 0.5 else 0
        else:
            n_sp = min(W - 1, max(1, int(round(W * p_sp))))
        return "selfplay" if int(worker_id) < n_sp else "pool_rival"

    def _sample_slot_assignment(
        self,
        sl: _GameSlotState,
        *,
        fixed_mode: Optional[str] = None,
    ) -> MatchAssignment:
        mode = self._slot_target_mode(sl.worker_id) if fixed_mode is None else str(fixed_mode)
        k_d = self._sample_k_delay()
        if mode == "selfplay":
            return MatchAssignment(
                mode="selfplay",
                p1_delay_range=self.cfg.native_delay_range,
                p2_delay_range=self.cfg.native_delay_range,
                k_delay=k_d,
            )

        # Alternate `1P` (0) <-> `2P` (1) deterministically on every completed BO3 match for this worker!
        learner_side = (int(sl.worker_id) + int(sl.matches_completed)) % 2

        # Deterministic probe slots (e.g. AlphaStar Exploiter curriculum keeps 25% slots probing target Main!)
        chosen_rival: Optional[RivalSpec] = None
        if self._forced_probe_rival is not None and self._forced_probe_prob > 0.0:
            pr_wids = [s.worker_id for s in self._slots if self._slot_target_mode(s.worker_id) == "pool_rival"]
            if pr_wids:
                n_probe = min(len(pr_wids), max(1, int(round(len(pr_wids) * self._forced_probe_prob))))
                if int(sl.worker_id) in pr_wids[:n_probe]:
                    chosen_rival = self._forced_probe_rival

        if chosen_rival is None:
            non_anchor = [(r, w) for r, w in zip(self.rivals, self.rival_weights) if not r.fixed_anchor]
            has_pool = len(non_anchor) > 0

            denom = max(1e-6, 1.0 - self.cfg.selfplay_prob)
            anc_share = min(1.0, self.cfg.anchor_prob / denom)
            if (not has_pool) or (self.rng.random() < anc_share):
                chosen_rival = self.anchor_spec
            else:
                if not self._rival_draws:
                    self._refresh_rival_draws()
                chosen_rival = self.rng.choice(self._rival_draws)

        use_human_lag = (self.cfg.rival_human_delay_prob > 0.0) and (
            self.rng.random() < self.cfg.rival_human_delay_prob
        )
        riv_lag = self.cfg.rival_human_delay_range if use_human_lag else self.cfg.native_delay_range
        p1_lag = self.cfg.native_delay_range if learner_side == 0 else riv_lag
        p2_lag = riv_lag if learner_side == 0 else self.cfg.native_delay_range
        # 在分配 BO3 时只抽一次，重试保持原卡组；普通对手仍由环境抽牌。
        bound = chosen_rival.draw_eval_deck(self.rng) if chosen_rival.deck_pool is not None else None
        return MatchAssignment(
            mode="pool_rival",
            learner_side=learner_side,
            rival=chosen_rival,
            p1_deck=bound if learner_side == 1 else None,
            p2_deck=bound if learner_side == 0 else None,
            p1_delay_range=p1_lag,
            p2_delay_range=p2_lag,
            k_delay=k_d,
        )

    def _boot_slot_match(self, sl: _GameSlotState, asg: MatchAssignment) -> None:
        sl.cur_assignment = asg
        sl.match_hp_dealt = [0, 0]
        sl.rival_sessions = [None, None]
        if asg.mode == "pool_rival":
            assert asg.rival is not None
            r_side = 1 - int(asg.learner_side)
            sl.rival_sessions[r_side] = self._make_rival_seat_controller(sl.worker_id, r_side, asg.rival)

    @torch.no_grad()
    def _peek_bootstrap_values(
        self, pairs: Sequence[Tuple[LiveAgentSession, SideObs]]
    ) -> Tuple[List[float], List[Dict[str, torch.Tensor]], List[torch.Tensor]]:
        if not pairs:
            return [], [], []
        sessions = [p[0] for p in pairs]
        obs_list = [p[1] for p in pairs]
        x_prepped = [sess._prepare_step_inputs(obs_list[i].x_step) for i, sess in enumerate(sessions)]
        x_b = {k: torch.cat([xp[k] for xp in x_prepped], dim=0) for k in LIVE_INPUT_KEYS}

        st_list: List[LiveStateVNext] = []
        for sess, obs in pairs:
            st_i = sess.state.clone()
            if obs.is_new_match:
                st_i = self.rollout_net.init_live_state(1, device=self.rollout_device, dtype=torch.float32)
            elif obs.is_new_round:
                st_i = st_i.reset_round_where(torch.ones((1,), dtype=torch.bool, device=self.rollout_device))
            st_list.append(st_i)

        h_b = torch.cat([s.rglru_h for s in st_list], dim=0)
        kv_b = (
            (
                torch.cat([s.kv_cache[0] for s in st_list], dim=0),
                torch.cat([s.kv_cache[1] for s in st_list], dim=0),
                torch.cat([s.kv_cache[2] for s in st_list], dim=0),
                torch.cat([s.kv_cache[3] for s in st_list], dim=0),
            )
            if st_list[0].kv_cache is not None
            else None
        )
        core_b, _, _, st_d = self.rollout_net.step_features(
            x_b, LiveStateVNext(rglru_h=h_b, kv_cache=kv_b), in_place_cache=False
        )
        vals = self.rollout_net.value(st_d, h_temp=core_b)
        crit_keys = ("self", "opp", "rel", "card", "weather", "enemy", "own_obj")
        st_per = [
            {k: st_d[k][i : i + 1].detach().to(device=self.device) for k in crit_keys}
            for i in range(len(pairs))
        ]
        core_per = [core_b[i : i + 1].detach().to(device=self.device) for i in range(len(pairs))]
        return [float(v) for v in vals.detach().cpu().tolist()], st_per, core_per

    @torch.no_grad()
    def _peek_bootstrap_values_from_shm(
        self,
        items: Sequence[Tuple[Dict[str, np.ndarray], bool, bool]],
    ) -> Tuple[List[float], List[Dict[str, torch.Tensor]], List[torch.Tensor]]:
        """Compute tail `V(s_T)` AND export detached tail features for post-Critic fresh `V_new(s_T)` GAE."""
        if not items:
            return [], [], []
        B = len(items)
        x_b = {
            k: torch.from_numpy(np.concatenate([it[0][f"tail_x_{k}"] for it in items], axis=0)).to(device=self.device)
            for k in LIVE_INPUT_KEYS
        }
        h_list = []
        k_list = []
        v_list = []
        m_list = []
        s_list = []
        for rv, is_new_m, is_new_r in items:
            if is_new_m:
                h_list.append(np.zeros((1, self.model_cfg.d_model), dtype=np.float32))
                k_list.append(np.zeros((1, 4, 64, 64), dtype=np.float32))
                v_list.append(np.zeros((1, 4, 64, 64), dtype=np.float32))
                m_list.append(np.zeros((1, 64), dtype=np.bool_))
                s_list.append(np.zeros((1,), dtype=np.int64))
            elif is_new_r:
                h_list.append(rv["tail_h"][None, :].copy())
                k_list.append(np.zeros((1, 4, 64, 64), dtype=np.float32))
                v_list.append(np.zeros((1, 4, 64, 64), dtype=np.float32))
                m_list.append(np.zeros((1, 64), dtype=np.bool_))
                s_list.append(np.zeros((1,), dtype=np.int64))
            else:
                h_list.append(rv["tail_h"][None, :].copy())
                k_list.append(rv["tail_k"][None, ...].copy())
                v_list.append(rv["tail_v"][None, ...].copy())
                m_list.append(rv["tail_valid"][None, :].astype(np.bool_, copy=True))
                s_list.append(rv["tail_step"].copy())

        st_b = LiveStateVNext(
            rglru_h=torch.from_numpy(np.concatenate(h_list, axis=0)).to(device=self.device, dtype=torch.float32),
            kv_cache=(
                torch.from_numpy(np.concatenate(k_list, axis=0)).to(device=self.device, dtype=torch.float32),
                torch.from_numpy(np.concatenate(v_list, axis=0)).to(device=self.device, dtype=torch.float32),
                torch.from_numpy(np.concatenate(m_list, axis=0)).to(device=self.device, dtype=torch.bool),
                torch.from_numpy(np.concatenate(s_list, axis=0)).to(device=self.device, dtype=torch.long),
            ),
        )
        core_b, _, _, st_d = self.net.step_features(x_b, st_b, in_place_cache=False)
        vals = self.net.value(st_d, h_temp=core_b)
        crit_keys = ("self", "opp", "rel", "card", "weather", "enemy", "own_obj")
        st_per = [{k: st_d[k][i : i + 1].detach() for k in crit_keys} for i in range(B)]
        core_per = [core_b[i : i + 1].detach() for i in range(B)]
        return [float(v) for v in vals.detach().cpu().tolist()], st_per, core_per

    def _collect_cpp_rollout(self) -> Tuple[List[Any], List[Dict[str, Any]]]:
        """
        Autonomous Pure-C++ AVX2 Multi-Process Rollout:
        Dispatches ONE `CPP_ROLLOUT` command to all `W` 0-Torch workers, which execute all `T_roll`
        frames concurrently in parallel across all CPU cores (0 per-frame IPC, 0 Python PyTorch dispatch)
        and write transitions + pre-chunk snapshots straight into zero-copy rollout SharedMemories.
        """
        assert self._learner_w_shm is not None
        T_roll = int(self.cfg.rollout_steps)
        C = int(self.cfg.chunk_len)
        max_crashes = int(self.cfg.max_env_crashes_per_update) or 4 * len(self._slots)

        if (self.update_idx - self._rival_draws_update) >= max(1, int(self.cfg.rival_rotate_updates)):
            self._refresh_rival_draws()

        slot_views: Dict[int, List[Dict[str, np.ndarray]]] = {}

        # Fire all W autonomous rollouts concurrently
        for sl in self._slots:
            assert isinstance(sl.env, SubprocSuikaMirrorEnv)
            target_mode = self._slot_target_mode(sl.worker_id)
            n_streams = 2 if target_mode == "selfplay" else 1
            r_shm_name, r_views = sl.env.ensure_rollout_shm(n_streams, T_roll, C)
            slot_views[sl.worker_id] = r_views

            # Pre-sample 8 upcoming match assignments with exact PFSP & deterministic 1P<->2P alternation.
            # When the worker already has an active BO3 in progress (`cpp_match_active == True`), slot 0 of
            # `asg_queue` will be consumed for the NEXT match (not the current one), so start at `saved_mc + 1`!
            saved_mc = sl.matches_completed
            q_offset = 1 if sl.cpp_match_active else 0
            asg_queue: List[Dict[str, Any]] = []
            for q_i in range(8):
                sl.matches_completed = saved_mc + q_offset + q_i
                a = self._sample_slot_assignment(sl, fixed_mode=target_mode)
                d = a.worker_request()
                if a.mode == "pool_rival" and a.rival is not None:
                    d["rival_id"] = a.rival.rival_id
                    d["rival_shm_name"] = self._get_rival_weight_shm_name(a.rival.ckpt_path)
                    d["rival_temps"] = (
                        float(a.rival.temperature),
                        float(a.rival.btn_temp),
                        float(a.rival.intent_temp),
                        float(a.rival.hold_temp),
                    )
                asg_queue.append(d)
            sl.matches_completed = saved_mc

            req = {
                "T_roll": T_roll,
                "chunk_len": C,
                "rollout_shm_name": r_shm_name,
                "learner_shm_name": self._learner_w_shm.name,
                "learner_temps": (1.0, 1.0, 1.0, 1.0),
                "charge_thresh": self._effective_charge_thresh(),
                "target_mode": target_mode,
                "assignment_queue": asg_queue,
                "env_boot_retries": int(self.cfg.env_boot_retries),
            }
            sl.env.send_cpp_rollout(req)

        # Wait for all W workers (pulsing heartbeat periodically)
        ordered_accs: List[_ShmRolloutAccumulator] = []
        match_records: List[Dict[str, Any]] = []
        boot_targets: List[_ShmRolloutAccumulator] = []
        boot_items: List[Tuple[Dict[str, np.ndarray], bool, bool]] = []
        tot_infer_s = 0.0
        tot_env_s = 0.0
        tot_respawns = 0
        tot_pad = 0
        tot_crashes = 0
        truncations = 0
        trunc_entries = []
        combat_rows = []

        active_rivals: set[str] = set()
        for sl in self._slots:
            assert isinstance(sl.env, SubprocSuikaMirrorEnv)
            self._heartbeat()
            rep = sl.env.recv_cpp_rollout(timeout_s=240.0)
            combat_rows.append(rep.get("combat", ()))
            truncations += rep["truncations"]
            for slot, t, snap in rep["trunc_snapshots"]:
                trunc_entries.append((len(ordered_accs) + slot, t, snap))
            if rep["active_rival_shm_name"] is not None:
                active_rivals.add(rep["active_rival_shm_name"])
            match_records.extend(rep["match_records"])
            sl.matches_completed += int(rep["matches_finished"])
            sl.cpp_match_active = True
            tot_respawns += int(rep["respawns"])
            tot_pad += int(rep["pad_frames"])
            c_i = int(rep["crashes"])
            tot_crashes += c_i
            sl.crashes += c_i
            self.total_env_crashes += c_i
            tot_infer_s += float(rep["infer_s"])
            tot_env_s += float(rep["env_s"])

            r_views = slot_views[sl.worker_id]
            t_meta = rep["tail_meta"]
            for st_slot, rv in enumerate(r_views):
                acc = _ShmRolloutAccumulator(sl.worker_id, st_slot, T_roll, C, rv)
                ordered_accs.append(acc)
                needs_b, is_nm, is_nr = t_meta[st_slot]
                if needs_b:
                    boot_targets.append(acc)
                    boot_items.append((rv, bool(is_nm), bool(is_nr)))

        self._trim_rival_weight_cache(active_rivals)
        if trunc_entries:
            _, states, cores = self._peek_bootstrap_values_from_shm(
                [(snap, False, False) for _, _, snap in trunc_entries])
            for (idx, t, _), st, core in zip(trunc_entries, states, cores):
                ordered_accs[idx].trunc_features.append((t, st, core))
        if tot_crashes > max_crashes:
            raise RuntimeError(
                f"{tot_crashes} game crashes within one update (> {max_crashes}); aborting for restart"
            )

        b_vals, b_sts, b_cores = self._peek_bootstrap_values_from_shm(boot_items)
        for acc, v_b, st_b, co_b in zip(boot_targets, b_vals, b_sts, b_cores):
            acc.tail_bootstrap = v_b
            acc.tail_st_det = st_b
            acc.tail_core_det = co_b

        W = max(1, len(self._slots))
        self._last_combat = merge_rollouts(combat_rows)
        self._last_collect_timing = {
            "infer_s": round(tot_infer_s / W, 3),
            "env_s": round(tot_env_s / W, 3),
            "respawns": tot_respawns,
            "pad_frames": tot_pad,
            "env_crashes": tot_crashes,
            "truncated": truncations,
        }
        return ordered_accs, match_records

    def _collect_batched_rollout(self) -> Tuple[List[Any], List[Dict[str, Any]]]:
        if self._use_cpp_rollout and all(r.kind == "vnext" for r in self.rivals):
            return self._collect_cpp_rollout()
        T_roll = int(self.cfg.rollout_steps)
        C = int(self.cfg.chunk_len)
        max_crashes = int(self.cfg.max_env_crashes_per_update) or 4 * len(self._slots)

        if (self.update_idx - self._rival_draws_update) >= max(1, int(self.cfg.rival_rotate_updates)):
            self._refresh_rival_draws()

        # NEVER abort an ongoing BO3 match at an update boundary! Only start a game if a slot is empty
        # (initial startup / after evaluation) or if `selfplay_prob` changed the slot's role (`Main <-> Exploiter`).
        # Boots requested HERE are awaited synchronously so the rollout does not start mostly padded; boots that
        # were still in flight from the previous rollout simply keep running in the background.
        start_boots: List[_GameSlotState] = []
        for sl in self._slots:
            target_mode = self._slot_target_mode(sl.worker_id)
            if sl.pending_reset is not None:
                if sl.cur_assignment is not None and sl.cur_assignment.mode == target_mode:
                    continue
                self._drain_pending_resets()
            if sl.cur_obs is None or sl.cur_assignment is None or sl.cur_assignment.mode != target_mode:
                self._submit_reset(sl, self._sample_slot_assignment(sl, fixed_mode=target_mode))
                start_boots.append(sl)
        for sl in start_boots:
            self._poll_pending_reset(sl, block=True)

        accs_by_stream: Dict[Tuple[int, int], _StreamChunkAccumulator] = {}
        ordered_accs: List[_StreamChunkAccumulator] = []
        for sl in self._slots:
            assert sl.cur_assignment is not None
            n_streams = 2 if sl.cur_assignment.mode == "selfplay" else 1
            for st_slot in range(n_streams):
                acc = _StreamChunkAccumulator(sl.worker_id, st_slot, T_roll, C, self.model_cfg)
                accs_by_stream[(sl.worker_id, st_slot)] = acc
                ordered_accs.append(acc)

        match_records: List[Dict[str, Any]] = []
        last_round_done_by_slot: Dict[int, bool] = {sl.worker_id: False for sl in self._slots}
        # Wall-clock breakdown of the rollout loop (seconds), exported into update metrics for profiling
        tm: Dict[str, Any] = {"infer_s": 0.0, "env_s": 0.0, "respawns": 0, "pad_frames": 0, "env_crashes": 0}

        for t in range(T_roll):
            if (t & 255) == 0:
                self._heartbeat()
            _t_inf0 = time.perf_counter()
            # 0. Slots still booting their next BO3 contribute padding frames (no stall for the others)
            live_slots: List[_GameSlotState] = []
            for sl in self._slots:
                assert sl.cur_assignment is not None
                if self._poll_pending_reset(sl):
                    live_slots.append(sl)
                    continue
                n_st = 2 if sl.cur_assignment.mode == "selfplay" else 1
                for st_slot in range(n_st):
                    acc_p = accs_by_stream[(sl.worker_id, st_slot)]
                    acc_p.record_pre_step_chunk_state(t, sl.learner_sessions[st_slot].state)
                    acc_p.record_pad(t)
                    tm["pad_frames"] += 1
                last_round_done_by_slot[sl.worker_id] = True

            # 1. Gather all active learner seats into ONE batched `[B_learn, ...]` forward pass
            l_meta: List[Tuple[int, int, int]] = []  # `(worker_id, physical_side, stream_slot)`
            l_sessions: List[LiveAgentSession] = []
            l_obs: List[SideObs] = []

            r_vnext_groups: Dict[Tuple[int, float, float, float, float], List[Tuple[int, int, LiveAgentSession, SideObs]]] = {}
            r_yidhar_jobs: List[Tuple[int, int, YidharV13SuikaRival, SideObs]] = []

            for sl in live_slots:
                assert sl.cur_obs is not None and sl.cur_assignment is not None
                asg = sl.cur_assignment
                for s in (0, 1):
                    obs_s = sl.cur_obs[s]
                    is_learner = (asg.mode == "selfplay") or (s == int(asg.learner_side))
                    if is_learner:
                        st_slot = s if asg.mode == "selfplay" else 0
                        # Pool-rival slots always bind stream_slot 0 to `sl.learner_sessions[0]` so mid-chunk
                        # BO3 completion + `1P <-> 2P` seat alternation stays on one unbroken `LiveStateVNext`!
                        sess = sl.learner_sessions[st_slot]
                        accs_by_stream[(sl.worker_id, st_slot)].record_pre_step_chunk_state(t, sess.state)
                        if obs_s.is_new_match:
                            sess.reset_match()
                        elif obs_s.is_new_round:
                            sess.reset_round()
                        l_meta.append((sl.worker_id, s, st_slot))
                        l_sessions.append(sess)
                        l_obs.append(obs_s)
                    else:
                        r_ctrl = sl.rival_sessions[s]
                        if isinstance(r_ctrl, YidharV13SuikaRival):
                            r_yidhar_jobs.append((sl.worker_id, s, r_ctrl, obs_s))
                        else:
                            assert isinstance(r_ctrl, LiveAgentSession)
                            if obs_s.is_new_match:
                                r_ctrl.reset_match()
                            elif obs_s.is_new_round:
                                r_ctrl.reset_round()
                            gkey = (
                                id(r_ctrl.net),
                                float(r_ctrl.temperature),
                                float(r_ctrl.btn_temp or r_ctrl.temperature),
                                float(r_ctrl.intent_temp),
                                float(r_ctrl.hold_temp),
                            )
                            r_vnext_groups.setdefault(gkey, []).append((sl.worker_id, s, r_ctrl, obs_s))

            cmds_by_slot: Dict[int, List[Tuple[int, int, int]]] = {
                sl.worker_id: [(0, 0, 0), (0, 0, 0)] for sl in live_slots
            }
            tick_by_stream: Dict[Tuple[int, int], Tuple[int, SessionTickResult]] = {}

            def _run_learner_batch() -> List[SessionTickResult]:
                return LiveAgentSession.step_frame_batch(
                    l_sessions,
                    [o.x_step for o in l_obs],
                    faces=[o.face for o in l_obs],
                    action_ids=[o.action_id for o in l_obs],
                    sequences=[o.sequence for o in l_obs],
                    poses=[o.pose for o in l_obs],
                    inflight_delays=[o.k_delay for o in l_obs],
                    cur_views=[o.fair_view for o in l_obs],
                    sides=[o.side for o in l_obs],
                    record_ppo=True,
                    generator=self.gen,
                    jit_step_fn=self._rollout_jit_fn,
                    skip_action_flags=[not o.active_battle for o in l_obs],
                    reflex_overrides=[o.reflex_override for o in l_obs],
                )

            def _run_rival_group(
                grp_items: List[Tuple[int, int, LiveAgentSession, SideObs]],
                gen_g: torch.Generator,
            ) -> Tuple[List[Tuple[int, int, LiveAgentSession, SideObs]], List[SessionTickResult]]:
                r_sess_l = [item[2] for item in grp_items]
                r_obs_l = [item[3] for item in grp_items]
                jit_r = self._jit_by_net_id.get(id(r_sess_l[0].net))
                r_ticks = LiveAgentSession.step_frame_batch(
                    r_sess_l,
                    [o.x_step for o in r_obs_l],
                    faces=[o.face for o in r_obs_l],
                    action_ids=[o.action_id for o in r_obs_l],
                    sequences=[o.sequence for o in r_obs_l],
                    poses=[o.pose for o in r_obs_l],
                    inflight_delays=[o.k_delay for o in r_obs_l],
                    cur_views=[o.fair_view for o in r_obs_l],
                    sides=[o.side for o in r_obs_l],
                    record_ppo=False,
                    generator=gen_g,
                    jit_step_fn=jit_r,
                    skip_action_flags=[not o.active_battle for o in r_obs_l],
                    reflex_overrides=[o.reflex_override for o in r_obs_l],
                )
                return grp_items, r_ticks

            rival_groups = list(r_vnext_groups.values())
            if self.rollout_device.type == "cpu" and rival_groups:
                # PyTorch C++ TorchScript releases the GIL -> step Learner + all frozen Rivals concurrently!
                r_futs = [
                    self._infer_pool.submit(_run_rival_group, grp, self._rival_gens[gi % len(self._rival_gens)])
                    for gi, grp in enumerate(rival_groups)
                ]
                l_ticks = _run_learner_batch()
                rival_outputs = [f.result() for f in r_futs]
            else:
                l_ticks = _run_learner_batch()
                rival_outputs = [
                    _run_rival_group(grp, self._rival_gens[gi % len(self._rival_gens)])
                    for gi, grp in enumerate(rival_groups)
                ]

            for (wid, phys_side, st_slot), tk in zip(l_meta, l_ticks):
                tick_by_stream[(wid, st_slot)] = (phys_side, tk)
                cmds_by_slot[wid][phys_side] = (tk.kx, tk.ky, tk.buttons_mask)

            for grp, r_ticks in rival_outputs:
                for (wid, s_idx, _, _), rtk in zip(grp, r_ticks):
                    cmds_by_slot[wid][s_idx] = (rtk.kx, rtk.ky, rtk.buttons_mask)

            for wid, s_idx, y_ctrl, y_obs in r_yidhar_jobs:
                cmds_by_slot[wid][s_idx] = y_ctrl.step_obs(y_obs)

            # 2. Step all live native `th123.exe` environments + NumPy feature builders in parallel!
            #    When backed by 0-Torch `SubprocSuikaMirrorEnv`, fire all `W` non-blocking sends first and
            #    receive directly in C (zero GIL serialization across workers AND zero thread-pool wakeup overhead!).
            _t_env0 = time.perf_counter()
            tm["infer_s"] += _t_env0 - _t_inf0
            if not live_slots:
                step_pairs = []
            elif isinstance(live_slots[0].env, SubprocSuikaMirrorEnv):
                step_pairs = []
                send_errs: Dict[int, Exception] = {}
                for sl_item in live_slots:
                    c0, c1 = cmds_by_slot[sl_item.worker_id]
                    try:
                        sl_item.env.send_step(c0, c1)
                    except Exception as exc:  # noqa: BLE001
                        send_errs[sl_item.worker_id] = exc
                for sl_item in live_slots:
                    if sl_item.worker_id in send_errs:
                        step_pairs.append((sl_item, None, send_errs[sl_item.worker_id]))
                    else:
                        try:
                            step_pairs.append((sl_item, sl_item.env.recv_step(), None))
                        except Exception as exc:  # noqa: BLE001
                            step_pairs.append((sl_item, None, exc))
            else:
                def _step_one_slot(sl_item: _GameSlotState):
                    c0, c1 = cmds_by_slot[sl_item.worker_id]
                    try:
                        return sl_item, sl_item.env.step(c0, c1), None
                    except Exception as exc:  # noqa: BLE001 - socket timeout, process death, protocol error
                        return sl_item, None, exc

                step_pairs = list(self._pool.map(_step_one_slot, live_slots))
            tm["env_s"] += time.perf_counter() - _t_env0

            # 3. Record transitions & respawn ONLY games whose BO3 naturally finished (`out.match_done`)
            #    or whose process crashed. Respawns boot asynchronously (other workers keep playing).
            for sl, out, err in step_pairs:
                assert sl.cur_obs is not None and sl.cur_assignment is not None
                n_st = 2 if sl.cur_assignment.mode == "selfplay" else 1

                if err is not None:
                    sl.crashes += 1
                    self.total_env_crashes += 1
                    tm["env_crashes"] += 1
                    print(
                        f"[ENV-CRASH] worker{sl.worker_id} t={t}: {type(err).__name__}: {err} -> match voided, rebooting",
                        file=sys.stderr,
                        flush=True,
                    )
                    if tm["env_crashes"] > max_crashes:
                        raise RuntimeError(
                            f"{tm['env_crashes']} game crashes within one update (> {max_crashes}); aborting for restart"
                        ) from err
                    for st_slot in range(n_st):
                        acc_c = accs_by_stream[(sl.worker_id, st_slot)]
                        acc_c.record_pad(t)  # the decision sampled at t is dropped (never executed)
                        if t > 0:
                            acc_c.round_done[t - 1] = True  # cut GAE at the last real frame (rare truncation)
                    last_round_done_by_slot[sl.worker_id] = True
                    with contextlib.suppress(Exception):
                        sl.env._close_active_game()
                    self._submit_reset(sl, self._sample_slot_assignment(sl, fixed_mode=sl.cur_assignment.mode))
                    tm["respawns"] += 1
                    continue

                sl.match_hp_dealt[0] += int(out.events[0].dealt)
                sl.match_hp_dealt[1] += int(out.events[1].dealt)
                sl.combat.step(sl.cur_obs, out, rollout=True,
                               learner_side=None if n_st == 2 else int(sl.cur_assignment.learner_side))
                last_round_done_by_slot[sl.worker_id] = bool(out.round_done)

                for st_slot in range(n_st):
                    sk = (sl.worker_id, st_slot)
                    phys_side, tk_s = tick_by_stream[sk]
                    accs_by_stream[sk].record_step(
                        t,
                        sl.cur_obs[phys_side],
                        tk_s,
                        reward=out.rewards[phys_side],
                        round_done=out.round_done,
                    )
                    if out.truncated and sl.cur_obs[phys_side].active_battle:
                        _, states, cores = self._peek_bootstrap_values(
                            [(sl.learner_sessions[st_slot], out.obs[phys_side])])
                        accs_by_stream[sk].trunc_features.append((t, states[0], cores[0]))

                if out.match_done:
                    p1w, p2w = int(out.p1_wins), int(out.p2_wins)
                    winner_side = int(p2w > p1w)
                    cur_asg = sl.cur_assignment
                    if out.truncated:
                        tm["truncated"] = tm.get("truncated", 0) + 1
                    elif cur_asg.mode == "pool_rival" and cur_asg.rival is not None:
                        ls = int(cur_asg.learner_side)
                        match_records.append(
                            {
                                "mode": "pool_rival",
                                "rival_id": cur_asg.rival.rival_id,
                                "learner_side": ls,
                                "won": bool(winner_side == ls),
                                "p1_wins": p1w,
                                "p2_wins": p2w,
                                "hp_diff": int(sl.match_hp_dealt[ls] - sl.match_hp_dealt[1 - ls]),
                            }
                        )
                    else:
                        match_records.append(
                            {
                                "mode": "selfplay",
                                "winner_side": winner_side,
                                "p1_wins": p1w,
                                "p2_wins": p2w,
                            }
                        )
                    sl.matches_completed += 1
                    # Flip `1P <-> 2P` seat and draw a fresh rival for the new BO3 (booted in the background)
                    self._submit_reset(sl, self._sample_slot_assignment(sl, fixed_mode=cur_asg.mode))
                    tm["respawns"] += 1
                else:
                    sl.cur_obs = out.obs

        # 4. Batched `V(s_T)` tail bootstrap for all ongoing rounds (booting / crashed slots end on a GAE cut)
        boot_targets: List[_StreamChunkAccumulator] = []
        boot_pairs: List[Tuple[LiveAgentSession, SideObs]] = []
        for sl in self._slots:
            assert sl.cur_assignment is not None
            if sl.cur_assignment.mode == "selfplay":
                seat_map = ((0, 0), (1, 1))
            else:
                seat_map = ((0, int(sl.cur_assignment.learner_side)),)
            for st_slot, phys_side in seat_map:
                acc = accs_by_stream[(sl.worker_id, st_slot)]
                if (
                    sl.pending_reset is not None
                    or sl.cur_obs is None
                    or last_round_done_by_slot[sl.worker_id]
                    or (not sl.cur_obs[phys_side].active_battle)
                ):
                    acc.tail_bootstrap = 0.0
                else:
                    boot_targets.append(acc)
                    boot_pairs.append((sl.learner_sessions[st_slot], sl.cur_obs[phys_side]))

        b_vals_p, b_sts_p, b_cores_p = self._peek_bootstrap_values(boot_pairs)
        for acc, v_b, st_b, co_b in zip(boot_targets, b_vals_p, b_sts_p, b_cores_p):
            acc.tail_bootstrap = v_b
            acc.tail_st_det = st_b
            acc.tail_core_det = co_b

        self._last_combat = merge_rollouts(sl.combat.drain() for sl in self._slots)
        self._last_collect_timing = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tm.items()}
        return ordered_accs, match_records

    @torch.no_grad()
    def _assemble_gpu_chunk_batch(self, accs: Sequence[_StreamChunkAccumulator]) -> ChunkedRolloutBatch:
        S = len(accs)
        T = accs[0].T
        C = accs[0].C
        K_c = T // C
        N_c = S * K_c

        x_chunks: Dict[str, torch.Tensor] = {}
        for k in LIVE_INPUT_KEYS:
            stacked = np.stack([a.x[k] for a in accs], axis=0)
            x_chunks[k] = torch.from_numpy(stacked.reshape(N_c, C, *stacked.shape[2:])).to(device=self.device)

        all_init_st: List[LiveStateVNext] = []
        for a in accs:
            all_init_st.extend(a.chunk_init_states)
        h_init = torch.cat([st.rglru_h for st in all_init_st], dim=0).to(device=self.device, dtype=torch.float32)
        if all_init_st[0].kv_cache is not None:
            kv_init = (
                torch.cat([st.kv_cache[0] for st in all_init_st], dim=0).to(device=self.device, dtype=torch.float32),
                torch.cat([st.kv_cache[1] for st in all_init_st], dim=0).to(device=self.device, dtype=torch.float32),
                torch.cat([st.kv_cache[2] for st in all_init_st], dim=0).to(device=self.device, dtype=torch.bool),
                torch.cat([st.kv_cache[3] for st in all_init_st], dim=0).to(device=self.device, dtype=torch.long),
            )
        else:
            kv_init = None
        init_state = LiveStateVNext(rglru_h=h_init, kv_cache=kv_init)

        def _f_chunk(attr: str, dt: torch.dtype) -> torch.Tensor:
            arr = np.stack([getattr(a, attr) for a in accs], axis=0)
            return torch.from_numpy(arr.reshape(N_c, C, *arr.shape[2:])).to(device=self.device, dtype=dt)

        rm = _f_chunk("reset_mask", torch.bool)
        rrm = _f_chunk("round_reset_mask", torch.bool)
        rdone = _f_chunk("round_done", torch.bool)
        aframe = _f_chunk("active_frame", torch.bool)
        adec = _f_chunk("active_decision", torch.bool)
        dthr = _f_chunk("defense_threat", torch.bool)
        rew = _f_chunk("rewards", torch.float32)
        iy = _f_chunk("intent", torch.long)
        dy = _f_chunk("direction", torch.long)
        by = _f_chunk("buttons", torch.float32)
        tr = _f_chunk("trig", torch.long)
        hy = _f_chunk("hold", torch.long)
        lock = _f_chunk("charge_lock_btn", torch.long)
        old_lp = _f_chunk("old_log_prob", torch.float32)
        tail_boot = torch.tensor([a.tail_bootstrap for a in accs], device=self.device, dtype=torch.float32)
        tail_valid_list = [a.tail_st_det is not None and a.tail_core_det is not None for a in accs]
        tail_valid_mask: Optional[torch.Tensor] = None
        tail_st_det: Optional[Dict[str, torch.Tensor]] = None
        tail_core_det: Optional[torch.Tensor] = None
        if any(tail_valid_list):
            first_valid = next(a for a in accs if a.tail_st_det is not None and a.tail_core_det is not None)
            assert first_valid.tail_st_det is not None and first_valid.tail_core_det is not None
            crit_keys = ("self", "opp", "rel", "card", "weather", "enemy", "own_obj")
            tail_valid_mask = torch.tensor(tail_valid_list, device=self.device, dtype=torch.bool)
            tail_st_det = {
                k: torch.cat(
                    [
                        a.tail_st_det[k] if a.tail_st_det is not None else torch.zeros_like(first_valid.tail_st_det[k])
                        for a in accs
                    ],
                    dim=0,
                )
                for k in crit_keys
            }
            tail_core_det = torch.cat(
                [
                    a.tail_core_det if a.tail_core_det is not None else torch.zeros_like(first_valid.tail_core_det)
                    for a in accs
                ],
                dim=0,
            )

        seat_keys = [(a.worker_id, a.stream_slot) for a in accs]
        anc_core_chunks, anc_init_state = _advance_bc(
            self._bc_net, self._anchor_states, seat_keys, x_chunks, rm, rrm)

        cuts = [(i*T+t, st, core) for i, acc in enumerate(accs) for t, st, core in acc.trunc_features]
        cut_args = {}
        if cuts:
            cut_args = dict(
                trunc_indices=torch.tensor([idx for idx, _, _ in cuts], device=self.device),
                trunc_st={k: torch.cat([st[k] for _, st, _ in cuts]) for k in cuts[0][1]},
                trunc_core=torch.cat([core for _, _, core in cuts]),
            )
        return ChunkedRolloutBatch(
            num_streams=S,
            steps_per_stream=T,
            chunk_len=C,
            x_chunks=x_chunks,
            init_state=init_state,
            anchor_init_state=anc_init_state,
            reset_mask=rm,
            round_reset_mask=rrm,
            round_done=rdone,
            active_decision=adec,
            defense_threat=dthr,
            rewards=rew,
            bootstrap=torch.zeros((N_c,), device=self.device, dtype=torch.float32),
            intent=iy,
            direction=dy,
            buttons=by,
            trig=tr,
            hold=hy,
            charge_lock_btn=lock,
            old_log_prob=old_lp,
            tail_bootstrap=tail_boot,
            active_frame=aframe,
            anchor_core=anc_core_chunks,
            tail_valid_mask=tail_valid_mask,
            tail_st_det=tail_st_det,
            tail_core_det=tail_core_det,
            **cut_args,
        )

    def step_update(self, *, force_critic_warmup: Optional[bool] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        accs, matches = self._collect_batched_rollout()
        t_collect = time.perf_counter() - t0

        t_up0 = time.perf_counter()
        batch = self._assemble_gpu_chunk_batch(accs)
        is_warm = (
            self.warmup_remaining > 0
            if force_critic_warmup is None
            else bool(force_critic_warmup)
        )
        metrics = ppo_update_chunks(
            self.net,
            self._bc_net,
            self.actor_opt,
            self.critic_opt,
            batch,
            self.entropy_ctrl,
            clip_eps=self.cfg.clip_eps,
            kl_coef=self.cfg.kl_coef,
            kl_threat_scale=self.cfg.kl_threat_scale,
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
            critic_epochs=self.cfg.critic_epochs,
            actor_epochs=self.cfg.actor_epochs,
            minibatch_chunks=self.cfg.minibatch_chunks,
            grad_clip=self.cfg.grad_clip,
            target_kl=self.cfg.target_kl,
            is_critic_warmup=is_warm,
            charge_continue_threshold=self._effective_charge_thresh(),
            assert_step0_ratio_tol=self.cfg.assert_step0_ratio_tol,
            seed=self.cfg.seed + self.update_idx,
        )
        # Always sync weights (critic moves during warm-up and supplies tail V(s_T) bootstrap),
        # but only recompile the step_features JIT when the Actor/Encoder actually changed (`not is_warm`).
        self._sync_rollout_net(recompile_jit=(not is_warm))
        t_update = time.perf_counter() - t_up0

        if is_warm:
            self.warmup_remaining = max(0, self.warmup_remaining - 1)
        self.update_idx += 1
        self.frames_seen += int(metrics["frames"])
        self._heartbeat(force=True)
        total_s = max(1e-6, time.perf_counter() - t0)
        metrics.update(
            {
                "update": self.update_idx,
                "frames_seen": self.frames_seen,
                "num_streams": len(accs),
                "fps": round(float(metrics["frames"]) / total_s, 1),
                "collect_s": round(t_collect, 3),
                "update_s": round(t_update, 3),
                "env_frames": int(self.cfg.rollout_steps) * len(self._slots),
                "env_fps": round(int(self.cfg.rollout_steps) * len(self._slots) / total_s, 1),
                **{f"collect_{k}": v for k, v in getattr(self, "_last_collect_timing", {}).items()},
                "env_crashes_total": int(self.total_env_crashes),
                "matches_finished": len(matches),
                "combat": self._last_combat,
                "voided": int(self._last_collect_timing.get("env_crashes", 0)),
                "matches": matches,
            }
        )
        return metrics

    def save_checkpoint(self, path: Path | str, *, extra: Optional[Dict[str, Any]] = None) -> Path:
        return save_ppo_checkpoint(
            path,
            self.net,
            self.actor_opt,
            self.critic_opt,
            self.entropy_ctrl,
            step=self.update_idx,
            frames_seen=self.frames_seen,
            source_val_nll=self.source_val_nll,
            train_cfg=asdict(self.cfg),
            extra={**(extra or {}), "warmup_remaining": self.warmup_remaining,
                   "sampling_rng": self.rng.getstate(), "rollout_rng": self.gen.get_state(),
                   "rival_rng": [g.get_state() for g in self._rival_gens]},
        )

    def evaluate_symmetric_bo3(
        self,
        cand_spec: RivalSpec,
        opp_spec: RivalSpec,
        *,
        n_pairs: int = 8,
        delay_range: Tuple[int, int] = (4, 2),
        k_delay: int = 0,
        max_job_retries: int = 2,
    ) -> Dict[str, Any]:
        """
        Symmetric paired `1P + 2P` BO3 evaluator with ROLLING dispatch across all `num_workers` games:
        every pair shares one deck pair with seats swapped; a worker that finishes its match immediately boots
        the next queued job (no waiting for the slowest match of a batch). A game crash re-queues its job
        (at most `max_job_retries` times) instead of aborting the evaluation.
        """
        self._drain_pending_resets()
        for sl in self._slots:
            sl.cur_obs = None
            sl.cur_assignment = None
            sl.cpp_match_active = False
            if isinstance(sl.env, SubprocSuikaMirrorEnv):
                sl.env.cpp_reset_session()
        self._anchor_states.clear()

        jobs: "deque[Dict[str, Any]]" = deque()
        for p_i in range(max(1, int(n_pairs))):
            d_cand = cand_spec.draw_eval_deck(self.rng)
            d_opp = opp_spec.draw_eval_deck(self.rng)
            jobs.append({"pair": p_i, "cand_side": 0, "p1_deck": d_cand, "p2_deck": d_opp, "retries": 0})
            jobs.append({"pair": p_i, "cand_side": 1, "p1_deck": d_opp, "p2_deck": d_cand, "retries": 0})
        n_jobs_total = len(jobs)
        ledger = PairedResults(n_jobs_total, max_job_retries)

        # Ultra-fast rolling pure-C++ AVX2 evaluation when both sides are V-Next models!
        if self._use_cpp_rollout and cand_spec.kind == "vnext" and opp_spec.kind == "vnext":
            cand_shm = self._get_rival_weight_shm_name(cand_spec.ckpt_path)
            opp_shm = self._get_rival_weight_shm_name(opp_spec.ckpt_path)
            self._trim_rival_weight_cache({cand_shm, opp_shm})
            c_temps = (
                float(cand_spec.temperature),
                float(cand_spec.btn_temp),
                float(cand_spec.intent_temp),
                float(cand_spec.hold_temp),
            )
            o_temps = (
                float(opp_spec.temperature),
                float(opp_spec.btn_temp),
                float(opp_spec.intent_temp),
                float(opp_spec.hold_temp),
            )

            inflight: Dict[int, Dict[str, Any]] = {}
            slot_map = {sl.worker_id: sl for sl in self._slots}
            while jobs or inflight:
                for sl in self._slots:
                    if not jobs:
                        break
                    if sl.worker_id in inflight:
                        continue
                    jb = jobs.popleft()
                    cs = int(jb["cand_side"])
                    req = {
                        "p1_shm_name": cand_shm if cs == 0 else opp_shm,
                        "p2_shm_name": opp_shm if cs == 0 else cand_shm,
                        "p1_temps": c_temps if cs == 0 else o_temps,
                        "p2_temps": o_temps if cs == 0 else c_temps,
                        "p1_greedy": False,
                        "p2_greedy": False,
                        "charge_thresh": self._effective_charge_thresh(),
                        "p1_delay_range": tuple(delay_range),
                        "p2_delay_range": tuple(delay_range),
                        "k_delay": int(k_delay),
                        "p1_deck": jb["p1_deck"],
                        "p2_deck": jb["p2_deck"],
                        "env_boot_retries": int(self.cfg.env_boot_retries),
                        "max_round_frames": self.cfg.eval_round_frames,
                    }
                    assert isinstance(sl.env, SubprocSuikaMirrorEnv)
                    try:
                        sl.env.send_cpp_eval_bo3(req)
                        inflight[sl.worker_id] = jb
                    except (OSError, RuntimeError) as exc:
                        self.total_env_crashes += 1
                        if ledger.finish(jb, error=repr(exc)):
                            jobs.appendleft(jb)

                self._heartbeat()
                # Poll all active workers and harvest whichever BO3 finished first
                harvested = False
                for wid in list(inflight.keys()):
                    env_w = slot_map[wid].env
                    assert isinstance(env_w, SubprocSuikaMirrorEnv)
                    if env_w._conn is not None and env_w._conn.poll(0.05):
                        jb = inflight.pop(wid)
                        harvested = True
                        try:
                            rep = env_w.recv_cpp_eval_bo3(timeout_s=5.0)
                        except Exception as exc:  # noqa: BLE001
                            self.total_env_crashes += 1
                            if ledger.finish(jb, error=repr(exc)):
                                jobs.appendleft(jb)
                            continue
                        if ledger.finish(jb, rep):
                            jobs.appendleft(jb)
                if not harvested and inflight:
                    time.sleep(0.05)

            for sl in self._slots:
                sl.cpp_match_active = False
                if isinstance(sl.env, SubprocSuikaMirrorEnv):
                    sl.env.cpp_reset_session()
            return dict(cand_id=cand_spec.rival_id, opp_id=opp_spec.rival_id, **ledger.summary())

        eval_asg = MatchAssignment(mode="eval", p1_delay_range=delay_range, p2_delay_range=delay_range, k_delay=k_delay)

        running: Dict[int, Dict[str, Any]] = {}   # worker_id -> live job state
        booting: Dict[int, Tuple[Future, Dict[str, Any]]] = {}

        slot_by_id = {sl.worker_id: sl for sl in self._slots}
        tick = 0

        eval_need_raw = (cand_spec.kind == "yidhar_v13") or (opp_spec.kind == "yidhar_v13")
        if eval_need_raw:
            ensure_soku_ref_path()

        def _start_job(sl_i: _GameSlotState, jb: Dict[str, Any]) -> None:
            fut = self._pool.submit(
                self._reset_env_with_retry,
                sl_i,
                eval_asg,
                p1_deck=jb["p1_deck"],
                p2_deck=jb["p2_deck"],
                delay_override=(delay_range, delay_range, int(k_delay)),
                need_raw_frame=eval_need_raw,
            )
            booting[sl_i.worker_id] = (fut, jb)

        while jobs or running or booting:
            # (a) hand queued jobs to idle workers
            for sl in self._slots:
                if not jobs:
                    break
                if sl.worker_id not in running and sl.worker_id not in booting:
                    _start_job(sl, jobs.popleft())
            # (b) promote finished boots to running matches
            for wid in list(booting.keys()):
                fut, jb = booting[wid]
                if not fut.done():
                    continue
                del booting[wid]
                try:
                    obs0 = fut.result()
                except Exception as exc:
                    self.total_env_crashes += 1
                    if ledger.finish(jb, error=repr(exc)):
                        jobs.appendleft(jb)
                    continue
                cs = int(jb["cand_side"])
                running[wid] = {
                    "job": jb,
                    "obs": obs0,
                    "cand": self._make_rival_seat_controller(wid, cs, cand_spec),
                    "opp": self._make_rival_seat_controller(wid, 1 - cs, opp_spec),
                    "hp": [0, 0],
                    "frames": 0,
                    "behavior": Behavior(),
                }
            if not running:
                if booting:
                    futures_wait([f for f, _ in booting.values()], timeout=1.0, return_when=FIRST_COMPLETED)
                continue

            tick += 1
            if (tick & 255) == 0:
                self._heartbeat()
            live_ids = list(running.keys())
            cmds_pair: Dict[int, List[Tuple[int, int, int]]] = {w: [(0, 0, 0), (0, 0, 0)] for w in live_ids}
            eval_vn_jobs: List[Tuple[List[Tuple[int, int, LiveAgentSession, SideObs]], torch.Generator]] = []
            for role_i, role in enumerate(("cand", "opp")):
                vn_items: List[Tuple[int, int, LiveAgentSession, SideObs]] = []
                for w in live_ids:
                    st = running[w]
                    cs = int(st["job"]["cand_side"])
                    s_i = cs if role == "cand" else 1 - cs
                    ctrl_i = st[role]
                    obs_i = st["obs"][s_i]
                    if isinstance(ctrl_i, YidharV13SuikaRival):
                        cmds_pair[w][s_i] = ctrl_i.step_obs(obs_i)
                    else:
                        if obs_i.is_new_match:
                            ctrl_i.reset_match()
                        elif obs_i.is_new_round:
                            ctrl_i.reset_round()
                        vn_items.append((w, s_i, ctrl_i, obs_i))
                if vn_items:
                    eval_vn_jobs.append((vn_items, self._rival_gens[role_i]))

            def _run_eval_role(
                items: List[Tuple[int, int, LiveAgentSession, SideObs]],
                gen_e: torch.Generator,
            ) -> Tuple[List[Tuple[int, int, LiveAgentSession, SideObs]], List[SessionTickResult]]:
                jit_e = self._jit_by_net_id.get(id(items[0][2].net))
                tks = LiveAgentSession.step_frame_batch(
                    [x[2] for x in items],
                    [x[3].x_step for x in items],
                    faces=[x[3].face for x in items],
                    action_ids=[x[3].action_id for x in items],
                    sequences=[x[3].sequence for x in items],
                    poses=[x[3].pose for x in items],
                    inflight_delays=[x[3].k_delay for x in items],
                    cur_views=[x[3].fair_view for x in items],
                    sides=[x[3].side for x in items],
                    record_ppo=False,
                    generator=gen_e,
                    jit_step_fn=jit_e,
                    skip_action_flags=[not x[3].active_battle for x in items],
                    reflex_overrides=[x[3].reflex_override for x in items],
                )
                return items, tks

            if self.rollout_device.type == "cpu" and len(eval_vn_jobs) == 2:
                f_opp = self._infer_pool.submit(_run_eval_role, eval_vn_jobs[1][0], eval_vn_jobs[1][1])
                res_list = [_run_eval_role(eval_vn_jobs[0][0], eval_vn_jobs[0][1]), f_opp.result()]
            else:
                res_list = [_run_eval_role(its, g_e) for its, g_e in eval_vn_jobs]
            for items, tks in res_list:
                for (w, s_i, _, _), tk in zip(items, tks):
                    cmds_pair[w][s_i] = (tk.kx, tk.ky, tk.buttons_mask)

            if live_ids and isinstance(slot_by_id[live_ids[0]].env, SubprocSuikaMirrorEnv):
                eval_step_out = []
                eval_send_err: Dict[int, Exception] = {}
                for w in live_ids:
                    c0, c1 = cmds_pair[w]
                    try:
                        slot_by_id[w].env.send_step(c0, c1)
                    except Exception as exc:  # noqa: BLE001
                        eval_send_err[w] = exc
                for w in live_ids:
                    if w in eval_send_err:
                        eval_step_out.append((w, None, eval_send_err[w]))
                    else:
                        try:
                            eval_step_out.append((w, slot_by_id[w].env.recv_step(), None))
                        except Exception as exc:  # noqa: BLE001
                            eval_step_out.append((w, None, exc))
            else:
                def _step_eval(w: int):
                    c0, c1 = cmds_pair[w]
                    try:
                        return w, slot_by_id[w].env.step(c0, c1), None
                    except Exception as exc:  # noqa: BLE001
                        return w, None, exc

                eval_step_out = list(self._pool.map(_step_eval, live_ids))

            for w, out, err in eval_step_out:
                st = running[w]
                jb = st["job"]
                if err is not None:
                    del running[w]
                    self.total_env_crashes += 1
                    with contextlib.suppress(Exception):
                        slot_by_id[w].env._close_active_game()
                    if ledger.finish(jb, error=repr(err)):
                        jobs.appendleft(jb)
                    continue
                st["behavior"].step(st["obs"], cmds_pair[w], out)
                st["hp"][0] += int(out.events[0].dealt)
                st["hp"][1] += int(out.events[1].dealt)
                st["frames"] += 1
                if out.match_done:
                    del running[w]
                    rep = dict(p1_wins=int(out.p1_wins), p2_wins=int(out.p2_wins),
                               truncated=out.truncated, voided=out.voided, hp_dealt=st["hp"],
                               frames=st["frames"], behavior=st["behavior"].export())
                    if ledger.finish(jb, rep):
                        jobs.appendleft(jb)
                else:
                    st["obs"] = out.obs

        return dict(cand_id=cand_spec.rival_id, opp_id=opp_spec.rival_id, **ledger.summary())

    def train(self, total_updates: int, *, log_path: Optional[Path] = None) -> List[Dict[str, Any]]:
        jlog = (self.out_dir / "ppo_train_log.jsonl") if log_path is None else Path(log_path)
        history: List[Dict[str, Any]] = []
        for _ in range(int(total_updates)):
            m = self.step_update()
            log_row = {k: v for k, v in m.items() if k != "matches"}
            history.append(m)
            with open(jlog, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(log_row, ensure_ascii=False) + "\n")
            tag = "WARMUP" if m["warmup_only"] else "PPO"
            print(
                f"[{tag} u={m['update']:04d}] fps={m['fps']:6.0f} streams={m['num_streams']} "
                f"dec={m['decisions']:4d} lp_diff={m['init_lp_diff']:.5f} "
                f"v_loss={m['critic_loss_first']:.3f}->{m['critic_loss_last']:.3f} ev={m['explained_var']:.3f} "
                f"pi={m['policy_loss']:.4f} fkl={m['forward_kl']:.4f} k3={m['approx_kl_k3']:.5f} "
                f"H={m['entropy']:.3f}(a={m['alpha_ent']:.4f}) bo3={m['matches_finished']}",
                flush=True,
            )
            if self.cfg.save_every > 0 and (self.update_idx % self.cfg.save_every == 0):
                self.save_checkpoint(self.out_dir / "latest.pt")
        self.save_checkpoint(self.out_dir / "latest.pt")
        return history
