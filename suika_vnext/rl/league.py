"""单卡三角色交替联赛。冻结评估、在线 PFSP 和持续学习器分别保存。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import os
import re
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from .payoff import SymmetricPayoffMatrix, solve_symmetric_nash, pfsp_probs

from .headless_env import DEFAULT_RL_BASE_PORT, DEFAULT_WORKERS_ROOT
from .ppo_trainer import PPOTrainConfig, RivalSpec, SuikaMirrorPPOTrainer
from .population import (MAIN, ME, LE, champion_gaps, choose_main, clean_specialty, curriculum,
                         exploiter_role, inherited_rate, le_reset, missing_pair, guard_main_lineage, series_offset)
from .milestones import MilestoneRegistry


def wilson_lower_bound(wins: int, n: int, *, z: float = 1.645) -> float:
    """One-sided Wilson score lower bound of a binomial win rate (z=1.645 -> 95% one-sided)."""
    if n <= 0:
        return 0.0
    p = float(wins) / float(n)
    z2 = z * z
    center = p + z2 / (2.0 * n)
    margin = z * np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return float(max(0.0, (center - margin) / (1.0 + z2 / n)))


@dataclass
class SuikaLeagueConfig:
    """
    Configuration for the unattended single-machine Suika Mirror League (Main <-> Main Exploiter).

    Budgets are expressed in GAME FRAMES (`rollout_steps * num_workers` per PPO update), not in update counts,
    so they mean the same amount of experience regardless of worker count. Defaults (`1.5M` frames per phase,
    roughly `6–7` wall-clock minutes / `200–350` BO3 at `W=16` C++ AVX2 `~3,600 env-fps`) are a scheduling
    choice and are logged with every run.
    """

    out_dir: str
    anchor_ckpt: str
    init_main_ckpt: Optional[str] = None
    generations: int = 0                      # 0 = run until a STOP file appears in out_dir
    num_workers: int = 16
    workers_root: str = str(DEFAULT_WORKERS_ROOT)
    base_port: int = DEFAULT_RL_BASE_PORT
    rollout_steps: int = 1024
    chunk_len: int = 64
    main_phase_frames: int = 1_500_000        # Main training between two pool snapshots
    exploiter_max_frames: int = 1_500_000     # Exploiter timeout (AlphaStar: graduate at 70% OR timeout)
    exploiter_eval_every_frames: int = 300_000
    enable_exploiter: bool = True
    exploiter_admit_on_timeout: bool = True   # Admit on timeout ONLY if WR >= `exploiter_timeout_min_wr`
    exploiter_timeout_min_wr: float = 0.35
    curriculum_exit_wr: float = 0.20
    gamma: float = 0.999
    gae_lambda: float = 0.97
    eval_round_frames: int = 18000
    nash_pair_budget: int = 2
    diagnostic_ckpt: Optional[str] = None
    recheck_pairs: int = 8
    exploiter_curriculum_wr_thresh: float = 0.10   # AlphaStar: switch to variance history curriculum when WR vs Main <= 10%
    exploiter_curriculum_probe_prob: float = 0.25  # Deterministic Main probe slots during curriculum (prevents deadlock)
    main_kl_coef: float = 0.06
    main_kl_threat_scale: float = 1.0
    exploiter_kl_coef: float = 0.015
    exploiter_kl_threat_scale: float = 1.0
    exploiter_win_gate: float = 0.70          # AlphaStar main-exploiter graduation threshold
    exploiter_wilson_lb_gate: float = 0.50    # 95% one-sided Wilson lower bound guard (blocks graduation if voided games shrink N)
    main_selfplay_prob: float = 0.30
    main_anchor_prob: float = 0.05
    rival_human_delay_prob: float = 0.0
    actor_lr: float = 3e-5
    critic_lr: float = 3e-4
    critic_warmup_updates: int = 3
    exploiter_critic_warmup_updates: int = 2
    eval_pairs: int = 8                       # 8 pairs = 16 BO3 per evaluation
    eval_prior_rivals: int = 3                # 现任冠军、上代 Main、最新陪练，去重后按 Nash 权重补位
    eval_yidhar_ckpt: Optional[str] = None
    include_yidhar_in_pool: bool = False
    max_concurrent_pool_rivals: int = 2
    pfsp_refresh_updates: int = 8
    live_pfsp_decay: float = 0.85             # fast per-BO3 EMA for actively learning Main (separate from frozen Nash matrix!)
    checkpoint_every_updates: int = 10        # resume checkpoint cadence inside a phase
    reward_profile: str = "zero_sum_v1"
    qos: str = "max"
    device: str = "auto"
    rollout_device: str = "auto"
    rollout_cpu_threads: int = 0
    use_mp_env: bool = True
    seed: int = 2026
    exploiter_schedule: str = "1:1"
    le_kl_coef: Optional[float] = None
    me_kl_coef: Optional[float] = None
    le_specialty_min_matches: int = 16
    kl_teacher_ckpt: Optional[str] = None
    secondary_kl_teacher_ckpt: Optional[str] = None
    secondary_kl_coef: float = 0.
    entropy_ref_ckpt: Optional[str] = None
    agent_prefix: str = "g"

    def __post_init__(self):
        if not isinstance(self.agent_prefix, str) or not re.fullmatch("[a-z]", self.agent_prefix):
            raise ValueError("agent_prefix 只能是一个小写英文字母")
        exploiter_role(0, self.exploiter_schedule)
        if (type(self.le_specialty_min_matches) is not int or
                self.le_specialty_min_matches < 2 or self.le_specialty_min_matches % 2):
            raise ValueError("专项复评场数必须为正偶数")
        if not all(0 <= value < float("inf") for value in
                   (self.main_kl_coef, self.secondary_kl_coef, self.exploiter_kl_coef)):
            raise ValueError("KL 系数必须为非负有限值")
        for value in (self.le_kl_coef, self.me_kl_coef):
            if value is not None and not 0 <= value < float("inf"):
                raise ValueError("陪练 KL 系数必须为非负有限值")

    def kl_for_role(self, role):
        override = {LE: self.le_kl_coef, ME: self.me_kl_coef}[role]
        return self.exploiter_kl_coef if override is None else override


def _saved_main_parent(state, latest_main=None):
    # 刚换代尚未调用 _start_role，此时角色断点才是下一代继承的父节点。
    fallback = state.get("roles", {}).get(MAIN, {}).get("agent_id") or latest_main
    if state.get("learner_ckpt") and "series_gen" in state:
        current = f"main_{state.get('agent_prefix','g')}{state['series_gen']:02d}"
        fallback = state.get("lineage",{}).get(current, fallback)
    return state.get("parent", fallback)


class SuikaMirrorLeagueCoordinator:
    """
    Unattended single-machine league orchestrator (Main phase <-> Main Exploiter phase) reusing ONE persistent
    worker pool. All progress (`league_state.json`, `pool.json`, `payoff_matrix.json`, the active learner's
    resume checkpoint) is persisted atomically at every checkpoint, so a crash or a `STOP` file costs at most
    `checkpoint_every_updates` updates; `scripts/league_supervisor.py` restarts the process and it resumes.
    """

    STATE_VERSION = 3

    def __init__(self, cfg: SuikaLeagueConfig, *, env_factory: Optional[Any] = None) -> None:
        self.cfg = cfg
        self.out_dir = Path(cfg.out_dir)
        if (self.out_dir/".lineage-repair-pending.json").exists():
            raise RuntimeError("离线修复未完成，请恢复备份后再启动联赛")
        # 在创建训练器、打开任何游戏槽位之前拒绝串档。旧档没有系列字段，按 g 处理。
        state_file = self.out_dir / "league_state.json"
        pool_file = self.out_dir / "pool.json"
        matrix_file = self.out_dir / "payoff_matrix.json"
        if state_file.exists() or pool_file.exists() or matrix_file.exists():
            missing = [p.name for p in (pool_file, matrix_file) if not p.is_file()]
            if missing:
                raise ValueError("联赛断点不完整，缺少 " + ", ".join(missing))
        if state_file.is_file():
            saved = json.loads(state_file.read_text(encoding="utf-8-sig"))
            if saved.get("agent_prefix", "g") != cfg.agent_prefix:
                raise ValueError("断点系列与 --agent-prefix 不一致，禁止原地切换系列")
            # 在训练器拉起游戏前就拦截断链。旧 g 档缺角色或父节点时仍走原来的迁移逻辑。
            frozen = json.loads(pool_file.read_text(encoding="utf-8-sig"))
            series_offset(saved, frozen)
            if saved.get("role") == MAIN:
                matrix = SymmetricPayoffMatrix.from_dict(json.loads(matrix_file.read_text(encoding="utf-8-sig")))
                mains = {r["rival_id"]:r.get("generation",0) for r in frozen if r.get("role",MAIN) == MAIN}
                latest = max(mains, key=lambda rid: (mains[rid],rid), default=None)
                guard_main_lineage(saved, matrix, set(mains), _saved_main_parent(saved, latest))
        elif cfg.agent_prefix != "g" and (self.out_dir/"pool.json").exists():
            raise ValueError("缺少系列断点，请先离线开档")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "pool").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "generations").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "active_learner").mkdir(parents=True, exist_ok=True)

        self.pool_path = self.out_dir / "pool.json"
        self.payoff_path = self.out_dir / "payoff_matrix.json"
        self.state_path = self.out_dir / "league_state.json"
        self.log_path = self.out_dir / "league_log.jsonl"
        self.champion_path = self.out_dir / "CHAMPION_SUIKA_MIRROR.pt"
        self.stop_path = self.out_dir / "STOP"
        self.role_paths = {role: self.out_dir / "active_learner" / f"{role}_resume.pt"
                           for role in (MAIN, ME, LE)}
        if not (0 < cfg.gamma <= 1 and 0 <= cfg.gae_lambda <= 1):
            raise ValueError("Invalid gamma or gae_lambda")
        if min(cfg.eval_pairs, cfg.recheck_pairs, cfg.eval_round_frames, cfg.pfsp_refresh_updates) <= 0:
            raise ValueError("Invalid evaluation budget")
        if cfg.diagnostic_ckpt and not Path(cfg.diagnostic_ckpt).is_file():
            raise FileNotFoundError(cfg.diagnostic_ckpt)

        init_ckpt = cfg.init_main_ckpt or cfg.anchor_ckpt
        ppo_cfg = PPOTrainConfig(
            init_ckpt=str(init_ckpt),
            anchor_ckpt=str(cfg.anchor_ckpt),
            kl_teacher_ckpt=cfg.kl_teacher_ckpt,
            secondary_kl_teacher_ckpt=cfg.secondary_kl_teacher_ckpt,
            secondary_kl_coef=cfg.secondary_kl_coef,
            entropy_ref_ckpt=cfg.entropy_ref_ckpt,
            out_dir=str(self.out_dir / "active_learner"),
            num_workers=cfg.num_workers,
            workers_root=cfg.workers_root,
            base_port=cfg.base_port,
            rollout_steps=cfg.rollout_steps,
            chunk_len=cfg.chunk_len,
            gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, eval_round_frames=cfg.eval_round_frames,
            actor_lr=cfg.actor_lr,
            critic_lr=cfg.critic_lr,
            kl_coef=cfg.main_kl_coef,
            kl_threat_scale=cfg.main_kl_threat_scale,
            critic_warmup_updates=cfg.critic_warmup_updates,
            selfplay_prob=cfg.main_selfplay_prob,
            anchor_prob=cfg.main_anchor_prob,
            rival_human_delay_prob=cfg.rival_human_delay_prob,
            reward_profile=cfg.reward_profile,
            qos=cfg.qos,
            device=cfg.device,
            rollout_device=cfg.rollout_device,
            rollout_cpu_threads=cfg.rollout_cpu_threads,
            use_mp_env=cfg.use_mp_env,
            seed=cfg.seed,
            save_every=0,
            max_concurrent_pool_rivals=cfg.max_concurrent_pool_rivals,
            heartbeat_path=str(self.out_dir / "heartbeat.txt"),
        )
        self.trainer = SuikaMirrorPPOTrainer(ppo_cfg, env_factory=env_factory)
        self.frames_per_update = int(cfg.rollout_steps) * int(cfg.num_workers)

        self.pool: List[RivalSpec] = []
        self.payoff = SymmetricPayoffMatrix(decay=0.99)
        self.state: Dict[str, Any] = {}
        try:
            self._init_or_load_state()
        except BaseException:
            self.trainer.close()
            raise

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def close(self) -> None:
        self.trainer.close()

    def _atomic_write_json(self, path: Path, obj: Any) -> None:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    @property
    def milestones(self):
        return MilestoneRegistry(self.out_dir)

    def _save_league_state(self) -> None:
        if self.milestones.path.is_file():
            self.state["milestone_registry"] = self.milestones.path.relative_to(self.out_dir).as_posix()
        self.state["updated_ts"] = round(time.time(), 3)
        self._atomic_write_json(self.pool_path, [asdict(r) for r in self.pool])
        self._atomic_write_json(self.payoff_path, self.payoff.to_dict())
        self._atomic_write_json(self.state_path, self.state)

    def register_frozen_sparring(self, rival_id: str, checkpoint: Path, deck_config: Path,
                                 *, results: Sequence[Dict[str, Any]] = ()) -> RivalSpec:
        """只供已验收的专项陪练在联赛安全边界显式注册，不触发学习器加载或重置。"""
        if not rival_id.isidentifier() or not rival_id.startswith("exp_"):
            raise ValueError("专项陪练 ID 应以 exp_ 开头")
        dst = self.out_dir / "pool" / f"{rival_id}.pt"
        if dst.exists() or any(r.rival_id == rival_id for r in self.pool):
            raise ValueError(f"冻结对手已存在：{rival_id}")
        from ..training.checkpoint import load_bc_checkpoint
        load_bc_checkpoint(checkpoint, map_location="cpu", expected_cfg=self.trainer.model_cfg)
        spec = RivalSpec(rival_id, str(dst.resolve()), role="exploiter", generation=self.state["gen"],
                         deck_config=str(Path(deck_config).resolve()))
        ids = {r.rival_id for r in self.pool}
        for row in results:
            if (row["opp_id"] not in ids or row.get("cand_id", rival_id) != rival_id or
                    min(row["wins"], row["losses"]) < 0 or row["wins"] + row["losses"] != row["matches"] or
                    row["matches"] <= 0 or row["matches"] % 2):
                raise ValueError("复评结果必须来自已入池对手的有效换边配对")
        tmp = dst.with_suffix(".pt.tmp")
        try:
            shutil.copyfile(checkpoint, tmp)
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
        self.pool.append(spec)
        self.payoff.ensure_agent(rival_id)
        for row in results:
            self.payoff.record_matches(rival_id, row["opp_id"], wins_a=row["wins"], losses_a=row["losses"])
        self._save_league_state()
        return spec

    def _append_log(self, event: Dict[str, Any]) -> None:
        row = {"ts": round(time.time(), 3), **event}
        if event.get("phase") in ("main", "exploiter"):
            row["role_step"] = self.state["base_role_step"] + self.state["phase_updates"]
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _fresh_phase_state(self, gen: int, phase: str) -> Dict[str, Any]:
        # 只有 ID 用系列内编号。血缘、Nash 破同分、排班及重置随机流使用全局代数。
        offset = int(self.state.get("gen", 0)) - int(self.state.get("series_gen", self.state.get("gen", 0)))
        return {
            "version": self.STATE_VERSION,
            "gen": int(gen),
            "agent_prefix": self.cfg.agent_prefix,
            "series_gen": int(gen) - offset,
            "phase": phase,
            "role": exploiter_role(gen, self.cfg.exploiter_schedule) if phase == "exploiter" else MAIN,
            **{k: self.state[k] for k in ("milestone_registry", "registered_sparring", "allow_orphan_seed")
               if k in self.state},
            **({"nash_tried": self.state["nash_tried"]} if self.state.get("gen") == gen and "nash_tried" in self.state else {}),
            "roles": self.state.get("roles", {}),
            "lineage": self.state.get("lineage", {}),
            "direct": self.state.get("direct", {}),
            "reset_history": self.state.get("reset_history", []),
            "phase_frames": 0,
            "phase_updates": 0,
            "learner_ckpt": None,
            "live_pfsp": {},
            "exp_next_eval_frames": int(self.cfg.exploiter_eval_every_frames),
            "exp_last_eval": None,
            "total_updates": int(self.state.get("total_updates", 0)) if self.state else 0,
            "total_frames_seen": int(self.state.get("total_frames_seen", 0)) if self.state else 0,
            "restarts": int(self.state.get("restarts", 0)) if self.state else 0,
        }

    def _agent_id(self, kind: str) -> str:
        local_gen = self.state.get("series_gen", self.state["gen"])
        return f"{kind}_{self.cfg.agent_prefix}{local_gen:02d}"

    def _init_or_load_state(self) -> None:
        if self.pool_path.is_file() and self.payoff_path.is_file():
            raw_pool = json.loads(self.pool_path.read_text(encoding="utf-8-sig"))
            self.pool = [RivalSpec(**d) for d in raw_pool]
            self.payoff = SymmetricPayoffMatrix.from_dict(json.loads(self.payoff_path.read_text(encoding="utf-8-sig")))
            if self.state_path.is_file():
                self.state = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
                self.state["restarts"] = int(self.state.get("restarts", 0)) + 1
                ck = self.state.get("learner_ckpt")
                if ck and not Path(ck).is_file():
                    raise FileNotFoundError(f"Active checkpoint missing: {ck}")
                if self.state.get("version", 2) == 2:
                    # 旧联赛中所有进行中的陪练均为 ME，不得按代号误接到 LE。
                    if self.state["phase"] == "exploiter" and self.state.get("role") in (None, "exploiter"):
                        self.state["role"] = ME
                    self.state.setdefault("role", MAIN)
                    self.state["version"] = self.STATE_VERSION
                    self.state["legacy_resume"] = bool(ck)
                if self.state["version"] != self.STATE_VERSION:
                    raise ValueError("Unsupported league state version")
                if self.state["phase"] == "exploiter":
                    # 旧快照缺角色时按旧版绝对代数恢复。新排班只作用于新开启的陪练阶段。
                    role = self.state.setdefault("role", exploiter_role(self.state["gen"]))
                    if role not in (ME, LE):
                        raise ValueError(f"无效的陪练断点角色：{role}")
            else:
                # Legacy layout (pool without state file): continue with the next generation's Main phase
                mains = [r for r in self.pool if r.role == MAIN]
                n_main = max(len(mains), max((r.generation for r in mains), default=-1) + 1)
                self.state = self._fresh_phase_state(n_main, "main")
            self.state.setdefault("agent_prefix", "g")
            self.state.setdefault("series_gen", self.state["gen"])
            if not 0 <= self.state["series_gen"] <= self.state["gen"]:
                raise ValueError("断点的系列代数无效")
            self.state.setdefault("live_pfsp", {})
            for key in ("roles", "direct", "lineage"):
                self.state.setdefault(key, {})
            self.state.setdefault("reset_history", [])
            previous = self.trainer.anchor_spec.rival_id
            for spec in sorted((r for r in self.pool if r.role == MAIN), key=lambda r: r.generation):
                if self.state["series_gen"] == self.state["gen"]:
                    self.state["lineage"].setdefault(spec.rival_id, previous)
                previous = spec.rival_id
            self.trainer.update_idx = int(self.state.get("total_updates", 0))
            self.trainer.frames_seen = int(self.state.get("total_frames_seen", 0))
            if self.state.get("role") == MAIN:
                recent = self._latest_main()
                self._guard_parent(_saved_main_parent(self.state, recent.rival_id if recent else None))
            return

        anchor_spec = self.trainer.anchor_spec
        self.pool = [anchor_spec]
        self.payoff.ensure_agent(anchor_spec.rival_id)

        if self.cfg.include_yidhar_in_pool and self.cfg.eval_yidhar_ckpt:
            yp = Path(self.cfg.eval_yidhar_ckpt)
            if yp.is_file():
                yspec = RivalSpec(
                    rival_id="yidhar_b88_suika",
                    ckpt_path=str(yp.resolve()),
                    kind="yidhar_v13",
                    role="external",
                    generation=0,
                    temperature=1.0,
                    fixed_anchor=False,
                )
                self.pool.append(yspec)
                self.payoff.ensure_agent(yspec.rival_id)
        self.state = self._fresh_phase_state(0, "main")
        self._save_league_state()

    def _checkpoint_phase(self, role: str, agent_id: str) -> None:
        role = self.state["role"]
        info = self.state["roles"].setdefault(role, {})
        info.update(agent_id=agent_id, generation=self.state["gen"],
                    role_step=self.state["base_role_step"] + self.state["phase_updates"])
        path = self.role_paths[role]
        self.trainer.save_checkpoint(path, extra={
            **info, "role": role, "resume": True, "parent": self.state["parent"],
            "reset_history": list(self.state["reset_history"]),
        })
        self.state.update(learner_ckpt=str(path.resolve()), legacy_resume=False)
        self._save_league_state()

    def _start_role(self, role, agent_id, previous_main=None):
        st = self.state
        st["role"] = role
        info = st["roles"].setdefault(role, {})
        anchor = self.trainer.anchor_spec.rival_id
        path = self.role_paths[role]
        if st.get("learner_ckpt"):
            ckpt = Path(st["learner_ckpt"])
            if not st.get("legacy_resume") and ckpt.resolve() != path.resolve():
                raise ValueError("Learner checkpoint belongs to a different role")
            st.setdefault("base_role_step", 0)
            fallback = previous_main.rival_id if previous_main else anchor
            st.setdefault("parent", _saved_main_parent(st, fallback) if role == MAIN else fallback)
            return ckpt
        inherit = role == MAIN or (role == LE and not info.get("reset_next", True))
        if inherit and "agent_id" in info:
            if not path.is_file():
                raise FileNotFoundError(path)
            ckpt = path
            parent = info["agent_id"] if role == MAIN else info["agent_id"] + ":latest"
        elif role == MAIN and previous_main:
            ckpt, parent = Path(previous_main.ckpt_path), previous_main.rival_id
        else:
            ckpt = Path((self.cfg.init_main_ckpt if role == MAIN else None) or self.cfg.anchor_ckpt)
            parent = None if role == MAIN and self.cfg.init_main_ckpt else anchor
        st["base_role_step"] = int(info.get("role_step", 0)) if inherit else 0
        st["parent"] = parent
        st["lineage"][agent_id] = parent
        if role != MAIN:
            st["lineage"][agent_id + ":latest"] = parent
        return ckpt

    def _guard_parent(self, parent):
        mains = {r.rival_id for r in self.pool if r.role == MAIN}
        guard_main_lineage(self.state, self.payoff, mains, parent)

    def _prior(self, opponent):
        return inherited_rate(self.payoff, self.state["lineage"], self.state["direct"],
                              self.state.get("parent", self.trainer.anchor_spec.rival_id), opponent)


    def stop_requested(self) -> bool:
        return self.stop_path.is_file()

    # ------------------------------------------------------------------
    # Opponent distribution
    # ------------------------------------------------------------------
    def _latest_main(self, *, before_gen: Optional[int] = None) -> Optional[RivalSpec]:
        mains = (r for r in self.pool if r.role == MAIN and (before_gen is None or r.generation < before_gen))
        return max(mains, key=lambda r: (r.generation, r.rival_id), default=None)

    def _spec_by_id(self, rid: str) -> Optional[RivalSpec]:
        for r in self.pool:
            if r.rival_id == rid:
                return r
        return None

    def _configure_main_opponents(self, current_main_id: str, prev_main_id: Optional[str]) -> Dict[str, float]:
        """
        PFSP `(1 - p)^2` over every non-anchor pool member using the CURRENT learner's fast online EMA
        (`state["live_pfsp"]`, decay=0.85/BO3) once >= 2.5 effective games are recorded, falling back to
        the previous frozen Main's symmetric payoff in `self.payoff` (which stays 100% pure frozen-vs-frozen).
        """
        self._guard_parent(self.state.get("parent"))
        non_anchor = [r for r in self.pool if not r.fixed_anchor]
        self.trainer.set_forced_probe_rival(None, 0.0)
        if not non_anchor:
            self.trainer.set_opponent_distribution([self.trainer.anchor_spec], [1.0])
            return {self.trainer.anchor_spec.rival_id: 1.0}

        live_pfsp: Dict[str, Dict[str, float]] = self.state.setdefault("live_pfsp", {})
        wrs = []
        for r in non_anchor:
            rec = live_pfsp.get(r.rival_id)
            if rec is not None and float(rec.get("g", 0.0)) >= 2.5:
                wrs.append((float(rec["w"]) + 0.5) / (float(rec["g"]) + 1.0))
            else:
                wrs.append(self._prior(r.rival_id))
        pfsp_w = pfsp_probs(wrs, weighting="squared").tolist()
        all_rivals = [self.trainer.anchor_spec] + non_anchor
        # Anchor quota is handled explicitly by `trainer.cfg.anchor_prob`; PFSP weights apply to non-anchor rivals
        self.trainer.set_opponent_distribution(all_rivals, [1.0] + pfsp_w)
        return {r.rival_id: round(w, 4) for r, w in zip(non_anchor, pfsp_w)}

    def _configure_exploiter_opponents(self, main_spec: RivalSpec) -> Dict[str, Any]:
        if self.state.get("role") == LE:
            # 锚点和其他冻结快照统一抽样，LE 不再叠加固定 BC 配额。
            rivals = [RivalSpec(**{**asdict(r), "fixed_anchor": False}) for r in self.pool]
            wrs = []
            for r in rivals:
                rec = self.state["live_pfsp"].get(r.rival_id)
                wrs.append((rec["w"] + 0.5) / (rec["g"] + 1) if rec and rec["g"] >= 2
                           else self._prior(r.rival_id))
            weights = pfsp_probs(wrs, weighting="linear_capped").tolist()
            self.trainer.set_forced_probe_rival(None)
            self.trainer.set_opponent_distribution(rivals, weights)
            return {"mode": "league", "weights": dict(zip([r.rival_id for r in rivals], weights))}
        live_pfsp: Dict[str, Dict[str, float]] = self.state.setdefault("live_pfsp", {})
        rec_m = live_pfsp.get(main_spec.rival_id)
        p_main: Optional[float] = None
        if rec_m is not None and float(rec_m.get("g", 0.0)) >= 3.0:
            # Mild prior (0.25 / 0.5) so 0/3 losses -> 7.1% <= 10% triggers curriculum promptly
            p_main = (float(rec_m["w"]) + 0.25) / (float(rec_m["g"]) + 0.5)
        last_ev = self.state.get("exp_last_eval") or {}
        stage = last_ev["sym_win_rate"] if last_ev.get("matches", 0) >= 4 else None
        if p_main is None:
            p_main = stage

        hist_raw = [r for r in self.pool if r.kind == "vnext" and r.rival_id != main_spec.rival_id]
        # 正式阶段校验与在线估计共同决定退出，避免单场偶胜导致来回跳转。
        use_hist = curriculum(self.state.get("curriculum", False), p_main, stage,
                              self.cfg.exploiter_curriculum_wr_thresh, self.cfg.curriculum_exit_wr)
        self.state["curriculum"] = use_hist
        if use_hist and hist_raw and self.cfg.exploiter_curriculum_probe_prob > 0:
            hist_specs = [
                RivalSpec(**{**asdict(r), "fixed_anchor": False}) if r.fixed_anchor else r for r in hist_raw
            ]
            wrs_h = []
            for h in hist_specs:
                rh = live_pfsp.get(h.rival_id)
                if rh is not None and float(rh.get("g", 0.0)) >= 2.0:
                    wrs_h.append((float(rh["w"]) + 0.5) / (float(rh["g"]) + 1.0))
                else:
                    wrs_h.append(self._prior(h.rival_id))
            w_var = pfsp_probs(wrs_h, weighting="variance").tolist()
            self.trainer.set_forced_probe_rival(main_spec, probe_prob=float(self.cfg.exploiter_curriculum_probe_prob))
            self.trainer.set_opponent_distribution(hist_specs, w_var)
            return {
                "mode": "curriculum",
                "p_main": None if p_main is None else round(p_main, 3),
                "probe_prob": float(self.cfg.exploiter_curriculum_probe_prob),
                "hist": {h.rival_id: round(w, 3) for h, w in zip(hist_specs, w_var)},
            }

        self.trainer.set_forced_probe_rival(None, 0.0)
        self.trainer.set_opponent_distribution([main_spec], [1.0])
        return {
            "mode": "direct",
            "p_main": None if p_main is None else round(p_main, 3),
            main_spec.rival_id: 1.0,
        }

    def _record_live_training_matches(self, matches: Sequence[Dict[str, Any]]) -> None:
        """Update fast online PFSP EMA ONLY (never contaminates frozen-snapshot `self.payoff` / Nash matrix)."""
        live_pfsp: Dict[str, Dict[str, float]] = self.state.setdefault("live_pfsp", {})
        d = float(self.cfg.live_pfsp_decay)
        for m in matches:
            if m.get("mode") != "pool_rival":
                continue
            rid = str(m["rival_id"])
            rec = live_pfsp.setdefault(rid, {"w": 0.0, "g": 0.0})
            rec["w"] = float(rec["w"]) * d + (1.0 if m.get("won") else 0.0)
            rec["g"] = float(rec["g"]) * d + 1.0

    def _incumbent(self):
        """区分首次选冠与冠军记录损坏，后者不得当作空白联赛发布。"""
        if not hasattr(self, "out_dir"):
            return None, None
        path = self.out_dir / "CHAMPION.json"
        if not path.exists() and not (self.out_dir / "CHAMPION_SUIKA_MIRROR.pt").exists():
            return None, None
        try:
            rid = json.loads(path.read_text(encoding="utf-8-sig"))["champion_id"]
            if not isinstance(rid, str) or not rid:
                raise ValueError("empty champion_id")
        except (OSError, ValueError, KeyError, TypeError):
            rid, reason = None, "冠军记录不可读或缺失"
        else:
            spec = self._spec_by_id(rid)
            if spec and spec.kind == "vnext" and spec.role == MAIN:
                return rid, None
            reason = "冠军 ID 不在有效 Main 池中"
        logging.getLogger(__name__).warning("%s：%s，暂缓换冠", reason, rid)
        return rid, reason

    def _select_eval_prior_rivals(self, main_spec: RivalSpec) -> List[RivalSpec]:
        limit = max(0, int(self.cfg.eval_prior_rivals))
        members = {r.rival_id: r for r in self.pool if not r.fixed_anchor
                   and r.kind == "vnext" and r.rival_id != main_spec.rival_id}
        incumbent, error = self._incumbent()
        order = []
        if not error and incumbent in members:
            order.append(incumbent)
        previous = max((r for r in members.values() if r.role == MAIN and r.generation < main_spec.generation),
                       key=lambda r: (r.generation, r.rival_id), default=None)
        latest_exp = next((r for r in reversed(self.pool) if r.role == "exploiter"
                           and r.rival_id in members), None)
        order.extend(r.rival_id for r in (previous, latest_exp) if r and r.rival_id in members)
        chosen = list(dict.fromkeys(order))
        if len(chosen) < limit and self.payoff.agents:
            p, _ = solve_symmetric_nash(self.payoff.win_rate_matrix())
            weights = dict(zip(self.payoff.agents, p))
            chosen.extend(sorted(members.keys() - set(chosen), key=lambda k: (-weights.get(k, 0), k)))
        return [members[rid] for rid in chosen[:limit]]

    def _ranking(self, incumbent):
        matrix = self.payoff.win_rate_matrix()
        probs, _ = solve_symmetric_nash(matrix)
        scores = matrix @ probs
        candidate, score = choose_main(self.pool, self.payoff.agents, probs, scores, incumbent)
        return candidate, score, probs, scores

    def _complete_support(self):
        specs = {r.rival_id: r for r in self.pool if r.kind == "vnext"}
        reservations = self.state.setdefault("nash_tried", [])
        tried = {tuple(pair) for pair in reservations}
        # 常规面板已经耗尽补赛仍无有效配对时，不再从 Nash 预算重试同一组。
        if self.state.get("main_eval_panel"):
            anchor, prior, external = self.state["main_eval_panel"]
            tried.update((ev["cand_id"], ev["opp_id"]) for ev in (anchor, *prior, external)
                         if ev and ev.get("matches") == 0 and "cand_id" in ev and "opp_id" in ev)
        incumbent, error = self._incumbent()
        if error:
            return
        while len(reservations) < min(2, self.cfg.nash_pair_budget):
            if self.stop_requested():
                break
            candidate, _, probs, _ = self._ranking(incumbent)
            pair = missing_pair(self.payoff, probs, specs, tried, candidate.rival_id, incumbent)
            if not pair or self.stop_requested():
                break
            a, b = pair
            # 在昂贵的对局前持久化名额。中断或无有效配对也不在本代重复派发。
            tried.add(pair)
            reservations.append(list(pair))
            if hasattr(self, "state_path"):
                self._save_league_state()
            if self.stop_requested():
                reservations.pop()
                if hasattr(self, "state_path"):
                    self._save_league_state()
                break
            start = time.monotonic()
            try:
                ev = self.trainer.evaluate_symmetric_bo3(specs[a], specs[b], n_pairs=self.cfg.eval_pairs)
            except (OSError, EOFError, RuntimeError) as exc:
                ev = dict(wins=0, losses=0, error=str(exc))
            self.payoff.record_matches(a, b, wins_a=ev["wins"], losses_a=ev["losses"])
            self._append_log(dict(ev, phase="nash_fill", gen=self.state["gen"], pair=[a,b],
                                  used=len(reservations), elapsed_s=round(time.monotonic()-start,3)))
            if hasattr(self, "state_path"):
                self._save_league_state()

    def _update_champion(self) -> Tuple[Optional[str], Optional[float]]:
        incumbent, reason = self._incumbent()
        best, score, probs, scores = self._ranking(incumbent)
        rid = best.rival_id
        gaps = champion_gaps(self.payoff, probs, rid, incumbent)
        if not reason and gaps:
            reason = "候选缺少必要的直接对局"
        if not reason and not self.payoff.games[self.payoff.agents.index(rid)].any():
            reason = "候选没有任何实测对局"
        if reason:
            self._append_log(dict(phase="champion_hold", gen=self.state["gen"], candidate=rid,
                                  incumbent=incumbent, reason=reason, missing=gaps,
                                  nash_fills=len(self.state.get("nash_tried", []))))
            old_score = (float(scores[self.payoff.agents.index(incumbent)])
                         if incumbent in self.payoff.agents else None)
            return incumbent, old_score
        tmp_c = self.champion_path.with_name(f"CHAMPION_SUIKA_MIRROR.{os.getpid()}.tmp")
        shutil.copy2(best.ckpt_path, tmp_c)
        os.replace(tmp_c, self.champion_path)
        self._atomic_write_json(self.out_dir / "CHAMPION.json",
                                {"champion_id": rid, "nash_expected_wr": round(score, 4),
                                 "ts": round(time.time(), 3)})
        return rid, score


    @staticmethod
    def _enough_matches(ev: Dict[str, Any]) -> bool:
        # matches 只含完整换边配对，补赛耗尽时允许损失至多一半预算。
        return ev["matches"] >= max(2, ev.get("scheduled", ev["matches"]) // 2)

    @staticmethod
    def _candidate_rank(ev: Dict[str, Any]) -> tuple:
        return ev["sym_win_rate"], ev["wins"], ev["mean_hp_diff"]

    def _admit_on_timeout(self, role: str, review: Dict[str, Any]) -> bool:
        if not self.cfg.exploiter_admit_on_timeout or not self._enough_matches(review):
            return False
        if review["sym_win_rate"] >= self.cfg.exploiter_timeout_min_wr:
            return True
        if role != LE:
            return False
        # 旧版配置对象没有专项字段时沿用四场规则，新配置默认要求十六场。
        minimum = getattr(self.cfg, "le_specialty_min_matches", 4)
        return any(clean_specialty(row, minimum) for row in self._specialty_rows(review))

    def _specialty_rows(self, review):
        non_anchors = {r.rival_id for r in self.pool if not r.fixed_anchor and r.role != "anchor"}
        rows = list(review["by_rival"])
        if review.get("specialty"):
            rows.append(review["specialty"])
        return [row for row in rows if row["opp_id"] in non_anchors]

    def _check_specialty(self, spec, review):
        # 常规面板通常每人只有四场。只给最有希望的一名对手独立加试，不把筛选战绩混入加试。
        if (self.state["role"] != LE or review.get("specialty") or not self.cfg.exploiter_admit_on_timeout
                or not self._enough_matches(review) or self._admit_on_timeout(LE, review)
                or self.stop_requested()):
            return
        minimum = self.cfg.le_specialty_min_matches
        promising = [r for r in self._specialty_rows(review)
                     if r["matches"] < minimum and clean_specialty(r, 2)]
        if not promising:
            return
        row = max(promising, key=lambda r: (self._candidate_rank(r), r["opp_id"]))
        opp = self._spec_by_id(row["opp_id"])
        extra = self.trainer.evaluate_symmetric_bo3(spec, opp, n_pairs=minimum//2)
        review["specialty"] = extra
        self._append_log(dict(extra, phase="le_specialty", gen=self.state["gen"]))

    def _exploiter_graduated(self, ev: Dict[str, Any]) -> bool:
        """Require BOTH the point win-rate gate (>= 70%) AND 95% one-sided Wilson LB > 50% (guards against voided games)."""
        matches = int(ev.get("matches", 0))
        wins = int(ev.get("wins", 0))
        if not self._enough_matches(ev):
            return False
        if float(ev["sym_win_rate"]) < float(self.cfg.exploiter_win_gate):
            return False
        lb_gate = float(self.cfg.exploiter_wilson_lb_gate)
        if lb_gate > 0.0 and wilson_lower_bound(wins, matches) <= lb_gate:
            return False
        return True

    def _log_eval(self, tag: str, ev: Dict[str, Any]) -> None:
        lb = wilson_lower_bound(int(ev["wins"]), int(ev["matches"]))
        ev["wilson_lb95"] = round(lb, 4)
        print(
            f"[{tag}] {ev['cand_id']} vs {ev['opp_id']}: WR={ev['sym_win_rate']:.1%} ({ev['wins']}/{ev['matches']}, "
            f"Wilson95-LB={lb:.1%}) 1P={ev['p1_win_rate']:.0%} 2P={ev['p2_win_rate']:.0%} "
            f"rounds={ev['round_score']} dHP={ev['mean_hp_diff']:+.0f} voided={ev.get('voided', 0)}"
            f" trunc={ev.get('trunc_rate', 0):.1%} incomplete_pairs={ev.get('incomplete_pairs', 0)}",
            flush=True,
        )

    def _print_update(self, tag: str, m: Dict[str, Any]) -> None:
        k3_str = f"{m['approx_kl_k3']:.5f}"
        if m.get("kl_early_stopped"):
            k3_str += f"(max={m.get('max_kl_k3', 0.0):.4f}!)"
        print(
            f"[{tag} g={self.state['gen']:02d} u={self.state['phase_updates']:04d} "
            f"{self.state['phase_frames'] / 1e6:.2f}M] env_fps={m.get('env_fps', 0):5.0f} "
            f"col={m['collect_s']:.1f}s(inf {m.get('collect_infer_s', 0):.1f} env {m.get('collect_env_s', 0):.1f} "
            f"pad {m.get('collect_pad_frames', 0)} crash {m.get('collect_env_crashes', 0)}) upd={m['update_s']:.1f}s "
            f"dec={m['decisions']:4d} lp_diff={m['init_lp_diff']:.5f} ev={m['explained_var']:.3f} "
            f"fkl={m['forward_kl']:.4f} k3={k3_str} H={m['entropy']:.3f}(a={m['alpha_ent']:.4f}) "
            f"bo3={m['matches_finished']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Phases
    # ------------------------------------------------------------------
    def _run_main_phase(self) -> bool:
        """Returns False if a STOP request interrupted the phase (state already checkpointed)."""
        gen = int(self.state["gen"])
        main_id = self._agent_id("main")
        prev_main = self._latest_main(before_gen=gen)
        prev_main_id = prev_main.rival_id if prev_main is not None else None
        start_ckpt = self._start_role(MAIN, main_id, prev_main)
        self._guard_parent(self.state["parent"])
        # `reset_optimizers=True` restores the checkpoint's own AdamW moments (never the Exploiter's)
        self.trainer.reset_learner_to_checkpoint(
            start_ckpt,
            expected_role=MAIN if (prev_main or self.state.get("learner_ckpt")) else None,
            kl_coef=self.cfg.main_kl_coef,
            kl_threat_scale=self.cfg.main_kl_threat_scale,
            selfplay_prob=self.cfg.main_selfplay_prob,
            anchor_prob=self.cfg.main_anchor_prob,
            rival_human_delay_prob=self.cfg.rival_human_delay_prob,
            reset_optimizers=True,
        )
        pfsp = self._configure_main_opponents(main_id, prev_main_id)
        print(
            f"\n==================== [GEN {gen:02d} | MAIN {main_id}] resume_from={Path(start_ckpt).name} "
            f"at {self.state['phase_frames'] / 1e6:.2f}M / {self.cfg.main_phase_frames / 1e6:.2f}M frames | PFSP={pfsp}",
            flush=True,
        )

        while int(self.state["phase_frames"]) < int(self.cfg.main_phase_frames):
            if self.stop_requested():
                self._checkpoint_phase("main", main_id)
                return False
            is_warm = self.trainer.warmup_remaining > 0
            m = self.trainer.step_update(force_critic_warmup=is_warm)
            self.state["phase_updates"] += 1
            self.state["phase_frames"] += self.frames_per_update
            self.state["total_updates"] = int(self.trainer.update_idx)
            self.state["total_frames_seen"] = int(self.trainer.frames_seen)
            self._record_live_training_matches(m["matches"])
            self._append_log({"phase": "main", "gen": gen, "agent_id": main_id, **{k: v for k, v in m.items() if k != "matches"}})
            self._print_update("MAIN-WARM" if m["warmup_only"] else "MAIN-PPO", m)
            if int(self.state["phase_updates"]) % max(1, int(self.cfg.pfsp_refresh_updates)) == 0:
                self._configure_main_opponents(main_id, prev_main_id)
            if int(self.state["phase_updates"]) % max(1, int(self.cfg.checkpoint_every_updates)) == 0:
                self._checkpoint_phase("main", main_id)

        self._checkpoint_phase(MAIN, main_id)
        # --- Snapshot the Main into the pool (persisted immediately) ---
        main_ckpt_path = self.out_dir / "pool" / f"{main_id}.pt"
        self.trainer.save_checkpoint(main_ckpt_path, extra={"role": "main", "generation": gen, "agent_id": main_id})
        main_spec = RivalSpec(
            rival_id=main_id,
            ckpt_path=str(main_ckpt_path.resolve()),
            kind="vnext",
            role="main",
            generation=gen,
            temperature=1.0,
            btn_temp=1.0,
            intent_temp=1.0,
            hold_temp=1.0,
        )
        self.pool = [r for r in self.pool if r.rival_id != main_id] + [main_spec]
        self.state.update({"phase": "main_eval", "learner_ckpt": None})
        self._save_league_state()
        return True

    def _main_eval_panel(self, main_spec):
        n_pairs = int(self.cfg.eval_pairs)

        self.payoff.ensure_agent(main_spec.rival_id)
        ev_anchor = self.trainer.evaluate_symmetric_bo3(main_spec, self.trainer.anchor_spec, n_pairs=n_pairs)
        self.payoff.record_matches(main_spec.rival_id, self.trainer.anchor_spec.rival_id, wins_a=ev_anchor["wins"], losses_a=ev_anchor["losses"])
        self._log_eval("EVAL", ev_anchor)

        prior_evals = []
        for pr in self._select_eval_prior_rivals(main_spec):
            ev_pr = self.trainer.evaluate_symmetric_bo3(main_spec, pr, n_pairs=n_pairs)
            self.payoff.record_matches(main_spec.rival_id, pr.rival_id, wins_a=ev_pr["wins"], losses_a=ev_pr["losses"])
            self._log_eval("EVAL", ev_pr)
            prior_evals.append(ev_pr)

        yidhar_eval: Optional[Dict[str, Any]] = None
        if self.cfg.eval_yidhar_ckpt and Path(self.cfg.eval_yidhar_ckpt).is_file():
            yspec = RivalSpec(
                rival_id="yidhar_b88_suika",
                ckpt_path=str(Path(self.cfg.eval_yidhar_ckpt).resolve()),
                kind="yidhar_v13",
                role="external",
                generation=0,
                temperature=1.0,
            )
            yidhar_eval = self.trainer.evaluate_symmetric_bo3(main_spec, yspec, n_pairs=n_pairs)
            if self.cfg.include_yidhar_in_pool:
                self.payoff.record_matches(main_spec.rival_id, yspec.rival_id, wins_a=yidhar_eval["wins"], losses_a=yidhar_eval["losses"])
            self._log_eval("BLIND-EXAM", yidhar_eval)

        return ev_anchor, prior_evals, yidhar_eval

    def _run_main_eval(self) -> Dict[str, Any]:
        gen = int(self.state["gen"])
        main_spec = self._spec_by_id(self._agent_id("main"))
        assert main_spec is not None
        started = time.monotonic()
        # 补赛会保存中间断点，恢复时不能重复计入已完成的常规面板。
        if "main_eval_panel" not in self.state:
            self.state["main_eval_panel"] = self._main_eval_panel(main_spec)
        ev_anchor, prior_evals, yidhar_eval = self.state["main_eval_panel"]
        self._complete_support()
        diagnostic = None
        if self.cfg.diagnostic_ckpt and not self.stop_requested():
            target = RivalSpec("defense_diagnostic", str(Path(self.cfg.diagnostic_ckpt).resolve()))
            diagnostic = self.trainer.evaluate_symmetric_bo3(main_spec, target, n_pairs=self.cfg.eval_pairs)
            self._log_eval("DIAGNOSTIC", diagnostic)
        champ_id, champ_score = self._update_champion()
        rec = {
            "phase": "main_eval",
            "gen": gen,
            "main_id": main_spec.rival_id,
            "eval_vs_anchor": ev_anchor,
            "eval_vs_prior": prior_evals,
            "eval_vs_yidhar_b88": yidhar_eval,
            "defense_diagnostic": diagnostic,
            "champion_id": champ_id,
            "champion_nash_wr": round(champ_score, 4) if champ_score is not None else None,
            "nash_fills": len(self.state.get("nash_tried", [])),
            "eval_seconds": round(time.monotonic() - started, 3),
        }
        self._append_log(rec)
        next_phase = "exploiter" if (self.cfg.enable_exploiter and self.cfg.exploiter_max_frames > 0) else "main"
        if next_phase == "main":
            self.state = self._fresh_phase_state(gen + 1, "main")
        else:
            self.state = self._fresh_phase_state(gen, "exploiter")
        self._save_league_state()
        return rec

    def _run_exploiter_phase(self) -> bool:
        gen = int(self.state["gen"])
        exp_id = self._agent_id("exp")
        main_id = self._agent_id("main")
        main_spec = self._spec_by_id(main_id)
        assert main_spec is not None, f"Exploiter phase of gen {gen} requires {main_id} in the pool"
        role = self.state["role"]
        start_ckpt = self._start_role(role, exp_id)
        expected = "exploiter" if self.state.get("legacy_resume") else role
        self.trainer.reset_learner_to_checkpoint(
            start_ckpt,
            expected_role=expected,
            kl_coef=self.cfg.kl_for_role(role),
            kl_threat_scale=self.cfg.exploiter_kl_threat_scale,
            selfplay_prob=0.0,
            anchor_prob=0.0,
            rival_human_delay_prob=0.0,
            reset_optimizers=True,
        )
        if not self.state.get("learner_ckpt") and self.state["parent"] == self.trainer.anchor_spec.rival_id:
            self.trainer.warmup_remaining = self.cfg.exploiter_critic_warmup_updates
        exp_sched = self._configure_exploiter_opponents(main_spec)
        last_exp_mode = exp_sched["mode"]
        print(
            f"\n-------------------- [GEN {gen:02d} | {role} {exp_id} -> {main_spec.rival_id}] "
            f"resume_from={Path(start_ckpt).name} at {self.state['phase_frames'] / 1e6:.2f}M / "
            f"{self.cfg.exploiter_max_frames / 1e6:.2f}M frames | gate={self.cfg.exploiter_win_gate:.0%} "
            f"timeout_min={self.cfg.exploiter_timeout_min_wr:.0%} | sched={exp_sched}",
            flush=True,
        )
        gen_dir = self.out_dir / "generations" / f"gen_{gen:02d}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        cand_path = gen_dir / f"{exp_id}_candidate.pt"
        best_path = gen_dir / f"{exp_id}_best.pt"
        graduated = self.state.get("confirmed_early", False)

        while not graduated:
            timed_out = int(self.state["phase_frames"]) >= int(self.cfg.exploiter_max_frames)
            if timed_out:
                break
            if self.stop_requested():
                self._checkpoint_phase("exploiter", exp_id)
                return False
            is_warm = self.trainer.warmup_remaining > 0
            em = self.trainer.step_update(force_critic_warmup=is_warm)
            self.state["phase_updates"] += 1
            self.state["phase_frames"] += self.frames_per_update
            self.state["total_updates"] = int(self.trainer.update_idx)
            self.state["total_frames_seen"] = int(self.trainer.frames_seen)
            self._record_live_training_matches(em["matches"])
            self._append_log({"phase": "exploiter", "role": role, "gen": gen, "agent_id": exp_id, **{k: v for k, v in em.items() if k != "matches"}})
            self._print_update("EXP-WARM" if em["warmup_only"] else "EXP-PPO", em)

            if int(self.state["phase_updates"]) % max(1, int(self.cfg.pfsp_refresh_updates)) == 0:
                exp_sched = self._configure_exploiter_opponents(main_spec)
                if exp_sched["mode"] != last_exp_mode:
                    print(f"[EXP-SCHED] {exp_id} switched {last_exp_mode} -> {exp_sched}", flush=True)
                    last_exp_mode = exp_sched["mode"]

            if int(self.state["phase_frames"]) >= int(self.state["exp_next_eval_frames"]) and not is_warm:
                self.state["exp_next_eval_frames"] = int(self.state["phase_frames"]) + int(self.cfg.exploiter_eval_every_frames)
                ev = self._eval_exploiter_candidate(exp_id, main_spec, cand_path)
                if role == ME and self._exploiter_graduated(ev):
                    review = self._review_best(exp_id, main_spec, best_path)
                    if self._exploiter_graduated(review):
                        graduated = True
                        self.state["confirmed_early"] = True
                        self._save_league_state()
                        break
                exp_sched = self._configure_exploiter_opponents(main_spec)
                if exp_sched["mode"] != last_exp_mode:
                    print(f"[EXP-SCHED] {exp_id} switched {last_exp_mode} -> {exp_sched}", flush=True)
                    last_exp_mode = exp_sched["mode"]
            if int(self.state["phase_updates"]) % max(1, int(self.cfg.checkpoint_every_updates)) == 0:
                self._checkpoint_phase("exploiter", exp_id)

        last_ev = self.state.get("exp_last_eval")
        if not last_ev or last_ev["at_frames"] != self.state["phase_frames"]:
            last_ev = self._eval_exploiter_candidate(exp_id, main_spec, cand_path)
        if self.stop_requested():
            return False
        # 复评冻结的最佳候选，持续学习器始终保留最后一步的优化器、Critic 和熵控。
        best_ev = self.state.get("exp_best_eval")
        review = self._review_best(exp_id, main_spec, best_path) if best_ev else None
        graduated = bool(role == ME and review and self._exploiter_graduated(review))
        admit = graduated or bool(review and self._admit_on_timeout(role, review))
        if role == LE:
            self.state["direct"][exp_id + ":latest"] = {
                v["opp_id"]: {"wins": v["wins"], "matches": v["matches"]}
                for v in last_ev["by_rival"] if v["matches"]}
        if not self.state.get("reset_decided"):
            reset = role == ME or le_reset(self.cfg.seed, gen)
            self.state["reset_decided"] = True
            self.state["roles"][role]["reset_next"] = reset
            event = dict(gen=gen, role=role, reset_next=reset, source=self.state["parent"])
            self.state["reset_history"].append(event)
            self._checkpoint_phase(role, exp_id)
            self._append_log({"phase": "reset_decision", **event})
        if admit:
            exp_final = self.out_dir / "pool" / f"{exp_id}.pt"
            tmp = exp_final.with_suffix(".tmp")
            shutil.copy2(best_path, tmp)
            os.replace(tmp, exp_final)
            exp_spec = RivalSpec(
                rival_id=exp_id,
                ckpt_path=str(exp_final.resolve()),
                kind="vnext",
                role="exploiter",
                generation=gen,
                temperature=1.0,
                btn_temp=1.0,
                intent_temp=1.0,
                hold_temp=1.0,
            )
            self.pool = [r for r in self.pool if r.rival_id != exp_id] + [exp_spec]
            for result in review["by_rival"]:
                self.payoff.record_matches(exp_id, result["opp_id"], wins_a=result["wins"],
                                           losses_a=result["losses"])
            if review.get("specialty"):
                result = review["specialty"]
                self.payoff.record_matches(exp_id, result["opp_id"], wins_a=result["wins"],
                                           losses_a=result["losses"])
        print(f"[POOL {'ADMIT' if admit else 'SKIP'}] {role} {exp_id} graduated={graduated} "
              f"review={review['sym_win_rate'] if review else 'incomplete'}", flush=True)
        champ_id, champ_score = self._update_champion()
        self._append_log(
            {
                "phase": "gen_summary",
                "gen": gen,
                "exp_id": exp_id,
                "admitted": admit,
                "graduated": graduated,
                "role": role, "last_eval": last_ev, "best_eval": best_ev, "review": review,
                "eval_vs_main": review if role == ME else None,
                "champion_id": champ_id,
                "champion_nash_wr": round(champ_score, 4) if champ_score is not None else None,
                "pool_size": len(self.pool),
                "nash_mixture": self.payoff.to_dict()["nash_mixture"],
            }
        )
        score_text = f"{champ_score:.1%}" if champ_score is not None else "未发布"
        print(f"[GEN {gen:02d} COMPLETE] Champion={champ_id} (Nash WR={score_text}) | Pool size={len(self.pool)}", flush=True)
        self.state = self._fresh_phase_state(gen + 1, "main")
        self._save_league_state()
        return True

    def _league_panel(self, main: RivalSpec, pairs: int) -> List[Tuple[RivalSpec, int]]:
        pool = {r.rival_id: r for r in self.pool}
        if "le_panel" not in self.state:
            # 以两次评估中较小的预算选人。预留最新 Main 的位置，再按原始 Nash 权重排序。
            limit = min(4, pairs, self.cfg.eval_pairs, self.cfg.recheck_pairs)
            probs, _ = solve_symmetric_nash(self.payoff.win_rate_matrix())
            weight = dict(zip(self.payoff.agents, probs))
            rivals = [rid for rid, r in pool.items()
                      if rid != main.rival_id and not r.fixed_anchor and r.role != "anchor"]
            support = sorted((rid for rid in rivals if weight.get(rid, 0) > 1e-11),
                             key=lambda rid: (-weight[rid], rid))
            chosen = support[:limit-1] + [main.rival_id]
            chosen.sort(key=lambda rid: -weight.get(rid, 0))
            offset = (self.cfg.seed + self.state["gen"]) % max(1, len(rivals))
            chosen.extend(rid for rid in rivals[offset:] + rivals[:offset] if rid not in chosen)
            if len(pool) < 4:
                chosen.extend(rid for rid in pool if rid not in chosen)
            self.state["le_panel"] = chosen[:limit]

        # 面板随阶段断点保存。独立复评只重新抽取对局，不更换对手。
        ids = self.state["le_panel"]
        if pairs < len(ids):
            raise ValueError("Not enough pairs for the saved LE panel")
        base, extra = divmod(pairs, len(ids))
        return [(pool[rid], base + int(i < extra)) for i, rid in enumerate(ids)]

    def _score_candidate(self, spec, main, pairs):
        if self.state["role"] == ME:
            panel = [(main, pairs)]
        else:
            panel = self._league_panel(main, pairs)
        rows = [self.trainer.evaluate_symmetric_bo3(spec, opp, n_pairs=n) for opp, n in panel]
        if len(rows) == 1:
            return {**rows[0], "by_rival": rows}
        fields = ("matches", "wins", "losses", "scheduled", "attempts", "voided", "truncated",
                  "incomplete_pairs", "total_frames")
        out = {k: sum(r[k] for r in rows) for k in fields}
        for k in ("sym_win_rate", "p1_win_rate", "p2_win_rate", "mean_hp_diff"):
            out[k] = sum(r[k]*r["matches"] for r in rows) / max(1, out["matches"])
        out["sym_win_rate"] = out["wins"] / max(1, out["matches"])
        out["trunc_rate"] = out["truncated"] / max(1, out["attempts"])
        out["round_score"] = ":".join(str(sum(int(r["round_score"].split(":")[i])
                                             for r in rows)) for i in (0, 1))
        return dict(out, cand_id=spec.rival_id, opp_id="league_panel", by_rival=rows)

    def _review_best(self, exp_id, main, path):
        # 重启不得对同一个最佳快照反复抽取复评结果。
        if not self.state.get("exp_review"):
            spec = RivalSpec(exp_id, str(path.resolve()), role="exploiter", generation=self.state["gen"])
            ev = self._score_candidate(spec, main, self.cfg.recheck_pairs)
            self._check_specialty(spec, ev)
            self._log_eval("INDEPENDENT", ev)
            self.state["exp_review"] = ev
            self._append_log({"phase": "exploiter_review", "gen": self.state["gen"], **ev})
            self._save_league_state()
        return self.state["exp_review"]


    def _eval_exploiter_candidate(self, exp_id: str, main_spec: RivalSpec, cand_path: Path) -> Dict[str, Any]:
        gen = int(self.state["gen"])
        self.trainer.save_checkpoint(cand_path, extra={"role": self.state["role"], "generation": gen, "agent_id": exp_id, "target": main_spec.rival_id})
        cand_spec = RivalSpec(
            rival_id=exp_id,
            ckpt_path=str(cand_path.resolve()),
            kind="vnext",
            role="exploiter",
            generation=gen,
            temperature=1.0,
            btn_temp=1.0,
            intent_temp=1.0,
            hold_temp=1.0,
        )
        ev = self._score_candidate(cand_spec, main_spec, int(self.cfg.eval_pairs))
        self._log_eval("EVAL-EXP", ev)
        ev["at_frames"] = int(self.state["phase_frames"])
        self.state["exp_last_eval"] = ev
        best = self.state.get("exp_best_eval")
        if self._enough_matches(ev) and (not best or self._candidate_rank(ev) > self._candidate_rank(best)):
            target = cand_path.with_name(f"{exp_id}_best.pt")
            tmp = target.with_suffix(".tmp")
            shutil.copy2(cand_path, tmp)
            os.replace(tmp, target)
            self.state.update(exp_best_eval=ev, exp_review=None)
        self._append_log({"phase": "exploiter_eval", "gen": gen, **ev})
        # Persist learner + state right after an evaluation (the evaluation itself is the expensive part)
        self._checkpoint_phase("exploiter", exp_id)
        # Evaluation booted fresh games on every slot; training resumes with new BO3s on the next update
        return ev

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        """Run until `generations` complete generations (0 = forever) or a STOP file appears."""
        self._append_log({"phase": "start", "cfg": asdict(self.cfg), "state": dict(self.state)})
        gens_done = 0
        stopped = False
        while True:
            if self.cfg.generations > 0 and gens_done >= int(self.cfg.generations):
                break
            if self.stop_requested():
                stopped = True
                break
            phase = self.state.get("phase", "main")
            if phase == "main":
                if not self._run_main_phase():
                    stopped = True
                    break
            elif phase == "main_eval":
                self._run_main_eval()
                if not (self.cfg.enable_exploiter and self.cfg.exploiter_max_frames > 0):
                    gens_done += 1
            elif phase == "exploiter":
                if not self._run_exploiter_phase():
                    stopped = True
                    break
                gens_done += 1
            else:
                raise RuntimeError(f"Unknown league phase {phase!r} in {self.state_path}")

        self._save_league_state()
        self._append_log({"phase": "exit", "stopped": stopped, "gens_done_this_run": gens_done, "state": dict(self.state)})
        return {
            "out_dir": str(self.out_dir),
            "champion_path": str(self.champion_path),
            "pool_size": len(self.pool),
            "stopped_by_file": stopped,
            "generations_completed_this_run": gens_done,
            "state": dict(self.state),
            "payoff": self.payoff.to_dict(),
        }
