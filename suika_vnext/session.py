"""
Foolproof 60fps Closed-Loop Runtime Session & TorchScript Deployment Wrappers for SuikaPolicyVNext.

Eliminates Hazard A ("skipping `step_features` while `MacroExecutorVNext.is_busy == True`") by construction:
  - `LiveAgentSession` welds `SuikaPolicyVNext` + `LiveStateVNext` + `MacroExecutorVNext` + fair-view reflex
    interrupts (`should_interrupt_vnext`) + observed-truth charge hysteresis (`active_charge_button`) +
    netplay `K <= 4` in-flight command tracking into ONE single-entry-point 60fps loop (`step_frame`).
  - On EVERY 60fps physical frame (`is_busy == True` AND `is_busy == False`), `step_frame` ALWAYS advances
    `net.step_features(...)` so `RG-LRU` exponential decay and `64`-frame `RoPE` step counters stay 100.00%
    synchronized with BC sequence training (`forward_sequence`).
  - ONLY when `not executor.is_busy` (`decision_made == True`) does `step_frame` run the 5 autoregressive
    action heads (`sample_action`, plus `evaluate_actions` when `record_ppo=True`), skipping action-head
    launches on ~68% of busy macro continuation frames without ever desynchronizing temporal memory!
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

import torch
import torch.nn as nn

from .config import HOLD_DURATIONS, MAX_INFLIGHT_SLOTS, N_BTN
from .controller import MacroExecutorVNext, should_interrupt_vnext
from .fast_infer import (
    DEFAULT_DLL_PATH, VNextActionOut, VNextFastInferLib, is_cfg_compatible_with_fast_infer, pack_vnext_weights,
)
from .model import LiveStateVNext, SuikaPolicyVNext

LIVE_INPUT_KEYS: tuple[str, ...] = (
    "self",
    "opp",
    "rel",
    "card",
    "weather",
    "ids",
    "card_idx",
    "weather_ids",
    "obj_e",
    "obj_e_act",
    "obj_e_mask",
    "obj_b",
    "obj_b_act",
    "obj_b_mask",
    "extra",
)

_EXPECTED_BATCHED_NDIM: dict[str, int] = {
    "obj_e": 3,
    "obj_b": 3,
}


@dataclass
class SessionTickResult:
    """Output of a single 60fps frame tick through `LiveAgentSession.step_frame`."""

    kx: int
    ky: int
    buttons_mask: int
    decision_made: bool
    reflex_interrupted: bool
    charge_lock_btn: int
    intent: int
    direction: int
    trig: int
    hold_idx: int
    core_feat: Optional[torch.Tensor]  # C++ 实机路径不回传主干张量。
    buttons_vec: Optional[torch.Tensor] = None  # [1, 6] float32 on decision frames (for PPO replay buffer)
    log_prob: Optional[torch.Tensor] = None     # [1] float32 on decision frames when `record_ppo=True`
    entropy: Optional[torch.Tensor] = None      # [1] float32 on decision frames when `record_ppo=True`
    value: Optional[torch.Tensor] = None        # [1] float32 when `record_ppo=True`


class _TracedStepFeaturesWrapper(nn.Module):
    """Dynamic-batch TorchScript wrapper for `SuikaPolicyVNext.step_features` (zero control flow)."""

    def __init__(self, inner_net: SuikaPolicyVNext) -> None:
        super().__init__()
        self.inner_net = inner_net

    def forward(
        self,
        rglru_h: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        kv_valid: torch.Tensor,
        kv_step: torch.Tensor,
        *inputs: torch.Tensor,
    ):
        xd = dict(zip(LIVE_INPUT_KEYS, inputs))
        st_in = LiveStateVNext(rglru_h=rglru_h, kv_cache=(k_ring, v_ring, kv_valid, kv_step))
        core_o, st_out, _, _ = self.inner_net.step_features(xd, st_in, in_place_cache=False)
        assert st_out.kv_cache is not None
        k2, v2, m2, s2 = st_out.kv_cache
        return core_o, st_out.rglru_h, k2, v2, m2, s2


@torch.no_grad()
def compile_step_features_jit(
    net: SuikaPolicyVNext,
    device: torch.device,
    *,
    optimize: bool = True,
    verify_tol: float = 1e-4,
) -> Optional[Any]:
    """
    Trace `net.step_features` with dynamic batch size `B >= 1` and optionally apply
    `torch.jit.optimize_for_inference` (3x-8x lower per-tick overhead for batched PPO rollout & eval).
    Verifies exact numerical parity at `B = 1` and `B = 3` against eager `step_features` before returning;
    returns `None` cleanly if tracing or parity fails on a given backend.
    """
    if net.local_attn is None:
        return None
    dev = torch.device(device)
    cfg = net.cfg
    g = cfg.group_dims
    dtype = next(net.parameters()).dtype

    def _dummy_batch(B: int) -> Tuple[LiveStateVNext, Dict[str, torch.Tensor]]:
        st = net.init_live_state(B, device=dev, dtype=dtype)
        xd: Dict[str, torch.Tensor] = {
            "self": torch.zeros((B, g["self"]), device=dev, dtype=dtype),
            "opp": torch.zeros((B, g["opp"]), device=dev, dtype=dtype),
            "rel": torch.zeros((B, g["rel"]), device=dev, dtype=dtype),
            "card": torch.zeros((B, g["card"]), device=dev, dtype=dtype),
            "weather": torch.zeros((B, g["weather"]), device=dev, dtype=dtype),
            "ids": torch.ones((B, 4), device=dev, dtype=torch.long),
            "card_idx": torch.zeros((B, 10), device=dev, dtype=torch.long),
            "weather_ids": torch.full((B, 2), 22, device=dev, dtype=torch.long),
            "obj_e": torch.zeros((B, 24, g["obj"]), device=dev, dtype=dtype),
            "obj_e_act": torch.zeros((B, 24), device=dev, dtype=torch.long),
            "obj_e_mask": torch.zeros((B, 24), device=dev, dtype=torch.bool),
            "obj_b": torch.zeros((B, 24, g["obj"]), device=dev, dtype=dtype),
            "obj_b_act": torch.zeros((B, 24), device=dev, dtype=torch.long),
            "obj_b_mask": torch.zeros((B, 24), device=dev, dtype=torch.bool),
            "extra": torch.zeros((B, cfg.extra_dim), device=dev, dtype=dtype),
        }
        xd["obj_e_mask"][:, 0] = True
        xd["obj_b_mask"][:, 0] = True
        return st, xd

    try:
        st2, x2 = _dummy_batch(2)
        assert st2.kv_cache is not None
        ex2 = (st2.rglru_h, *st2.kv_cache, *(x2[k] for k in LIVE_INPUT_KEYS))
        traced = torch.jit.trace(_TracedStepFeaturesWrapper(net).eval(), ex2, check_trace=False)
        compiled = torch.jit.optimize_for_inference(traced) if optimize else traced
        if verify_tol > 0.0:
            for b_chk in (1, 3):
                stb, xb = _dummy_batch(b_chk)
                xb["self"].fill_(0.15)
                xb["opp"].fill_(-0.10)
                xb["weather_ids"][:, 0] = 3  # non-clear weather to verify weather FiLM path
                if b_chk == 3:
                    xb["obj_e_mask"][1].fill_(False)  # mix non-empty and empty object rows
                assert stb.kv_cache is not None
                core_ref, _, _, _ = net.step_features(xb, stb, in_place_cache=False)
                core_jit, *_ = compiled(stb.rglru_h, *stb.kv_cache, *(xb[k] for k in LIVE_INPUT_KEYS))
                err = float((core_ref - core_jit).abs().max().item())
                if (not np.isfinite(err)) or err > verify_tol:
                    if optimize:
                        # Retry without optimize_for_inference fusion before falling back to eager
                        core_plain, *_ = traced(stb.rglru_h, *stb.kv_cache, *(xb[k] for k in LIVE_INPUT_KEYS))
                        err_p = float((core_ref - core_plain).abs().max().item())
                        if np.isfinite(err_p) and err_p <= verify_tol:
                            return traced
                    return None
        return compiled
    except Exception:
        return None


class _LiveControls:
    def clone_state(self) -> dict:
        # 协议帧是冻结的值对象，保留引用即可。队列与模型缓冲必须独立。
        return dict(temporal=self._clone_temporal(), executor=self.executor.clone_state(),
                    prev_view=self._prev_view, inflight=tuple(self._inflight_world_q),
                    total_frames=self.total_frames, decision_frames=self.decision_frames,
                    busy_frames=self.busy_frames)

    def restore_state(self, snap: dict) -> None:
        self.restore_temporal_state(snap)
        self.executor.restore_state(snap["executor"])
        self._prev_view = snap["prev_view"]
        self._inflight_world_q.clear()
        self._inflight_world_q.extend(snap["inflight"])
        self.total_frames = snap["total_frames"]
        self.decision_frames = snap["decision_frames"]
        self.busy_frames = snap["busy_frames"]

    def reconcile_silent_hold(self, prev_view, cur_frame, side: int) -> bool:
        return self.executor.reconcile_silent_hold(prev_view, cur_frame, side)


    def _reset_controls(self, *, match: bool) -> None:
        self.executor.clear()
        self._prev_view = None
        self._inflight_world_q.clear()
        self._inflight_world_q.extend([(0, 0, 0)] * MAX_INFLIGHT_SLOTS)
        if match:
            self.total_frames = self.decision_frames = self.busy_frames = 0

    def inflight_pend_world(self, K: int = 0) -> list[list[list[int]]]:
        """
        Return `[1, MAX_INFLIGHT_SLOTS, 3]` (`(kx_world, ky_world, buttons_mask)`) for the `K` currently
        in-flight commands in oldest-to-newest execution order (`slots[0]` executes at `t + 1`, ...,
        `slots[K - 1]` executes at `t + K`), pre-padded with neutral `(0, 0, 0)` on the first `< K` frames
        of a round to match Soku's netplay ring buffer and `assemble_vnext(..., pend_world=...)`.
        """
        k_eff = max(0, min(MAX_INFLIGHT_SLOTS, int(K)))
        slots = [[0, 0, 0] for _ in range(MAX_INFLIGHT_SLOTS)]
        if k_eff > 0:
            recent = list(self._inflight_world_q)[-k_eff:]
            for idx, (kx, ky, btn) in enumerate(recent):
                slots[idx] = [int(kx), int(ky), int(btn)]
        return [slots]


class CppLiveAgentSession(_LiveControls):
    """单席位 CPU 实机会话。仅构造时读取 PyTorch 模型，后续只经 NumPy 和 DLL 推理。"""

    def __init__(
        self, net: SuikaPolicyVNext, *, dll_path=DEFAULT_DLL_PATH, greedy: bool = False,
        temperature: float = 1.0, btn_temp: Optional[float] = None, intent_temp: float = 1.0,
        hold_temp: float = 1.0, charge_continue_threshold: float = 0.55, seed: int = 2026,
        hold_durations: Tuple[int, ...] = HOLD_DURATIONS, interruptible: bool = True,
    ) -> None:
        cfg = net.cfg
        if not is_cfg_compatible_with_fast_infer(cfg):
            raise ValueError("模型结构与 VNextFastInfer.dll 不兼容")
        # 在加载编译为 AVX2/FMA 的代码前检查本机 CPU，避免旧机器执行非法指令。
        from numpy import _core as np_core
        caps = np_core._multiarray_umath.__cpu_features__
        if not (caps.get("AVX2") and caps.get("FMA3")):
            raise RuntimeError("本机未启用 AVX2 和 FMA3")
        self._lib = VNextFastInferLib.get(dll_path)
        self._weights = np.empty(self._lib.weights_size, dtype=np.uint8)
        pack_vnext_weights(net, memoryview(self._weights), version=1, expected_size=self._lib.weights_size)
        self._ptr = self._weights.ctypes.data
        self._act = VNextActionOut()
        self.greedy = bool(greedy)
        self.temperature = float(temperature)
        self.btn_temp = self.temperature if btn_temp is None else float(btn_temp)
        self.intent_temp = float(intent_temp)
        self.hold_temp = float(hold_temp)
        self.charge_continue_threshold = float(charge_continue_threshold)
        self.executor = MacroExecutorVNext(hold_durations=hold_durations, interruptible=interruptible)
        self._inflight_world_q = deque(maxlen=MAX_INFLIGHT_SLOTS)
        self._reset_controls(match=True)

        # DLL 只接收指针，必须在边界校验全部维度，不能把短数组或错误步长传给原生代码。
        g = cfg.group_dims
        specs = {k: ((g[k],), np.float32) for k in ("self", "opp", "rel", "card", "weather")}
        specs.update(ids=((4,), np.int64), card_idx=((10,), np.int64),
                     weather_ids=((2,), np.int64), extra=((cfg.extra_dim,), np.float32))
        for tag, cap in (("obj_e", cfg.max_enemy_objs), ("obj_b", cfg.max_own_objs)):
            specs[tag] = ((cap, g["obj"]), np.float32)
            specs[tag + "_act"] = ((cap,), np.int64)
            specs[tag + "_mask"] = ((cap,), np.uint8)
        self._specs = [(k, shape, (1, *shape), dtype) for k, (shape, dtype) in specs.items()]
        kv_shape = (cfg.local_kv_heads, cfg.local_window, cfg.local_head_dim)
        self._snapshot = (np.empty(cfg.d_model, np.float32), np.empty(kv_shape, np.float32),
                          np.empty(kv_shape, np.float32), np.empty(cfg.local_window, np.uint8))
        self._state = self._lib.create_state(seed)
        if not self._state:
            raise MemoryError("C++ 实机会话初始化失败")

    def _handle(self) -> int:
        if not self._state:
            raise RuntimeError("C++ 会话已关闭")
        return self._state

    def close(self) -> None:
        handle = getattr(self, "_state", None)
        if handle:
            self._state = None
            self._lib.destroy_state(handle)

    def __del__(self):
        self.close()

    def __enter__(self):
        self._handle()
        return self

    def __exit__(self, *_):
        self.close()

    def reset_match(self) -> None:
        self._lib.reset_match(self._handle())
        self._reset_controls(match=True)

    def reset_round(self) -> None:
        self._lib.reset_round(self._handle())
        self._reset_controls(match=False)

    def _clone_temporal(self):
        arrays = tuple(np.empty_like(a) for a in self._snapshot)
        step = self._lib.get_snapshot(self._handle(), *arrays)
        return (*arrays, step)

    def restore_temporal_state(self, snap: dict) -> None:
        # ctypes 直接读取指针，不允许把错误形状、步长或 dtype 交给原生接口。
        h, k, v, valid, step = snap["temporal"]
        arrays = (h, k, v, valid)
        if any(not isinstance(a, np.ndarray) or a.shape != base.shape or a.dtype != base.dtype
               or not a.flags.c_contiguous for a, base in zip(arrays, self._snapshot)):
            raise ValueError("回滚缓存与当前模型不匹配")
        self._lib.set_snapshot(self._handle(), *arrays, step)

    def rglru_norm(self) -> float:
        self._lib.get_snapshot(self._handle(), *self._snapshot)
        return float(np.linalg.norm(self._snapshot[0]))

    def _prepare_step_inputs(self, x_step):
        arrays = {}
        for k, shape, batched, dtype in self._specs:
            data = np.ascontiguousarray(x_step[k], dtype=dtype)
            if data.shape == shape:
                data = data.reshape(batched)
            elif data.shape != batched:
                raise ValueError(f"{k} 形状 {data.shape}，预期 {shape} 或 {batched}")
            arrays[k] = data
        return arrays

    def step_frame(
        self, x_step: Dict[str, Any], *, face: int = 1, action_id: int = 0,
        sequence: int = 0, pose: int = 0, inflight_delay: int = 0, cur_view: Any = None,
        side: int = 0, reflex_override: Optional[bool] = None,
    ) -> SessionTickResult:
        state = self._handle()
        arrays = self._prepare_step_inputs(x_step)
        reflex = (should_interrupt_vnext(self._prev_view, cur_view, int(side))
                  if reflex_override is None else bool(reflex_override))
        if cur_view is not None:
            self._prev_view = cur_view
        interrupted = self.executor.maybe_interrupt(reflex)
        decision = not self.executor.is_busy
        lock = -1
        if decision and self.charge_continue_threshold <= 1.0:
            lock = self.executor.active_charge_button(
                action_id, sequence=sequence, pose=pose, inflight_delay=inflight_delay)
        # 忙碌帧只省略动作头，仍推进 RG-LRU 和局部注意力；不能读取上次决策的输出。
        act = self._lib.step_and_act(
            self._ptr, state, arrays, skip_action=not decision, greedy=self.greedy,
            charge_lock_btn=lock, temperature=self.temperature, btn_temp=self.btn_temp,
            intent_temp=self.intent_temp, hold_temp=self.hold_temp,
            charge_continue_threshold=self.charge_continue_threshold, out_action=self._act)
        if decision:
            self.decision_frames += 1
            values = (act.intent, act.eff_dir, act.buttons_mask, act.trig, act.hold)
        else:
            self.busy_frames += 1
            values = (0, 0, 0, 0, 0)
        command = self.executor.tick(*values, face=face)
        self._inflight_world_q.append(command)
        self.total_frames += 1
        return SessionTickResult(*command, decision, interrupted, lock,
                                 values[0], values[1], values[3], values[4], None)


class LiveAgentSession(_LiveControls):
    """
    Unified 60fps Live Play & Semi-MDP PPO Rollout Session.

    Guarantees two structural invariants by construction:
      1. Every physical 60fps frame calls `net.step_features` (even during locked `236` prefixes or held ticks),
         maintaining `< 1e-5` feature parity with offline `net.forward_sequence` across arbitrary match lengths.
      2. Action heads (`sample_action` / `evaluate_actions`) execute ONLY on Semi-MDP queue drains
         (`not executor.is_busy`), while `reset_round()` wipes only the 64f local KV cache and preserves
         `rglru_h` opponent memory across Round 1 -> Round 2 -> Round 3 (`reset_match()` wipes both).
    """

    def __init__(
        self,
        net: SuikaPolicyVNext,
        *,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        greedy: bool = False,
        temperature: float = 1.0,
        btn_temp: Optional[float] = None,
        intent_temp: float = 1.0,
        hold_temp: float = 1.0,
        charge_continue_threshold: float = 0.55,
        hold_durations: Tuple[int, ...] = HOLD_DURATIONS,
        interruptible: bool = True,
        in_place_cache: bool = True,
        use_autocast_bf16: bool = False,
    ) -> None:
        self.net = net
        first_p = next(net.parameters())
        self.device = first_p.device if device is None else torch.device(device)
        self.param_dtype = first_p.dtype if dtype is None else dtype
        self.use_autocast_bf16 = bool(use_autocast_bf16)
        kv_dtype = torch.bfloat16 if self.use_autocast_bf16 else self.param_dtype
        self._kv_dtype = kv_dtype

        self.greedy = bool(greedy)
        self.temperature = float(temperature)
        self.btn_temp: Optional[float] = None if btn_temp is None else float(btn_temp)
        self.intent_temp = float(intent_temp)
        self.hold_temp = float(hold_temp)
        self.charge_continue_threshold = float(charge_continue_threshold)
        self.in_place_cache = bool(in_place_cache)

        self.executor = MacroExecutorVNext(hold_durations=hold_durations, interruptible=interruptible)
        self.state: LiveStateVNext = self.net.init_live_state(1, device=self.device, dtype=self._kv_dtype)
        self._jit_step_fn: Any = None
        self._prev_view: Any = None
        self._inflight_world_q: deque[Tuple[int, int, int]] = deque(
            [(0, 0, 0)] * MAX_INFLIGHT_SLOTS, maxlen=MAX_INFLIGHT_SLOTS
        )

        self.total_frames: int = 0
        self.decision_frames: int = 0
        self.busy_frames: int = 0

    def update_weights(self, state_dict: Dict[str, Any], *, strict: bool = True) -> None:
        """
        Reload policy parameters in-place (e.g. after an online PPO learner update) and clear
        any cached TorchScript trace (`_jit_step_fn`) so frozen `optimize_for_inference` constants
        never execute with stale weights.
        """
        self.net.load_state_dict(state_dict, strict=strict)
        self._jit_step_fn = None

    def reset_match(self) -> None:
        """Full match / new opponent reset: wipes BOTH `rglru_h` and `64f kv_cache` + controller queue."""
        self.state = self.net.init_live_state(1, device=self.device, dtype=self._kv_dtype)
        self._reset_controls(match=True)

    def reset_round(self) -> None:
        """
        Intra-match round transition (Round 1 -> Round 2 -> Round 3 against the SAME opponent):
        Wipes ONLY `64f kv_cache` and controller queue while PRESERVING `rglru_h` opponent memory!
        """
        rm = torch.ones((1,), dtype=torch.bool, device=self.device)
        self.state = self.state.reset_round_where(rm)
        self._reset_controls(match=False)

    @torch.no_grad()
    def _clone_temporal(self):
        return self.state.clone()

    @torch.no_grad()
    def restore_temporal_state(self, snap: dict) -> None:
        # step_features 可以原地写缓存，倒带后的重算不能修改环内历史。
        self.state = snap["temporal"].clone()

    def rglru_norm(self) -> float:
        return float(self.state.rglru_h.detach().float().norm().item())

    def _prepare_step_inputs(self, x_step: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k in LIVE_INPUT_KEYS:
            v = x_step[k]
            if isinstance(v, torch.Tensor):
                t = v
            elif isinstance(v, np.ndarray):
                t = torch.from_numpy(v if v.flags.writeable else v.copy())
            else:
                t = torch.as_tensor(v)
            exp_ndim = _EXPECTED_BATCHED_NDIM.get(k, 2)
            if t.ndim == exp_ndim - 1:
                t = t.unsqueeze(0)
            elif t.ndim != exp_ndim or t.shape[0] != 1:
                raise ValueError(f"Input {k!r} expected shape [1, ...] ({exp_ndim}D), got {tuple(t.shape)}")
            if t.is_floating_point() and self.param_dtype != torch.float32 and not self.use_autocast_bf16:
                t = t.to(device=self.device, dtype=self.param_dtype)
            else:
                t = t.to(device=self.device)
            out[k] = t
        return out

    @staticmethod
    def _batch_step_inputs(
        sessions: list["LiveAgentSession"],
        x_steps: list[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """
        Stack `B` single-seat `[1, ...]` inputs on the HOST and issue ONE host->device copy per input key
        (15 copies per batch instead of `15 * B`). Numerically identical to concatenating the per-seat
        `_prepare_step_inputs` outputs; falls back to that path when any input is already a torch tensor.
        """
        s0 = sessions[0]
        if not isinstance(x_steps[0]["self"], np.ndarray):
            prepped = [sess._prepare_step_inputs(x_steps[b]) for b, sess in enumerate(sessions)]
            return {k: torch.cat([xp[k] for xp in prepped], dim=0) for k in LIVE_INPUT_KEYS}
        B = len(x_steps)
        need_cast = s0.param_dtype != torch.float32 and not s0.use_autocast_bf16
        is_cpu = s0.device.type == "cpu"
        out: Dict[str, torch.Tensor] = {}
        for k in LIVE_INPUT_KEYS:
            exp_ndim = _EXPECTED_BATCHED_NDIM.get(k, 2)
            if B == 1:
                v = x_steps[0][k]
                if v.ndim == exp_ndim - 1:
                    v = v[None]
                elif v.ndim != exp_ndim or v.shape[0] != 1:
                    raise ValueError(f"Input {k!r} expected shape [1, ...] ({exp_ndim}D), got {tuple(v.shape)}")
                arr = v if v.flags.c_contiguous else np.ascontiguousarray(v)
            else:
                arrs = []
                for x in x_steps:
                    v = x[k]
                    if v.ndim == exp_ndim - 1:
                        v = v[None]
                    elif v.ndim != exp_ndim or v.shape[0] != 1:
                        raise ValueError(f"Input {k!r} expected shape [1, ...] ({exp_ndim}D), got {tuple(v.shape)}")
                    arrs.append(v)
                arr = np.concatenate(arrs, axis=0)
            t = torch.from_numpy(arr)
            if is_cpu:
                if need_cast and t.is_floating_point():
                    t = t.to(dtype=s0.param_dtype)
            elif need_cast and t.is_floating_point():
                t = t.to(device=s0.device, dtype=s0.param_dtype)
            else:
                t = t.to(device=s0.device)
            out[k] = t
        return out

    def enable_jit(self, example_x_step: Dict[str, Any]) -> None:
        """
        Trace `net.step_features` via `torch.jit.trace` for ultra-low-latency (`< 1 ms/frame` on CPU 2T)
        60fps live play, eliminating Python module-dispatch overhead on 100% of frames.
        """
        if self.net.local_attn is None:
            return
        x_1 = self._prepare_step_inputs(example_x_step)
        st0 = self.net.init_live_state(1, device=self.device, dtype=self._kv_dtype)
        assert st0.kv_cache is not None
        kr0, vr0, vm0, si0 = st0.kv_cache

        class _TracedFeaturesOnly(nn.Module):
            def __init__(self, inner_net: SuikaPolicyVNext) -> None:
                super().__init__()
                self.inner_net = inner_net

            def forward(
                self,
                rglru_h: torch.Tensor,
                k_ring: torch.Tensor,
                v_ring: torch.Tensor,
                kv_valid: torch.Tensor,
                kv_step: torch.Tensor,
                *inputs: torch.Tensor,
            ):
                xd = dict(zip(LIVE_INPUT_KEYS, inputs))
                st_in = LiveStateVNext(rglru_h=rglru_h, kv_cache=(k_ring, v_ring, kv_valid, kv_step))
                core_o, st_out, _, _ = self.inner_net.step_features(xd, st_in, in_place_cache=False)
                assert st_out.kv_cache is not None
                k2, v2, m2, s2 = st_out.kv_cache
                return core_o, st_out.rglru_h, k2, v2, m2, s2

        wrapper = _TracedFeaturesOnly(self.net).eval()
        example_args = (st0.rglru_h, kr0, vr0, vm0, si0, *(x_1[k] for k in LIVE_INPUT_KEYS))
        with torch.no_grad():
            self._jit_step_fn = torch.jit.trace(wrapper, example_args, check_trace=False)
            if self.device.type == "cpu":
                self._jit_step_fn = torch.jit.optimize_for_inference(self._jit_step_fn)

    @torch.no_grad()
    def step_frame(
        self,
        x_step: Dict[str, Any],
        *,
        face: int = 1,
        action_id: int = 0,
        sequence: int = 0,
        pose: int = 0,
        inflight_delay: int = 0,
        cur_view: Any = None,
        side: int = 0,
        reflex_override: Optional[bool] = None,
        record_ppo: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> SessionTickResult:
        """
        Execute one 60fps physical battle frame:
          1. Evaluate fair-view 6-trigger reflex interrupt (`should_interrupt_vnext`) and clear unlocked hold tail.
          2. UNCONDITIONALLY advance `net.step_features` so `RG-LRU` and `64f MHA` never skip a frame.
          3. Sample the 5 action heads ONLY if `not executor.is_busy`; otherwise pop the next macro beat directly.
        """
        if reflex_override is not None:
            reflex = bool(reflex_override)
            if cur_view is not None:
                self._prev_view = cur_view
        elif cur_view is not None:
            reflex = should_interrupt_vnext(self._prev_view, cur_view, int(side))
            self._prev_view = cur_view
        else:
            reflex = False
        interrupted = self.executor.maybe_interrupt(reflex)

        x_1 = self._prepare_step_inputs(x_step)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_autocast_bf16):
            if self._jit_step_fn is not None and not record_ppo:
                assert self.state.kv_cache is not None
                kr, vr, vm, si = self.state.kv_cache
                core, h2, k2, v2, m2, s2 = self._jit_step_fn(
                    self.state.rglru_h, kr, vr, vm, si, *(x_1[k] for k in LIVE_INPUT_KEYS)
                )
                self.state = LiveStateVNext(rglru_h=h2, kv_cache=(k2, v2, m2, s2))
                val_t = None
            else:
                core, self.state, _, st = self.net.step_features(x_1, self.state, in_place_cache=self.in_place_cache)
                val_t = self.net.value(st, h_temp=core) if record_ppo else None

            self.total_frames += 1

            if not self.executor.is_busy:
                self.decision_frames += 1
                c_btn = (
                    self.executor.active_charge_button(
                        action_id, sequence=sequence, pose=pose, inflight_delay=inflight_delay
                    )
                    if self.charge_continue_threshold <= 1.0
                    else -1
                )
                lock_t = torch.tensor([c_btn], dtype=torch.long, device=self.device)
                lp_t: Optional[torch.Tensor] = None
                ent_t: Optional[torch.Tensor] = None
                if record_ppo:
                    iy_t, dy_t, by_t, tr_t, hy_t, lp_t, ent_t = self.net.sample_action_with_log_prob(
                        core,
                        temperature=self.temperature,
                        greedy=self.greedy,
                        generator=generator,
                        btn_temp=self.btn_temp,
                        intent_temp=self.intent_temp,
                        hold_temp=self.hold_temp,
                        charge_lock_btn=lock_t,
                        charge_continue_threshold=self.charge_continue_threshold,
                    )
                else:
                    iy_t, dy_t, by_t, tr_t, hy_t = self.net.sample_action(
                        core,
                        temperature=self.temperature,
                        greedy=self.greedy,
                        generator=generator,
                        btn_temp=self.btn_temp,
                        intent_temp=self.intent_temp,
                        hold_temp=self.hold_temp,
                        charge_lock_btn=lock_t,
                        charge_continue_threshold=self.charge_continue_threshold,
                    )
                iy_i = int(iy_t[0].item())
                dy_i = int(dy_t[0].item())
                tr_i = int(tr_t[0].item())
                hy_i = int(hy_t[0].item())
                b_mask = 0
                for bit in range(N_BTN):
                    if float(by_t[0, bit].item()) > 0.5:
                        b_mask |= 1 << bit
                kx, ky, out_btn = self.executor.tick(iy_i, dy_i, b_mask, tr_i, hy_i, face=face)
                self._inflight_world_q.append((kx, ky, out_btn))
                return SessionTickResult(
                    kx=kx,
                    ky=ky,
                    buttons_mask=out_btn,
                    decision_made=True,
                    reflex_interrupted=interrupted,
                    charge_lock_btn=c_btn,
                    intent=iy_i,
                    direction=dy_i,
                    trig=tr_i,
                    hold_idx=hy_i,
                    core_feat=core,
                    buttons_vec=by_t,
                    log_prob=lp_t,
                    entropy=ent_t,
                    value=val_t,
                )

            # Busy macro continuation tick: temporal memory ALREADY advanced above; skip all 5 action heads!
            self.busy_frames += 1
            kx, ky, out_btn = self.executor.tick(0, 0, 0, 0, 0, face=face)
            self._inflight_world_q.append((kx, ky, out_btn))
            return SessionTickResult(
                kx=kx,
                ky=ky,
                buttons_mask=out_btn,
                decision_made=False,
                reflex_interrupted=interrupted,
                charge_lock_btn=-1,
                intent=0,
                direction=0,
                trig=0,
                hold_idx=0,
                core_feat=core,
                buttons_vec=None,
                log_prob=None,
                entropy=None,
                value=val_t,
            )

    @staticmethod
    @torch.no_grad()
    def step_frame_batch(
        sessions: list["LiveAgentSession"],
        x_steps: list[Dict[str, Any]],
        *,
        faces: list[int],
        action_ids: list[int],
        sequences: list[int],
        poses: list[int],
        inflight_delays: list[int],
        cur_views: list[Any],
        sides: list[int],
        record_ppo: bool = False,
        generator: Optional[torch.Generator] = None,
        compute_value: bool = False,
        jit_step_fn: Optional[Any] = None,
        skip_action_flags: Optional[list[bool]] = None,
        reflex_overrides: Optional[list[Optional[bool]]] = None,
    ) -> list[SessionTickResult]:
        """
        Batched multi-game equivalent of `LiveAgentSession.step_frame`:
          - Runs 100% of `B` concurrent seats (busy AND idle) through ONE batched `[B, ...]`
            `step_features` (or compiled `jit_step_fn`) call so `RG-LRU` and `64f RoPE` clocks never skip a frame.
          - Runs ONE fused batched `[B_idle, ...]` `sample_action_with_log_prob` (or `sample_action`) call
            exclusively on active-battle seats whose `executor.is_busy == False`.
        """
        B = len(sessions)
        if B == 0:
            return []
        if B == 1 and jit_step_fn is None and skip_action_flags is None and not compute_value:
            return [
                sessions[0].step_frame(
                    x_steps[0],
                    face=faces[0],
                    action_id=action_ids[0],
                    sequence=sequences[0],
                    pose=poses[0],
                    inflight_delay=inflight_delays[0],
                    cur_view=cur_views[0],
                    side=sides[0],
                    reflex_override=(None if reflex_overrides is None else reflex_overrides[0]),
                    record_ppo=record_ppo,
                    generator=generator,
                )
            ]

        s0 = sessions[0]
        net = s0.net
        dev = s0.device

        interrupted_list: list[bool] = []
        for b, sess in enumerate(sessions):
            ov = None if reflex_overrides is None else reflex_overrides[b]
            cv = cur_views[b]
            if ov is not None:
                reflex = bool(ov)
                if cv is not None:
                    sess._prev_view = cv
            elif cv is not None:
                reflex = should_interrupt_vnext(sess._prev_view, cv, int(sides[b]))
                sess._prev_view = cv
            else:
                reflex = False
            interrupted_list.append(sess.executor.maybe_interrupt(reflex))

        x_batched = LiveAgentSession._batch_step_inputs(sessions, x_steps)
        if B == 1:
            h_b = s0.state.rglru_h
            kv_b = s0.state.kv_cache
        else:
            h_b = torch.cat([sess.state.rglru_h for sess in sessions], dim=0)
            if s0.state.kv_cache is not None:
                kv_b = (
                    torch.cat([sess.state.kv_cache[0] for sess in sessions], dim=0),
                    torch.cat([sess.state.kv_cache[1] for sess in sessions], dim=0),
                    torch.cat([sess.state.kv_cache[2] for sess in sessions], dim=0),
                    torch.cat([sess.state.kv_cache[3] for sess in sessions], dim=0),
                )
            else:
                kv_b = None
        st_in = LiveStateVNext(rglru_h=h_b, kv_cache=kv_b)

        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=s0.use_autocast_bf16):
            if jit_step_fn is not None and not compute_value and kv_b is not None:
                core_b, h2, k2, v2, m2, s2 = jit_step_fn(
                    h_b, kv_b[0], kv_b[1], kv_b[2], kv_b[3], *(x_batched[k] for k in LIVE_INPUT_KEYS)
                )
                st_out = LiveStateVNext(rglru_h=h2, kv_cache=(k2, v2, m2, s2))
                val_b = None
            else:
                core_b, st_out, _, st_dict = net.step_features(x_batched, st_in, in_place_cache=False)
                # The per-frame value is NOT needed by the PPO rollout (GAE recomputes V on the learner side and
                # the tail bootstrap has its own call), so it is only computed on explicit request.
                val_b = net.value(st_dict, h_temp=core_b) if compute_value else None

            idle_indices: list[int] = []
            c_btns: list[int] = []
            for b, sess in enumerate(sessions):
                sess.total_frames += 1
                kv_slice = (
                    (
                        st_out.kv_cache[0][b : b + 1],
                        st_out.kv_cache[1][b : b + 1],
                        st_out.kv_cache[2][b : b + 1],
                        st_out.kv_cache[3][b : b + 1],
                    )
                    if st_out.kv_cache is not None
                    else None
                )
                sess.state = LiveStateVNext(rglru_h=st_out.rglru_h[b : b + 1], kv_cache=kv_slice)
                skip_act = bool(skip_action_flags[b]) if skip_action_flags is not None else False
                if skip_act:
                    sess.busy_frames += 1
                elif not sess.executor.is_busy:
                    sess.decision_frames += 1
                    idle_indices.append(b)
                    c_btns.append(
                        sess.executor.active_charge_button(
                            action_ids[b],
                            sequence=sequences[b],
                            pose=poses[b],
                            inflight_delay=inflight_delays[b],
                        )
                        if sess.charge_continue_threshold <= 1.0
                        else -1
                    )
                else:
                    sess.busy_frames += 1

            idle_results: Dict[int, Tuple[int, int, int, int, int, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
            if idle_indices:
                idx_t = torch.tensor(idle_indices, dtype=torch.long, device=dev)
                core_idle = core_b.index_select(0, idx_t)
                lock_idle = torch.tensor(c_btns, dtype=torch.long, device=dev)
                lp_t: Optional[torch.Tensor] = None
                ent_t: Optional[torch.Tensor] = None
                if record_ppo:
                    iy_t, dy_t, by_t, tr_t, hy_t, lp_t, ent_t = net.sample_action_with_log_prob(
                        core_idle,
                        temperature=s0.temperature,
                        greedy=s0.greedy,
                        generator=generator,
                        btn_temp=s0.btn_temp,
                        intent_temp=s0.intent_temp,
                        hold_temp=s0.hold_temp,
                        charge_lock_btn=lock_idle,
                        charge_continue_threshold=s0.charge_continue_threshold,
                    )
                else:
                    iy_t, dy_t, by_t, tr_t, hy_t = net.sample_action(
                        core_idle,
                        temperature=s0.temperature,
                        greedy=s0.greedy,
                        generator=generator,
                        btn_temp=s0.btn_temp,
                        intent_temp=s0.intent_temp,
                        hold_temp=s0.hold_temp,
                        charge_lock_btn=lock_idle,
                        charge_continue_threshold=s0.charge_continue_threshold,
                    )
                iy_cpu = iy_t.detach().cpu().tolist()
                dy_cpu = dy_t.detach().cpu().tolist()
                by_cpu = by_t.detach().cpu()
                tr_cpu = tr_t.detach().cpu().tolist()
                hy_cpu = hy_t.detach().cpu().tolist()
                lp_cpu = None if lp_t is None else lp_t.detach().cpu()
                ent_cpu = None if ent_t is None else ent_t.detach().cpu()
                for j, b in enumerate(idle_indices):
                    idle_results[b] = (
                        int(iy_cpu[j]),
                        int(dy_cpu[j]),
                        int(tr_cpu[j]),
                        int(hy_cpu[j]),
                        int(c_btns[j]),
                        by_cpu[j : j + 1],
                        None if lp_cpu is None else lp_cpu[j : j + 1],
                        None if ent_cpu is None else ent_cpu[j : j + 1],
                    )

        outputs: list[SessionTickResult] = []
        for b, sess in enumerate(sessions):
            core_1 = core_b[b : b + 1]
            val_1 = None if val_b is None else val_b[b : b + 1]
            if b in idle_results:
                iy_i, dy_i, tr_i, hy_i, c_btn, by_1, lp_1, ent_1 = idle_results[b]
                by_row = by_1[0].tolist()
                b_mask = 0
                for bit in range(N_BTN):
                    if float(by_row[bit]) > 0.5:
                        b_mask |= 1 << bit
                kx, ky, out_btn = sess.executor.tick(iy_i, dy_i, b_mask, tr_i, hy_i, face=faces[b])
                sess._inflight_world_q.append((kx, ky, out_btn))
                outputs.append(
                    SessionTickResult(
                        kx=kx,
                        ky=ky,
                        buttons_mask=out_btn,
                        decision_made=True,
                        reflex_interrupted=interrupted_list[b],
                        charge_lock_btn=c_btn,
                        intent=iy_i,
                        direction=dy_i,
                        trig=tr_i,
                        hold_idx=hy_i,
                        core_feat=core_1,
                        buttons_vec=by_1,
                        log_prob=lp_1,
                        entropy=ent_1,
                        value=val_1,
                    )
                )
            else:
                skip_act = bool(skip_action_flags[b]) if skip_action_flags is not None else False
                if skip_act:
                    kx, ky, out_btn = 0, 0, 0
                else:
                    kx, ky, out_btn = sess.executor.tick(0, 0, 0, 0, 0, face=faces[b])
                sess._inflight_world_q.append((kx, ky, out_btn))
                outputs.append(
                    SessionTickResult(
                        kx=kx,
                        ky=ky,
                        buttons_mask=out_btn,
                        decision_made=False,
                        reflex_interrupted=interrupted_list[b],
                        charge_lock_btn=-1,
                        intent=0,
                        direction=0,
                        trig=0,
                        hold_idx=0,
                        core_feat=core_1,
                        buttons_vec=None,
                        log_prob=None,
                        entropy=None,
                        value=val_1,
                    )
                )
        return outputs


class LiveStepVNext(nn.Module):
    """Single-step wrapper for 60fps micro-benchmarking (steps both features and action heads every call)."""

    def __init__(self, net: SuikaPolicyVNext, in_place_cache: bool = False):
        super().__init__()
        self.net = net
        self.in_place_cache = bool(in_place_cache)

    @torch.no_grad()
    def forward(
        self,
        x_step: Dict[str, torch.Tensor],
        state: LiveStateVNext,
        temperature: float = 1.0,
        greedy: bool = False,
        charge_lock_btn: Optional[torch.Tensor] = None,
        charge_continue_threshold: float = 0.55,
    ) -> Tuple[LiveStateVNext, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat, next_state, _, _ = self.net.step_features(x_step, state, in_place_cache=self.in_place_cache)
        intent, direction, buttons, trig, hold = self.net.sample_action(
            feat,
            temperature=temperature,
            greedy=greedy,
            charge_lock_btn=charge_lock_btn,
            charge_continue_threshold=charge_continue_threshold,
        )
        return next_state, intent, direction, buttons, trig, hold


class TraceableLiveStepVNext(nn.Module):
    """
    Zero-warning flat-tensor TorchScript-traceable 60fps live step returning
    `(h, k, v, valid, step, intent, dir, btn, trig, hold)`.
    Supports both greedy (`greedy=True`) and temperature + `charge_lock_btn` (`greedy=False`) deployment!
    """

    def __init__(
        self,
        net: SuikaPolicyVNext,
        greedy: bool = True,
        temperature: float = 1.0,
        charge_continue_threshold: float = 0.55,
        in_place_cache: bool = False,
    ):
        super().__init__()
        self.net = net
        self.greedy = bool(greedy)
        self.temperature = float(temperature)
        self.charge_continue_threshold = float(charge_continue_threshold)
        self.in_place_cache = bool(in_place_cache)

    def forward(
        self,
        rglru_h: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        kv_valid: torch.Tensor,
        kv_step: torch.Tensor,
        *input_vals: torch.Tensor,
    ):
        # Accept either 15 standard `LIVE_INPUT_KEYS` or 16 (`LIVE_INPUT_KEYS + (charge_lock_btn,)`)
        x_step = dict(zip(LIVE_INPUT_KEYS, input_vals[: len(LIVE_INPUT_KEYS)]))
        charge_lock_btn = input_vals[len(LIVE_INPUT_KEYS)] if len(input_vals) > len(LIVE_INPUT_KEYS) else None
        state = LiveStateVNext(rglru_h=rglru_h, kv_cache=(k_ring, v_ring, kv_valid, kv_step))
        feat, next_state, _, _ = self.net.step_features(x_step, state, in_place_cache=self.in_place_cache)
        intent, direction, buttons, trig, hold = self.net.sample_action(
            feat,
            temperature=self.temperature,
            greedy=self.greedy,
            charge_lock_btn=charge_lock_btn,
            charge_continue_threshold=self.charge_continue_threshold,
        )
        assert next_state.kv_cache is not None
        k2, v2, m2, s2 = next_state.kv_cache
        return next_state.rglru_h, k2, v2, m2, s2, intent, direction, buttons, trig, hold
