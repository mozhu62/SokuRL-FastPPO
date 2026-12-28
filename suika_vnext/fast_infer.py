"""
Zero-PyTorch ctypes wrapper & PyTorch weight packer for `VNextFastInfer.dll`
(Pure C++ AVX2+FMA3 streaming inference engine for `SuikaPolicyVNext`).

Design invariants:
  - Importing this module does NOT import PyTorch (`0` Torch/ROCm overhead inside worker subprocesses!).
  - `pack_vnext_weights(net, dst_buf, version)` is called ONLY from the main trainer process where PyTorch
    already lives; it writes the exact flat POD `VNextWeights` (~10.48 MB) into a `SharedMemory` buffer
    read-only mapped by all `W` 0-Torch workers.
  - Byte size and magic (`0x564E5831`, `"VNX1"`) are hard-asserted against the compiled DLL at pack time.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import struct
from typing import Any, Dict, Optional, Tuple

import numpy as np

DEFAULT_DLL_PATH = Path(__file__).resolve().parent / "cpp" / "VNextFastInfer.dll"
VNEXT_INFER_MAGIC = 0x564E5831

# Must match VNextFastInfer.cpp exact constants!
_D_MODEL = 256
_LOCAL_HEADS = 4
_LOCAL_WIN = 64
_LOCAL_HD = 64
_N_BTN = 6


class VNextActionOut(ctypes.Structure):
    _fields_ = [
        ("intent", ctypes.c_int32),
        ("eff_dir", ctypes.c_int32),
        ("trig", ctypes.c_int32),
        ("hold", ctypes.c_int32),
        ("buttons_mask", ctypes.c_int32),
        ("buttons_vec", ctypes.c_float * _N_BTN),
        ("log_prob", ctypes.c_float),
        ("entropy", ctypes.c_float),
    ]


class VNextFastInferLib:
    """0-Torch ctypes handle for `VNextFastInfer.dll` (safe to instantiate inside worker subprocesses)."""

    _instance: Optional["VNextFastInferLib"] = None
    _instance_path: Optional[Path] = None

    def __init__(self, dll_path: Path | str = DEFAULT_DLL_PATH) -> None:
        self.dll_path = Path(dll_path)
        if not self.dll_path.is_file():
            raise FileNotFoundError(f"VNextFastInfer.dll not found at {self.dll_path}")
        dll = ctypes.CDLL(str(self.dll_path))
        self.dll = dll

        c_void_p = ctypes.c_void_p
        c_f_p = ctypes.POINTER(ctypes.c_float)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i32 = ctypes.c_int32
        c_u32 = ctypes.c_uint32
        c_u64 = ctypes.c_uint64
        c_i64 = ctypes.c_int64
        c_f = ctypes.c_float

        dll.vnext_infer_weights_size.argtypes = []
        dll.vnext_infer_weights_size.restype = c_i32

        dll.vnext_infer_state_size.argtypes = []
        dll.vnext_infer_state_size.restype = c_i32

        dll.vnext_infer_magic.argtypes = []
        dll.vnext_infer_magic.restype = c_u32

        dll.vnext_state_create.argtypes = [c_u64]
        dll.vnext_state_create.restype = c_void_p

        dll.vnext_state_destroy.argtypes = [c_void_p]
        dll.vnext_state_destroy.restype = None

        dll.vnext_state_reset_match.argtypes = [c_void_p]
        dll.vnext_state_reset_match.restype = None

        dll.vnext_state_reset_round.argtypes = [c_void_p]
        dll.vnext_state_reset_round.restype = None

        dll.vnext_state_get_snapshot.argtypes = [c_void_p, c_f_p, c_f_p, c_f_p, c_u8_p, c_i64_p]
        dll.vnext_state_get_snapshot.restype = None

        dll.vnext_state_set_snapshot.argtypes = [c_void_p, c_f_p, c_f_p, c_f_p, c_u8_p, c_i64]
        dll.vnext_state_set_snapshot.restype = None

        dll.vnext_infer_step_and_act.argtypes = [
            c_void_p,  # weights_ptr
            c_void_p,  # state_ptr
            c_f_p,     # x_self
            c_f_p,     # x_opp
            c_f_p,     # x_rel
            c_f_p,     # x_card
            c_f_p,     # x_weather
            c_i64_p,   # x_ids
            c_i64_p,   # x_card_idx
            c_i64_p,   # x_weather_ids
            c_f_p,     # x_obj_e
            c_i64_p,   # x_obj_e_act
            c_u8_p,    # x_obj_e_mask
            c_f_p,     # x_obj_b
            c_i64_p,   # x_obj_b_act
            c_u8_p,    # x_obj_b_mask
            c_f_p,     # x_extra
            c_i32,     # skip_action
            c_i32,     # compute_log_prob
            c_i32,     # greedy
            c_i32,     # charge_lock_btn
            c_f,       # temperature
            c_f,       # btn_temp
            c_f,       # intent_temp
            c_f,       # hold_temp
            c_f,       # charge_continue_threshold
            c_f_p,     # out_core_opt
            ctypes.POINTER(VNextActionOut),  # out_action
        ]
        dll.vnext_infer_step_and_act.restype = c_i32

        dll.vnext_infer_eval_action.argtypes = [
            c_void_p,  # weights_ptr
            c_f_p,     # core
            c_i32,     # intent
            c_i32,     # direction
            c_f_p,     # buttons
            c_i32,     # trig
            c_i32,     # hold
            c_i32,     # charge_lock_btn
            c_f,       # temperature
            c_f,       # btn_temp
            c_f,       # intent_temp
            c_f,       # hold_temp
            c_f,       # charge_continue_threshold
            c_f_p,     # out_log_prob
            c_f_p,     # out_entropy
        ]
        dll.vnext_infer_eval_action.restype = c_i32

        self.weights_size: int = int(dll.vnext_infer_weights_size())
        self.state_size: int = int(dll.vnext_infer_state_size())
        magic = int(dll.vnext_infer_magic())
        if magic != VNEXT_INFER_MAGIC:
            raise RuntimeError(f"VNextFastInfer magic mismatch: got 0x{magic:08X}, expected 0x{VNEXT_INFER_MAGIC:08X}")

    @classmethod
    def get(cls, dll_path: Path | str = DEFAULT_DLL_PATH) -> "VNextFastInferLib":
        p = Path(dll_path)
        if cls._instance is None or cls._instance_path != p:
            cls._instance = cls(p)
            cls._instance_path = p
        return cls._instance

    @staticmethod
    def is_available(dll_path: Path | str = DEFAULT_DLL_PATH) -> bool:
        return Path(dll_path).is_file()

    def create_state(self, seed: int = 1) -> int:
        return int(self.dll.vnext_state_create(int(seed) & 0xFFFFFFFFFFFFFFFF))

    def destroy_state(self, state_ptr: int) -> None:
        if state_ptr:
            self.dll.vnext_state_destroy(ctypes.c_void_p(state_ptr))

    def reset_match(self, state_ptr: int) -> None:
        self.dll.vnext_state_reset_match(ctypes.c_void_p(state_ptr))

    def reset_round(self, state_ptr: int) -> None:
        self.dll.vnext_state_reset_round(ctypes.c_void_p(state_ptr))

    def get_snapshot(
        self,
        state_ptr: int,
        h_out: np.ndarray,
        k_out: np.ndarray,
        v_out: np.ndarray,
        valid_out: np.ndarray,
    ) -> int:
        step_v = ctypes.c_int64(0)
        self.dll.vnext_state_get_snapshot(
            ctypes.c_void_p(state_ptr),
            h_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            valid_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(step_v),
        )
        return int(step_v.value)

    def set_snapshot(
        self,
        state_ptr: int,
        h_in: np.ndarray,
        k_in: np.ndarray,
        v_in: np.ndarray,
        valid_in: np.ndarray,
        kv_step: int,
    ) -> None:
        self.dll.vnext_state_set_snapshot(
            ctypes.c_void_p(state_ptr),
            h_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            k_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            valid_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int64(int(kv_step)),
        )

    def step_and_act(
        self,
        weights_ptr: int,
        state_ptr: int,
        x_step: Dict[str, np.ndarray],
        *,
        skip_action: bool = False,
        compute_log_prob: bool = False,
        greedy: bool = False,
        charge_lock_btn: int = -1,
        temperature: float = 1.0,
        btn_temp: float = 1.0,
        intent_temp: float = 1.0,
        hold_temp: float = 1.0,
        charge_continue_threshold: float = 0.55,
        out_core: Optional[np.ndarray] = None,
        out_action: Optional[VNextActionOut] = None,
    ) -> VNextActionOut:
        c_f_p = ctypes.POINTER(ctypes.c_float)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        act = out_action if out_action is not None else VNextActionOut()
        core_ptr = out_core.ctypes.data_as(c_f_p) if out_core is not None else ctypes.cast(0, c_f_p)
        rc = self.dll.vnext_infer_step_and_act(
            ctypes.c_void_p(weights_ptr),
            ctypes.c_void_p(state_ptr),
            x_step["self"].ctypes.data_as(c_f_p),
            x_step["opp"].ctypes.data_as(c_f_p),
            x_step["rel"].ctypes.data_as(c_f_p),
            x_step["card"].ctypes.data_as(c_f_p),
            x_step["weather"].ctypes.data_as(c_f_p),
            x_step["ids"].ctypes.data_as(c_i64_p),
            x_step["card_idx"].ctypes.data_as(c_i64_p),
            x_step["weather_ids"].ctypes.data_as(c_i64_p),
            x_step["obj_e"].ctypes.data_as(c_f_p),
            x_step["obj_e_act"].ctypes.data_as(c_i64_p),
            x_step["obj_e_mask"].ctypes.data_as(c_u8_p),
            x_step["obj_b"].ctypes.data_as(c_f_p),
            x_step["obj_b_act"].ctypes.data_as(c_i64_p),
            x_step["obj_b_mask"].ctypes.data_as(c_u8_p),
            x_step["extra"].ctypes.data_as(c_f_p),
            1 if skip_action else 0,
            1 if compute_log_prob else 0,
            1 if greedy else 0,
            int(charge_lock_btn),
            float(temperature),
            float(btn_temp),
            float(intent_temp),
            float(hold_temp),
            float(charge_continue_threshold),
            core_ptr,
            ctypes.byref(act),
        )
        if rc != 0:
            raise RuntimeError(f"vnext_infer_step_and_act failed with rc={rc}")
        return act

    def eval_action(
        self,
        weights_ptr: int,
        core: np.ndarray,
        intent: int,
        direction: int,
        buttons: np.ndarray,
        trig: int,
        hold: int,
        *,
        charge_lock_btn: int = -1,
        temperature: float = 1.0,
        btn_temp: float = 1.0,
        intent_temp: float = 1.0,
        hold_temp: float = 1.0,
        charge_continue_threshold: float = 0.55,
    ) -> Tuple[float, float]:
        c_f_p = ctypes.POINTER(ctypes.c_float)
        lp = ctypes.c_float(0.0)
        ent = ctypes.c_float(0.0)
        btn_f = np.ascontiguousarray(buttons, dtype=np.float32)
        rc = self.dll.vnext_infer_eval_action(
            ctypes.c_void_p(weights_ptr),
            core.ctypes.data_as(c_f_p),
            int(intent),
            int(direction),
            btn_f.ctypes.data_as(c_f_p),
            int(trig),
            int(hold),
            int(charge_lock_btn),
            float(temperature),
            float(btn_temp),
            float(intent_temp),
            float(hold_temp),
            float(charge_continue_threshold),
            ctypes.byref(lp),
            ctypes.byref(ent),
        )
        if rc != 0:
            raise RuntimeError(f"vnext_infer_eval_action failed with rc={rc}")
        return float(lp.value), float(ent.value)


def is_cfg_compatible_with_fast_infer(cfg: Any) -> bool:
    """Return True iff `SuikaVNextConfig` matches the exact compile-time dims of `VNextFastInfer.cpp`."""
    g = cfg.group_dims
    return (
        int(cfg.n_act) == 4922
        and int(cfg.emb_act) == 16
        and int(cfg.n_chars) == 21
        and int(cfg.emb_char) == 16
        and int(cfg.n_obj_act) == 890
        and int(cfg.emb_obj_act) == 12
        and int(cfg.n_card) == 483
        and int(cfg.emb_card) == 8
        and int(cfg.n_weather_ids) == 24
        and int(cfg.emb_w_active) == 16
        and int(cfg.emb_w_disp) == 12
        and int(g["self"]) == 168
        and int(g["opp"]) == 169
        and int(g["rel"]) == 34
        and int(g["card"]) == 108
        and int(g["weather"]) == 41
        and int(g["obj"]) == 56
        and int(cfg.extra_dim) == 96
        and bool(cfg.drop_keyhold)
        and int(cfg.stem_self) == 128
        and int(cfg.stem_opp) == 128
        and int(cfg.stem_rel) == 64
        and int(cfg.stem_card) == 64
        and int(cfg.stem_weather) == 64
        and int(cfg.max_enemy_objs) == 24
        and int(cfg.max_own_objs) == 24
        and int(cfg.d_enemy) == 128
        and int(cfg.d_bg) == 128
        and int(cfg.d_obj_attn) == 128
        and int(cfg.enemy_heads) == 4
        and int(cfg.bg_heads) == 2
        and int(cfg.d_model) == 256
        and int(cfg.trunk_ff) == 512
        and bool(cfg.use_local_attn)
        and int(cfg.local_window) == 64
        and int(cfg.local_q_heads) == 4
        and int(cfg.local_kv_heads) == 4
        and int(cfg.local_head_dim) == 64
        and int(cfg.temporal_ff) == 384
        and int(cfg.btn_hidden) == 128
        and int(cfg.trig_hidden) == 64
        and int(cfg.hold_hidden) == 128
    )


def pack_vnext_weights(
    net: Any,
    dst_buf: Optional[memoryview | bytearray] = None,
    *,
    version: int = 1,
    expected_size: Optional[int] = None,
) -> bytearray:
    """
    Pack a `SuikaPolicyVNext` PyTorch module into the exact flat POD byte layout of `VNextWeights`.
    Runs ONLY in the main process (~1.5 ms) and writes straight into a `SharedMemory` buffer when provided.
    """
    import torch
    import torch.nn.functional as F

    cfg = net.cfg
    if not is_cfg_compatible_with_fast_infer(cfg):
        raise ValueError("SuikaVNextConfig dimensions do not match compiled VNextFastInfer.cpp layout")

    def _f32(t: torch.Tensor) -> bytes:
        return t.detach().cpu().contiguous().to(torch.float32).numpy().tobytes()

    flags = (
        (1 if cfg.drop_keyhold else 0)
        | (2 if cfg.filter_vfx_tokens else 0)
        | (4 if cfg.use_weather_film else 0)
        | (8 if cfg.use_opp_film else 0)
        | (16 if cfg.film_rel_weather else 0)
    )

    with torch.no_grad():
        w_ref = net._weather_ref(net.trunk_in.weight).reshape(-1)
        c_log_a = float(cfg.rglru_c) * F.logsigmoid(net.rglru.a_param.detach().float())
        rope_inv = net.local_attn.rope_inv_freq.detach().float()

    film_w_proj_w = (
        _f32(net.dual_film.w_proj.weight)
        if net.dual_film.w_proj is not None
        else bytes(1536 * 64 * 4)
    )
    film_w_proj_b = (
        _f32(net.dual_film.w_proj.bias)
        if (net.dual_film.w_proj is not None and net.dual_film.w_proj.bias is not None)
        else bytes(1536 * 4)
    )
    film_opp_table = (
        _f32(net.dual_film.opp_table.weight)
        if net.dual_film.opp_table is not None
        else bytes(21 * 1536 * 4)
    )

    parts = [
        struct.pack("<IIII", VNEXT_INFER_MAGIC, int(version) & 0xFFFFFFFF, flags, 0),
        # Embeddings
        _f32(net.act_emb.weight),
        _f32(net.char_emb.weight),
        _f32(net.obj_emb.weight),
        _f32(net.card_emb.weight),
        _f32(net.wa_emb.weight),
        _f32(net.wd_emb.weight),
        # 5 Stems
        _f32(net.s_self[0].weight), _f32(net.s_self[0].bias), _f32(net.s_self[1].weight),
        _f32(net.s_opp[0].weight), _f32(net.s_opp[0].bias), _f32(net.s_opp[1].weight),
        _f32(net.s_rel[0].weight), _f32(net.s_rel[0].bias), _f32(net.s_rel[1].weight),
        _f32(net.s_card[0].weight), _f32(net.s_card[0].bias), _f32(net.s_card[1].weight),
        _f32(net.s_weather[0].weight), _f32(net.s_weather[0].bias), _f32(net.s_weather[1].weight),
        # Query
        _f32(net.query[0].weight), _f32(net.query[0].bias), _f32(net.query[1].weight),
        # Dual FiLM
        _f32(w_ref),
        film_w_proj_w,
        film_w_proj_b,
        film_opp_table,
        # Enemy Object Pool
        _f32(net.en_in[0].weight), _f32(net.en_in[0].bias), _f32(net.en_in[1].weight),
        _f32(net.en_sa_norm.weight),
        _f32(net.en_sa.q_proj.weight), _f32(net.en_sa.k_proj.weight), _f32(net.en_sa.v_proj.weight), _f32(net.en_sa.o_proj.weight),
        _f32(net.en_kv_norm.weight),
        _f32(net.en_ca.q_proj.weight), _f32(net.en_ca.k_proj.weight), _f32(net.en_ca.v_proj.weight), _f32(net.en_ca.o_proj.weight),
        _f32(net.ca_empty), _f32(net.mp_empty), _f32(net.ln_ca.weight), _f32(net.ln_mp.weight),
        # Own Tactical Object Pool
        _f32(net.bg_in[0].weight), _f32(net.bg_in[0].bias), _f32(net.bg_in[1].weight),
        _f32(net.bg_ca.q_proj.weight), _f32(net.bg_ca.k_proj.weight), _f32(net.bg_ca.v_proj.weight), _f32(net.bg_ca.o_proj.weight),
        _f32(net.bg_empty), _f32(net.ln_bc.weight),
        # Spatial Trunk
        _f32(net.trunk_in.weight), _f32(net.trunk_in.bias),
        _f32(net.trunk_blk1.norm.weight), _f32(net.trunk_blk1.w_gate.weight), _f32(net.trunk_blk1.w_val.weight), _f32(net.trunk_blk1.w_out.weight),
        _f32(net.trunk_blk2.norm.weight), _f32(net.trunk_blk2.w_gate.weight), _f32(net.trunk_blk2.w_val.weight), _f32(net.trunk_blk2.w_out.weight),
        # Temporal Core
        _f32(net.extra_in[0].weight), _f32(net.extra_in[1].weight), _f32(net.extra_in[1].bias),
        _f32(net.rglru.norm.weight),
        _f32(net.rglru.x_proj.weight),
        _f32(net.rglru.gate_proj.weight), _f32(net.rglru.gate_proj.bias),
        _f32(net.rglru.r_proj.weight), _f32(net.rglru.r_proj.bias),
        _f32(net.rglru.i_proj.weight), _f32(net.rglru.i_proj.bias),
        _f32(net.rglru.out_proj.weight), _f32(net.rglru.out_proj.bias),
        _f32(c_log_a),
        _f32(net.local_attn.norm.weight),
        _f32(net.local_attn.q_proj.weight), _f32(net.local_attn.k_proj.weight), _f32(net.local_attn.v_proj.weight), _f32(net.local_attn.o_proj.weight),
        _f32(rope_inv),
        _f32(net.temp_ffn.norm.weight), _f32(net.temp_ffn.w_gate.weight), _f32(net.temp_ffn.w_val.weight), _f32(net.temp_ffn.w_out.weight),
        _f32(net.final_norm.weight),
        # 5 Action Heads
        _f32(net.h_intent.weight), _f32(net.h_intent.bias),
        _f32(net.h_dir.weight), _f32(net.h_dir.bias),
        _f32(net.h_btn[0].weight), _f32(net.h_btn[0].bias), _f32(net.h_btn[2].weight), _f32(net.h_btn[2].bias),
        _f32(net.h_trig[0].weight), _f32(net.h_trig[0].bias), _f32(net.h_trig[2].weight), _f32(net.h_trig[2].bias),
        _f32(net.h_hold[0].weight), _f32(net.h_hold[0].bias), _f32(net.h_hold[2].weight), _f32(net.h_hold[2].bias),
    ]

    raw = b"".join(parts)
    # Pad tail to 32-byte struct alignment matching `struct alignas(32) VNextWeights`
    rem = len(raw) % 32
    if rem != 0:
        raw += bytes(32 - rem)

    if expected_size is not None and len(raw) != int(expected_size):
        raise RuntimeError(
            f"VNextWeights packed byte size ({len(raw)}) != DLL sizeof(VNextWeights) ({expected_size})!"
        )
    if dst_buf is not None:
        dst_buf[: len(raw)] = raw
        return bytearray()
    return bytearray(raw)
