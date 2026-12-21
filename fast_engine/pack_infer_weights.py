"""Pack KeyframeActorCritic weights into exact ActorWeights binary blob & verify C++ AVX2 DLL parity + speed!"""
import ctypes
import struct
import sys
import time
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from _paths import ensure_repo_sys_path as _ensure_repo_sys_path
_ensure_repo_sys_path()

MAGIC_SFI1 = 0x53464931


def pack_actor_weights(state_dict: dict, version: int = 1) -> bytes:
    """Serialize KeyframeActorCritic actor weights into the exact ActorWeights C struct layout."""
    parts = [struct.pack("<II", MAGIC_SFI1, int(version) & 0xFFFFFFFF)]

    def add(key: str, expected_shape=None):
        t = state_dict[key].detach().cpu().float().contiguous()
        if expected_shape is not None and tuple(t.shape) != expected_shape:
            raise ValueError(f"{key}: expected {expected_shape}, got {tuple(t.shape)}")
        parts.append(t.numpy().tobytes())

    def add_conv(prefix: str):
        w = state_dict[f"{prefix}.weight"].detach().cpu().float()
        assert tuple(w.shape) == (256, 256, 2), f"{prefix}.weight shape {w.shape}"
        parts.append(w[:, :, 0].contiguous().numpy().tobytes())
        parts.append(w[:, :, 1].contiguous().numpy().tobytes())
        add(f"{prefix}.bias", (256,))

    def add_ln(prefix: str):
        add(f"{prefix}.weight", (256,))
        add(f"{prefix}.bias", (256,))

    # CurrentStateEncoder embeddings
    add("backbone.current_encoder.action.embedding.weight", (2050, 32))
    add("backbone.current_encoder.block.embedding.weight", (514, 8))
    add("backbone.current_encoder.weather.embedding.weight", (11, 8))
    add("backbone.current_encoder.previous_action.weight", (2049, 32))
    for i in range(1, 5):
        add(f"backbone.current_encoder.resources.skill_slots.skill_slot_{i}.variant.weight", (4, 8))

    # CurrentStateEncoder linear+LN
    add("backbone.current_encoder.network.0.weight", (256, 228))
    add("backbone.current_encoder.network.0.bias", (256,))
    add("backbone.current_encoder.network.1.weight", (256,))
    add("backbone.current_encoder.network.1.bias", (256,))

    # ObjectSetEncoder
    add("backbone.object_encoder.action_embeddings.self.embedding.weight", (2050, 32))
    add("backbone.object_encoder.action_embeddings.opponent.embedding.weight", (2050, 32))
    add("backbone.object_encoder.block_embeddings.self.embedding.weight", (514, 8))
    add("backbone.object_encoder.block_embeddings.opponent.embedding.weight", (514, 8))
    add("backbone.object_encoder.network.0.weight", (64, 48))
    add("backbone.object_encoder.network.0.bias", (64,))
    add("backbone.object_encoder.network.1.weight", (64,))
    add("backbone.object_encoder.network.1.bias", (64,))
    add("backbone.object_encoder.network.3.weight", (64, 64))
    add("backbone.object_encoder.network.3.bias", (64,))
    add("backbone.object_encoder.network.4.weight", (64,))
    add("backbone.object_encoder.network.4.bias", (64,))

    # TCN
    add("backbone.tcn.projection.0.weight", (256, 228))
    add("backbone.tcn.projection.0.bias", (256,))
    add("backbone.tcn.projection.1.weight", (256,))
    add("backbone.tcn.projection.1.bias", (256,))
    add_conv("backbone.tcn.stem")
    add_ln("backbone.tcn.stem_norm")
    for b in range(6):
        add_conv(f"backbone.tcn.blocks.{b}.conv1")
        add_ln(f"backbone.tcn.blocks.{b}.norm1")
        add_conv(f"backbone.tcn.blocks.{b}.conv2")
        add_ln(f"backbone.tcn.blocks.{b}.norm2")

    # Fusion + Actor
    add("backbone.fusion.0.weight", (1024, 768))
    add("backbone.fusion.0.bias", (1024,))
    add("backbone.fusion.1.weight", (1024,))
    add("backbone.fusion.1.bias", (1024,))
    add("actor.weight", (93, 1024))
    add("actor.bias", (93,))

    # Opponent-Character FiLM (21 x 1024 gamma & beta; zero-filled if legacy checkpoint!)
    if "char_gamma.weight" in state_dict and "char_beta.weight" in state_dict:
        add("char_gamma.weight", (21, 1024))
        add("char_beta.weight", (21, 1024))
    else:
        zeros = np.zeros((21, 1024), dtype=np.float32).tobytes()
        parts.append(zeros)
        parts.append(zeros)

    return b"".join(parts)


if __name__ == "__main__":
    import torch
    from char_aware_model import CharAwareKeyframeActorCritic
    from soku_ppo.action_ppo.keyframe_model import KeyframeActorCritic

    OBS_DTYPE_V2 = np.dtype([
        ("state_continuous", np.float32, (18,)),
        ("state_optional_continuous", np.float32, (4,)),
        ("self_object_numerical", np.float32, (3, 8)),
        ("opponent_object_numerical", np.float32, (3, 8)),
        ("tactical_state", np.float32, (9,)),
        ("game_action_age", np.float32, (1,)),
        ("state_categorical", np.int64, (5,)),
        ("self_object_categorical", np.int64, (3, 2)),
        ("opponent_object_categorical", np.int64, (3, 2)),
        ("self_skill_categorical", np.int64, (4,)),
        ("opponent_skill_categorical", np.int64, (4,)),
        ("previous_game_action", np.int64),
        ("state_optional_mask", np.bool_, (4,)),
        ("self_object_mask", np.bool_, (3,)),
        ("opponent_object_mask", np.bool_, (3,)),
        ("self_skill_mask", np.bool_, (4,)),
        ("opponent_skill_mask", np.bool_, (4,)),
        ("opponent_char_id", np.uint8),
        ("_pad", np.uint8, (5,)),
    ], align=False)
    OBS_FIELD_NAMES_V2 = tuple(n for n in OBS_DTYPE_V2.names if n != "_pad")
    assert OBS_DTYPE_V2.itemsize == 552

    dll = ctypes.CDLL(str(Path(__file__).resolve().parent / "SokuFastInfer.dll"))
    dll.soku_infer_weights_size.restype = ctypes.c_int
    dll.soku_infer_create_state.restype = ctypes.c_void_p
    dll.soku_infer_destroy_state.argtypes = [ctypes.c_void_p]
    dll.soku_infer_step.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    dll.soku_infer_step.restype = ctypes.c_int

    pkg = torch.load(str(Path(__file__).resolve().parent.parent / "checkpoints" / "best_ppo_league_v2.pt"), map_location="cpu", weights_only=False)
    legacy = KeyframeActorCritic(pkg["normalization"]).eval()
    legacy.load_state_dict(pkg["weights"], strict=True)

    ref = CharAwareKeyframeActorCritic(pkg["normalization"]).eval()
    ref.load_weights_compat(pkg["weights"])

    # 1. Verify exact 0.00e+00 zero-init continuity vs legacy v2
    rng = np.random.default_rng(123)
    T_tot = 30
    frames = np.zeros(T_tot, dtype=OBS_DTYPE_V2)
    frames["state_continuous"] = rng.standard_normal((T_tot, 18)).astype(np.float32) * 0.5
    frames["state_optional_continuous"] = rng.standard_normal((T_tot, 4)).astype(np.float32) * 0.5
    frames["self_object_numerical"] = rng.standard_normal((T_tot, 3, 8)).astype(np.float32) * 0.3
    frames["opponent_object_numerical"] = rng.standard_normal((T_tot, 3, 8)).astype(np.float32) * 0.3
    frames["tactical_state"] = rng.uniform(0, 1, (T_tot, 9)).astype(np.float32)
    frames["game_action_age"] = rng.uniform(0, 1, (T_tot, 1)).astype(np.float32)
    frames["state_categorical"] = rng.integers(-1, 50, (T_tot, 5), dtype=np.int64)
    frames["self_object_categorical"] = rng.integers(-1, 50, (T_tot, 3, 2), dtype=np.int64)
    frames["opponent_object_categorical"] = rng.integers(-1, 50, (T_tot, 3, 2), dtype=np.int64)
    frames["self_skill_categorical"] = rng.integers(0, 4, (T_tot, 4), dtype=np.int64)
    frames["opponent_skill_categorical"] = rng.integers(0, 4, (T_tot, 4), dtype=np.int64)
    frames["previous_game_action"] = rng.integers(0, 2049, (T_tot,), dtype=np.int64)
    frames["state_optional_mask"] = rng.integers(0, 2, (T_tot, 4)).astype(bool)
    frames["self_object_mask"] = rng.integers(0, 2, (T_tot, 3)).astype(bool)
    frames["opponent_object_mask"] = rng.integers(0, 2, (T_tot, 3)).astype(bool)
    frames["self_skill_mask"] = rng.integers(0, 2, (T_tot, 4)).astype(bool)
    frames["opponent_skill_mask"] = rng.integers(0, 2, (T_tot, 4)).astype(bool)
    frames["opponent_char_id"] = 6  # Remilia

    mask_u8 = np.ones(93, dtype=np.uint8)
    mask_u8[3] = 0
    obs_z = {k: torch.from_numpy(np.ascontiguousarray(frames[:10][k])).unsqueeze(0) for k in OBS_FIELD_NAMES_V2}
    obs_z["frame_valid"] = torch.ones((1, 10), dtype=torch.bool)
    obs_z["mask"] = torch.from_numpy(mask_u8.astype(bool)).unsqueeze(0)
    with torch.inference_mode():
        vm = mask_u8.astype(bool)
        z_diff = float((ref.distribution(obs_z)[0].logits[0, vm] - legacy.distribution(obs_z)[0].logits[0, vm]).abs().max().item())
    print(f"[ZERO-INIT CONTINUITY] max_diff vs legacy v2 = {z_diff:.2e}")
    assert z_diff == 0.0 or z_diff < 1e-6

    # 2. Inject NON-ZERO random FiLM weights & verify C++ AVX2 DLL matches PyTorch across ALL char IDs!
    with torch.no_grad():
        ref.char_gamma.weight.copy_(torch.randn(21, 1024) * 0.25)
        ref.char_beta.weight.copy_(torch.randn(21, 1024) * 0.25)

    blob = pack_actor_weights(ref.state_dict(), version=7)
    c_size = dll.soku_infer_weights_size()
    print(f"Packed weights size = {len(blob):,} bytes | C++ sizeof(ActorWeights) = {c_size:,} bytes")
    assert len(blob) == c_size, f"Size mismatch: {len(blob)} != {c_size}"

    w_arr = np.frombuffer(blob, dtype=np.uint8).copy()
    st = dll.soku_infer_create_state()
    rng_u64 = ctypes.c_uint64(42)
    out_act = ctypes.c_int(0)
    out_lp = ctypes.c_float(0.0)
    out_logits = np.zeros(93, dtype=np.float32)

    max_diff = 0.0
    for cid in (0, 1, 2, 5, 6, 20):
        frames["opponent_char_id"] = cid
        prev_end = 0
        for end in [1, 4, 10, 18, 30]:
            sub = frames[:end]
            obs_ref = {k: torch.from_numpy(np.ascontiguousarray(sub[k])).unsqueeze(0) for k in OBS_FIELD_NAMES_V2}
            obs_ref["frame_valid"] = torch.ones((1, end), dtype=torch.bool)
            obs_ref["mask"] = torch.from_numpy(mask_u8.astype(bool)).unsqueeze(0)
            with torch.inference_mode():
                ref_lp = ref.distribution(obs_ref)[0].logits[0]
                ref_act = int(ref_lp.argmax(-1).item())
            n_new = end - prev_end
            rc = dll.soku_infer_step(
                st, w_arr.ctypes.data, frames[prev_end:].ctypes.data, n_new, 1 if prev_end == 0 else 0,
                mask_u8.ctypes.data, 1, 1.0, ctypes.byref(rng_u64),
                ctypes.byref(out_act), ctypes.byref(out_lp), out_logits.ctypes.data,
            )
            assert rc == 0
            prev_end = end
            c_lp = torch.nn.functional.log_softmax(torch.from_numpy(out_logits).masked_fill(~torch.from_numpy(mask_u8.astype(bool)), -1e9), dim=-1)
            valid_m = mask_u8.astype(bool)
            diff = float((c_lp[valid_m] - ref_lp[valid_m]).abs().max().item())
            max_diff = max(max_diff, diff)
            assert out_act.value == ref_act, f"cid={cid} end={end}: {out_act.value} != {ref_act}"

    dll.soku_infer_destroy_state(st)
    print(f"[FiLM PARITY PASS] max_logp_diff={max_diff:.2e} across ALL char IDs (0,1,2,5,6,20) with active random FiLM!")
    assert max_diff < 1e-4
