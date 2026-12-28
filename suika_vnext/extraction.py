"""
Backward-compatible pure-NumPy facade re-exporting `suika_vnext.data`.

All implementation lives in single-responsibility modules under `suika_vnext/data/`:
  - `types.py`: shard constants, `ensure_soku_ref_path`, `InMemoryMatchBlock`, `block_perspective_weight`
  - `capture.py`: headless worker trees, Job Object guard, `PersistentReplayDaemon`, AVX2 wire unpacker
  - `labeling.py`: unified 3-branch `split_hold_runs_vnext` & fair-view `compute_match_labels_vnext`
  - `shard_io.py`: lossless VFX pruning, sparse box packing, `save_vnext_shard_zst` / `load_vnext_shard_zst`
  - `dataset.py`: `assemble_vnext`, `sample_sequence_batch_from_blocks`, `build_match_tbptt_stream`
"""
from __future__ import annotations

from .data import *  # noqa: F401,F403
from .data import (  # explicit private-helper re-exports for legacy callers & tests
    _bullet_contact_classes,
    _get_fast_unpack_dll,
    _install_vnext_bridge_plugin,
    _IntentLabelsVNext,
    _label_intents_vnext,
    _opp_action_class,
    _pack_sparse_fighter_boxes,
    _pure_numpy_objfeat_arrays,
    _unpack_sparse_fighter_boxes,
    _wait_port_free,
    _wrap_i8,
    _wrap_i16,
    _wrap_u16,
)
from .data import __all__ as __all__
