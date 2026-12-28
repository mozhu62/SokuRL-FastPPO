"""
Pure-NumPy Replay Capture, Universal-Hold Labeling, Zstd Shard I/O, and TBPTT Dataset Subpackage.

Guaranteed 100% free of `import torch` so 16-process CPU replay extraction workers never pay
PyTorch/ROCm initialization or pagefile overhead.
"""
from __future__ import annotations

from .capture import (
    PersistentReplayDaemon,
    _get_fast_unpack_dll,
    _install_vnext_bridge_plugin,
    _wait_port_free,
    capture_replay_stream,
    capture_replay_to_memory_block,
    ensure_private_workers,
    frames_exts_to_memory_block,
    owned_headless_game,
    unpack_raw_wire_stream_to_block,
)
from .dataset import (
    assemble_vnext,
    build_match_tbptt_stream,
    sample_sequence_batch_from_blocks,
)
from .labeling import (
    _bullet_contact_classes,
    _IntentLabelsVNext,
    _label_intents_vnext,
    _opp_action_class,
    _pure_numpy_objfeat_arrays,
    compute_match_labels_vnext,
    split_hold_runs_vnext,
)
from .live_features import LiveFeatureBuilderVNext
from .shard_io import (
    _pack_sparse_fighter_boxes,
    _unpack_sparse_fighter_boxes,
    load_vnext_shard_zst,
    prune_vfx_objects_in_block,
    save_vnext_shard_zst,
)
from .tbptt_loader import (
    PerspectiveEntry,
    ShardCorpusIndex,
    SlotTBPTTGenerator,
    StatefulTBPTTPrefetcher,
    TBPTTBufferLayout,
    alloc_tbptt_buffer,
    set_current_process_below_normal_priority,
    shard_path_for_match,
    tbptt_buffer_views,
)
from .types import (
    ABOVE_NORMAL_PRIORITY,
    BELOW_NORMAL_PRIORITY,
    BULLET_EDGES,
    K_CHOICES_VNEXT,
    K_PROBS_VNEXT,
    READONLY_DATS,
    REPO_ROOT,
    SHARD_MAGIC,
    InMemoryMatchBlock,
    _wrap_i8,
    _wrap_i16,
    _wrap_u16,
    block_perspective_weight,
    ensure_soku_ref_path,
)

__all__ = [
    "SHARD_MAGIC",
    "REPO_ROOT",
    "BELOW_NORMAL_PRIORITY",
    "ABOVE_NORMAL_PRIORITY",
    "READONLY_DATS",
    "BULLET_EDGES",
    "K_CHOICES_VNEXT",
    "K_PROBS_VNEXT",
    "ensure_soku_ref_path",
    "InMemoryMatchBlock",
    "block_perspective_weight",
    "owned_headless_game",
    "ensure_private_workers",
    "capture_replay_stream",
    "unpack_raw_wire_stream_to_block",
    "frames_exts_to_memory_block",
    "capture_replay_to_memory_block",
    "PersistentReplayDaemon",
    "split_hold_runs_vnext",
    "compute_match_labels_vnext",
    "prune_vfx_objects_in_block",
    "save_vnext_shard_zst",
    "load_vnext_shard_zst",
    "assemble_vnext",
    "LiveFeatureBuilderVNext",
    "sample_sequence_batch_from_blocks",
    "build_match_tbptt_stream",
    "PerspectiveEntry",
    "ShardCorpusIndex",
    "SlotTBPTTGenerator",
    "StatefulTBPTTPrefetcher",
    "TBPTTBufferLayout",
    "alloc_tbptt_buffer",
    "tbptt_buffer_views",
    "shard_path_for_match",
    "set_current_process_below_normal_priority",
]
