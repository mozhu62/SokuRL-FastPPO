"""
Layer 3: Background CPU Double-Buffered Host Stager + Hardware-Aligned GPU Transfer Prefetcher.

独立分配各输入张量以保持 GPU 地址对齐。使用可分页的主存缓冲区，
在后台准备下一批数据，避免 Windows ROCm 退出时释放大块锁页内存。
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch

from ..data.tbptt_loader import StatefulTBPTTPrefetcher, TBPTTBufferLayout


def _torch_views_of_uint8_buffer(
    flat_u8: torch.Tensor,
    layout: TBPTTBufferLayout,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Create typed `[B, T, ...]` PyTorch tensor views over a contiguous `uint8` flat tensor."""
    dtype_map = {
        np.dtype("float32"): torch.float32,
        np.dtype("int64"): torch.int64,
        np.dtype("bool"): torch.bool,
    }
    x_out: dict[str, torch.Tensor] = {}
    t_out: dict[str, torch.Tensor] = {}
    for name, s, e, shape, np_dt in layout.x_slices:
        x_out[name] = flat_u8[s:e].view(dtype_map[np_dt]).view(shape)
    for name, s, e, shape, np_dt in layout.t_slices:
        t_out[name] = flat_u8[s:e].view(dtype_map[np_dt]).view(shape)
    return x_out, t_out


_SPARSE_OBJ_KEYS = frozenset(
    ("obj_e", "obj_e_act", "obj_e_mask", "obj_b", "obj_b_act", "obj_b_mask")
)

_NP_TO_TORCH_DTYPE = {
    np.dtype("float32"): torch.float32,
    np.dtype("int64"): torch.int64,
    np.dtype("bool"): torch.bool,
}


def _alloc_aligned_tensor_dict_pair(
    layout: TBPTTBufferLayout,
    *,
    device: torch.device,
    skip_x_keys: frozenset[str] = frozenset(),
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Allocate independent 256-byte hardware-aligned tensors for all 15 inputs & 21 targets."""
    x_d = {
        name: torch.empty(shape, dtype=_NP_TO_TORCH_DTYPE[np_dt], device=device)
        for name, _, _, shape, np_dt in layout.x_slices
        if name not in skip_x_keys
    }
    t_d = {
        name: torch.empty(shape, dtype=_NP_TO_TORCH_DTYPE[np_dt], device=device)
        for name, _, _, shape, np_dt in layout.t_slices
    }
    return x_d, t_d


def _alloc_compact_obj_staging(
    layout: TBPTTBufferLayout,
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Allocate 256-byte hardware-aligned active-row staging buffers `[B*T, K, ...]` for sparse object pools."""
    n_flat = int(layout.batch_size) * int(layout.seq_len)
    shapes = {name: shape for name, _, _, shape, _ in layout.x_slices}
    _, _, k_e, d_e = shapes["obj_e"]
    _, _, k_b, d_b = shapes["obj_b"]
    return {
        "idx_e": torch.empty((n_flat,), dtype=torch.int64, device=device),
        "obj_e": torch.empty((n_flat, k_e, d_e), dtype=torch.float32, device=device),
        "obj_e_act": torch.empty((n_flat, k_e), dtype=torch.int64, device=device),
        "obj_e_mask": torch.empty((n_flat, k_e), dtype=torch.bool, device=device),
        "idx_b": torch.empty((n_flat,), dtype=torch.int64, device=device),
        "obj_b": torch.empty((n_flat, k_b, d_b), dtype=torch.float32, device=device),
        "obj_b_act": torch.empty((n_flat, k_b), dtype=torch.int64, device=device),
        "obj_b_mask": torch.empty((n_flat, k_b), dtype=torch.bool, device=device),
    }


class AsyncGPUDoubleBufferPrefetcher:
    """
    Overlaps Zstd + Feature Assembly + Global SharedMemory -> Active-Row Compact Host Staging
    100% in parallel with GPU forward/backward compute, issuing all 256-byte hardware-aligned H2D
    copies back-to-back (`0` mid-copy WDDM kernel flushes) before reconstructing sparse object pools in VRAM.
    """

    def __init__(
        self,
        shm_prefetcher: StatefulTBPTTPrefetcher,
        *,
        device: torch.device,
        num_buffers: int = 2,
    ) -> None:
        self.shm_prefetcher = shm_prefetcher
        self.device = device
        self.layout = shm_prefetcher.full_layout
        self.num_host_buffers = max(2, int(num_buffers))
        self.is_cuda = device.type == "cuda"
        self._closed = False
        self._stop_evt = threading.Event()

        self._n_flat = int(self.layout.batch_size) * int(self.layout.seq_len)
        x_shapes = {name: shape for name, _, _, shape, _ in self.layout.x_slices}
        _, _, self._k_e, self._d_e = x_shapes["obj_e"]
        _, _, self._k_b, self._d_b = x_shapes["obj_b"]
        self._dense_x_keys = tuple(
            name for name, _, _, _, _ in self.layout.x_slices if name not in _SPARSE_OBJ_KEYS
        )

        skip_host_sparse = _SPARSE_OBJ_KEYS if self.is_cuda else frozenset()
        self._host_bufs: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = [
            _alloc_aligned_tensor_dict_pair(
                self.layout, device=torch.device("cpu"), skip_x_keys=skip_host_sparse
            )
            for _ in range(self.num_host_buffers)
        ]
        self._host_compact: list[dict[str, torch.Tensor]] = (
            [
                _alloc_compact_obj_staging(self.layout, device=torch.device("cpu"))
                for _ in range(self.num_host_buffers)
            ]
            if self.is_cuda
            else []
        )
        self._compact_counts: list[tuple[int, int]] = [(0, 0)] * self.num_host_buffers

        self._gpu_pair: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = (
            _alloc_aligned_tensor_dict_pair(self.layout, device=self.device) if self.is_cuda else None
        )
        self._gpu_compact: dict[str, torch.Tensor] | None = (
            _alloc_compact_obj_staging(self.layout, device=self.device) if self.is_cuda else None
        )

        self._stat_lock = threading.Lock()
        self._shm_wait_sec = 0.0
        self._host_copy_sec = 0.0
        self._staged_batches = 0

        self._free_q: queue.Queue[int | None] = queue.Queue(maxsize=self.num_host_buffers)
        self._ready_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=self.num_host_buffers)
        for slot_i in range(self.num_host_buffers):
            self._free_q.put(slot_i)

        self._thread = threading.Thread(target=self._host_stage_loop, name="vnext-host-stage", daemon=True)
        self._thread.start()

    def _host_stage_loop(self) -> None:
        """Pure CPU thread: stages dense tensors + active non-empty object rows concurrently behind GPU compute."""
        try:
            n_flat = self._n_flat
            k_e, d_e = self._k_e, self._d_e
            k_b, d_b = self._k_b, self._d_b
            while not self._stop_evt.is_set():
                try:
                    h_slot = self._free_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if h_slot is None:
                    break

                t0 = time.perf_counter()
                ring_slot, x_np, t_np = self.shm_prefetcher.acquire_ring_views()
                t1 = time.perf_counter()
                try:
                    hx, ht = self._host_bufs[h_slot]
                    if not self.is_cuda:
                        for k, arr in x_np.items():
                            np.copyto(hx[k].numpy(), arr)
                    else:
                        for k in self._dense_x_keys:
                            np.copyto(hx[k].numpy(), x_np[k])
                        hc = self._host_compact[h_slot]

                        em_flat = x_np["obj_e_mask"].reshape(n_flat, k_e)
                        oe_flat = x_np["obj_e"].reshape(n_flat, k_e, d_e)
                        ea_flat = x_np["obj_e_act"].reshape(n_flat, k_e)
                        idx_e = np.flatnonzero(em_flat.any(axis=1))
                        m_e = int(idx_e.shape[0])
                        if m_e > 0:
                            hc["idx_e"].numpy()[:m_e] = idx_e
                            np.take(oe_flat, idx_e, axis=0, out=hc["obj_e"].numpy()[:m_e])
                            np.take(ea_flat, idx_e, axis=0, out=hc["obj_e_act"].numpy()[:m_e])
                            np.take(em_flat, idx_e, axis=0, out=hc["obj_e_mask"].numpy()[:m_e])

                        bm_flat = x_np["obj_b_mask"].reshape(n_flat, k_b)
                        ob_flat = x_np["obj_b"].reshape(n_flat, k_b, d_b)
                        ba_flat = x_np["obj_b_act"].reshape(n_flat, k_b)
                        idx_b = np.flatnonzero(bm_flat.any(axis=1))
                        m_b = int(idx_b.shape[0])
                        if m_b > 0:
                            hc["idx_b"].numpy()[:m_b] = idx_b
                            np.take(ob_flat, idx_b, axis=0, out=hc["obj_b"].numpy()[:m_b])
                            np.take(ba_flat, idx_b, axis=0, out=hc["obj_b_act"].numpy()[:m_b])
                            np.take(bm_flat, idx_b, axis=0, out=hc["obj_b_mask"].numpy()[:m_b])

                        self._compact_counts[h_slot] = (m_e, m_b)

                    for k, arr in t_np.items():
                        np.copyto(ht[k].numpy(), arr)
                finally:
                    self.shm_prefetcher.release_ring_slot(ring_slot)
                t2 = time.perf_counter()

                with self._stat_lock:
                    self._shm_wait_sec += t1 - t0
                    self._host_copy_sec += t2 - t1
                    self._staged_batches += 1

                while not self._stop_evt.is_set():
                    try:
                        self._ready_q.put(("OK", h_slot), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as ex:
            try:
                self._ready_q.put(("ERROR", f"{type(ex).__name__}: {ex}"), timeout=1.0)
            except Exception:
                pass

    def acquire_batch(self) -> Tuple[int, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Pop an already-staged host batch, execute all pageable H2D copies back-to-back first (`0` mid-copy
        WDDM kernel flushes!), and reconstruct sparse object pools inside VRAM on 256-byte aligned tensors.
        """
        if self._closed:
            raise RuntimeError("AsyncGPUDoubleBufferPrefetcher is closed")
        tag, payload = self._ready_q.get()
        if tag == "ERROR":
            self.close()
            raise RuntimeError(f"AsyncGPUDoubleBufferPrefetcher failed: {payload}")
        h_slot = int(payload)
        hx, ht = self._host_bufs[h_slot]
        if not self.is_cuda:
            return h_slot, hx, ht

        assert self._gpu_pair is not None and self._gpu_compact is not None
        gx, gt = self._gpu_pair
        gc = self._gpu_compact
        hc = self._host_compact[h_slot]
        m_e, m_b = self._compact_counts[h_slot]
        n_flat = self._n_flat

        # 1) Issue ALL pageable H2D copies back-to-back while stream is clean (0 mid-copy GPU kernel flushes!)
        for k in self._dense_x_keys:
            gx[k].copy_(hx[k])
        for k, src in ht.items():
            gt[k].copy_(src)
        if m_e > 0:
            gc["idx_e"][:m_e].copy_(hc["idx_e"][:m_e])
            gc["obj_e"][:m_e].copy_(hc["obj_e"][:m_e])
            gc["obj_e_act"][:m_e].copy_(hc["obj_e_act"][:m_e])
            gc["obj_e_mask"][:m_e].copy_(hc["obj_e_mask"][:m_e])
        if m_b > 0:
            gc["idx_b"][:m_b].copy_(hc["idx_b"][:m_b])
            gc["obj_b"][:m_b].copy_(hc["obj_b"][:m_b])
            gc["obj_b_act"][:m_b].copy_(hc["obj_b_act"][:m_b])
            gc["obj_b_mask"][:m_b].copy_(hc["obj_b_mask"][:m_b])

        # 2) Pure async GPU scatter in VRAM (chained directly into forward_sequence with 0 host sync!)
        gx["obj_e"].zero_()
        gx["obj_e_act"].zero_()
        gx["obj_e_mask"].zero_()
        if m_e > 0:
            g_ie = gc["idx_e"][:m_e]
            gx["obj_e"].view(n_flat, self._k_e, self._d_e).index_copy_(0, g_ie, gc["obj_e"][:m_e])
            gx["obj_e_act"].view(n_flat, self._k_e).index_copy_(0, g_ie, gc["obj_e_act"][:m_e])
            gx["obj_e_mask"].view(n_flat, self._k_e).index_copy_(0, g_ie, gc["obj_e_mask"][:m_e])

        gx["obj_b"].zero_()
        gx["obj_b_act"].zero_()
        gx["obj_b_mask"].zero_()
        if m_b > 0:
            g_ib = gc["idx_b"][:m_b]
            gx["obj_b"].view(n_flat, self._k_b, self._d_b).index_copy_(0, g_ib, gc["obj_b"][:m_b])
            gx["obj_b_act"].view(n_flat, self._k_b).index_copy_(0, g_ib, gc["obj_b_act"][:m_b])
            gx["obj_b_mask"].view(n_flat, self._k_b).index_copy_(0, g_ib, gc["obj_b_mask"][:m_b])

        return h_slot, gx, gt

    def release_batch(self, slot: int) -> None:
        if self._closed:
            return
        self._free_q.put(int(slot))

    def pop_window_telemetry(self) -> Dict[str, float]:
        """Return and reset background staging timings (measured concurrently behind GPU execution!)."""
        with self._stat_lock:
            n = max(1, self._staged_batches)
            out = {
                "bg_worker_wait_ms": round(1000.0 * self._shm_wait_sec / n, 2),
                "bg_pin_copy_ms": round(1000.0 * self._host_copy_sec / n, 2),
            }
            self._shm_wait_sec = 0.0
            self._host_copy_sec = 0.0
            self._staged_batches = 0
            return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_evt.set()
        while True:
            try:
                self._ready_q.get_nowait()
            except queue.Empty:
                break
        try:
            self._free_q.put_nowait(None)
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._host_bufs.clear()
        self._host_compact.clear()
        self._gpu_pair = None
        self._gpu_compact = None

    def __enter__(self) -> AsyncGPUDoubleBufferPrefetcher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
