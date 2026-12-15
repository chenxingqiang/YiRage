# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""Real PyTorch engine model for RuntimeFusion integration tests.

This replaces ``engine_stub`` for *measured* runs: tensors live on CPU/CUDA and
ops go through ``torch`` matmul / F.silu, not NumPy reference loops.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .engine_stub import QWEN2_MLP_HF_ATTACH
from .torch_exec import default_device, mlp_torch, require_torch, to_torch


class RowProjection:
    """Single-process FP32 down projection with rank-major CPU or root CUDA buffers."""

    def __init__(self, devices, *, root=0, library=None, capacity=4, budget_bytes=512 << 20,
                 cache_weights=False):
        import ctypes as c
        import threading

        self._ids = tuple(devices)
        if (len(self._ids) < 2 or any(type(i) is not int or not 0 <= i < 2**31
                                     for i in self._ids)
                or len(set(self._ids)) != len(self._ids)):
            raise ValueError("Expected distinct nonnegative CUDA device IDs")
        if type(root) is not int or not 0 <= root < len(self._ids):
            raise ValueError("Invalid broadcast root rank")
        if any(type(v) is not int or not 0 < v <= c.c_size_t(-1).value
               for v in (capacity, budget_bytes)):
            raise ValueError("Invalid row cache limits")
        self._root = root
        self._lock = threading.Lock()
        self._closed = False
        self.calls = 0
        self.weight_broadcasts = 0
        self._cache_weights = cache_weights
        self._next_slot = 0
        self._weights = {}
        self._lib = None
        if library is not None:
            lib = c.CDLL(str(library))
            ptr, size, integer = c.c_void_p, c.c_size_t, c.c_int
            lib.yirage_rows_create_v1.argtypes = [size, size]
            lib.yirage_rows_create_v1.restype = ptr
            lib.yirage_rows_destroy_v1.argtypes = [ptr]
            lib.yirage_rows_destroy_v1.restype = None
            lib.yirage_rows_project_v1.argtypes = [
                ptr, c.POINTER(integer), integer, integer, integer, integer, integer,
                ptr, size, ptr, size, ptr, size, ptr, size,
            ]
            lib.yirage_rows_project_v1.restype = integer
            lib.yirage_rows_device_v1.argtypes = (
                lib.yirage_rows_project_v1.argtypes[:-2]
                + [c.c_uint64, c.c_uint64, ptr, size]
            )
            lib.yirage_rows_device_v1.restype = integer
            self._handle = lib.yirage_rows_create_v1(capacity, budget_bytes)
            if not self._handle:
                raise RuntimeError("Cannot create CUDA row cache")
            self._release = weakref.finalize(self, lib.yirage_rows_destroy_v1, self._handle)
            self._lib = lib

    def validate_device(self, device):
        import torch

        d = torch.device(device)
        if d.type == "cpu":
            return
        if self._lib is None or d.type != "cuda" or d.index != self._ids[self._root]:
            raise ValueError("Expected CPU or the explicit native CUDA root device")

    def invalidate_weights(self):
        """Assign fresh slots on next use, including after untracked writes."""
        with self._lock:
            self._weights.clear()

    def _weight_key(self, w):
        # Slot zero always uploads. Never key a session by a recycled pointer.
        if not self._cache_weights or w.is_inference():
            return 0, 0
        identity = id(w)
        meta = (w.data_ptr(), tuple(w.shape), w.stride(), w.is_neg())
        previous = self._weights.get(identity)
        if previous is None or previous[0]() is not w or previous[1] != meta:
            self._weights = {k: v for k, v in self._weights.items() if v[0]() is not None}
            self._next_slot += 1
            self._weights[identity] = (weakref.ref(w), meta, self._next_slot)
        return self._weights[identity][2], w._version

    @property
    def backend(self):
        return "nccl_rows" if self._lib is not None else "torch_reference"

    def close(self):
        with self._lock:
            if self._lib is not None:
                self._release()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def shard(self, x):
        import torch.nn.functional as F

        ranks = len(self._ids)
        pad = -x.shape[0] % ranks
        padded = F.pad(x, (0, 0, 0, pad)) if pad else x
        return padded.reshape(ranks, -1, x.shape[1]).contiguous()

    def __call__(self, x, weight):
        import ctypes as c
        import torch

        with self._lock:
            if self._closed:
                raise RuntimeError("Row projection is closed")
            self.validate_device(x.device)
            for t in (x, weight):
                if (t.ndim != 2 or t.dtype != torch.float32 or t.device != x.device
                        or t.layout != torch.strided or t.requires_grad
                        or min(t.shape) <= 0 or max(t.shape) >= 2**31):
                    raise ValueError("Expected colocated nonempty FP32 inference matrices")
            if x.shape[1] != weight.shape[0]:
                raise ValueError("Incompatible projection dimensions")
            ranks = len(self._ids)
            if x.shape[0] < ranks:
                return x @ weight
            shards = self.shard(x.resolve_neg())
            w = weight.resolve_neg().contiguous()
            _, rows, k = shards.shape
            n = w.shape[1]
            if self._lib is None:
                out = torch.cat([part @ w for part in shards.unbind()])
            else:
                out = x.new_empty((rows * ranks, n))
                ids = (c.c_int * ranks)(*self._ids)
                error = c.create_string_buffer(512)
                args = (
                    self._handle, ids, ranks, self._root, rows, k, n,
                    shards.data_ptr(), shards.numel(), w.data_ptr(), w.numel(),
                    out.data_ptr(), out.numel(),
                )
                if x.is_cuda:
                    slot, version = self._weight_key(weight)
                    # Borrow storage synchronously. Native streams finish before return.
                    torch.cuda.current_stream(x.device).synchronize()
                    status = self._lib.yirage_rows_device_v1(
                        *args, slot, version, error, len(error)
                    )
                else:
                    status = self._lib.yirage_rows_project_v1(*args, error, len(error))
                    status = -1 if status else 1
                if status < 0:
                    raise RuntimeError(error.value.decode(errors="replace"))
                self.weight_broadcasts += status
            self.calls += 1
            return out[:x.shape[0]]


@dataclass
class TorchAttentionMeta:
    seq_lens: Optional[tuple] = None
    block_tables: Any = None


class TorchDecoderLayer:
    """One decoder layer with real ``torch`` weights (Attention toy + MLP)."""

    def __init__(
        self,
        layer_id: int,
        *,
        hidden_size: int,
        intermediate_size: int,
        seed: int = 0,
        device: Optional[str] = None,
        row_projection: Optional[RowProjection] = None,
    ):
        require_torch()
        import torch

        self.layer_id = int(layer_id)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.device = device or default_device()
        self.row_projection = row_projection
        if row_projection is not None:
            row_projection.validate_device(self.device)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + layer_id * 17)
        scale = 0.02

        def _w(shape):
            return torch.randn(shape, generator=gen, device="cpu", dtype=torch.float32) * scale

        self.attn_w = _w((hidden_size, hidden_size)).to(self.device)
        self.rms_weight = torch.ones((hidden_size,), device=self.device, dtype=torch.float32)
        self.w_gate = _w((hidden_size, intermediate_size)).to(self.device)
        self.w_up = _w((hidden_size, intermediate_size)).to(self.device)
        self.w_down = _w((intermediate_size, hidden_size)).to(self.device)
        self.hf_attach = {
            k: f"layers.{layer_id}.{v}" for k, v in QWEN2_MLP_HF_ATTACH.items()
        }

    def attention_forward(self, hidden, attn_meta: Optional[TorchAttentionMeta] = None):
        del attn_meta
        return hidden + hidden @ self.attn_w

    def mlp_forward(self, hidden):
        return mlp_torch(
            hidden,
            rms_weight=self.rms_weight,
            w_gate=self.w_gate,
            w_up=self.w_up,
            w_down=self.w_down,
            row_projection=self.row_projection,
        )

    def forward_engine_full(self, hidden, attn_meta: Optional[TorchAttentionMeta] = None):
        h = self.attention_forward(hidden, attn_meta)
        return self.mlp_forward(h)


class TorchEngineModel:
    """Stack of :class:`TorchDecoderLayer` — torch forward for parity/bench."""

    def __init__(
        self,
        num_layers: int,
        *,
        hidden_size: int = 32,
        intermediate_size: int = 64,
        seed: int = 0,
        device: Optional[str] = None,
        row_projection: Optional[RowProjection] = None,
    ):
        self.device = device or default_device()
        self.row_projection = row_projection
        if row_projection is not None:
            row_projection.validate_device(self.device)
        self.layers: List[TorchDecoderLayer] = [
            TorchDecoderLayer(
                i,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                seed=seed,
                device=self.device,
                row_projection=row_projection,
            )
            for i in range(num_layers)
        ]
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

    def forward_engine_full(self, hidden, attn_meta: Optional[TorchAttentionMeta] = None):
        h = to_torch(hidden, device=self.device)
        for layer in self.layers:
            h = layer.forward_engine_full(h, attn_meta)
        return h

    def inspect(self) -> Dict[str, Any]:
        return {
            "engine": "TorchEngineModel",
            "row_backend": self.row_projection.backend if self.row_projection else None,
            "device": self.device,
            "num_layers": len(self.layers),
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
        }
