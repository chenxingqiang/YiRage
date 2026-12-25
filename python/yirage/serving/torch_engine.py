# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""Real PyTorch engine model for RuntimeFusion integration tests.

This replaces ``engine_stub`` for *measured* runs: tensors live on CPU/CUDA and
ops go through ``torch`` matmul / F.silu, not NumPy reference loops.
"""

from __future__ import annotations

import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .engine_stub import QWEN2_MLP_HF_ATTACH
from .torch_exec import default_device, mlp_torch, require_torch, to_torch


@dataclass(frozen=True)
class MLPShard:
    """One contiguous intermediate interval, in YiRage [input, output] order."""

    gate: Any
    up: Any
    down: Any

    def __post_init__(self):
        import torch

        g, u, d = self.gate, self.up, self.down
        if (g.ndim != 2 or min(g.shape) <= 0 or g.shape != u.shape
                or d.shape != g.shape[::-1] or g.dtype not in
                (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                or any(w.device != g.device or w.dtype != g.dtype
                       or w.layout != torch.strided for w in (g, u, d))):
            raise ValueError("Expected matching dense floating gate/up and down weights")

    @classmethod
    def split(cls, gate, up, down, rank, world):
        cls(gate, up, down)
        width = gate.size(1)
        if not 0 <= rank < world <= width:
            raise ValueError("Invalid rank or empty intermediate shard")
        start, end = width * rank // world, width * (rank + 1) // world
        # Clone even contiguous views so a shard never pins the full checkpoint.
        return cls(*(w.detach().clone() for w in
                     (gate[:, start:end], up[:, start:end], down[start:end])))

    def partial(self, x):
        import torch.nn.functional as F

        # Column parallel gate/up feed a row parallel down without a gather.
        return (F.silu(x @ self.gate) * (x @ self.up)) @ self.down


class TensorParallelMLP:
    """Bias-free SwiGLU on replicated tokens. The caller owns norm and residual."""

    def __init__(self, shard, group, *, tile_rows=0, cost=None):
        import torch.distributed as dist
        from .plan import compile_tp_mlp

        if group is None or not dist.is_initialized() or dist.get_world_size(group) < 1:
            raise ValueError("Expected a live explicit TP process group")
        compile_tp_mlp(1, tile_rows, cost=cost, row_bytes=shard.gate.element_size() * shard.gate.size(0))
        self.cost = cost
        self._module = None
        self.shard = shard
        self.group = group
        self.tile_rows = tile_rows
        self.last_plan = None

    @classmethod
    def from_dense(cls, gate, up, down, group, *, tile_rows=0, cost=None):
        import torch.distributed as dist

        if group is None or not dist.is_initialized():
            raise ValueError("Initialize the TP group before splitting weights")
        shard = MLPShard.split(gate, up, down, dist.get_rank(group), dist.get_world_size(group))
        return cls(shard, group, tile_rows=tile_rows, cost=cost)

    @classmethod
    def from_engine(cls, mlp, engine, *, tile_rows=0, cost=None):
        """Borrow the existing TP group and already-local Qwen2 weights."""
        import torch.distributed as dist

        if engine == "vllm":
            from vllm.distributed.parallel_state import get_tp_group
        elif engine == "sglang":
            from sglang.srt.distributed.parallel_state import get_tp_group
        else:
            raise ValueError("Expected vllm or sglang")
        tp = get_tp_group()
        group = tp.device_group
        if (group is None or dist.get_world_size(group) != tp.world_size
                or dist.get_rank(group) != tp.rank_in_group):
            raise ValueError("Mismatched engine TP topology")
        gu, down = mlp.gate_up_proj, mlp.down_proj
        for linear in (gu, down):
            if getattr(linear, "quant_config", None) is not None:
                raise ValueError("Quantized TP weights require the engine kernel")
            if engine == "vllm" and (linear.tp_rank != tp.rank_in_group
                                     or linear.tp_size != tp.world_size):
                raise ValueError("Linear uses a different TP partition")
            if engine == "sglang" and linear.tp_group is not tp:
                raise ValueError("Linear uses a different TP group")
        if (gu.bias is not None or down.bias is not None
                or not getattr(down, "reduce_results", True)
                or gu.weight.ndim != 2 or gu.weight.size(0) % 2):
            raise ValueError("Expected bias-free local fused gate/up and reduced down")
        gate, up = gu.weight.detach().chunk(2, dim=0)
        adapter = cls(MLPShard(gate.T, up.T, down.weight.detach().T), group,
                      tile_rows=tile_rows, cost=cost)
        adapter._module = weakref.ref(mlp)
        return adapter

    @contextmanager
    def installed(self, module):
        """Temporarily route one idle worker's Qwen2 MLP through this plan."""
        if self._module is None or self._module() is not module or "forward" in vars(module):
            raise ValueError("Expected the original unpatched engine MLP")
        if (module.gate_up_proj.weight.data_ptr() != self.shard.gate.data_ptr()
                or module.down_proj.weight.data_ptr() != self.shard.down.data_ptr()):
            raise ValueError("Rebind TP after weight replacement")

        def forward(x, forward_batch=None):
            # Qwen2 SwiGLU uses replicated hidden states and no KV metadata.
            return self(x)

        module.forward = forward
        try:
            yield self
        finally:
            del module.forward

    def __call__(self, x):
        return self._execute(x, sequence=False)

    def measure_sequence(self, local_tokens, sizes, *, repeats=5):
        """Collect offline timings on the live group. All ranks must participate."""
        from statistics import median
        from time import perf_counter_ns
        import torch
        import torch.distributed as dist

        world = dist.get_world_size(self.group)
        if world < 2:
            raise ValueError("Sequence calibration requires at least two ranks")
        sizes = tuple(sizes)
        w = self.shard.gate
        if (local_tokens.ndim != 2 or local_tokens.size(1) != w.size(0)
                or local_tokens.dtype != w.dtype or local_tokens.device != w.device
                or local_tokens.requires_grad or w.device.type not in ("cpu", "cuda")):
            raise ValueError("Expected local CPU or CUDA inference tokens")
        if (type(repeats) is not int or repeats < 1
                or any(type(n) is not int or not 0 < n <= len(local_tokens) for n in sizes)
                or len(set(sizes)) < 2):
            raise ValueError("Expected at least two distinct local row counts and positive repeats")

        def timed(fn):
            def sync():
                if w.is_cuda:
                    torch.cuda.current_stream(w.device).synchronize()

            fn()
            sync()
            samples = []
            for _ in range(repeats):
                dist.barrier(group=self.group)
                sync()
                start = perf_counter_ns()
                fn()
                sync()
                elapsed = torch.tensor(perf_counter_ns() - start, device=w.device)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=self.group)
                samples.append(elapsed.item())
            return median(samples)

        compute, communication = [], []
        for count in sizes:
            x = local_tokens[:count].contiguous()
            full = x.new_empty((world * count, x.size(1)))
            out = torch.empty_like(x)
            volume = x.numel() * x.element_size() * (world - 1)
            gather = timed(lambda: dist.all_gather_into_tensor(full, x, group=self.group))
            compute.append((world * count, timed(lambda: self.shard.partial(full))))
            scatter = timed(lambda: dist.reduce_scatter_tensor(out, full, group=self.group))
            communication.extend(((volume, gather), (volume, scatter)))
        return {"compute": compute, "communication": communication}

    def sequence(self, local_tokens, *, residual=None):
        """Equal token counts per TP rank in, same local ownership out."""
        return self._execute(local_tokens, sequence=True, residual=residual)

    def _execute(self, x, *, sequence, residual=None):
        import torch
        import torch.distributed as dist
        from .plan import compile_tp_mlp

        w = self.shard.gate
        if (x.ndim != 2 or x.size(1) != w.size(0) or x.device != w.device
                or x.dtype != w.dtype or x.requires_grad):
            raise ValueError("Expected replicated inference tokens matching TP weights")
        if residual is not None and (
            residual.shape != x.shape or residual.dtype != x.dtype
            or residual.device != x.device or residual.requires_grad
            or residual.layout != torch.strided
        ):
            raise ValueError("Residual must match the local inference tokens")
        plan = self.last_plan = compile_tp_mlp(
            x.size(0), self.tile_rows, world=dist.get_world_size(self.group),
            row_bytes=x.size(1) * x.element_size(), sequence=sequence, residual=residual is not None,
            cost=self.cost,
        )
        if not plan.tiles:
            return x.new_empty(x.shape)
        outputs = []
        local = x.new_empty(x.shape) if sequence else None
        gathers, reductions = {}, {}
        try:
            for op, i in plan.steps:
                start, end = plan.tiles[i]
                if op == "gather":
                    source = x[start:end].contiguous()
                    target = x.new_empty((plan.world * (end - start), x.size(1)))
                    work = dist.all_gather_into_tensor(
                        target, source, group=self.group, async_op=plan.overlap
                    )
                    gathers[i] = (work, source, target)
                    del source, target
                elif op == "ready":
                    work, source, tile = gathers.pop(i)
                    if work is not None:
                        work.wait()
                    del source
                elif op == "compute":
                    partial = self.shard.partial(tile if sequence else x[start:end])
                    if sequence:
                        del tile
                elif op == "wait":
                    reductions.pop(i)[0].wait()
                elif op == "residual":
                    local[start:end].add_(residual[start:end])
                else:
                    if op == "reduce_scatter":
                        work = dist.reduce_scatter_tensor(
                            local[start:end], partial, group=self.group, async_op=plan.overlap
                        )
                    else:
                        outputs.append(partial)
                        work = dist.all_reduce(partial, group=self.group, async_op=plan.overlap)
                    if plan.overlap:
                        reductions[i] = (work, partial)
        finally:
            for work, *_ in (*gathers.values(), *reductions.values()):
                if work is not None:
                    work.wait()
        if sequence:
            return local
        return torch.cat(outputs) if plan.overlap else outputs[0]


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
        tp_group=None,
        tile_rows: int = 0,
        tp_cost=None,
    ):
        require_torch()
        import torch

        self.layer_id = int(layer_id)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.device = device or default_device()
        if tp_cost is not None and tp_group is None:
            raise ValueError("TP cost search requires a TP group")
        if tp_group is not None and row_projection is not None:
            raise ValueError("Choose either TP or token row projection")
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
        gate, up = _w((hidden_size, intermediate_size)), _w((hidden_size, intermediate_size))
        down = _w((intermediate_size, hidden_size))
        self.tp_mlp = None
        if tp_group is not None:
            import torch.distributed as dist

            local = MLPShard.split(gate, up, down, dist.get_rank(tp_group),
                                   dist.get_world_size(tp_group))
            gate, up, down = local.gate, local.up, local.down
        self.w_gate, self.w_up, self.w_down = (w.to(self.device) for w in (gate, up, down))
        if tp_group is not None:
            self.tp_mlp = TensorParallelMLP(MLPShard(self.w_gate, self.w_up, self.w_down),
                                            tp_group, tile_rows=tile_rows, cost=tp_cost)
        self.hf_attach = {
            k: f"layers.{layer_id}.{v}" for k, v in QWEN2_MLP_HF_ATTACH.items()
        }

    def attention_forward(self, hidden, attn_meta: Optional[TorchAttentionMeta] = None):
        del attn_meta
        return hidden + hidden @ self.attn_w

    def mlp_forward(self, hidden):
        if self.tp_mlp is not None:
            from .torch_exec import rms_norm_torch

            return hidden + self.tp_mlp(rms_norm_torch(hidden, self.rms_weight))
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
        tp_group=None,
        tile_rows: int = 0,
        tp_cost=None,
    ):
        self.device = device or default_device()
        if tp_cost is not None and tp_group is None:
            raise ValueError("TP cost search requires a TP group")
        if tp_group is not None and row_projection is not None:
            raise ValueError("Choose either TP or token row projection")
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
                tp_group=tp_group,
                tile_rows=tile_rows,
                tp_cost=tp_cost,
            )
            for i in range(num_layers)
        ]
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

    def forward_sequence(self, local_hidden):
        """Keep token ownership across layers with token-local toy attention."""
        from .torch_exec import rms_norm_torch

        h = to_torch(local_hidden, device=self.device)
        for layer in self.layers:
            if layer.tp_mlp is None:
                raise ValueError("Sequence execution requires TP on every layer")
            residual = layer.attention_forward(h)
            normalized = rms_norm_torch(residual, layer.rms_weight)
            h = layer.tp_mlp.sequence(normalized, residual=residual)
        return h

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
