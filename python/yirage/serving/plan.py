# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""FusionPlan: search-time / cacheable local execution plan."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple

from .kv_meta import PageRef, page_key

if TYPE_CHECKING:
    from .kv_meta import PagedKvMeta


@dataclass(frozen=True)
class FusionPlan:
    """YiRage standard name for a local fused execution plan.

    Replaces legacy product wording ``µGraph`` / ``MuGraph`` in serving narrative.
    Implementation may still be stored under legacy mugraph paths (chore rename later).
    """

    name: str
    kind: str  # e.g. "mlp", "attn_tile", "decoder_fragment"
    hidden_size: int
    intermediate_size: Optional[int] = None
    dtype: str = "float32"
    backend: str = "eager_numpy"
    version: str = "s1"
    notes: Tuple[str, ...] = ()
    legacy_aliases: Tuple[str, ...] = ()
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def mlp(
        cls,
        *,
        name: str = "mlp_rms_gated_residual",
        hidden_size: int,
        intermediate_size: int,
        dtype: str = "float32",
        backend: str = "eager_numpy",
    ) -> "FusionPlan":
        return cls(
            name=name,
            kind="mlp",
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            backend=backend,
            notes=(
                "rmsnorm + silu(gate)*up + down + residual",
                "RF-selectable FusionCapsule (S1)",
            ),
            legacy_aliases=("mugraph_mlp", "pk_silu_mul_linear_fragment"),
        )


@dataclass(frozen=True)
class KvPage:
    """One immutable token interval [start, stop) in a named or default pool."""

    ref: PageRef
    logical_id: str
    start: int
    stop: int
    layout: str
    dtype: str
    allocated: str
    ready: str
    # Owner ID and release event. None keeps that reference beyond this plan.
    owners: Tuple[Tuple[str, Optional[str]], ...] = ()
    reclaim: Optional[str] = None


@dataclass(frozen=True)
class KvAccess:
    """A whole-page read, or a copy when a fresh destination is supplied."""

    source: PageRef
    issue: str
    source_done: str
    destination: Optional[PageRef] = None


def _check_page_ref(ref: Tuple[int, int]) -> None:
    if not isinstance(ref, tuple) or len(ref) != 2 or any(type(n) is not int or n < 0 for n in ref):
        raise ValueError(f"invalid page reference {ref!r}")


@dataclass(frozen=True)
class KvQuantization:
    """Symmetric per-token, per-head encoding of independent K and V vectors."""

    bits: int

    def encode(self, tensor) -> QuantizedKvTensor:
        import torch

        if type(self.bits) is not int or self.bits not in (4, 8):
            raise ValueError("expected INT4 or INT8")
        x = tensor.detach().float()
        if not torch.isfinite(x).all():
            raise ValueError("non-finite active KV values")
        limit = (1 << (self.bits - 1)) - 1
        peak = x.abs().amax(dim=-1, keepdim=True)
        scales = torch.where(peak == 0, 1.0, peak / limit)
        if (scales == 0).any() or not torch.isfinite(scales * limit).all():
            raise ValueError("KV range cannot be represented with FP32 scales")
        codes = (x / scales).round().clamp(-limit, limit).to(torch.int8)
        if self.bits == 4:
            # Two's complement, even channel in the low nibble. Zero-pad odd D.
            if codes.shape[-1] % 2:
                codes = torch.nn.functional.pad(codes, (0, 1))
            nibble = codes.to(torch.uint8) & 15
            codes = nibble[..., 0::2] | (nibble[..., 1::2] << 4)
        return QuantizedKvTensor(codes, scales, x.shape[-1])


@dataclass(frozen=True)
class QuantizedKvTensor:
    """Independent CPU buffers. Byte counts exclude Python and allocator overhead."""

    payload: Any
    scales: Any
    width: int

    @property
    def nbytes(self) -> int:
        return self.payload.nbytes + self.scales.nbytes

    def dequantize(self):
        """Return a fresh FP32 tensor in the source layout."""
        import torch

        codes = self.payload
        if codes.dtype == torch.uint8:
            pairs = torch.stack((codes & 15, codes >> 4), dim=-1)
            codes = pairs.flatten(-2)[..., : self.width].to(torch.int8)
            codes = (codes ^ 8) - 8
        return codes.float() * self.scales


@dataclass(frozen=True)
class KvSelection:
    """Per-KV-head token budget for SnapKV or page budget for Quest."""

    policy: str
    budget: int
    window: int = 1
    pool_kernel: int = 1

    def verify(self):
        if any(type(n) is not int or n <= 0 for n in (self.budget, self.window, self.pool_kernel)):
            raise ValueError("positive integer budget, window and kernel required")
        if self.policy == "quest":
            if self.window != 1 or self.pool_kernel != 1:
                raise ValueError("Quest requires one decode query and no pooling")
        elif self.policy != "snapkv" or self.window > self.budget or self.pool_kernel % 2 == 0:
            raise ValueError("invalid selection policy, observation window or pooling kernel")

    def positions(self, keys, query, page_size):
        import torch

        heads, length, width = keys.shape
        positions = torch.arange(length).expand(heads, -1)
        if self.policy == "snapkv":
            if length <= self.budget:
                return positions.clone()
            prefix = length - self.window
            logits = (query @ keys.transpose(1, 2)) / (width**0.5)
            future = torch.arange(length)[None, :] > torch.arange(prefix, length)[:, None]
            weights = logits.masked_fill(future, -torch.inf).softmax(-1)
            scores = weights[:, :, :prefix].sum(dim=1)
            if self.pool_kernel > 1:
                scores = torch.nn.functional.max_pool1d(
                    scores.unsqueeze(0), self.pool_kernel, stride=1, padding=self.pool_kernel // 2
                ).squeeze(0)
            count = self.budget - self.window
        else:
            # Reserve the newest page, including any partial tail, for every head.
            prefix = ((length - 1) // page_size) * page_size
            if prefix // page_size < self.budget:
                return positions.clone()
            pages = keys[:, :prefix].reshape(heads, -1, page_size, width)
            low, high = torch.aminmax(pages, dim=2)
            scores = torch.maximum(query * low, query * high).sum(dim=-1)
            count = self.budget - 1
        if not torch.isfinite(scores).all():
            raise ValueError("non-finite selection scores")
        top = scores.argsort(dim=-1, descending=True, stable=True)[:, :count]
        if self.policy == "quest":
            top = (top.unsqueeze(-1) * page_size + torch.arange(page_size)).flatten(1)
        return torch.cat((top.sort(dim=-1).values, positions[:, prefix:]), dim=1)


@dataclass(frozen=True)
class SelectedKvRow:
    """Original positions [H,N] and private K/V in HND order, optionally encoded."""

    positions: Any
    key: Any
    value: Any


@dataclass(frozen=True)
class KvStatePlan:
    """Static KV dependencies. Events are declared in topological order.

    Only explicit predecessor edges and their transitive closure establish
    ordering. The verifier does not issue work or infer device completion.
    """

    pages: Tuple[KvPage, ...]
    accesses: Tuple[KvAccess, ...]
    events: Tuple[Tuple[str, Tuple[str, ...]], ...]

    quantization: Optional[KvQuantization] = None
    selection: Optional[KvSelection] = None

    def verify(self) -> None:
        """Reject unsafe lifetimes and unsupported transformations before lowering."""
        if self.selection is not None:
            self.selection.verify()
            if any(a.destination is not None for a in self.accesses):
                raise ValueError("selection requires read-only inputs")
        ancestors = {}
        for name, deps in self.events:
            if not isinstance(name, str) or not name or name in ancestors:
                raise ValueError(f"invalid or duplicate event {name!r}")
            if not isinstance(deps, tuple):
                raise ValueError("expected a tuple of predecessors")
            prior = set()
            for dep in deps:
                if dep not in ancestors:
                    raise ValueError(f"unknown or non-topological predecessor {dep} for {name}")
                prior.add(dep)
                prior.update(ancestors[dep])
            ancestors[name] = prior

        def before(first, second):
            if first not in ancestors or second not in ancestors:
                raise ValueError(f"unknown event in {first} -> {second}")
            if first not in ancestors[second]:
                raise ValueError(f"{first} must precede {second}")

        pages = {}
        for page in self.pages:
            page_key(page.ref)
            if page.ref in pages:
                raise ValueError(f"duplicate page {page.ref}")
            pages[page.ref] = page
            if (
                not isinstance(page.logical_id, str)
                or not page.logical_id
                or type(page.start) is not int
                or type(page.stop) is not int
                or not 0 <= page.start < page.stop
            ):
                raise ValueError(f"invalid logical interval for {page.ref}")
            if page.layout not in ("NHD", "HND") or page.dtype not in (
                "float32",
                "float16",
                "bfloat16",
                "int8",
                "int4",
            ):
                raise ValueError(f"unsupported layout or precision for {page.ref}")
            if page.allocated not in ancestors:
                raise ValueError(f"unknown allocation event for {page.ref}")
            if page.ready != page.allocated:
                before(page.allocated, page.ready)
            if page.reclaim is not None:
                before(page.ready, page.reclaim)
            owners = set()
            for owner, release in page.owners:
                if not isinstance(owner, str) or not owner or owner in owners:
                    raise ValueError(f"invalid or duplicate owner for {page.ref}")
                owners.add(owner)
                if release is not None:
                    before(page.ready, release)
                if page.reclaim is not None:
                    if release is None:
                        raise ValueError(f"live owner {owner} prevents reclaim of {page.ref}")
                    before(release, page.reclaim)

        # Check physical reuse independently of the order of page declarations.
        previous = {}
        for ref in sorted(pages, key=page_key):
            block = page_key(ref)[:2]
            if block in previous:
                old = previous[block]
                if old.reclaim is None:
                    raise ValueError(f"cannot reuse live page {old.ref}")
                before(old.reclaim, pages[ref].allocated)
            previous[block] = pages[ref]

        def lookup(ref):
            page_key(ref)
            if ref not in pages:
                raise ValueError(f"unknown page {ref}")
            return pages[ref]

        if self.quantization is not None:
            bits = self.quantization.bits
            if type(bits) is not int or bits not in (4, 8):
                raise ValueError("unsupported quantization precision")
            if any(a.destination is not None for a in self.accesses):
                raise ValueError("quantization requires read-only inputs")
            if any(p.dtype not in ("float16", "bfloat16", "float32") for p in self.pages):
                raise ValueError("quantization requires floating point pages")
        writers = set()
        for access in self.accesses:
            src = lookup(access.source)
            before(src.ready, access.issue)
            before(access.issue, access.source_done)
            if src.reclaim is not None:
                before(access.source_done, src.reclaim)
            if access.destination is None:
                continue
            dst = lookup(access.destination)
            if dst.ref in writers:
                raise ValueError(f"multiple writers for {dst.ref}")
            writers.add(dst.ref)
            if (
                src.logical_id != dst.logical_id
                or (src.start, src.stop) != (dst.start, dst.stop)
                or src.layout != dst.layout
                or src.dtype != dst.dtype
            ):
                raise ValueError(f"copy changes logical contents or representation of {src.ref}")
            before(dst.allocated, access.issue)
            before(access.issue, dst.ready)
            if dst.reclaim is not None:
                before(access.source_done, dst.reclaim)


@dataclass(frozen=True)
class KvPolicyResult:
    """No plan means the caller must keep the original engine path."""

    plan: Optional[KvExecutionPlan]
    fallback_reason: Optional[str]


@dataclass(frozen=True)
class KvExecutionPlan:
    """Read-only source schedule for one batch in a single engine pool."""

    ir: KvStatePlan
    rows: Tuple[Tuple[Tuple[int, int], ...], ...]
    lengths: Tuple[int, ...]
    page_size: int
    layout: str
    dtype: str

    def quantize_cpu(
        self,
        batch: PagedKvMeta,
        pages: Mapping[Tuple[int, int], Tuple[Any, Any]],
        *,
        generations: Mapping[int, int],
        layout: str,
        dtype: str,
    ) -> Dict[Tuple[int, int], Tuple[QuantizedKvTensor, QuantizedKvTensor]]:
        """Encode active tokens into detached buffers under the caller's pool guard.

        Raise ValueError on invalid evidence. No output is installed in the pool.
        """
        spec = self.ir.quantization
        if spec is None or self.ir.selection is not None:
            raise ValueError("expected a standalone quantization policy")
        active = self._active_pages(batch, pages, generations, layout, dtype)
        return {ref: (spec.encode(key), spec.encode(value)) for ref, (key, value) in active.items()}

    def select_cpu(self, batch, pages, queries, *, generations, layout, dtype):
        """Select from a protected snapshot using post-position queries in HWD order."""
        import torch

        selection = self.ir.selection
        if selection is None or len(queries) != len(self.rows):
            raise ValueError("one query tensor per row and a selection policy required")
        source = self._active_pages(batch, pages, generations, layout, dtype)
        results = []
        for row, query, length in zip(self.rows, queries, self.lengths):

            def gather_source(index):
                tensors = [source[ref][index].detach() for ref in row]
                if layout == "NHD":
                    tensors = [t.transpose(0, 1) for t in tensors]
                if any(t.shape[::2] != tensors[0].shape[::2] for t in tensors):
                    raise ValueError("inconsistent head count or width across pages")
                return torch.cat(tensors, dim=1)

            keys, values = gather_source(0), gather_source(1)
            if (
                not isinstance(query, torch.Tensor)
                or query.device.type != "cpu"
                or query.layout != torch.strided
                or not query.is_floating_point()
                or query.shape != (keys.shape[0], min(selection.window, length), keys.shape[2])
                or not all(torch.isfinite(t).all() for t in (query, keys, values))
            ):
                raise ValueError("invalid CPU query or non-finite active KV")
            positions = selection.positions(keys.float(), query.detach().float(), self.page_size)

            def select(tensor):
                selected = tensor.gather(1, positions.unsqueeze(-1).expand(-1, -1, tensor.shape[2]))
                return self.ir.quantization.encode(selected) if self.ir.quantization else selected

            results.append(SelectedKvRow(positions, select(keys), select(values)))
        return tuple(results)

    def _active_pages(self, batch, pages, generations, layout, dtype):
        import torch

        bound = self.bind(batch, generations=generations, layout=layout, dtype=dtype)
        if bound.plan is None:
            raise ValueError(bound.fallback_reason)
        for ref in pages:
            _check_page_ref(ref)
        axis = 0 if layout == "NHD" else 1
        outputs = {}
        for page in self.ir.pages:
            pair = pages.get(page.ref)
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(f"missing K/V pair for {page.ref}")
            active = page.stop - page.start
            for tensor in pair:
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.device.type != "cpu"
                    or tensor.layout != torch.strided
                    or tensor.ndim != 3
                    or tensor.dtype != getattr(torch, dtype)
                    or min(tensor.shape) < 1
                    or not active <= tensor.shape[axis] <= self.page_size
                ):
                    raise ValueError(f"invalid CPU KV tensor for {page.ref}")
            key, value = pair
            if key.shape[:2] != value.shape[:2]:
                raise ValueError("K/V token and head counts differ")
            outputs[page.ref] = (
                key.narrow(axis, 0, active),
                value.narrow(axis, 0, active),
            )
        return outputs

    def bind(
        self, batch: PagedKvMeta, *, generations: Mapping[int, int], layout: str, dtype: str
    ) -> KvPolicyResult:
        """Recheck under the engine's launch guard. This does not pin pages."""
        if (layout, dtype) != (self.layout, self.dtype):
            return KvPolicyResult(None, "KV representation changed")
        try:
            rows, lengths = _kv_snapshot(batch, generations)
        except ValueError as exc:
            return KvPolicyResult(None, str(exc))
        if batch.page_size != self.page_size or lengths != self.lengths or rows != self.rows:
            return KvPolicyResult(None, "KV page mapping, length or generation changed")
        return KvPolicyResult(self, None)


def _kv_snapshot(batch: PagedKvMeta, generations: Mapping[int, int]):
    """Check both addressing views and detach all active references from mutable arrays."""
    import numpy as np

    from .kv_meta import PagedKvMeta, block_tables_to_paged_kv

    if not isinstance(batch, PagedKvMeta) or not isinstance(generations, Mapping):
        raise ValueError("missing paged metadata or generations")
    if any(type(block) is not int or block < 0 for block in generations):
        raise ValueError("invalid physical block ID in generation snapshot")
    if type(batch.page_size) is not int or batch.page_size <= 0:
        raise ValueError("invalid page size")
    arrays = (
        batch.block_tables,
        batch.seq_lens,
        batch.paged_kv_indptr,
        batch.paged_kv_indices,
        batch.paged_kv_last_page_len,
    )
    if any(not isinstance(a, np.ndarray) or a.dtype != np.int32 for a in arrays):
        raise ValueError("expected int32 paged metadata")
    if (
        type(batch.batch_size) is not int
        or batch.batch_size <= 0
        or batch.seq_lens.shape != (batch.batch_size,)
        or np.any(batch.seq_lens <= 0)
    ):
        raise ValueError("empty or invalid KV row")
    expected = block_tables_to_paged_kv(
        batch.block_tables, batch.seq_lens, page_size=batch.page_size
    )
    if not all(
        np.array_equal(actual, canonical)
        for actual, canonical in zip(
            arrays[2:],
            (expected.paged_kv_indptr, expected.paged_kv_indices, expected.paged_kv_last_page_len),
        )
    ):
        raise ValueError("inconsistent paged KV metadata")
    rows = []
    offsets = expected.paged_kv_indptr.tolist()
    for start, stop in zip(offsets, offsets[1:]):
        row = []
        for block in expected.paged_kv_indices[start:stop].tolist():
            generation = generations.get(block)
            if type(generation) is not int or generation < 0:
                raise ValueError(f"missing or invalid generation for block {block}")
            row.append((block, generation))
        rows.append(tuple(row))
    return tuple(rows), tuple(expected.seq_lens.tolist())


def compile_kv_policy(
    policy: str,
    batch: PagedKvMeta,
    *,
    generations: Mapping[int, int],
    layout: str,
    dtype: str,
    budget: Optional[int] = None,
    window: int = 1,
    pool_kernel: int = 1,
    quant_bits: Optional[int] = None,
) -> KvPolicyResult:
    """Lower a readable launch snapshot to verified, ordered whole-page reads.

    Row references describe this launch only. The engine retains global ownership.
    No engine pool mutation is authorized. Encoded outputs remain separate.
    """
    selection = None
    if policy in ("snapkv", "quest"):
        if budget is None:
            return KvPolicyResult(None, "selection budget required")
        selection = KvSelection(policy, budget, window, pool_kernel)
    elif policy not in ("identity", "int8", "int4"):
        return KvPolicyResult(None, f"unsupported KV policy: {policy}")
    elif budget is not None or window != 1 or pool_kernel != 1 or quant_bits is not None:
        return KvPolicyResult(None, "unexpected selection parameters")
    elif policy != "identity":
        quant_bits = int(policy[3:])
    if layout not in ("NHD", "HND") or dtype not in ("float32", "float16", "bfloat16"):
        return KvPolicyResult(None, "unsupported KV representation")
    try:
        rows, lengths = _kv_snapshot(batch, generations)
        spans = {}
        owners = {}
        for i, row in enumerate(rows):
            for j, ref in enumerate(row):
                start = j * batch.page_size
                span = (start, min(start + batch.page_size, lengths[i]))
                if spans.setdefault(ref, span) != span:
                    raise ValueError(f"conflicting token ranges for page {ref}")
                owners.setdefault(ref, []).append((f"row:{i}", None))
        pages = tuple(
            KvPage(
                ref,
                f"snapshot:{ref[0]}:{ref[1]}",
                start,
                stop,
                layout,
                dtype,
                "ready",
                "ready",
                owners=tuple(owners[ref]),
            )
            for ref, (start, stop) in spans.items()
        )
        ir = KvStatePlan(
            pages=pages,
            selection=selection,
            quantization=KvQuantization(quant_bits) if quant_bits is not None else None,
            accesses=tuple(KvAccess(page.ref, "launch", "done") for page in pages),
            events=(("ready", ()), ("launch", ("ready",)), ("done", ("launch",))),
        )
        ir.verify()
    except ValueError as exc:
        return KvPolicyResult(None, str(exc))
    return KvPolicyResult(KvExecutionPlan(ir, rows, lengths, batch.page_size, layout, dtype), None)


@dataclass(frozen=True)
class KvSearchCase:
    """One immutable offline snapshot with one H x 1 x D decode query per row."""

    batch: PagedKvMeta
    pages: Mapping[Tuple[int, int], Tuple[Any, Any]]
    queries: Tuple[Any, ...]
    generations: Mapping[int, int]
    layout: str
    dtype: str


@dataclass(frozen=True)
class KvSearchResult:
    """Held-out measurements refer to the proposed winner, even after a veto."""

    policy: str
    shortlist: Tuple[str, ...]
    fallback_reason: Optional[str]
    baseline_bytes: Optional[int] = None
    verified_bytes: Optional[int] = None
    worst_relative_l2: Optional[float] = None


def _kv_decode_cpu(plan, active, queries):
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    if len(queries) != len(plan.rows):
        raise ValueError("expected one query per KV row")
    for row, query in zip(plan.rows, queries):

        def gather(index):
            parts = [active[ref][index].detach().float() for ref in row]
            if plan.layout == "NHD":
                parts = [part.transpose(0, 1) for part in parts]
            if any(t.shape[::2] != parts[0].shape[::2] for t in parts):
                raise ValueError("inconsistent KV dimensions")
            return torch.cat(parts, dim=1)

        key, value = gather(0), gather(1)
        if (
            not isinstance(query, torch.Tensor)
            or query.device.type != "cpu"
            or query.layout != torch.strided
            or not query.is_floating_point()
            or query.shape != (key.shape[0], 1, key.shape[2])
            or not torch.isfinite(query).all()
        ):
            raise ValueError("invalid CPU decode query")
        yield scaled_dot_product_attention(query.detach().float(), key, value)


def _measure_kv_cpu(policy, cases):
    import math

    original = encoded = 0
    worst = 0.0
    for case in cases:
        opts = dict(generations=case.generations, layout=case.layout, dtype=case.dtype)
        baseline = compile_kv_policy("identity", case.batch, **opts)
        proposal = compile_kv_policy(policy, case.batch, **opts)
        if baseline.plan is None or proposal.plan is None:
            raise ValueError(baseline.fallback_reason or proposal.fallback_reason)
        active = baseline.plan._active_pages(
            case.batch, case.pages, case.generations, case.layout, case.dtype
        )
        packed = proposal.plan.quantize_cpu(case.batch, case.pages, **opts)
        plain_size = sum(t.nbytes for pair in active.values() for t in pair)
        packed_size = sum(t.nbytes for pair in packed.values() for t in pair)
        if packed_size >= plain_size:
            raise ValueError("no active storage saving")
        original += plain_size
        encoded += packed_size
        restored = {ref: tuple(t.dequantize() for t in pair) for ref, pair in packed.items()}
        reference = _kv_decode_cpu(baseline.plan, active, case.queries)
        candidate = _kv_decode_cpu(proposal.plan, restored, case.queries)
        for expected, actual in zip(reference, candidate):
            norm = expected.double().norm().item()
            delta = (actual.double() - expected.double()).norm().item()
            if not math.isfinite(norm) or not math.isfinite(delta) or (not norm and delta):
                raise ValueError("undefined relative attention error")
            worst = max(worst, delta / norm if norm else 0.0)
    return original, encoded, worst


def _kv_case_storage(cases):
    """Detect shared CPU storage even when the caller renames or detaches a view."""
    import torch

    pointers = set()
    for case in cases:
        if not isinstance(case.pages, Mapping) or not isinstance(case.queries, (tuple, list)):
            raise ValueError("expected a page mapping and decode queries")
        for group in (case.queries, *case.pages.values()):
            if not isinstance(group, (tuple, list)):
                raise ValueError("expected grouped tensors")
            for tensor in group:
                if (
                    isinstance(tensor, torch.Tensor)
                    and tensor.device.type == "cpu"
                    and tensor.layout == torch.strided
                    and tensor.numel()
                ):
                    pointers.add(tensor.untyped_storage().data_ptr())
    return pointers


def search_kv_cpu(
    calibration: Mapping[str, KvSearchCase],
    held_out: Mapping[str, KvSearchCase],
    *,
    max_relative_l2: float,
) -> KvSearchResult:
    """Rank verified CPU encodings by bytes. Recheck only the winner on unseen cases."""
    import math

    if (
        type(max_relative_l2) not in (int, float)
        or not math.isfinite(max_relative_l2)
        or max_relative_l2 < 0
    ):
        raise ValueError("expected a finite non-negative relative L2 limit")
    for group in (calibration, held_out):
        if (
            not isinstance(group, Mapping)
            or not group
            or any(
                not isinstance(name, str) or not name.strip() or not isinstance(case, KvSearchCase)
                for name, case in group.items()
            )
        ):
            raise ValueError("expected nonempty named KV cases")
    if set(calibration).intersection(held_out) or _kv_case_storage(
        calibration.values()
    ).intersection(_kv_case_storage(held_out.values())):
        raise ValueError("calibration and held-out cases must be disjoint")

    scores = []
    rejected = []
    for policy in ("int8", "int4"):
        try:
            _, size, error = _measure_kv_cpu(policy, calibration.values())
        except ValueError as exc:
            rejected.append(f"{policy} ({exc})")
            continue
        if error <= max_relative_l2:
            scores.append((size, error, policy))
        else:
            rejected.append(f"{policy} (relative L2 {error:.6g} exceeds limit)")
    shortlist = tuple(item[2] for item in sorted(scores))
    if not shortlist:
        return KvSearchResult("identity", (), "calibration rejected " + ", ".join(rejected))
    winner = shortlist[0]
    try:
        metrics = _measure_kv_cpu(winner, held_out.values())
    except ValueError as exc:
        return KvSearchResult("identity", shortlist, f"held-out verification failed: {exc}")
    if metrics[2] > max_relative_l2:
        return KvSearchResult("identity", shortlist, "held-out error exceeds limit", *metrics)
    return KvSearchResult(winner, shortlist, None, *metrics)


@dataclass(frozen=True)
class TPCost:
    """Shared per-rank profile for one model, dtype, topology and group size."""

    compute_ns_per_row: float
    launch_ns: float
    bytes_per_ns: float

    def __post_init__(self):
        import math

        for v in (self.compute_ns_per_row, self.launch_ns, self.bytes_per_ns):
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError("Expected finite nonnegative TP costs")
        if not self.bytes_per_ns:
            raise ValueError("Expected positive bandwidth")

    @classmethod
    def fit(cls, compute, communication):
        """Fit (global rows, ns) and (per-rank wire bytes, ns) samples."""
        import math
        from statistics import median

        compute, communication = tuple(compute), tuple(communication)
        for count, ns in compute + communication:
            if (type(count) is not int or count <= 0 or type(ns) not in (int, float)
                    or not math.isfinite(ns) or ns <= 0):
                raise ValueError("Expected positive measured sizes and elapsed times")
        if not compute or len({size for size, _ in communication}) < 2:
            raise ValueError("Need compute timings and two distinct transfer sizes")
        x = sum(n for n, _ in communication) / len(communication)
        y = sum(t for _, t in communication) / len(communication)
        slope = sum((n - x) * (t - y) for n, t in communication) / sum(
            (n - x) ** 2 for n, _ in communication
        )
        if slope <= 0:
            raise ValueError("Nonpositive communication slope")
        return cls(median(t / n for n, t in compute), max(0, y - slope * x), 1 / slope)


@dataclass(frozen=True)
class TPMLPPlan:
    """Intervals are local token rows for sequence parallelism."""

    tiles: Tuple[Tuple[int, int], ...]
    steps: Tuple[Tuple[str, int], ...]
    world: int = 1
    collective: str = "sum"
    estimated_ns: Optional[float] = None

    @property
    def peak_gather_rows(self) -> int:
        """Bound on live gathered input rows, excluding transport scratch."""
        if self.collective != "reduce_scatter":
            return 0
        return self.world * sum(b - a for a, b in self.tiles[:2])

    @property
    def overlap(self) -> bool:
        return len(self.tiles) > 1


def compile_tp_mlp(rows: int, tile_rows: int = 0, *, world: int = 1,
                   row_bytes: int = 0, sequence: bool = False,
                   residual: bool = False, cost: Optional[TPCost] = None) -> TPMLPPlan:
    """Compare synchronous execution and up to eight tiles using a ring model."""
    if any(type(i) is not int or i < 0 for i in (rows, tile_rows, row_bytes)):
        raise ValueError("Expected nonnegative integer token and tile counts")
    if type(world) is not int or world < 1 or type(sequence) is not bool:
        raise ValueError("Invalid tensor parallel layout")
    if type(residual) is not bool or (residual and not sequence):
        raise ValueError("Residual scheduling requires sequence mode")
    step = tile_rows or max(rows, 1)
    estimate = None
    if cost is not None:
        if tile_rows or not row_bytes or not isinstance(cost, TPCost):
            raise ValueError("Automatic TP search requires row bytes and no fixed tile")
        # A ring AllReduce moves twice the per-rank volume of ReduceScatter.
        def comm(count):
            if world == 1:
                return 0.0
            volume = count * row_bytes * (world - 1) / world
            return cost.launch_ns + volume * (1 if sequence else 2) / cost.bytes_per_ns

        def score(width):
            # One ordered communication stream and one compute stream.
            # Prefetch i+1 before computing i. SUM i follows the prefetch.
            compute = transfer = ready = 0.0
            if sequence and rows:
                ready = transfer = comm(min(width, rows) * world)
            for start in range(0, rows, width):
                count = min(width, rows - start) * (world if sequence else 1)
                compute = max(ready, compute)
                if sequence and start + width < rows:
                    ready = transfer = max(transfer, compute) + comm(
                        min(width, rows - start - width) * world
                    )
                compute += count * cost.compute_ns_per_row
                compute = max(transfer, compute)
                transfer = compute + comm(count)
            return transfer

        widths = {max(1, (rows + n - 1) // n) for n in (1, 2, 4, 8)}
        estimate, negative = min((score(width), -width) for width in widths)
        step = -negative

    tiles = tuple((i, min(rows, i + step)) for i in range(0, rows, step))
    collective = "reduce_scatter" if sequence else "sum"
    steps = [("gather", 0)] if sequence and rows else []

    def finish(index):
        if len(tiles) > 1:
            steps.append(("wait", index))
        if residual:
            steps.append(("residual", index))

    for i in range(len(tiles)):
        if sequence:
            steps.append(("ready", i))
            if i + 1 < len(tiles):
                steps.append(("gather", i + 1))
        steps.append(("compute", i))
        if i:
            finish(i - 1)
        steps.append((collective, i))
    if tiles:
        finish(len(tiles) - 1)
    return TPMLPPlan(tiles, tuple(steps), world, collective, estimate)
