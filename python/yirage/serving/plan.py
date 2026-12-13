# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""FusionPlan: search-time / cacheable local execution plan."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Tuple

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
    """One immutable token interval [start, stop) in a single physical pool."""

    ref: Tuple[int, int]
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

    source: Tuple[int, int]
    issue: str
    source_done: str
    destination: Optional[Tuple[int, int]] = None


def _check_page_ref(ref: Tuple[int, int]) -> None:
    if not isinstance(ref, tuple) or len(ref) != 2 or any(type(n) is not int or n < 0 for n in ref):
        raise ValueError(f"invalid page reference {ref!r}")


@dataclass(frozen=True)
class KvStatePlan:
    """Static KV dependencies. Events are declared in topological order.

    Only explicit predecessor edges and their transitive closure establish
    ordering. The verifier does not issue work or infer device completion.
    """

    pages: Tuple[KvPage, ...]
    accesses: Tuple[KvAccess, ...]
    events: Tuple[Tuple[str, Tuple[str, ...]], ...]

    def verify(self) -> None:
        """Reject unsafe lifetimes and unsupported transformations before lowering."""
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
            _check_page_ref(page.ref)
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
        for ref in sorted(pages):
            block, _ = ref
            if block in previous:
                old = previous[block]
                if old.reclaim is None:
                    raise ValueError(f"cannot reuse live page {old.ref}")
                before(old.reclaim, pages[ref].allocated)
            previous[block] = pages[ref]

        def lookup(ref):
            _check_page_ref(ref)
            if ref not in pages:
                raise ValueError(f"unknown page {ref}")
            return pages[ref]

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
    """Read-only identity schedule for one batch in a single engine pool."""

    ir: KvStatePlan
    rows: Tuple[Tuple[Tuple[int, int], ...], ...]
    lengths: Tuple[int, ...]
    page_size: int
    layout: str
    dtype: str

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
    policy: str, batch: PagedKvMeta, *, generations: Mapping[int, int], layout: str, dtype: str
) -> KvPolicyResult:
    """Lower a readable launch snapshot to verified, ordered whole-page reads.

    Row references describe this launch only. The engine retains global ownership.
    No copy, release, write, allocation or reclamation is authorized.
    """
    if policy != "identity":
        return KvPolicyResult(None, f"unsupported KV policy: {policy}")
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
            accesses=tuple(KvAccess(page.ref, "launch", "done") for page in pages),
            events=(("ready", ()), ("launch", ("ready",)), ("done", ("launch",))),
        )
        ir.verify()
    except ValueError as exc:
        return KvPolicyResult(None, str(exc))
    return KvPolicyResult(KvExecutionPlan(ir, rows, lengths, batch.page_size, layout, dtype), None)
