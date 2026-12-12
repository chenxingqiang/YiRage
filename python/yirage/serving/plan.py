# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""FusionPlan: search-time / cacheable local execution plan."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple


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
