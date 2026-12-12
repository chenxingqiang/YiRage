# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S4: bridge vLLM ``block_tables`` / seq lens → YiRage ``paged_kv_*`` meta.

Engine owns the KV pool; RuntimeFusion consumes a stable FlashInfer-style
indptr/indices view for Capsules that need non-contiguous KV addressing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


ArrayLike = Union[np.ndarray, Sequence[Sequence[int]], Sequence[int]]


@dataclass(frozen=True)
class PagedKvMeta:
    """FlashInfer-style paged KV addressing (matches PK meta buffer roles)."""

    paged_kv_indptr: np.ndarray  # int32 [batch + 1]
    paged_kv_indices: np.ndarray  # int32 [num_blocks_total]
    paged_kv_last_page_len: np.ndarray  # int32 [batch]
    page_size: int
    batch_size: int
    block_tables: np.ndarray  # int32 [batch, max_blocks] (normalized, -1 pad)
    seq_lens: np.ndarray  # int32 [batch]
    slot_mapping: Optional[np.ndarray] = None  # optional engine map

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "page_size": self.page_size,
            "batch_size": self.batch_size,
            "paged_kv_indptr": self.paged_kv_indptr.tolist(),
            "paged_kv_indices": self.paged_kv_indices.tolist(),
            "paged_kv_last_page_len": self.paged_kv_last_page_len.tolist(),
            "block_tables": self.block_tables.tolist(),
            "seq_lens": self.seq_lens.tolist(),
        }
        if self.slot_mapping is not None:
            d["slot_mapping"] = self.slot_mapping.tolist()
        return d

    def as_rf_extras(self) -> Dict[str, Any]:
        """Payload to merge into ``StepMeta.extras`` / capsule meta."""
        return {
            "paged_kv": self.to_dict(),
            "paged_kv_indptr": self.paged_kv_indptr,
            "paged_kv_indices": self.paged_kv_indices,
            "paged_kv_last_page_len": self.paged_kv_last_page_len,
            "page_size": self.page_size,
        }


def _as_int32_2d(block_tables: ArrayLike) -> np.ndarray:
    arr = np.asarray(block_tables, dtype=np.int32)
    if arr.ndim != 2:
        raise ValueError(f"block_tables must be rank-2 [B, max_blocks], got {arr.shape}")
    return arr


def _as_int32_1d(seq_lens: ArrayLike, batch: int) -> np.ndarray:
    arr = np.asarray(seq_lens, dtype=np.int32).reshape(-1)
    if arr.shape[0] != batch:
        raise ValueError(f"seq_lens length {arr.shape[0]} != batch {batch}")
    if np.any(arr < 0):
        raise ValueError("seq_lens must be non-negative")
    return arr


def _num_valid_blocks(row: np.ndarray) -> int:
    """Count leading valid physical block ids (padding = -1)."""
    n = 0
    for v in row.tolist():
        if int(v) < 0:
            break
        n += 1
    return n


def last_page_len_from_seq(seq_len: int, page_size: int) -> int:
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if seq_len <= 0:
        return 0
    rem = seq_len % page_size
    return page_size if rem == 0 else rem


def block_tables_to_paged_kv(
    block_tables: ArrayLike,
    seq_lens: ArrayLike,
    *,
    page_size: int = 16,
    slot_mapping: Optional[ArrayLike] = None,
) -> PagedKvMeta:
    """Convert vLLM-style block tables into ``paged_kv_indptr/indices/last_page_len``.

    ``block_tables[b, :]`` lists physical page ids for request ``b``, padded with ``-1``.
    ``seq_lens[b]`` is the logical KV length used to derive ``last_page_len``.
    """
    tables = _as_int32_2d(block_tables)
    batch, max_blocks = tables.shape
    lens = _as_int32_1d(seq_lens, batch)

    indptr = np.zeros(batch + 1, dtype=np.int32)
    indices_list = []
    last_page = np.zeros(batch, dtype=np.int32)

    for b in range(batch):
        nblocks = _num_valid_blocks(tables[b])
        expected = int((int(lens[b]) + page_size - 1) // page_size) if lens[b] > 0 else 0
        if nblocks < expected:
            raise ValueError(
                f"request {b}: block_tables has {nblocks} blocks but seq_len={lens[b]} "
                f"needs >= {expected} pages (page_size={page_size})"
            )
        # Use exactly the pages required by seq_len when present; else all valid.
        use = expected if lens[b] > 0 else nblocks
        chunk = tables[b, :use].astype(np.int32, copy=False)
        indices_list.append(chunk)
        indptr[b + 1] = indptr[b] + use
        last_page[b] = last_page_len_from_seq(int(lens[b]), page_size)

    indices = (
        np.concatenate(indices_list).astype(np.int32)
        if indices_list and indptr[-1] > 0
        else np.zeros(0, dtype=np.int32)
    )
    slot = None
    if slot_mapping is not None:
        slot = np.asarray(slot_mapping, dtype=np.int32)

    return PagedKvMeta(
        paged_kv_indptr=indptr,
        paged_kv_indices=indices,
        paged_kv_last_page_len=last_page,
        page_size=int(page_size),
        batch_size=batch,
        block_tables=tables,
        seq_lens=lens,
        slot_mapping=slot,
    )


def attach_paged_kv_to_step_meta(
    step_meta: Mapping[str, Any],
    *,
    block_tables: ArrayLike,
    seq_lens: ArrayLike,
    page_size: int = 16,
    slot_mapping: Optional[ArrayLike] = None,
) -> Dict[str, Any]:
    """Return a new step-meta dict with ``block_tables`` + converted ``paged_kv`` extras."""
    paged = block_tables_to_paged_kv(
        block_tables,
        seq_lens,
        page_size=page_size,
        slot_mapping=slot_mapping,
    )
    out = dict(step_meta)
    out["block_tables"] = paged.block_tables
    extras = dict(out.get("extras") or {})
    extras.update(paged.as_rf_extras())
    out["extras"] = extras
    return out


# Physical block ID and allocator generation within one engine pool.
PageRef = Tuple[int, int]


@dataclass
class _PageState:
    owners: set = field(default_factory=set)
    ready: bool = True
    source: Optional[PageRef] = None


class KvLifetimeTrace:
    """Check a serialized trace of immutable KV pages in one pool.

    The adapter supplies complete owner events and generation snapshots.
    This diagnostic never allocates pages or waits on device events. A fresh
    copy destination remains reserved until both completion events arrive.
    """

    def __init__(self) -> None:
        self._live: Dict[PageRef, _PageState] = {}
        self._generation: Dict[int, int] = {}
        self._reads: Dict[object, set] = {}

    @staticmethod
    def _validate(ref: PageRef) -> None:
        if any(type(n) is not int or n < 0 for n in ref):
            raise ValueError("block and generation must be non-negative integers")

    def _page(self, ref: PageRef, *, readable: bool = False) -> _PageState:
        self._validate(ref)
        if ref not in self._live:
            raise ValueError(f"stale or unknown page {ref}")
        page = self._live[ref]
        if readable and not page.ready:
            raise ValueError(f"page {ref} is not ready")
        return page

    def register(self, ref: PageRef) -> None:
        """Observe an already readable allocation, never an in-place overwrite."""
        block, generation = ref
        self._validate(ref)
        last = self._generation.get(block, -1)
        if (block, last) in self._live:
            raise ValueError(f"block {block} is still live")
        if generation <= last:
            raise ValueError(f"generation did not advance for block {block}")
        self._generation[block] = generation
        self._live[ref] = _PageState()

    def retain(self, ref: PageRef, owner: str) -> None:
        owners = self._page(ref, readable=True).owners
        if owner in owners:
            raise ValueError(f"duplicate owner {owner} for {ref}")
        owners.add(owner)

    def release(self, ref: PageRef, owner: str) -> None:
        owners = self._page(ref).owners
        if owner not in owners:
            raise ValueError(f"unknown owner {owner} for {ref}")
        owners.remove(owner)

    def begin_read(self, batch: PagedKvMeta, generations: Mapping[int, int]) -> object:
        """Pin the active index set once per launch, including shared prefixes."""
        blocks = set(batch.paged_kv_indices.tolist())
        if not blocks.issubset(generations):
            raise ValueError("missing generation for active KV block")
        refs = {(block, generations[block]) for block in blocks}
        for ref in refs:
            self._page(ref, readable=True)
        ticket = object()
        self._reads[ticket] = refs
        return ticket

    def end_read(self, ticket: object) -> None:
        if ticket not in self._reads:
            raise ValueError("unknown or completed read")
        del self._reads[ticket]

    def begin_copy(self, src: PageRef, dst: PageRef) -> None:
        self._page(src, readable=True)
        self.register(dst)
        self._live[dst] = _PageState(ready=False, source=src)

    def mark_ready(self, dst: PageRef) -> None:
        """Observe destination visibility, independent of source access."""
        page = self._page(dst)
        if page.ready:
            raise ValueError(f"page {dst} already ready")
        page.ready = True

    def end_source(self, dst: PageRef) -> None:
        """Observe the last source access for the copy identified by dst."""
        page = self._page(dst)
        if page.source is None:
            raise ValueError(f"no outstanding copy source for {dst}")
        page.source = None

    def reclaim(self, ref: PageRef) -> None:
        page = self._page(ref)
        if page.owners:
            raise ValueError(f"page {ref} still has owners")
        if not page.ready or page.source is not None:
            raise ValueError(f"pending copy destination {ref}")
        if any(ref in refs for refs in self._reads.values()):
            raise ValueError(f"active read of {ref}")
        if any(other.source == ref for other in self._live.values()):
            raise ValueError(f"active copy from {ref}")
        del self._live[ref]

    def finish(self) -> None:
        """Require drained operations. Resident pages and owners may persist."""
        if self._reads or any(not p.ready or p.source is not None for p in self._live.values()):
            raise ValueError("unfinished KV read or copy")


class VllmAllocatorTrace:
    """Observe one dedicated vLLM 0.26.0 full-attention pool during diagnostics.

    Pass as metrics_collector at manager construction and checkpoint after each
    allocator mutation with every active request ID. Callbacks only record IDs.
    The trace uses logical allocations, never device readiness or completion.
    Discard the capture after a failed checkpoint.
    """

    device_completion_observed = False

    def __init__(self) -> None:
        self._pool = None
        self._allocated = []
        self._evicted = set()
        self._accessed = []
        self._generation: Dict[int, int] = {}
        self._owners: Dict[int, set] = {}
        self._events = []
        self._invalid = False

    @property
    def events(self) -> tuple:
        return tuple(self._events)

    def attach_scheduler(self, scheduler) -> None:
        """Observe a dedicated, unused vLLM 0.26 scheduler until shutdown."""
        pool = scheduler.kv_cache_manager.block_pool
        if self._pool is not None or self._invalid or pool.metrics_collector is not None:
            raise ValueError("collector already attached or invalid")
        if scheduler.requests or any(
            b.ref_cnt or b.block_hash is not None for b in pool.blocks if not b.is_null
        ):
            raise ValueError("attach before submitting requests")
        if not pool.enable_caching or scheduler.defer_block_free:
            raise ValueError("expected prefix caching and synchronous block release")
        self._pool = pool
        pool.metrics_collector = self
        self.checkpoint_scheduler(scheduler)

    def checkpoint_scheduler(self, scheduler) -> None:
        """Sample after schedule or finish_requests, including queued cancellations."""
        manager = scheduler.kv_cache_manager
        if manager.block_pool is not self._pool:
            raise ValueError("unexpected scheduler pool")
        self.checkpoint(manager, tuple(scheduler.requests))

    def on_block_allocated(self, block) -> None:
        self._allocated.append(block.block_id)

    def on_block_evicted(self, block) -> None:
        # vLLM also calls this before allocating a never-cached block.
        if block.block_hash is not None:
            self._evicted.add(block.block_id)

    def on_block_accessed(self, block) -> None:
        # A scheduler call can allocate a prefix and immediately share it.
        self._accessed.append(
            (block.block_id, block.block_id in self._allocated, block.block_hash)
        )

    def reset(self) -> None:
        self._invalid = True

    def checkpoint(self, manager, request_ids: Sequence[str]) -> None:
        """Join pool callbacks with request tables. Free has no metrics callback."""
        pool = manager.block_pool
        if self._invalid or pool.metrics_collector is not self or not pool.enable_caching:
            raise ValueError("incomplete capture or unsupported pool")
        self._invalid = True
        if self._pool is not None and pool is not self._pool:
            raise ValueError("cannot mix pools")
        self._pool = pool
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("duplicate request ID")
        fresh = set(self._allocated)
        if len(fresh) != len(self._allocated) or pool.cached_block_hashes_by_block:
            raise ValueError("missed allocation boundary or multiple prefix hashes")
        owners = {}
        for request_id in request_ids:
            groups = manager.get_block_ids(request_id)
            if len(groups) != 1:
                raise ValueError("expected one KV group")
            for idx in groups[0]:
                owners.setdefault(idx, set()).add(f"request:{request_id}")

        for block in pool.blocks:
            idx = block.block_id
            if block.is_null:
                if idx in owners:
                    raise ValueError("null blocks are unsupported")
                continue
            current = owners.setdefault(idx, set())
            if block.ref_cnt != len(current):
                raise ValueError(f"reference count mismatch for block {idx}")
            if block.block_hash is not None:
                if not pool.cached_block_hash_to_block.contain(block.block_hash, idx):
                    raise ValueError("prefix index mismatch")
                current.add("prefix")
            previous = self._owners.get(idx, set())
            generation = self._generation.get(idx, 0)
            if idx in fresh:
                if previous - {"prefix"}:
                    raise ValueError("reuse before observing request release")
                if "prefix" in previous and idx not in self._evicted:
                    raise ValueError("missing prefix eviction")
                if generation:
                    if previous:
                        self._events.append(("release", (idx, generation), "prefix"))
                    self._events.append(("reclaim", (idx, generation), None))
                generation += 1
                self._generation[idx] = generation
                self._events.append(("register", (idx, generation), None))
                previous = set()
            if current and not generation:
                raise ValueError("unobserved allocation")
            if "prefix" in previous - current and idx not in self._evicted:
                raise ValueError("missing prefix eviction")
            for owner in sorted(previous - current):
                self._events.append(("release", (idx, generation), owner))
            for owner in sorted(current - previous):
                self._events.append(("retain", (idx, generation), owner))
        # The allocation owns one reference and each subsequent touch adds one.
        touches = Counter(idx for idx, _, _ in self._accessed)
        for idx, after_allocation, prefix_hash in self._accessed:
            if idx in fresh:
                block = pool.blocks[idx]
                if (
                    not after_allocation
                    or prefix_hash is None
                    or prefix_hash != block.block_hash
                    or block.ref_cnt != 1 + touches[idx]
                ):
                    raise ValueError("unverified same-step prefix access")
            elif "prefix" not in self._owners.get(idx, set()):
                raise ValueError("unobserved prefix access")
        self._owners = owners
        self._allocated.clear()
        self._evicted.clear()
        self._accessed.clear()
        self._invalid = False

    def replay(self) -> KvLifetimeTrace:
        """Check allocator ownership only. No device reads are inferred."""
        if self._invalid or self._pool is None or any(
            (self._allocated, self._evicted, self._accessed)
        ):
            raise ValueError("incomplete allocator capture")
        # free() has no callback. Refuse an out-of-date final snapshot.
        for block in self._pool.blocks:
            if block.is_null:
                continue
            owners = self._owners[block.block_id]
            cached = "prefix" in owners
            if block.ref_cnt != len(owners) - int(cached) or cached != (block.block_hash is not None):
                raise ValueError("incomplete allocator capture after pool mutation")
        trace = KvLifetimeTrace()
        for op, ref, owner in self._events:
            if op == "register":
                trace.register(ref)
            elif op == "reclaim":
                trace.reclaim(ref)
            elif op == "retain":
                trace.retain(ref, owner)
            else:
                trace.release(ref, owner)
        trace.finish()
        return trace
