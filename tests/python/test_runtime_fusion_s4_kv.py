# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S4 contracts: block_tables → paged_kv_* bridge + RF.step extras."""

from __future__ import annotations

import numpy as np
import pytest

from serving_test_utils import serving, torch  # noqa: F401


def test_block_tables_to_paged_kv_basic(serving):
    block_tables = np.array(
        [
            [10, 11, -1, -1],
            [7, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    seq_lens = np.array([20, 16], dtype=np.int32)
    paged = serving.block_tables_to_paged_kv(block_tables, seq_lens, page_size=16)
    np.testing.assert_array_equal(paged.paged_kv_indptr, [0, 2, 3])
    np.testing.assert_array_equal(paged.paged_kv_indices, [10, 11, 7])
    np.testing.assert_array_equal(paged.paged_kv_last_page_len, [4, 16])
    assert paged.batch_size == 2


def test_block_tables_rejects_insufficient_pages(serving):
    block_tables = np.array([[1, -1]], dtype=np.int32)
    seq_lens = np.array([33], dtype=np.int32)
    with pytest.raises(ValueError, match="needs >="):
        serving.block_tables_to_paged_kv(block_tables, seq_lens, page_size=16)


def test_attach_paged_kv_to_step_meta(serving):
    meta = serving.attach_paged_kv_to_step_meta(
        {"enabled": {"mlp_layer_0"}},
        block_tables=[[3, 4, -1]],
        seq_lens=[17],
        page_size=16,
    )
    assert "paged_kv" in meta["extras"]
    assert meta["extras"]["paged_kv"]["paged_kv_indptr"] == [0, 2]
    assert meta["extras"]["paged_kv"]["paged_kv_indices"] == [3, 4]
    assert meta["extras"]["paged_kv"]["paged_kv_last_page_len"] == [1]


def test_rf_step_auto_bridges_block_tables(serving, torch):
    seen = {}

    class _ProbeCapsule(serving.FusionCapsule):
        def execute(self, inputs, meta=None):
            seen["meta"] = dict(meta or {})
            return {"hidden": inputs["hidden"]}

    from yirage.serving.plan import FusionPlan

    plan = FusionPlan.mlp(name="probe", hidden_size=4, intermediate_size=8)
    cap = _ProbeCapsule(plan)
    rf = serving.RuntimeFusion([cap])
    x = torch.zeros(1, 4, dtype=torch.float32)
    result = rf.step(
        {"hidden": x},
        meta={
            "enabled": {"probe"},
            "block_tables": [[9, 8, -1]],
            "seq_lens": [20],
            "page_size": 16,
        },
    )
    assert result.ran == ["probe"]
    assert "paged_kv_indptr" in seen["meta"]
    np.testing.assert_array_equal(seen["meta"]["paged_kv_indptr"], [0, 2])
    np.testing.assert_array_equal(seen["meta"]["paged_kv_indices"], [9, 8])
    np.testing.assert_array_equal(seen["meta"]["paged_kv_last_page_len"], [4])
    assert result.meta is not None
    assert result.meta.extras["paged_kv"]["page_size"] == 16


def test_last_page_len_helper(serving):
    assert serving.last_page_len_from_seq(0, 16) == 0
    assert serving.last_page_len_from_seq(16, 16) == 16
    assert serving.last_page_len_from_seq(17, 16) == 1


def test_last_page_len_depends_on_page_size(serving):
    seq_len = 20
    len_16 = serving.last_page_len_from_seq(seq_len, 16)
    len_6 = serving.last_page_len_from_seq(seq_len, 6)
    assert len_16 == 4
    assert len_6 == 2
    assert len_16 != len_6
    for page_size, last_len in ((16, len_16), (6, len_6)):
        assert isinstance(last_len, int) and not isinstance(last_len, bool)
        assert 0 < last_len <= page_size


def test_block_tables_trim_to_seq_and_stop_at_pad(serving):
    """Indices follow seq_len pages and ignore ids after the first pad.

    The stored table keeps the raw row, including pad and anything after it.
    A regression that counts every non-negative id, or that emits every valid
    block, would address the wrong KV pages.
    """
    block_tables = np.array(
        [
            [10, 11, 12, -1, 99],
            [7, 8, 9, -1, -1],
        ],
        dtype=np.int32,
    )
    seq_lens = np.array([20, 0], dtype=np.int32)
    paged = serving.block_tables_to_paged_kv(block_tables, seq_lens, page_size=16)
    np.testing.assert_array_equal(paged.block_tables, block_tables)
    np.testing.assert_array_equal(paged.paged_kv_indptr, [0, 2, 5])
    np.testing.assert_array_equal(paged.paged_kv_indices, [10, 11, 7, 8, 9])
    np.testing.assert_array_equal(paged.paged_kv_last_page_len, [4, 0])

    # Ids after the pad must not satisfy a longer sequence.
    with pytest.raises(ValueError, match="needs >="):
        serving.block_tables_to_paged_kv(
            np.array([[1, -1, 2, 3]], dtype=np.int32),
            np.array([48], dtype=np.int32),
            page_size=16,
        )


def test_block_tables_rejects_malformed_kv_inputs(serving):
    tables = np.array([[10, 11, -1]], dtype=np.int32)
    with pytest.raises(ValueError, match="rank-2"):
        serving.block_tables_to_paged_kv(np.array([10, 11, -1]), [16], page_size=16)
    with pytest.raises(ValueError, match="seq_lens length"):
        serving.block_tables_to_paged_kv(tables, [16, 16], page_size=16)
    with pytest.raises(ValueError, match="non-negative"):
        serving.block_tables_to_paged_kv(tables, [-1], page_size=16)
    with pytest.raises(ValueError, match="page_size"):
        serving.last_page_len_from_seq(5, 0)
    with pytest.raises(ValueError, match="page_size"):
        serving.block_tables_to_paged_kv(tables, [20], page_size=-4)


def test_attach_paged_kv_keeps_unrelated_extras(serving):
    original = {"enabled": {"mlp_layer_0"}, "extras": {"note": "keep", "page_size": 1}}
    meta = serving.attach_paged_kv_to_step_meta(
        original,
        block_tables=[[3, 4, -1]],
        seq_lens=[16],
        page_size=16,
        slot_mapping=[100],
    )
    assert original["extras"] == {"note": "keep", "page_size": 1}
    assert meta["extras"]["note"] == "keep"
    assert meta["extras"]["page_size"] == 16
    assert meta["extras"]["paged_kv"]["paged_kv_indices"] == [3]
    np.testing.assert_array_equal(meta["extras"]["paged_kv_last_page_len"], [16])
    np.testing.assert_array_equal(meta["extras"]["paged_kv"]["slot_mapping"], [100])


@pytest.fixture
def kv_trace(serving):
    from yirage.serving.kv_meta import KvLifetimeTrace

    trace = KvLifetimeTrace()
    trace.register((7, 1))
    return trace


def test_kv_trace_shared_prefix_and_overlapping_batches(kv_trace):
    from yirage.serving.kv_meta import block_tables_to_paged_kv

    page = (7, 1)
    kv_trace.retain(page, "prefix")
    kv_trace.retain(page, "request")
    batch = block_tables_to_paged_kv([[7, -1], [7, 99]], [16, 8])
    a = kv_trace.begin_read(batch, {7: 1})
    b = kv_trace.begin_read(batch, {7: 1})
    kv_trace.release(page, "request")
    with pytest.raises(ValueError, match="owner"):
        kv_trace.reclaim(page)
    kv_trace.release(page, "prefix")
    kv_trace.end_read(b)
    with pytest.raises(ValueError, match="read"):
        kv_trace.reclaim(page)
    kv_trace.end_read(a)
    kv_trace.reclaim(page)
    kv_trace.finish()


@pytest.mark.parametrize("ready_first", [True, False])
def test_kv_trace_copy_has_independent_fences(kv_trace, ready_first):
    src, dst = (7, 1), (8, 1)
    kv_trace.begin_copy(src, dst)
    with pytest.raises(ValueError, match="ready"):
        kv_trace.retain(dst, "decode")
    with pytest.raises(ValueError, match="pending"):
        kv_trace.reclaim(dst)
    if ready_first:
        kv_trace.mark_ready(dst)
        kv_trace.retain(dst, "decode")
        with pytest.raises(ValueError, match="copy"):
            kv_trace.reclaim(src)
        kv_trace.release(dst, "decode")
        kv_trace.end_source(dst)
    else:
        kv_trace.end_source(dst)
        kv_trace.reclaim(src)
        kv_trace.register((7, 2))
        with pytest.raises(ValueError, match="ready"):
            kv_trace.begin_copy(dst, (9, 1))
        kv_trace.mark_ready(dst)
    kv_trace.reclaim(dst)
    kv_trace.finish()


def test_kv_trace_stale_completion_and_reuse(kv_trace):
    src, dst = (7, 1), (8, 1)
    with pytest.raises(ValueError, match="live"):
        kv_trace.begin_copy(src, (7, 2))
    kv_trace.begin_copy(src, dst)
    kv_trace.mark_ready(dst)
    with pytest.raises(ValueError, match="ready"):
        kv_trace.mark_ready(dst)
    kv_trace.end_source(dst)
    kv_trace.reclaim(dst)
    with pytest.raises(ValueError, match="generation"):
        kv_trace.register(dst)
    kv_trace.begin_copy(src, (8, 2))
    with pytest.raises(ValueError, match="stale"):
        kv_trace.end_source(dst)
    with pytest.raises(ValueError, match="unfinished"):
        kv_trace.finish()


def test_kv_trace_invalid_batch_is_atomic(kv_trace):
    from yirage.serving.kv_meta import block_tables_to_paged_kv

    batch = block_tables_to_paged_kv([[7, 8]], [17])
    with pytest.raises(ValueError, match="generation"):
        kv_trace.begin_read(batch, {7: 1})
    with pytest.raises(ValueError, match="stale"):
        kv_trace.begin_read(batch, {7: 1, 8: 1})
    kv_trace.reclaim((7, 1))
    kv_trace.finish()


def test_kv_trace_double_release_and_unknown_read(kv_trace):
    page = (7, 1)
    kv_trace.retain(page, "prefix")
    with pytest.raises(ValueError, match="owner"):
        kv_trace.retain(page, "prefix")
    kv_trace.release(page, "prefix")
    with pytest.raises(ValueError, match="owner"):
        kv_trace.release(page, "prefix")
    with pytest.raises(ValueError, match="read"):
        kv_trace.end_read(object())


def test_kv_trace_fanout_keeps_last_copy_pinned(kv_trace):
    src = (7, 1)
    for dst in [(8, 1), (9, 1)]:
        kv_trace.begin_copy(src, dst)
        kv_trace.mark_ready(dst)
    kv_trace.end_source((8, 1))
    with pytest.raises(ValueError, match="copy"):
        kv_trace.end_source((8, 1))
    with pytest.raises(ValueError, match="copy"):
        kv_trace.reclaim(src)
    kv_trace.end_source((9, 1))
    kv_trace.reclaim(src)
    kv_trace.finish()


def test_kv_trace_rejects_numeric_aliases(kv_trace):
    from yirage.serving.kv_meta import block_tables_to_paged_kv

    batch = block_tables_to_paged_kv([[7]], [8])
    with pytest.raises(ValueError, match="integer"):
        kv_trace.begin_read(batch, {7: True})
    with pytest.raises(ValueError, match="integer"):
        kv_trace.reclaim((7.0, 1))


def test_kv_policy_shared_prefix_and_stale_binding(serving):
    compile_kv_policy = serving.compile_kv_policy

    batch = serving.block_tables_to_paged_kv([[7, 2, 99], [7, 8, -1]], [6, 7], page_size=4)
    options = dict(generations={7: 1, 2: 4, 8: 2}, layout="NHD", dtype="float16")
    result = compile_kv_policy("identity", batch, **options)
    assert result.fallback_reason is None
    plan = result.plan
    assert plan.rows == (((7, 1), (2, 4)), ((7, 1), (8, 2)))
    assert len(plan.ir.pages) == len(plan.ir.accesses) == 3
    assert plan.ir.pages[0].owners == (("row:0", None), ("row:1", None))
    assert [(p.start, p.stop) for p in plan.ir.pages] == [(0, 4), (4, 6), (4, 7)]
    assert all(a.destination is None for a in plan.ir.accesses)
    assert plan.bind(batch, **options).plan is plan
    for change in ({"dtype": "float32"}, {"layout": "HND"}, {"generations": {}}):
        assert plan.bind(batch, **{**options, **change}).plan is None
    wider = serving.block_tables_to_paged_kv([[7, 2, 99], [7, 8, -1]], [6, 7], page_size=8)
    assert plan.bind(wider, **options).plan is None
    options["generations"][7] += 1
    stale = plan.bind(batch, **options)
    assert stale.plan is None and stale.fallback_reason
    assert plan.rows[0][0] == (7, 1)


@pytest.mark.parametrize(
    "case",
    [
        "unsupported",
        "precision",
        "layout",
        "missing",
        "boolean",
        "alias",
        "empty",
        "indices",
        "offsets",
        "tail",
        "mutated_table",
        "conflicting_range",
    ],
)
def test_kv_policy_fallback(serving, case):
    compile_kv_policy = serving.compile_kv_policy

    tables = [[1, 2], [1, 3]]
    lengths = [6, 7]
    if case == "alias":
        tables[0][1] = 1
    if case == "conflicting_range":
        lengths[1] = 2
    if case == "empty":
        lengths[0] = 0
    batch = serving.block_tables_to_paged_kv(tables, lengths, page_size=4)
    for name, array in (
        ("indices", batch.paged_kv_indices),
        ("offsets", batch.paged_kv_indptr),
        ("tail", batch.paged_kv_last_page_len),
        ("mutated_table", batch.block_tables),
    ):
        if case == name:
            array.flat[0] += 1
    before = batch.to_dict()
    generations = {1: 1, 2: 1, 3: 1}
    if case == "missing":
        del generations[2]
    if case == "boolean":
        generations[1] = True
    result = compile_kv_policy(
        "evict" if case == "unsupported" else "identity",
        batch,
        generations=generations,
        layout="unknown" if case == "layout" else "HND",
        dtype="int4" if case == "precision" else "float32",
    )
    assert result.plan is None and result.fallback_reason
    assert batch.to_dict() == before


@pytest.mark.parametrize("policy", ["identity", "int8", "int4"])
def test_kv_policy_llama_greedy_cpu(serving, torch, policy):
    from inspect import signature
    from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

    compile_kv_policy = serving.compile_kv_policy

    # Compare contiguous model KV against model KV read in compiled page order.
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(17)
        model = (
            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    max_position_embeddings=32,
                )
            )
            .cpu()
            .eval()
        )
        cache_key = "cache" if "cache" in signature(model.forward).parameters else "past_key_values"
        tokens = torch.tensor([[1, 9, 7, 2, 5]])
        baseline = model(tokens, use_cache=True)
        candidate = model(tokens, use_cache=True)
        for _ in range(4):
            layer = getattr(candidate, cache_key).layers[0]
            length = layer.keys.shape[-2]
            blocks = list(reversed(range((length + 1) // 2)))
            batch = serving.block_tables_to_paged_kv([blocks], [length], page_size=2)
            opts = dict(generations={b: 1 for b in blocks}, layout="HND", dtype="float32")
            result = compile_kv_policy(policy, batch, **opts)
            assert result.plan is not None
            bound = result.plan.bind(batch, **opts)
            assert bound.plan is not None

            pages = {
                (b, 1): (k.squeeze(0), v.squeeze(0))
                for b, k, v in zip(
                    blocks, layer.keys.split(2, dim=-2), layer.values.split(2, dim=-2)
                )
            }
            if policy != "identity":
                encoded = bound.plan.quantize_cpu(batch, pages, **opts)
                pages = {ref: (k.dequantize(), v.dequantize()) for ref, (k, v) in encoded.items()}

            def read_pages(index):
                return torch.cat(
                    [pages[ref][index] for ref in bound.plan.rows[0]], dim=-2
                ).unsqueeze(0)

            cache = DynamicCache()
            cache.update(read_pages(0), read_pages(1), 0)
            token = baseline.logits[:, -1].argmax(-1, keepdim=True)
            baseline = model(token, use_cache=True, **{cache_key: getattr(baseline, cache_key)})
            candidate = model(token, use_cache=True, **{cache_key: cache})
            if policy == "identity":
                torch.testing.assert_close(candidate.logits, baseline.logits, rtol=0, atol=0)
                assert torch.equal(candidate.logits.argmax(-1), baseline.logits.argmax(-1))
            else:
                # Fixed-input logit drift on this seeded fixture only.
                error = (candidate.logits - baseline.logits).norm() / baseline.logits.norm()
                assert torch.equal(candidate.logits.argmax(-1), baseline.logits.argmax(-1))
                assert error < (0.01 if policy == "int8" else 0.10)


def test_kv_policy_rejects_missing_budget_and_cross_policy_params(serving):
    batch = serving.block_tables_to_paged_kv([[1, 2]], [6], page_size=4)
    opts = dict(generations={1: 1, 2: 1}, layout="HND", dtype="float32")
    compile_kv_policy = serving.compile_kv_policy

    for policy in ("snapkv", "quest"):
        missing = compile_kv_policy(policy, batch, **opts)
        assert missing.plan is None and "budget" in missing.fallback_reason
    for policy, extra in (
        ("identity", {"budget": 1}),
        ("int8", {"window": 2}),
        ("int4", {"quant_bits": 4}),
        ("quest", {"budget": 2, "window": 2}),
        ("quest", {"budget": 2, "pool_kernel": 3}),
    ):
        rejected = compile_kv_policy(policy, batch, **extra, **opts)
        assert rejected.plan is None and rejected.fallback_reason


def test_kv_policy_rejects_block_key_alias_and_reordered_batch(serving):
    batch = serving.block_tables_to_paged_kv([[1, 2]], [8], page_size=4)
    opts = dict(layout="NHD", dtype="float32")
    compile_kv_policy = serving.compile_kv_policy

    for key in (True, 1.0):
        result = compile_kv_policy("identity", batch, generations={key: 1, 2: 1}, **opts)
        assert result.plan is None and result.fallback_reason
    opts["generations"] = {1: 1, 2: 1}
    plan = compile_kv_policy("identity", batch, **opts).plan
    for table, length in (([2, 1], 8), ([1, 2], 7)):
        changed = serving.block_tables_to_paged_kv([table], [length], page_size=4)
        assert plan.bind(changed, **opts).plan is None


def test_kv_policy_rejects_negative_generation_and_non_int32_metadata(serving):
    """A freed-block sentinel or a widened metadata array must not compile.

    Generation 0 is a live first allocation. Negative generations, negative
    physical ids, and int64 views would otherwise address the wrong page or
    wrap when later code assumes int32.
    """
    from dataclasses import replace

    import numpy as np

    batch = serving.block_tables_to_paged_kv([[1, 2]], [6], page_size=4)
    compile_kv_policy = serving.compile_kv_policy
    opts = dict(layout="HND", dtype="float32")
    before = batch.to_dict()

    live = compile_kv_policy("identity", batch, generations={1: 0, 2: 0}, **opts)
    assert live.plan is not None and live.fallback_reason is None
    assert live.plan.rows == (((1, 0), (2, 0)),)

    for generations, fragment in (
        ({1: -1, 2: 1}, "invalid generation"),
        ({1: 1, 2: 1, -3: 1}, "invalid physical block"),
    ):
        rejected = compile_kv_policy("identity", batch, generations=generations, **opts)
        assert rejected.plan is None and fragment in rejected.fallback_reason

    widened = replace(batch, seq_lens=batch.seq_lens.astype(np.int64))
    rejected = compile_kv_policy(
        "identity", widened, generations={1: 1, 2: 1}, **opts
    )
    assert rejected.plan is None and "int32" in rejected.fallback_reason
    assert batch.to_dict() == before


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_kv_quant_roundtrip_and_storage(serving, torch, bits, layout, dtype):
    batch = serving.block_tables_to_paged_kv([[5], [5]], [3, 3], page_size=4)
    opts = dict(generations={5: 2}, layout=layout, dtype=dtype)
    plan = serving.compile_kv_policy(f"int{bits}", batch, **opts).plan
    assert plan.ir.quantization.bits == bits
    x = torch.arange(4 * 2 * 5).view(4, 2, 5).to(getattr(torch, dtype)) - 10
    x[0, 0] = 0
    x[3] = float("nan")  # Padding must never contribute to scale or payload.
    if layout == "HND":
        x = x.transpose(0, 1)
    original = x.clone()
    pages = {(5, 2): (x, -x * 3)}
    result = plan.quantize_cpu(batch, pages, **opts)
    assert list(result) == [(5, 2)]
    torch.testing.assert_close(x, original, equal_nan=True)
    for encoded, source in zip(result[(5, 2)], pages[(5, 2)]):
        active = source.narrow(0 if layout == "NHD" else 1, 0, 3).float()
        assert encoded.nbytes == 6 * ((5 if bits == 8 else 3) + 4)
        assert encoded.scales.shape == active.shape[:-1] + (1,)
        assert encoded.scales.dtype == torch.float32
        assert encoded.payload.dtype == (torch.int8 if bits == 8 else torch.uint8)
        if bits == 4:
            assert torch.all(encoded.payload[..., -1] < 16)
        recon = encoded.dequantize()
        assert recon.shape == active.shape
        assert torch.all((active - recon).abs() <= encoded.scales * 0.50001 + 1e-6)
        assert not torch.count_nonzero(recon[0, 0])
        assert not encoded.payload.requires_grad and not encoded.scales.requires_grad


def test_kv_quant_int4_encoding(serving, torch):
    batch = serving.block_tables_to_paged_kv([[2]], [1])
    opts = dict(generations={2: 1}, layout="NHD", dtype="float32")
    plan = serving.compile_kv_policy("int4", batch, **opts).plan
    x = torch.tensor([[[-7.0, -1.0, 0.0, 1.0, 7.0]]], requires_grad=True)
    key, value = plan.quantize_cpu(batch, {(2, 1): (x, x)}, **opts)[(2, 1)]
    assert key.payload.tolist() == [[[0xF9, 0x10, 0x07]]]
    assert key.payload.data_ptr() != value.payload.data_ptr()
    assert not key.scales.requires_grad
    torch.testing.assert_close(key.dequantize(), x)


@pytest.mark.parametrize(
    "case", ["stale", "missing", "alias", "dtype", "short", "nan", "inf", "identity"]
)
def test_kv_quant_rejects_bad_inputs(serving, torch, case):
    batch = serving.block_tables_to_paged_kv([[2]], [2])
    opts = dict(generations={2: 1}, layout="NHD", dtype="float32")
    policy = "identity" if case == "identity" else "int8"
    plan = serving.compile_kv_policy(policy, batch, **opts).plan
    x = torch.ones(2, 1, 8)
    if case == "stale":
        opts["generations"][2] = 2
    if case in ("nan", "inf"):
        x[0, 0, 0] = float(case)
    if case == "dtype":
        x = x.half()
    if case == "short":
        x = x[:1]
    pages = {} if case == "missing" else {(2, True if case == "alias" else 1): (x, x)}
    with pytest.raises(ValueError):
        plan.quantize_cpu(batch, pages, **opts)


@pytest.mark.parametrize("policy,storage", [("int8", 33792), ("int4", 17408)])
def test_kv_quant_fp16_page_footprint(serving, torch, policy, storage):
    batch = serving.block_tables_to_paged_kv([[7]], [16])
    opts = dict(generations={7: 1}, layout="NHD", dtype="float16")
    rng = torch.Generator().manual_seed(17)
    pair = tuple(torch.randn(16, 8, 128, generator=rng).half() for _ in range(2))
    plan = serving.compile_kv_policy(policy, batch, **opts).plan
    encoded = plan.quantize_cpu(batch, {(7, 1): pair}, **opts)[(7, 1)]
    assert sum(t.nbytes for t in pair) == 65536
    actual = sum(t.untyped_storage().nbytes() for v in encoded for t in (v.payload, v.scales))
    assert actual == storage == sum(v.nbytes for v in encoded)
    error = torch.stack([v.dequantize() for v in encoded]) - torch.stack(pair).float()
    assert error.square().mean().sqrt() < (0.007 if policy == "int8" else 0.12)


def test_kv_execution_rejects_wrong_policy_and_page_layout(serving, torch):
    batch = serving.block_tables_to_paged_kv([[1, 2]], [6], page_size=4)
    opts = dict(generations={1: 1, 2: 1}, layout="HND", dtype="float32")
    identity = serving.compile_kv_policy("identity", batch, **opts).plan
    quantized = serving.compile_kv_policy("int8", batch, **opts).plan
    selected = serving.compile_kv_policy("snapkv", batch, budget=1, **opts).plan
    pages = {
        (1, 1): (torch.ones(2, 4, 3), torch.ones(2, 4, 3)),
        (2, 1): (torch.ones(2, 4, 3), torch.ones(2, 4, 3)),
    }
    query = torch.ones(2, 1, 3)
    with pytest.raises(ValueError, match="quantization"):
        identity.quantize_cpu(batch, pages, **opts)
    with pytest.raises(ValueError, match="quantization"):
        selected.quantize_cpu(batch, pages, **opts)
    with pytest.raises(ValueError, match="selection"):
        identity.select_cpu(batch, pages, [query], **opts)
    with pytest.raises(ValueError, match="selection"):
        quantized.select_cpu(batch, pages, [query], **opts)

    wide = dict(pages)
    wide[(2, 1)] = (torch.ones(3, 4, 3), torch.ones(3, 4, 3))
    with pytest.raises(ValueError, match="inconsistent"):
        selected.select_cpu(batch, wide, [query], **opts)
    mismatched = dict(pages)
    mismatched[(1, 1)] = (torch.ones(2, 4, 3), torch.ones(3, 4, 3))
    with pytest.raises(ValueError, match="head"):
        quantized.quantize_cpu(batch, mismatched, **opts)
    too_long = dict(pages)
    too_long[(1, 1)] = (torch.ones(2, 5, 3), torch.ones(2, 5, 3))
    with pytest.raises(ValueError, match="invalid CPU KV"):
        quantized.quantize_cpu(batch, too_long, **opts)
    poisoned = dict(pages)
    bad = torch.ones(2, 4, 3)
    bad[0, 0, 0] = float("nan")
    poisoned[(1, 1)] = (bad, torch.ones(2, 4, 3))
    with pytest.raises(ValueError, match="non-finite"):
        selected.select_cpu(batch, poisoned, [query], **opts)


def test_kv_quant_ir_rejects_writes_and_invalid_widths(serving):
    from dataclasses import replace

    batch = serving.block_tables_to_paged_kv([[4]], [16])
    plan = serving.compile_kv_policy(
        "int8", batch, generations={4: 1}, layout="HND", dtype="float16"
    ).plan
    ir = plan.ir
    with pytest.raises(ValueError, match="precision"):
        replace(ir, quantization=replace(ir.quantization, bits=3)).verify()
    with pytest.raises(ValueError, match="read-only"):
        replace(ir, accesses=(replace(ir.accesses[0], destination=(5, 1)),)).verify()
    with pytest.raises(ValueError, match="floating point"):
        replace(ir, pages=(replace(ir.pages[0], dtype="int8"),)).verify()


@pytest.mark.parametrize("policy", ["snapkv", "quest"])
@pytest.mark.parametrize("bits", [None, 8, 4])
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_kv_selection_long_prefix_isolation(serving, torch, policy, bits, layout):
    # Two requests share 4,096 tokens. Their queries favor opposite distant keys.
    size, n = 16, 4096
    blocks = list(reversed(range(n // size)))
    batch = serving.block_tables_to_paged_kv(
        [blocks + [300], blocks + [301]], [n + 2, n + 2], page_size=size
    )
    keys = torch.zeros(2, n, 3)
    keys[:, 37, 0], keys[:, 3079, 0] = 32, -32
    values = keys * 2
    pages = {(b, 1): (k, v) for b, k, v in zip(blocks, keys.split(size, 1), values.split(size, 1))}
    for b in [300, 301]:
        tail = torch.zeros(2, size, 3)
        tail[:, 2:] = float("nan")
        pages[(b, 1)] = (tail, tail)
    if layout == "NHD":
        pages = {ref: (k.transpose(0, 1), v.transpose(0, 1)) for ref, (k, v) in pages.items()}
    opts = dict(generations={b: 1 for b, _ in pages}, layout=layout, dtype="float32")
    window = 2 if policy == "snapkv" else 1
    budget = 3 if policy == "snapkv" else 2
    plan = serving.compile_kv_policy(
        policy, batch, budget=budget, window=window, quant_bits=bits, **opts
    ).plan
    assert plan.ir.selection.policy == policy
    q = torch.zeros(2, window, 3)
    q[0, :, 0], q[1, :, 0] = 1, -1
    rows = plan.select_cpu(batch, pages, [q, -q], **opts)
    for row, targets in zip(rows, ((37, 3079), (3079, 37))):
        assert row.positions.shape == (2, 3 if policy == "snapkv" else 18)
        assert row.positions[:, -2:].tolist() == [[n, n + 1], [n, n + 1]]
        val = row.value.dequantize() if bits else row.value
        for head, target in enumerate(targets):
            idx = row.positions[head].tolist().index(target)
            assert val[head, idx, 0] == values[head, target, 0]
    assert torch.count_nonzero(keys) == 4
    opts["generations"][blocks[0]] = 2
    with pytest.raises(ValueError, match="generation"):
        plan.select_cpu(batch, pages, [q, -q], **opts)


@pytest.mark.parametrize("policy", ["snapkv", "quest"])
def test_kv_selection_ties_and_guardrails(serving, torch, policy):
    batch = serving.block_tables_to_paged_kv([[0, 1, 2]], [6], page_size=2)
    opts = dict(generations={0: 1, 1: 1, 2: 1}, layout="HND", dtype="float32")
    x = torch.zeros(1, 2, 1)
    pages = {(b, 1): (x, x) for b in range(3)}
    q = torch.ones(1, 1, 1)
    plan = serving.compile_kv_policy(policy, batch, budget=2, **opts).plan
    (out,) = plan.select_cpu(batch, pages, [q], **opts)
    assert out.positions.tolist() == ([[0, 5]] if policy == "snapkv" else [[0, 1, 4, 5]])
    for queries in ([], [q * float("nan")], [q.expand(2, 1, 1)]):
        with pytest.raises(ValueError):
            plan.select_cpu(batch, pages, queries, **opts)
    for bad in (
        dict(budget=0),
        dict(budget=True),
        dict(budget=2, window=3),
        dict(budget=2, pool_kernel=2),
        dict(budget=2, quant_bits=3),
    ):
        assert serving.compile_kv_policy(policy, batch, **bad, **opts).plan is None
    full = serving.compile_kv_policy(policy, batch, budget=9, **opts).plan
    assert full.select_cpu(batch, pages, [q], **opts)[0].positions.tolist() == [list(range(6))]


def test_kv_selection_quest_envelope_and_snapkv_pooling(serving, torch):
    batch = serving.block_tables_to_paged_kv([[0, 1, 2]], [6], page_size=2)
    opts = dict(generations={0: 1, 1: 1, 2: 1}, layout="HND", dtype="float32")
    keys = torch.tensor(
        [[[6.0, 0.0], [0.0, -6.0], [5.0, -5.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]
    )
    pages = {(i, 1): (x, x) for i, x in enumerate(keys.split(2, 1))}
    q = torch.tensor([[[1.0, -1.0]]])
    # Page 0's bound is 12, although the best actual dot product is 10 on page 1.
    quest = serving.compile_kv_policy("quest", batch, budget=2, **opts).plan
    assert quest.select_cpu(batch, pages, [q], **opts)[0].positions.tolist() == [[0, 1, 4, 5]]
    snap = serving.compile_kv_policy("snapkv", batch, budget=4, pool_kernel=3, **opts).plan
    assert snap.select_cpu(batch, pages, [q], **opts)[0].positions.tolist() == [[1, 2, 3, 5]]


@pytest.mark.parametrize("policy", ["snapkv", "quest"])
@pytest.mark.parametrize("tokens", [256, 1024, 4096])
def test_kv_selection_attention_reference(serving, torch, policy, tokens):
    """A fixed 4K stress case. Score a later query than SnapKV's observation."""
    from torch.nn.functional import scaled_dot_product_attention

    rng = torch.Generator().manual_seed(53)
    heads, length, width, size = 8, 4096, 32, 16
    k = torch.randn(heads, length, width, generator=rng)
    v = torch.randn(heads, length, width, generator=rng)
    q = torch.randn(heads, 1, width, generator=rng)
    targets = torch.arange(heads) * 379 + 17
    k[torch.arange(heads), targets] = q[:, 0] * 1.7
    obs = q + 0.3 * torch.randn(heads, 8, width, generator=rng)
    blocks = list(range(length // size))
    pages = {(i, 1): pair for i, pair in enumerate(zip(k.split(size, 1), v.split(size, 1)))}
    batch = serving.block_tables_to_paged_kv([blocks], [length], page_size=size)
    opts = dict(generations={i: 1 for i in blocks}, layout="HND", dtype="float32")
    params = (
        dict(window=8, budget=tokens, pool_kernel=3)
        if policy == "snapkv"
        else dict(budget=tokens // size)
    )
    plan = serving.compile_kv_policy(policy, batch, **params, **opts).plan
    (selected,) = plan.select_cpu(batch, pages, [obs if policy == "snapkv" else q], **opts)
    assert selected.positions.shape == (heads, tokens)
    assert torch.all(selected.positions[:, 1:] > selected.positions[:, :-1])
    indices = selected.positions.unsqueeze(-1).expand(-1, -1, width)
    torch.testing.assert_close(selected.key, k.gather(1, indices))
    torch.testing.assert_close(selected.value, v.gather(1, indices))
    full = scaled_dot_product_attention(q, k, v)
    sparse = scaled_dot_product_attention(q, selected.key, selected.value)
    mask = torch.zeros(heads, 1, length, dtype=torch.bool)
    mask.scatter_(2, selected.positions.unsqueeze(1), True)
    torch.testing.assert_close(
        sparse, scaled_dot_product_attention(q, k, v, attn_mask=mask), atol=1e-5, rtol=1e-5
    )
    best = (q @ k.transpose(-1, -2)).argmax(-1)
    hits = (selected.positions == best).any(-1).sum().item()
    drift = ((sparse - full).norm() / full.norm()).item()
    print(f"{policy} {tokens}: top-1 hits {hits}/{heads}, relative L2 {drift:.6f}")
    assert hits == heads
    if tokens == length:
        torch.testing.assert_close(sparse, full)
    assert torch.isfinite(sparse).all()


def test_kv_selection_snapkv_causal_window(serving, torch):
    batch = serving.block_tables_to_paged_kv([[7]], [4], page_size=4)
    opts = dict(generations={7: 1}, layout="HND", dtype="float32")
    keys = torch.tensor([[[4.0, 0.0], [0.0, 2.0], [0.0, 0.0], [100.0, 0.0]]])
    q = torch.eye(2).unsqueeze(0)
    # The huge last key is in the future for the first observation.
    plan = serving.compile_kv_policy("snapkv", batch, budget=3, window=2, **opts).plan
    (row,) = plan.select_cpu(batch, {(7, 1): (keys, keys)}, [q], **opts)
    assert row.positions.tolist() == [[0, 2, 3]]


def test_kv_migration_pool_scoped_dependencies(serving):
    from dataclasses import replace
    from yirage.serving.plan import KvPage, KvAccess, KvStatePlan

    src = KvPage(("decode", 7, 1), "a", 0, 8, "NHD", "float32", "input", "input", reclaim="free")
    dst = replace(src, ref=("prefill", 7, 1), allocated="reserve", ready="visible", reclaim=None)
    reused = replace(src, ref=("decode", 7, 2), allocated="next", ready="next", reclaim=None)
    plan = KvStatePlan(
        (src, dst, reused),
        (KvAccess(src.ref, "issue", "done", dst.ref),),
        (
            ("input", ()),
            ("reserve", ()),
            ("issue", ("input", "reserve")),
            ("visible", ("issue",)),
            ("done", ("issue",)),
            ("free", ("done",)),
            ("next", ("free",)),
        ),
    )
    plan.verify()
    with pytest.raises(ValueError, match="must precede"):
        replace(plan, events=plan.events[:-1] + (("next", ("visible",)),)).verify()
    with pytest.raises(ValueError, match="duplicate"):
        replace(plan, pages=(src, replace(dst, ref=src.ref))).verify()


@pytest.mark.parametrize("ready_first", [True, False])
def test_kv_migration_fences_and_batch_pin(serving, ready_first):
    from yirage.serving.kv_meta import KvLifetimeTrace

    trace = KvLifetimeTrace()
    src, dst = ("a", 3, 1), ("b", 3, 1)
    trace.register(src)
    trace.begin_copy(src, dst)
    batch = serving.block_tables_to_paged_kv([[3]], [8])
    if ready_first:
        trace.mark_ready(dst)
        with pytest.raises(ValueError, match="copy"):
            trace.reclaim(src)
        trace.end_source(dst)
    else:
        trace.end_source(dst)
        with pytest.raises(ValueError, match="ready"):
            trace.begin_read(batch, {3: 1}, pool="b")
        trace.mark_ready(dst)
    ticket = trace.begin_read(batch, {3: 1}, pool="b")
    trace.reclaim(src)
    with pytest.raises(ValueError, match="read"):
        trace.reclaim(dst)
    trace.end_read(ticket)
    trace.reclaim(dst)
    trace.finish()


@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_kv_migration_async_round_trip(serving, torch, layout):
    from concurrent.futures import ThreadPoolExecutor

    src, dst, back = ("hot", 7, 1), ("cold", 7, 1), ("hot", 7, 2)
    key = torch.arange(64, dtype=torch.float32).reshape(4, 2, 8)
    if layout == "HND":
        key = key.transpose(0, 1)
    value = -key
    with ThreadPoolExecutor(max_workers=2) as workers:
        transfer = serving.CpuKvMigration(workers)
        transfer.register(src, key, value, layout=layout)
        transfer.retain(src, "prefix")
        with transfer.read(src):
            outbound = transfer.submit(src, dst)
            with pytest.raises(ValueError, match="ready"):
                with transfer.read(dst):
                    pytest.fail("pending copy was visible")
            transfer.complete(dst)
            with pytest.raises(ValueError, match="owner"):
                transfer.reclaim(src)
            transfer.release(src, "prefix")
            with pytest.raises(ValueError, match="read"):
                transfer.reclaim(src)
        transfer.reclaim(src)
        inbound = transfer.submit(dst, back)
        assert inbound.pages[1].logical_id == outbound.pages[0].logical_id
        transfer.complete(back)
        transfer.reclaim(dst)
        with transfer.read(back) as (k, v):
            assert torch.equal(k, key) and torch.equal(v, value)
            assert k.data_ptr() != key.data_ptr() and v.data_ptr() != value.data_ptr()
        with pytest.raises(ValueError, match="stale"):
            transfer.complete(dst)
        transfer.finish()


def test_kv_migration_cancel_queued_and_retry(serving, torch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    src, dst = ("hot", 0, 0), ("cold", 0, 0)
    x = torch.ones(2, 1, 3)
    gate = Event()
    with ThreadPoolExecutor(max_workers=1) as workers:
        blocker = workers.submit(gate.wait, 15)
        try:
            transfer = serving.CpuKvMigration(workers)
            transfer.register(src, x, x, layout="NHD")
            transfer.submit(src, dst)
            with pytest.raises(ValueError, match="copy"):
                transfer.reclaim(src)
            with pytest.raises(ValueError, match="unfinished"):
                transfer.finish()
            transfer.cancel(dst)
            with pytest.raises(ValueError, match="generation"):
                transfer.submit(src, dst)
        finally:
            gate.set()
        assert blocker.result()
        retry = ("cold", 0, 1)
        transfer.submit(src, retry)
        with pytest.raises(ValueError, match="stale"):
            transfer.complete(dst)
        transfer.complete(retry)
        transfer.reclaim(src)
        transfer.finish()


def test_kv_migration_rejected_submit_unpins_source(serving, torch):
    from concurrent.futures import ThreadPoolExecutor

    workers = ThreadPoolExecutor(max_workers=1)
    transfer = serving.CpuKvMigration(workers)
    workers.shutdown()
    x = torch.ones(2, 1, 3)
    src = ("hot", 2, 1)
    transfer.register(src, x, x, layout="NHD")
    with pytest.raises(RuntimeError):
        transfer.submit(src, ("cold", 2, 1))
    transfer.reclaim(src)
    transfer.finish()


def test_kv_migration_fanout_cancel_after_worker_exit(serving, torch):
    from concurrent.futures import ThreadPoolExecutor

    src, a, b = ("decode", 7, 2), ("host", 7, 1), ("prefill", 7, 1)
    x = torch.randn(4, 2, 8)
    with ThreadPoolExecutor(max_workers=1) as workers:
        transfer = serving.CpuKvMigration(workers)
        transfer.register(src, x, x, layout="NHD", logical_id="prefix", start=16)
        transfer.submit(src, a)
        plan = transfer.submit(src, b)
        assert (plan.pages[1].start, plan.pages[1].stop) == (16, 20)
        # A single worker executes this after the two copies. Neither is published yet.
        workers.submit(torch.get_num_threads).result(timeout=10)
        transfer.cancel(a)
        with pytest.raises(ValueError, match="stale"):
            transfer.complete(a)
        with pytest.raises(ValueError, match="copy"):
            transfer.reclaim(src)
        transfer.complete(b)
        transfer.reclaim(src)
        with transfer.read(b) as (key, value):
            torch.testing.assert_close(key, x)
            torch.testing.assert_close(value, x)
        transfer.finish()


def test_kv_migration_invalid_ref_and_wrong_controller(serving, torch):
    from concurrent.futures import ThreadPoolExecutor

    x = torch.ones(2, 1, 3)
    ref = ("a", 2, 1)
    with ThreadPoolExecutor(max_workers=1) as workers:
        transfer = serving.CpuKvMigration(workers)
        for invalid in ((" ", 2, 1), ("a", 2, True), (2, 1)):
            with pytest.raises(ValueError):
                transfer.register(invalid, x, x, layout="NHD")
        transfer.register(ref, x, x, layout="NHD")
        with pytest.raises(RuntimeError, match="controller"):
            workers.submit(transfer.reclaim, ref).result(timeout=10)
        with pytest.raises(RuntimeError, match="controller"):
            workers.submit(transfer.finish).result(timeout=10)
        transfer.reclaim(ref)


def test_kv_migration_executor_cancellation_never_publishes(serving, torch):
    from concurrent.futures import CancelledError, ThreadPoolExecutor
    from threading import Event

    gate = Event()
    src, dst = ("hot", 1, 0), ("cold", 1, 0)
    x = torch.ones(2, 1, 3)
    with ThreadPoolExecutor(max_workers=1) as workers:
        workers.submit(gate.wait, 15)
        try:
            transfer = serving.CpuKvMigration(workers)
            transfer.register(src, x, x, layout="NHD")
            transfer.submit(src, dst)
            workers.shutdown(wait=False, cancel_futures=True)
            with pytest.raises(CancelledError):
                transfer.complete(dst)
            with pytest.raises(ValueError, match="stale"):
                with transfer.read(dst):
                    pytest.fail("cancelled page was visible")
            transfer.reclaim(src)
            transfer.finish()
        finally:
            gate.set()


def _search_case(serving, torch, seed, *, exact=False, layout="NHD"):
    rng = torch.Generator().manual_seed(seed)
    pair = tuple(torch.randn(16, 2, 32, generator=rng).half() for _ in range(2))
    if exact:
        pair = tuple(t.sign() for t in pair)
    if layout == "HND":
        pair = tuple(t.transpose(0, 1) for t in pair)
    # Two requests share one page. Only the first 11 tokens are active.
    batch = serving.block_tables_to_paged_kv([[3], [3]], [11, 11])
    queries = tuple(torch.randn(2, 1, 32, generator=rng) for _ in range(2))
    return serving.KvSearchCase(batch, {(3, 1): pair}, queries, {3: 1}, layout, "float16")


@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_kv_search_verified_bytes_and_attention(serving, torch, layout):
    train = {"a": _search_case(serving, torch, 1, layout=layout)}
    held = {"b": _search_case(serving, torch, 2, layout=layout)}
    result = serving.search_kv_cpu(train, held, max_relative_l2=0.03)
    print(result)
    assert result.policy == "int8" and result.fallback_reason is None
    assert result.verified_bytes == 11 * 2 * (32 + 4) * 2
    assert result.baseline_bytes == 11 * 2 * 32 * 2 * 2
    assert 0 < result.worst_relative_l2 <= 0.03
    assert result.shortlist == ("int8",)


def test_kv_search_holdout_veto_no_second_choice(serving, torch):
    train = {"a": _search_case(serving, torch, 1, exact=True)}
    held = {"b": _search_case(serving, torch, 2, exact=True)}
    good = serving.search_kv_cpu(train, held, max_relative_l2=0.03)
    assert good.shortlist == ("int4", "int8") and good.policy == "int4"
    held["c"] = _search_case(serving, torch, 3)
    veto = serving.search_kv_cpu(train, held, max_relative_l2=0.03)
    assert veto.shortlist == good.shortlist
    assert veto.policy == "identity" and "held-out" in veto.fallback_reason
    assert veto.worst_relative_l2 > 0.03


def test_kv_search_rejects_invalid_feedback(serving, torch):
    case = _search_case(serving, torch, 3)
    other = _search_case(serving, torch, 4)
    search = serving.search_kv_cpu
    for held in ({}, {"a": other}, {"b": case}):
        with pytest.raises(ValueError):
            search({"a": case}, held, max_relative_l2=0.1)
    with pytest.raises(ValueError):
        search({}, {"b": other}, max_relative_l2=0.1)
    for train, held in (
        ({"": case}, {"b": other}),
        ({"  ": case}, {"b": other}),
        ({"a": case}, {"": other}),
        ({"a": object()}, {"b": other}),
    ):
        with pytest.raises(ValueError, match="named"):
            search(train, held, max_relative_l2=0.1)
    for limit in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            search({"a": case}, {"b": other}, max_relative_l2=limit)
    strict = search({"a": case}, {"b": other}, max_relative_l2=0)
    assert strict.policy == "identity" and not strict.shortlist
    other.generations[3] += 1
    bad = search({"a": case}, {"b": other}, max_relative_l2=1)
    assert bad.policy == "identity" and "missing" in bad.fallback_reason
    case.queries[1].fill_(float("nan"))
    invalid = search({"a": case}, {"b": other}, max_relative_l2=1)
    assert invalid.policy == "identity" and not invalid.shortlist


def test_kv_search_split_storage_and_no_savings(serving, torch):
    from dataclasses import replace

    case = _search_case(serving, torch, 3)
    other = _search_case(serving, torch, 4)
    search = serving.search_kv_cpu
    for copy in (
        replace(other, queries=tuple(q.detach() for q in case.queries)),
        replace(other, pages={(3, 1): tuple(t[:, :, :] for t in case.pages[(3, 1)])}),
    ):
        with pytest.raises(ValueError, match="disjoint"):
            search({"a": case}, {"b": copy}, max_relative_l2=1)
    narrow = replace(
        other,
        pages={(3, 1): tuple(t[:, :, :2] for t in other.pages[(3, 1)])},
        queries=tuple(q[:, :, :2] for q in other.queries),
    )
    result = search({"a": case}, {"b": narrow}, max_relative_l2=1)
    assert result.policy == "identity" and "no active storage saving" in result.fallback_reason
