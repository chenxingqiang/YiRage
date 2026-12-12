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


def test_kv_policy_llama_greedy_cpu(serving, torch):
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
            result = compile_kv_policy("identity", batch, **opts)
            assert result.plan is not None
            bound = result.plan.bind(batch, **opts)
            assert bound.plan is not None

            def read_pages(tensor):
                physical = dict(zip(blocks, tensor.split(2, dim=-2)))
                return torch.cat([physical[b] for b, _ in bound.plan.rows[0]], dim=-2)

            cache = DynamicCache()
            cache.update(read_pages(layer.keys), read_pages(layer.values), 0)
            token = baseline.logits[:, -1].argmax(-1, keepdim=True)
            baseline = model(token, use_cache=True, **{cache_key: getattr(baseline, cache_key)})
            candidate = model(token, use_cache=True, **{cache_key: cache})
            torch.testing.assert_close(candidate.logits, baseline.logits, rtol=0, atol=0)
            assert torch.equal(candidate.logits.argmax(-1), baseline.logits.argmax(-1))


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
