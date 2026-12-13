# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S12: SGLang ForwardBatch full-path MLP RF e2e (torch; sglang when installed)."""

from __future__ import annotations

import pytest

from serving_test_utils import sglang_available, serving, torch  # noqa: F401


def test_torch_sglang_mlp_rf_e2e_partial_radix(serving):
    batch = serving.SglangForwardBatchSpec(
        extend_seq_lens=[0, 3, 0],
        seq_lens=[8, 12, 16],
    )
    report = serving.run_torch_sglang_mlp_rf_e2e(
        forward_batch=batch,
        hidden_size=16,
        intermediate_size=32,
        batch=3,
        bench=False,
    )
    assert report.parity_ok
    assert report.radix_partial
    assert report.used_rf_mlp


def test_torch_sglang_mlp_rf_e2e_all_radix_hit(serving):
    batch = serving.SglangForwardBatchSpec(
        extend_seq_lens=[0, 0],
        seq_lens=[4, 4],
    )
    report = serving.run_torch_sglang_mlp_rf_e2e(
        forward_batch=batch,
        hidden_size=8,
        intermediate_size=16,
        batch=2,
        bench=False,
    )
    assert report.parity_ok
    assert report.radix_all_hit
    assert not report.used_rf_mlp


def test_torch_sglang_hybrid_full_e2e_with_kv(serving):
    batch = serving.SglangForwardBatchSpec(
        extend_seq_lens=[0, 3, 0, 0],
        seq_lens=[32, 18, 24, 16],
        block_tables=[[1, 2, -1], [3, 4, -1], [5, 6, -1], [7, 8, -1]],
        page_size=16,
    )
    report = serving.run_torch_sglang_hybrid_full_e2e(
        forward_batch=batch,
        num_layers=3,
        max_rf_mlp_layers=2,
        hidden_size=16,
        intermediate_size=32,
        batch=4,
        bench=False,
    )
    assert report.parity_ok
    assert report.rf_layer_ids == [0, 1]
    meta = batch.as_meta(enabled={"mlp_layer_0"})
    assert "paged_kv" in meta["extras"]


def test_sglang_e2e_auto_returns_report(serving):
    report = serving.run_sglang_mlp_rf_e2e_auto(
        hidden_size=16,
        intermediate_size=32,
        batch=2,
        bench=False,
    )
    assert report.parity_ok


@pytest.mark.skipif(not sglang_available(), reason="requires installed sglang")
def test_sglang_qwen2_mlp_rf_e2e(serving):
    pytest.importorskip("transformers")
    report = serving.run_sglang_qwen2_mlp_rf_e2e(
        hidden_size=64,
        intermediate_size=128,
        batch=2,
        bench=False,
    )
    assert report.plugin == "SglangQwen2MlpRfHook"
    assert report.parity_ok


def test_rf_inspect_version_s12(serving):
    assert serving.RuntimeFusion([]).inspect()["version"] == "s50"


def test_torch_sglang_partial_radix_tiny_parity(serving):
    batch = serving.SglangForwardBatchSpec(
        extend_seq_lens=[0, 1],
        seq_lens=[4, 4],
    )
    report = serving.run_torch_sglang_hybrid_full_e2e(
        forward_batch=batch,
        num_layers=2,
        max_rf_mlp_layers=2,
        hidden_size=8,
        intermediate_size=16,
        batch=2,
        bench=False,
    )
    assert report.parity_ok is True


@pytest.mark.skipif(not sglang_available(), reason="requires sglang")
def test_sglang_paged_policy_cross_engine(serving, torch):
    import sglang
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from yirage.serving.sglang_plugin import sglang_kv_snapshot

    assert sglang.__version__ == "1.0.0"
    pool = ReqToTokenPool(size=3, max_context_len=8, device="cpu", enable_memory_saver=False)
    alloc = PagedTokenToKVPoolAllocator(16, 4, torch.float32, "cpu", None, False)
    rows = pool.alloc_rows(2)
    ids = alloc.alloc(12).to(torch.int32)
    pool.write((rows[0], slice(0, 6)), torch.cat((ids[:4], ids[4:6])))
    pool.write((rows[1], slice(0, 6)), torch.cat((ids[:4], ids[8:10])))
    batch = ForwardBatch(
        ForwardMode.DECODE,
        2,
        torch.tensor([1, 2]),
        torch.tensor(rows),
        torch.tensor([6, 6]),
        torch.tensor([0, 0]),
        12,
    )
    generations = {int(ids[i]) // 4: 1 for i in (0, 4, 8)}
    row_gen = tuple(int(pool.req_generation[r]) for r in rows)
    snap = sglang_kv_snapshot(batch, pool, 4, expected_row_generations=row_gen)
    vllm_batch = serving.block_tables_to_paged_kv(
        [[int(ids[0]) // 4, int(ids[4]) // 4], [int(ids[0]) // 4, int(ids[8]) // 4]],
        [6, 6],
        page_size=4,
    )
    opts = dict(generations=generations, layout="HND", dtype="float32")
    pages = {(i, 1): (torch.randn(1, 4, 3), torch.randn(1, 4, 3)) for i in generations}
    queries = [torch.ones(1, 1, 3), -torch.ones(1, 1, 3)]
    for policy, kwargs in (
        ("identity", {}),
        ("int8", {}),
        ("int4", {}),
        ("snapkv", {"budget": 3, "quant_bits": 8}),
        ("quest", {"budget": 1, "quant_bits": 4}),
    ):
        a = serving.compile_kv_policy(policy, snap, **opts, **kwargs).plan
        b = serving.compile_kv_policy(policy, vllm_batch, **opts, **kwargs).plan
        assert a.rows == b.rows
        assert a.ir == b.ir
        if policy in ("snapkv", "quest"):
            for x, y in zip(
                a.select_cpu(snap, pages, queries, **opts),
                b.select_cpu(vllm_batch, pages, queries, **opts),
            ):
                assert torch.equal(x.positions, y.positions)
                assert torch.equal(x.key.payload, y.key.payload)
                assert torch.equal(x.value.payload, y.value.payload)
        elif policy in ("int8", "int4"):
            x = a.quantize_cpu(snap, pages, **opts)
            y = b.quantize_cpu(vllm_batch, pages, **opts)
            assert all(torch.equal(x[ref][0].payload, y[ref][0].payload) for ref in x)
    stale_generations = dict(generations)
    stale_generations[int(ids[0]) // 4] += 1
    identity = serving.compile_kv_policy("identity", snap, **opts).plan
    assert identity.bind(snap, **{**opts, "generations": stale_generations}).plan is None
    pool.free_rows([rows[0]])
    with pytest.raises(ValueError, match="free"):
        sglang_kv_snapshot(batch, pool, 4, expected_row_generations=row_gen)
    assert pool.alloc_rows(1) == [rows[0]]
    with pytest.raises(ValueError, match="generation"):
        sglang_kv_snapshot(batch, pool, 4, expected_row_generations=row_gen)
    pool.req_to_token[rows[0], 1] = 99
    with pytest.raises(ValueError, match="aligned"):
        sglang_kv_snapshot(
            batch,
            pool,
            4,
            expected_row_generations=tuple(int(pool.req_generation[r]) for r in rows),
        )
