# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S13: vLLM PagedAttention + full-layer MLP RF hook e2e (torch)."""

from __future__ import annotations

import numpy as np
import pytest

from serving_test_utils import serving, torch  # noqa: F401


def test_vllm_paged_kv_batch_spec_meta(serving):
    spec = serving.VllmPagedKvBatchSpec(
        block_tables=[[1, 2, -1], [3, 4, -1]],
        seq_lens=[32, 18],
        page_size=16,
    )
    meta = spec.as_rf_meta()
    assert "paged_kv" in meta["extras"]
    assert meta["extras"]["paged_kv"]["paged_kv_indptr"] == [0, 2, 4]


def test_paged_kv_batch_spec_keeps_engine_quota_and_trims_pages(serving):
    """The paged spec is the meta vLLM steps actually pass into RF.

    A zero SM budget must stay zero, caller quota must replace the 108/8
    default, and indices must stop at the pages ``seq_len`` needs.
    """
    tables = [[10, 11, 12, -1, 99], [7, 8, 9, -1, -1]]
    spec = serving.VllmPagedKvBatchSpec(
        block_tables=tables,
        seq_lens=[20, 16],
        page_size=16,
    )
    caller = {"total_sms": 32, "reserved_aux_sms": 4, "note": "engine"}
    meta = spec.as_rf_meta(sm_budget=0, extras=caller)
    assert meta is not caller
    assert meta["sm_budget"] == 0
    assert meta["page_size"] == 16
    assert meta["extras"]["total_sms"] == 32
    assert meta["extras"]["reserved_aux_sms"] == 4
    assert meta["extras"]["note"] == "engine"
    assert meta["extras"]["page_size"] == 16
    assert caller == {"total_sms": 32, "reserved_aux_sms": 4, "note": "engine"}

    paged = meta["extras"]["paged_kv"]
    assert paged["paged_kv_indptr"] == [0, 2, 3]
    assert paged["paged_kv_indices"] == [10, 11, 7]
    assert paged["paged_kv_last_page_len"] == [4, 16]
    assert paged["seq_lens"] == [20, 16]
    np.testing.assert_array_equal(meta["extras"]["paged_kv_indptr"], [0, 2, 3])
    np.testing.assert_array_equal(meta["block_tables"], tables)

    with pytest.raises(ValueError, match="needs >="):
        serving.VllmPagedKvBatchSpec(
            block_tables=[[1, -1, 2]],
            seq_lens=[48],
            page_size=16,
        ).as_rf_meta()


def test_torch_vllm_paged_full_layer_e2e(serving):
    report = serving.run_torch_vllm_paged_full_layer_e2e(
        num_layers=3,
        hidden_size=16,
        intermediate_size=32,
        batch=4,
        bench=False,
    )
    assert report.parity_ok
    assert report.all_layers_rf
    assert report.paged_kv_bridged
    assert report.rf_layer_ids == [0, 1, 2]
    assert report.plugin == "HybridModelOverride+PagedKv+TorchDecoderMlpRfHook"


def test_vllm_paged_auto_entry(serving):
    report = serving.run_vllm_paged_full_layer_e2e_auto(
        num_layers=2,
        hidden_size=8,
        intermediate_size=16,
        batch=2,
        bench=False,
    )
    assert report.parity_ok
    assert report.all_layers_rf


def test_rf_inspect_version_s13(serving):
    assert serving.RuntimeFusion([]).inspect()["version"] == "s50"


def test_torch_paged_full_layer_tiny_parity(serving):
    report = serving.run_torch_vllm_paged_full_layer_e2e(
        num_layers=2,
        hidden_size=8,
        intermediate_size=16,
        batch=2,
        paged_batch=serving.VllmPagedKvBatchSpec(
            block_tables=[[1, 2, -1], [3, 4, -1]],
            seq_lens=[32, 18],
            page_size=16,
        ),
        bench=False,
    )
    assert report.parity_ok is True
    if hasattr(report, "paged_kv_bridged"):
        assert report.paged_kv_bridged is True


def test_vllm_allocator_trace_shared_prefix_and_reuse(serving):
    import torch
    import vllm
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.request import Request, RequestStatus

    from yirage.serving.kv_meta import VllmAllocatorTrace, block_tables_to_paged_kv

    assert vllm.__version__.split("+")[0] == "0.26.0"
    if not hasattr(kv_cache_utils, "NONE_HASH"):
        kv_cache_utils.init_none_hash(sha256)
    hasher = kv_cache_utils.get_request_block_hasher(16, sha256)

    def request(name, tokens):
        return Request(name, tokens, SamplingParams(max_tokens=1), None, block_hasher=hasher)

    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    config = KVCacheConfig(4, [], [KVCacheGroupSpec(["layer"], spec)])
    capture = VllmAllocatorTrace()
    manager = KVCacheManager(config, 64, 16, 16, metrics_collector=capture)
    a = request("a", [1] * 16 + [2])
    b = request("b", [1] * 16 + [3])
    assert manager.allocate_slots(a, 17) is not None
    capture.checkpoint(manager, ["a"])
    shared = manager.get_block_ids("a")[0][0]
    hit, count, _ = manager.get_computed_blocks(b)
    assert count == 16
    assert manager.allocate_slots(b, 1, count, hit) is not None
    capture.checkpoint(manager, ["a", "b"])
    assert manager.get_block_ids("b")[0][0] == shared
    assert manager.block_pool.blocks[shared].ref_cnt == 2
    a.status = RequestStatus.FINISHED_ABORTED
    manager.free(a)
    capture.checkpoint(manager, ["b"])
    assert manager.block_pool.blocks[shared].ref_cnt == 1
    manager.free(b)
    capture.checkpoint(manager, [])
    assert manager.block_pool.blocks[shared].ref_cnt == 0
    assert manager.block_pool.get_cached_block(a.block_hashes[0], [0]) is not None

    # Zero live requests still leave a cached prefix until actual eviction.
    with pytest.raises(ValueError, match="owner"):
        capture.replay().reclaim((shared, 1))

    pressure = request("pressure", [4] * 48)
    assert manager.allocate_slots(pressure, 48) is not None
    capture.checkpoint(manager, ["pressure"])
    assert shared in manager.get_block_ids("pressure")[0]
    assert manager.block_pool.get_cached_block(a.block_hashes[0], [0]) is None
    assert capture.device_completion_observed is False
    assert ("retain", (shared, 1), "request:b") in capture.events
    assert ("release", (shared, 1), "prefix") in capture.events
    assert ("register", (shared, 2), None) in capture.events
    trace = capture.replay()
    batch = block_tables_to_paged_kv([[shared]], [16])
    with pytest.raises(ValueError, match="stale"):
        trace.begin_read(batch, {shared: 1})
    with pytest.raises(ValueError, match="owner"):
        trace.reclaim((shared, 2))
    manager.free(pressure)
    with pytest.raises(ValueError, match="incomplete"):
        capture.replay()
    capture.checkpoint(manager, [])
    capture.replay()
    assert manager.allocate_slots(request("new", [5] * 16), 16) is not None
    with pytest.raises(ValueError, match="reference count"):
        capture.checkpoint(manager, [])
    with pytest.raises(ValueError, match="incomplete"):
        capture.replay()


@pytest.mark.parametrize("miss_launch", [False, True], ids=["complete", "missed-checkpoint"])
def test_vllm_scheduler_trace_abort_and_reuse(serving, tmp_path, miss_launch):
    import torch
    from transformers import LlamaConfig
    from vllm import SamplingParams
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager

    from yirage.serving.kv_meta import VllmAllocatorTrace

    # Local model metadata only. No weights, tokenizer or model runner.
    LlamaConfig(
        architectures=["LlamaForCausalLM"], hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
        max_position_embeddings=64,
    ).save_pretrained(tmp_path)
    # The missed checkpoint must fail even if two of three owners survive.
    capacity = 3 if miss_launch else 2
    config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True, max_model_len=64),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=True),
        scheduler_config=SchedulerConfig(
            max_model_len=64, max_num_seqs=capacity, max_num_batched_tokens=64,
            is_encoder_decoder=False, async_scheduling=False,
        ),
    )
    config.cache_config.num_gpu_blocks = capacity + 2
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    pool_config = KVCacheConfig(capacity + 2, [], [KVCacheGroupSpec(["layer"], spec)])
    scheduler = Scheduler(config, pool_config, StructuredOutputManager(config), 16, 16)
    if not hasattr(kv_cache_utils, "NONE_HASH"):
        kv_cache_utils.init_none_hash(sha256)
    hasher = kv_cache_utils.get_request_block_hasher(16, sha256)

    def submit(name, tokens):
        req = Request(name, tokens, SamplingParams(max_tokens=2), None, block_hasher=hasher)
        scheduler.add_request(req)
        return req

    try:
        manager = scheduler.kv_cache_manager
        capture = VllmAllocatorTrace()
        capture.attach_scheduler(scheduler)
        with pytest.raises(ValueError, match="already attached"):
            VllmAllocatorTrace().attach_scheduler(scheduler)
        a = submit("a", [1] * 16 + [2])
        b = submit("b", [1] * 16 + [3])
        expected = {"a": 17, "b": 1}
        if miss_launch:
            submit("c", [1] * 16 + [4])
            expected["c"] = 1
        waiting = submit("waiting", [5] * 17)
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == expected
        abort = RequestStatus.FINISHED_ABORTED
        if miss_launch:
            # Without the launch checkpoint one of the original owners is lost.
            assert scheduler.finish_requests("a", abort) == [a]
            with pytest.raises(ValueError, match="unverified same-step"):
                capture.checkpoint_scheduler(scheduler)
            with pytest.raises(ValueError, match="incomplete"):
                capture.replay()
            return
        capture.checkpoint_scheduler(scheduler)
        shared = manager.get_block_ids("a")[0][0]
        assert manager.get_block_ids("b")[0][0] == shared
        assert manager.block_pool.blocks[shared].ref_cnt == 2
        before = capture.events
        assert scheduler.finish_requests("waiting", abort) == [waiting]
        capture.checkpoint_scheduler(scheduler)
        assert capture.events == before
        assert scheduler.finish_requests("a", abort) == [a]
        assert a.status == abort and b.status == RequestStatus.RUNNING
        capture.checkpoint_scheduler(scheduler)
        assert manager.block_pool.blocks[shared].ref_cnt == 1
        assert ("release", (shared, 1), "request:a") in capture.events
        assert ("release", (shared, 1), "request:b") not in capture.events
        before = capture.events
        assert scheduler.finish_requests("a", abort) == []
        capture.checkpoint_scheduler(scheduler)
        assert capture.events == before
        assert scheduler.finish_requests("b", abort) == [b]
        capture.checkpoint_scheduler(scheduler)
        assert manager.block_pool.blocks[shared].ref_cnt == 0
        assert manager.block_pool.get_cached_block(a.block_hashes[0], [0]) is not None
        submit("pressure", [4] * 48)
        assert scheduler.schedule().num_scheduled_tokens == {"pressure": 48}
        capture.checkpoint_scheduler(scheduler)
        assert ("register", (shared, 2), None) in capture.events
        assert capture.device_completion_observed is False
        capture.replay()
    finally:
        scheduler.shutdown()
