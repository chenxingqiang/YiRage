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
