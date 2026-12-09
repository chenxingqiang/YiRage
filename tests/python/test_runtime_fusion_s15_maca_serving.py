# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S15: MACA serving meta bridge + vLLM-metax plugin tier (torch)."""

from __future__ import annotations

import os

import pytest

from serving_test_utils import maca_integration_enabled, serving, torch  # noqa: F401


def test_maca_serving_rf_spec_meta(serving):
    spec = serving.MacaServingRfSpec()
    meta = spec.as_rf_meta(sm_budget=96)
    assert meta["sm_budget"] == 96
    payload = meta["extras"]["maca_serving"]
    assert payload["warp_size"] == serving.MACA_SERVING_WARP_SIZE
    assert payload["sm_count"] == serving.MACA_SERVING_SM_COUNT_C500
    assert payload["block_dim"] == list(serving.MACA_SERVING_DEFAULT_BLOCK_DIM)


def test_validate_maca_block_dim_rejects_bad_warp(serving):
    with pytest.raises(ValueError, match="multiple of warp_size"):
        serving.validate_maca_block_dim((32, 1, 1))


def test_attach_maca_serving_to_step_meta(serving):
    merged = serving.attach_maca_serving_to_step_meta({"enabled": {"mlp_layer_0"}})
    assert serving.maca_serving_present(merged)
    assert merged["extras"]["total_sms"] == serving.MACA_SERVING_SM_COUNT_C500


def test_maca_block_dim_and_attach_keep_engine_sm_quota(serving):
    """MACA warp alignment must not clobber an engine SM quota already on the step."""
    with pytest.raises(ValueError, match="non-empty"):
        serving.validate_maca_block_dim(())
    with pytest.raises(ValueError, match="multiple of warp_size"):
        serving.validate_maca_block_dim((96, 1, 1))
    with pytest.raises(ValueError, match="multiple of warp_size"):
        serving.validate_maca_block_dim((63,))
    serving.validate_maca_block_dim((64,))
    serving.validate_maca_block_dim((128, 2, 1))
    with pytest.raises(ValueError, match="multiple of warp_size"):
        serving.MacaServingRfSpec(block_dim=(32, 1, 1))

    original_extras = {"total_sms": 16, "reserved_aux_sms": 4, "note": "engine"}
    meta = {"sm_budget": 3, "extras": original_extras}
    merged = serving.attach_maca_serving_to_step_meta(meta)
    assert merged is not meta
    assert merged["sm_budget"] == 3
    assert merged["extras"]["total_sms"] == 16
    assert merged["extras"]["reserved_aux_sms"] == 4
    assert merged["extras"]["note"] == "engine"
    assert merged["extras"]["maca_serving"]["sm_count"] == serving.MACA_SERVING_SM_COUNT_C500
    assert original_extras == {"total_sms": 16, "reserved_aux_sms": 4, "note": "engine"}

    partial = serving.attach_maca_serving_to_step_meta({"extras": {"total_sms": 80}})
    assert partial["extras"]["total_sms"] == 80
    assert partial["extras"]["reserved_aux_sms"] == serving.MacaServingRfSpec().reserved_aux_sms

    replaced = serving.attach_maca_serving_to_step_meta(
        {"extras": {"maca_serving": {"warp_size": 32, "block_dim": [32, 1, 1]}}}
    )
    assert replaced["extras"]["maca_serving"]["warp_size"] == serving.MACA_SERVING_WARP_SIZE
    assert replaced["extras"]["maca_serving"]["block_dim"] == list(
        serving.MACA_SERVING_DEFAULT_BLOCK_DIM
    )

    payload = serving.inspect_maca_serving_meta(merged)
    payload["warp_size"] = 32
    assert merged["extras"]["maca_serving"]["warp_size"] == serving.MACA_SERVING_WARP_SIZE
    assert serving.inspect_maca_serving_meta(None) is None
    assert serving.inspect_maca_serving_meta({}) is None
    assert serving.inspect_maca_serving_meta({"extras": {"maca_serving": [256, 1, 1]}}) is None
    assert serving.maca_serving_present(None) is False


def test_torch_maca_serving_full_layer_e2e(serving):
    report = serving.run_torch_maca_serving_full_layer_e2e(
        num_layers=3,
        hidden_size=16,
        intermediate_size=32,
        batch=4,
        bench=False,
    )
    assert report.parity_ok
    assert report.all_layers_rf
    assert report.maca_meta_bridged
    assert report.rf_layer_ids == [0, 1, 2]
    assert report.warp_size == 64
    assert report.plugin == "HybridModelOverride+MacaServingMeta+TorchDecoderMlpRfHook"


def test_maca_serving_auto_entry(serving):
    report = serving.run_maca_serving_full_layer_e2e_auto(
        num_layers=2,
        hidden_size=8,
        intermediate_size=16,
        batch=2,
        bench=False,
    )
    assert report.parity_ok
    assert report.all_layers_rf


def test_is_metax_torch_bool(serving):
    assert isinstance(serving.is_metax_torch(), bool)


def test_is_vllm_metax_available_bool(serving):
    assert isinstance(serving.is_vllm_metax_available(), bool)


def test_vllm_metax_hook_raises_without_tier(serving):
    if serving.is_vllm_metax_available():
        pytest.skip("vllm-metax tier available; skip negative test")
    with pytest.raises(RuntimeError, match="vLLM-metax"):
        serving.require_vllm_metax()


@pytest.mark.skipif(
    not maca_integration_enabled(),
    reason="requires vllm on MetaX host or YIRAGE_MACA_INTEGRATION=1",
)
def test_vllm_metax_plugin_requires_tier(serving):
    serving.require_vllm_metax()
    assert serving.is_vllm_metax_available()


def test_yirage_maca_tier_inspect(serving):
    info = serving.inspect_maca_serving_yirage_tier()
    assert "yirage_maca_available" in info
    assert isinstance(info["yirage_maca_available"], bool)


def test_rf_inspect_version_s15(serving):
    assert serving.RuntimeFusion([]).inspect()["version"] == "s50"


def test_backend_yirage_maca_constant(serving):
    assert serving.BACKEND_YIRAGE_MACA == "yirage_maca"
    assert serving.is_maca_serving_backend(serving.BACKEND_YIRAGE_MACA)
