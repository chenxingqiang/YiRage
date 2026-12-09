# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S9: SGLang ForwardBatch-style meta → RF StepMeta bridge (torch)."""

from __future__ import annotations

import numpy as np
import pytest

from serving_test_utils import serving, torch  # noqa: F401


def test_extend_lens_to_radix_hit_mask(serving):
    mask = serving.radix_hit_mask_from_sglang_extend_lens([0, 4, 0, 2])
    np.testing.assert_array_equal(mask, [True, False, True, False])


def test_build_sglang_rf_step_meta_kv_and_radix(serving):
    meta = serving.build_sglang_rf_step_meta(
        block_tables=[[1, 2, -1], [5, -1, -1]],
        seq_lens=[20, 16],
        extend_lens=[0, 3],
        page_size=16,
        enabled={"mlp_layer_0"},
    )
    np.testing.assert_array_equal(meta["radix_hit_mask"], [True, False])
    assert "paged_kv" in meta["extras"]
    assert meta["extras"]["paged_kv"]["paged_kv_indptr"] == [0, 2, 3]
    assert "sglang" in meta["extras"]
    assert meta["extras"]["sglang"]["extend_lens"] == [0, 3]


def test_rf_step_skips_all_hit_rows_from_sglang_meta(serving, torch):
    cap = serving.MlpFusionCapsule.from_random(
        hidden_size=8,
        intermediate_size=16,
        seed=3,
        name="mlp_a",
        backend=serving.BACKEND_TORCH,
    )
    rf = serving.RuntimeFusion([cap])
    x = torch.randn(3, 8, dtype=torch.float32)
    meta = serving.build_sglang_rf_step_meta(
        extend_lens=[0, 0, 0],
        enabled={"mlp_a"},
    )
    result = rf.step({"hidden": x}, meta=meta)
    assert result.ran == []
    assert result.skipped_radix == ["mlp_a"]
    assert torch.allclose(result.outputs["hidden"], x)


def test_hybrid_partial_sglang_extend_lens(serving, torch):
    model = serving.TorchEngineModel(1, hidden_size=8, intermediate_size=16, seed=5)
    hybrid = serving.HybridModelOverride(model, max_rf_mlp_layers=1)
    x = torch.randn(3, 8, dtype=torch.float32, device=model.device)
    meta = serving.build_sglang_rf_step_meta(extend_lens=[0, 3, 0])
    with torch.no_grad():
        layer = model.layers[0]
        h = layer.attention_forward(x)
        expected = h.clone()
        expected[1] = layer.mlp_forward(h[1:2])[0]
        out = hybrid.forward(x, rf_meta=meta)
    assert out.rf_layer_ids == [0]
    assert torch.allclose(out.hidden, expected, rtol=1e-5, atol=1e-6)


def test_rf_inspect_version_s9(serving):
    assert serving.RuntimeFusion([]).inspect()["version"] == "s50"


def test_explicit_radix_mask_wins_over_extend_lens(serving):
    meta = serving.build_sglang_rf_step_meta(
        extend_lens=[0, 0],
        radix_hit_mask=[False, True],
        seq_lens=[8, 8],
        sm_budget=3,
        enabled={"mlp_layer_0"},
    )
    np.testing.assert_array_equal(meta["radix_hit_mask"], [False, True])
    assert meta["extras"]["radix_hit"]["all_hit"] is False
    assert meta["extras"]["sglang"]["extend_lens"] == [0, 0]
    assert meta["sm_budget"] == 3
    assert meta["enabled"] == {"mlp_layer_0"}


def test_negative_extend_lens_rejected(serving):
    with pytest.raises(ValueError, match="non-negative"):
        serving.radix_hit_mask_from_sglang_extend_lens([1, -1])
    with pytest.raises(ValueError, match="non-negative"):
        serving.build_sglang_rf_step_meta(extend_lens=[0, -2])


def test_sglang_step_meta_keeps_engine_extras_across_kv_and_radix(serving):
    """KV and Radix attaches must not drop the engine's step extras.

    ``extras=`` is how a plugin passes SM quota and notes beside ForwardBatch
    fields. A rebuild that only keeps the paged/radix payload would schedule
    capsules with the default SM budget and lose ``slot_mapping``.
    """
    base_sglang = {"req_pool": [4, 5], "note": "base"}
    base = {
        "page_size": 8,
        "extras": {"sglang": dict(base_sglang), "from_base": "keep"},
    }
    caller_extras = {
        "total_sms": 32,
        "reserved_aux_sms": 4,
        "note": "engine",
        "slot_mapping": [100, 116],
        "paged_kv_indptr": [99],
    }
    enabled = ["mlp_layer_0"]
    meta = serving.build_sglang_rf_step_meta(
        base,
        block_tables=[[1, 2, 3, -1], [4, -1, -1, -1]],
        seq_lens=[20, 16],
        extend_lens=[0, 3],
        page_size=16,
        enabled=enabled,
        sm_budget=0,
        extras=caller_extras,
    )

    assert meta["page_size"] == 16
    assert meta["sm_budget"] == 0
    assert meta["enabled"] == {"mlp_layer_0"}
    enabled.append("mlp_layer_1")
    assert meta["enabled"] == {"mlp_layer_0"}
    np.testing.assert_array_equal(meta["radix_hit_mask"], [True, False])
    assert meta["extras"]["radix_hit"]["all_hit"] is False
    assert meta["extras"]["from_base"] == "keep"
    assert meta["extras"]["note"] == "engine"
    assert meta["extras"]["total_sms"] == 32
    assert meta["extras"]["reserved_aux_sms"] == 4
    assert meta["extras"]["sglang"]["req_pool"] == [4, 5]
    assert meta["extras"]["sglang"]["note"] == "base"
    assert meta["extras"]["sglang"]["extend_lens"] == [0, 3]
    assert base["extras"]["sglang"] == base_sglang
    assert caller_extras["paged_kv_indptr"] == [99]

    paged = meta["extras"]["paged_kv"]
    assert paged["paged_kv_indptr"] == [0, 2, 3]
    assert paged["paged_kv_indices"] == [1, 2, 4]
    assert paged["paged_kv_last_page_len"] == [4, 16]
    assert paged["page_size"] == 16
    assert meta["extras"]["page_size"] == 16
    np.testing.assert_array_equal(meta["extras"]["paged_kv_indptr"], [0, 2, 3])
    np.testing.assert_array_equal(paged["slot_mapping"], [100, 116])


def test_sglang_step_meta_rejects_partial_or_mismatched_batch(serving):
    """A half-built ForwardBatch must not invent KV or a short Radix mask."""
    tables_only = serving.build_sglang_rf_step_meta(
        block_tables=[[1, 2, -1]],
        extend_lens=[1],
        sm_budget=0,
    )
    assert "paged_kv" not in tables_only["extras"]
    assert tables_only["sm_budget"] == 0
    np.testing.assert_array_equal(tables_only["radix_hit_mask"], [False])

    lens_only = serving.build_sglang_rf_step_meta(seq_lens=[16, 16], extend_lens=[0, 2])
    assert "paged_kv" not in lens_only["extras"]
    np.testing.assert_array_equal(lens_only["radix_hit_mask"], [True, False])

    empty_enabled = serving.build_sglang_rf_step_meta(extend_lens=[1], enabled=[])
    assert empty_enabled["enabled"] == set()

    with pytest.raises(ValueError, match="radix_hit_mask length"):
        serving.build_sglang_rf_step_meta(
            seq_lens=[16, 16],
            radix_hit_mask=[True],
        )
    with pytest.raises(ValueError, match="needs >="):
        serving.build_sglang_rf_step_meta(
            block_tables=[[1, -1]],
            seq_lens=[48],
            extend_lens=[1],
            page_size=16,
        )


def test_all_zero_extend_lens_are_all_hit(serving, torch):
    extend_seq_lens = [0, 0, 0]
    mask = serving.radix_hit_mask_from_sglang_extend_lens(extend_seq_lens)
    np.testing.assert_array_equal(mask, [True, True, True])

    meta = serving.build_sglang_rf_step_meta(
        extend_lens=extend_seq_lens,
        seq_lens=[8, 8, 8],
        enabled={"mlp_a"},
    )
    np.testing.assert_array_equal(meta["radix_hit_mask"], [True, True, True])
    assert meta["extras"]["radix_hit"]["all_hit"] is True

    cap = serving.MlpFusionCapsule.from_random(
        hidden_size=8,
        intermediate_size=16,
        seed=3,
        name="mlp_a",
        backend=serving.BACKEND_TORCH,
    )
    rf = serving.RuntimeFusion([cap])
    x = torch.randn(3, 8, dtype=torch.float32)
    result = rf.step({"hidden": x}, meta=meta)
    assert result.ran == []
    assert result.skipped_radix == ["mlp_a"]
    assert torch.allclose(result.outputs["hidden"], x)
