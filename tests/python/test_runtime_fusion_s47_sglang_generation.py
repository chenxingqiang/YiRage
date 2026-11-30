# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S47: Multi-layer SGLang ForwardBatch generation parity (G7 chain D)."""

from __future__ import annotations

from serving_test_utils import serving
from test_runtime_fusion_s36_serving_dashboard import _synthetic_combined_for_dashboard


def _synthetic_combined_with_sglang_generation() -> dict:
    archive = _synthetic_combined_for_dashboard(version="s47")
    archive["sglang_generation"] = {
        "parity_ok": True,
        "token_match_ok": True,
    }
    return archive


def test_runtime_fusion_version_s47(serving):
    assert serving.RuntimeFusion([]).inspect()["version"] == "s50"


def test_sglang_multilayer_generation_parity(serving):
    serving.require_torch()
    decode_steps = 3
    report = serving.run_sglang_multilayer_generation(
        decode_steps=decode_steps,
        quick=True,
        version="s47",
    )
    assert report.num_layers >= 2
    assert report.max_rf_mlp_layers == report.num_layers
    assert report.parity_ok
    assert report.token_match_ok
    assert report.functional_chain == "chain_d_sglang_forward_batch_generation"
    assert report.engine_token_ids == report.hybrid_token_ids
    assert len(report.engine_token_ids) == decode_steps
    # Step 0 is a hit+miss mix, step 1 is a full miss, step 2 is an all-hit skip.
    assert report.radix_step_kinds == ["partial", "miss", "all_hit"]
    assert report.native_generation_parity_ok is (True if serving.is_sglang_available() else None)
    assert serving.validate_sglang_multilayer_generation(report.to_dict()) == []


def test_cpu_cert_manifest_s47_contract():
    from yirage.serving.cpu_cert import serving_cpu_cert_manifest

    names = [s.name for s in serving_cpu_cert_manifest(quick=True)]
    assert "s47_contract" in names


def test_archive_metadata_sglang_generation_fields(serving):
    from yirage.serving.combined_nightly_archive import (
        serving_combined_nightly_archive_metadata,
    )

    archive = _synthetic_combined_with_sglang_generation()
    meta = serving_combined_nightly_archive_metadata(
        archive,
        archive_path="artifacts/combined.json",
        validation_ok=True,
        quick=True,
    )
    assert meta["sglang_generation_parity_ok"] is True
    assert meta["sglang_generation_token_match_ok"] is True


def test_dashboard_sglang_generation_row(serving):
    from yirage.serving.serving_dashboard import build_serving_dashboard_from_combined_archive

    archive = _synthetic_combined_with_sglang_generation()
    report = build_serving_dashboard_from_combined_archive(archive)
    rows = [row for row in report.rows if row.section == "sglang_generation"]
    assert len(rows) == 1
    assert rows[0].parity_ok is True
    assert rows[0].metrics.get("token_match_ok") is True


def test_sglang_generation_try_native_false_leaves_native_unset(serving):
    serving.require_torch()
    report = serving.run_sglang_multilayer_generation(
        quick=True,
        try_native=False,
        version="s47",
    )
    assert report.parity_ok is True
    assert report.token_match_ok is True
    assert report.engine_token_ids == report.hybrid_token_ids
    assert report.native_generation_parity_ok is None
    assert report.native_generation_token_match_ok is None
    assert set(report.radix_step_kinds) >= {"partial", "miss", "all_hit"}


def _valid_s47_generation_payload(*, decode_steps: int = 3, kinds=None, num_layers: int = 2) -> dict:
    rows = [[1, 2] for _ in range(decode_steps)]
    if kinds is None:
        cycle = ["partial", "miss", "all_hit"]
        kinds = [cycle[i % 3] for i in range(decode_steps)]
    return {
        "serving_sglang_multilayer_generation": True,
        "parity_ok": True,
        "token_match_ok": True,
        "functional_chain": "chain_d_sglang_forward_batch_generation",
        "num_layers": num_layers,
        "decode_steps": decode_steps,
        "engine_token_ids": rows,
        "hybrid_token_ids": [list(row) for row in rows],
        "radix_step_kinds": list(kinds),
    }


def test_sglang_generation_validator_rejects_incomplete_gate(serving):
    """A 3-step chain-D report must fail closed when the merge-gate fields lie."""
    payload = _valid_s47_generation_payload()
    payload["serving_sglang_multilayer_generation"] = False
    payload["parity_ok"] = False
    payload["token_match_ok"] = 1
    payload["functional_chain"] = "chain_a"
    payload["num_layers"] = 1
    payload["engine_token_ids"] = [[1]]
    payload["radix_step_kinds"] = ["miss"]
    errors = serving.validate_sglang_multilayer_generation(payload)
    assert "missing serving_sglang_multilayer_generation=true marker" in errors
    assert "parity_ok must be true" in errors
    assert "token_match_ok must be true" in errors
    assert "functional_chain must be chain_d_sglang_forward_batch_generation" in errors
    assert "num_layers must be >= 2" in errors
    assert "engine_token_ids and hybrid_token_ids must be same-length lists" in errors
    assert any("radix_step_kinds must contain partial, miss, and all_hit" in err for err in errors)


def test_sglang_generation_validator_short_run_skips_full_radix_requirement(serving):
    """Two steps cannot rotate through every Radix kind; that rule starts at 3."""
    payload = _valid_s47_generation_payload(decode_steps=2, kinds=["partial", "miss"])
    assert serving.validate_sglang_multilayer_generation(payload) == []


def test_sglang_generation_validator_rejects_non_int_layer_count(serving):
    payload = _valid_s47_generation_payload(decode_steps=2, kinds=["partial", "miss"])
    payload["num_layers"] = "2"
    assert serving.validate_sglang_multilayer_generation(payload) == ["num_layers must be >= 2"]
