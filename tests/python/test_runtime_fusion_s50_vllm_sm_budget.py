# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S50: vLLM paged generation alternates SM skip and SM run, tokens still match."""

from __future__ import annotations

import pytest

from serving_test_utils import serving
from test_runtime_fusion_s36_serving_dashboard import _synthetic_combined_for_dashboard


def test_runtime_fusion_version_s50(serving):
    assert serving.RuntimeFusion([]).inspect()["version"] == "s50"


def test_vllm_paged_generation_sm_budget_skip_and_run(serving):
    serving.require_torch()
    report = serving.run_vllm_paged_generation_sm_budget(quick=True)
    payload = report.to_dict()
    serving.validate_vllm_paged_sm_budget_generation(payload)
    assert payload["version"] == "s50"
    assert payload["functional_chain"] == "chain_c_vllm_paged_generation_sm_budget"
    assert payload["sm_skip_observed"] is True
    assert payload["sm_run_observed"] is True
    assert payload["paged_kv_bridged"] is True
    assert payload["step_sm_budget"][0] == 0
    assert payload["step_used_rf"][0] is False
    assert payload["step_used_rf"][1] is True
    assert payload["parity_ok"] is True
    assert payload["token_match_ok"] is True
    assert payload["engine_token_ids"] == payload["hybrid_token_ids"]


def test_cpu_cert_manifest_s50_contract():
    from yirage.serving.cpu_cert import serving_cpu_cert_manifest

    names = [stage.name for stage in serving_cpu_cert_manifest(quick=True)]
    assert "s50_contract" in names


def test_archive_metadata_vllm_paged_sm_budget_fields(serving):
    from yirage.serving.combined_nightly_archive import (
        serving_combined_nightly_archive_metadata,
    )
    from yirage.serving.serving_dashboard import build_serving_dashboard_from_combined_archive

    archive = _synthetic_combined_for_dashboard(version="s50")
    archive["vllm_paged_sm_budget"] = {
        "parity_ok": True,
        "token_match_ok": True,
        "sm_skip_observed": True,
        "sm_run_observed": True,
        "paged_kv_bridged": True,
        "functional_chain": "chain_c_vllm_paged_generation_sm_budget",
        "decode_steps": 2,
        "num_layers": 2,
    }
    meta = serving_combined_nightly_archive_metadata(
        archive,
        archive_path="artifacts/serving-combined-nightly.json",
        validation_ok=True,
    )
    assert meta["vllm_paged_sm_budget_parity_ok"] is True
    assert meta["vllm_paged_sm_budget_token_match_ok"] is True
    assert meta["vllm_paged_sm_budget_skip_observed"] is True
    assert meta["vllm_paged_sm_budget_run_observed"] is True
    dash = build_serving_dashboard_from_combined_archive(archive, allow_partial=True)
    sections = [row.section for row in dash.rows]
    assert "vllm_paged_sm_budget" in sections


def test_vllm_paged_sm_budget_floors_degenerate_shape(serving):
    """Paged SM-budget generation keeps both budgets when the request is empty.

    The floor matches the SGLang path: one requested step becomes skip-then-run,
    and paged KV stays bridged on both. A removed floor leaves ``sm_run_observed``
    false and fails the S50 validator.
    """
    serving.require_torch()
    report = serving.run_vllm_paged_generation_sm_budget(
        decode_steps=1,
        num_layers=0,
        batch=0,
        quick=False,
        seed=3,
    )
    payload = report.to_dict()
    serving.validate_vllm_paged_sm_budget_generation(payload)
    assert payload["decode_steps"] == 2
    assert payload["num_layers"] == 1
    assert payload["batch"] == 1
    assert payload["step_sm_budget"] == [0, 64]
    assert payload["step_used_rf"] == [False, True]
    assert payload["paged_kv_bridged"] is True
    assert payload["sm_skip_observed"] is True
    assert payload["sm_run_observed"] is True
    assert payload["engine_token_ids"] == payload["hybrid_token_ids"]


def test_vllm_paged_sm_budget_three_layers(serving):
    serving.require_torch()
    report = serving.run_vllm_paged_generation_sm_budget(
        decode_steps=2,
        num_layers=3,
        batch=3,
        hidden_size=8,
        intermediate_size=16,
        quick=False,
        seed=5,
    )
    payload = report.to_dict()
    serving.validate_vllm_paged_sm_budget_generation(payload)
    assert payload["num_layers"] == 3
    assert payload["batch"] == 3
    assert payload["step_sm_budget"] == [0, 64]
    assert payload["step_used_rf"] == [False, True]
    assert payload["paged_kv_bridged"] is True
    assert payload["engine_token_ids"] == payload["hybrid_token_ids"]


def _valid_s50_sm_budget_report() -> dict:
    return {
        "version": "s50",
        "functional_chain": "chain_c_vllm_paged_generation_sm_budget",
        "parity_ok": True,
        "token_match_ok": True,
        "sm_skip_observed": True,
        "sm_run_observed": True,
        "paged_kv_bridged": True,
        "decode_steps": 2,
        "step_sm_budget": [0, 64],
        "step_used_rf": [False, True],
        "step_parity_ok": [True, True],
        "step_token_match_ok": [True, True],
        "engine_token_ids": [[1], [2]],
        "hybrid_token_ids": [[1], [2]],
    }


def test_vllm_paged_sm_budget_validator_accepts_complete_report(serving):
    serving.validate_vllm_paged_sm_budget_generation(_valid_s50_sm_budget_report())


def test_vllm_paged_sm_budget_validator_rejects_gate_flags(serving):
    cases = (
        ("version", "s49", "version must be s50"),
        ("functional_chain", "chain_c_vllm_paged_multistep", "functional_chain must be"),
        ("parity_ok", False, "parity/token match failed"),
        ("token_match_ok", False, "parity/token match failed"),
        ("sm_skip_observed", False, "both skip and run"),
        ("sm_run_observed", False, "both skip and run"),
    )
    for key, value, match in cases:
        payload = _valid_s50_sm_budget_report()
        payload[key] = value
        with pytest.raises(ValueError, match=match):
            serving.validate_vllm_paged_sm_budget_generation(payload)


def test_vllm_paged_sm_budget_validator_requires_strict_kv_bridge(serving):
    """Only the boolean True keeps paged KV attached; truthy substitutes are rejected."""
    for bad in (False, None, 1):
        payload = _valid_s50_sm_budget_report()
        payload["paged_kv_bridged"] = bad
        with pytest.raises(ValueError, match="paged KV meta must stay bridged"):
            serving.validate_vllm_paged_sm_budget_generation(payload)


def test_vllm_paged_sm_budget_validator_rejects_truncated_step_trace(serving):
    payload = _valid_s50_sm_budget_report()
    payload["step_used_rf"] = [False]
    with pytest.raises(ValueError, match="step_used_rf length 1 != decode_steps 2"):
        serving.validate_vllm_paged_sm_budget_generation(payload)
