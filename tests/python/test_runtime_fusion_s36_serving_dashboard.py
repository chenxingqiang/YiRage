# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S36: Unified Serving dashboard from combined nightly archive."""

from __future__ import annotations

import json

import pytest

from serving_test_utils import serving


def _synthetic_combined_for_dashboard(*, version: str = "s38") -> dict:
    ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    return {
        "serving_combined_nightly_archive": True,
        "version": version,
        "parity_ok": True,
        "quick": True,
        "functional_chains": [
            "chain_b_decode_step",
            "chain_c_vllm_torch",
            "chain_d_sglang_torch",
            "chain_b_multistep_generation",
            "chain_c_vllm_torch_multistep",
            "chain_d_sglang_torch_multistep",
            "chain_c_vllm_paged_multistep",
        ],
        "decode": {
            "serving_qwen_decode_bench": True,
            "version": version,
            "parity_ok": True,
            "speedup_yirage_vs_native": 1.05,
            "serving_search_tier": "seed_verify",
            "max_rf_mlp_layers": 1,
            "rows": [
                {"name": "native_decode_step", "mean_ms": 10.0, "iters": 8, "device": "cpu"},
                {"name": "yirage_rf_decode_step", "mean_ms": 9.5, "iters": 8, "device": "cpu"},
            ],
        },
        "engine_g1": {
            "serving_engine_g1_regression": True,
            "version": version,
            "parity_ok": True,
            "native_parity_ok": None,
            "vllm_native_available": False,
            "sglang_native_available": False,
            "chains": [
                {"chain_id": "chain_c_vllm_torch", "parity_ok": True},
                {"chain_id": "chain_d_sglang_torch", "parity_ok": True},
            ],
            "vllm_hybrid": {"parity_ok": True, "rf_layer_ids": [0]},
            "sglang_hybrid": {"parity_ok": True, "rf_layer_ids": [0]},
        },
        "multistep": {
            "serving_qwen_multistep_generation_bench": True,
            "version": version,
            "parity_ok": True,
            "token_match_ok": True,
            "max_new_tokens": 4,
            "mlp_backend": "yirage_cpu",
            "yirage_core_used": True,
            "native_token_ids": ids,
            "rf_token_ids": ids,
        },
        "engine_multistep": {
            "serving_engine_native_multistep_bench": True,
            "version": version,
            "parity_ok": True,
            "decode_steps": 3,
            "native_parity_ok": None,
            "chains": [
                {"chain_id": "chain_c_vllm_torch_multistep", "parity_ok": True},
                {"chain_id": "chain_d_sglang_torch_multistep", "parity_ok": True},
            ],
        },
        "paged_multistep": {
            "serving_vllm_paged_multistep_bench": True,
            "version": version,
            "parity_ok": True,
            "token_match_ok": True,
            "decode_steps": 3,
            "paged_kv_bridged": True,
            "functional_chain": "chain_c_vllm_paged_multistep",
            "engine_token_ids": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            "hybrid_token_ids": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            "generation_parity_ok": True,
            "generation_token_match_ok": True,
            "generation_engine_token_ids": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            "generation_hybrid_token_ids": [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            "vllm_native_available": False,
            "native_parity_ok": None,
            "native_step_parity_ok": [],
            "native_full_layer_parity_ok": None,
            "native_full_layer_step_parity_ok": [],
            "native_decoder_parity_ok": None,
            "native_decoder_token_match_ok": None,
            "native_decoder_step_parity_ok": [],
            "native_decoder_step_token_match_ok": [],
        },
    }


def test_runtime_fusion_version_s36(serving):
    assert serving.RuntimeFusion([]).inspect()["version"] == "s50"


def test_build_dashboard_from_synthetic_archive(serving):
    from yirage.serving.serving_dashboard import (
        build_serving_dashboard_from_combined_archive,
        validate_serving_dashboard,
    )

    archive = _synthetic_combined_for_dashboard()
    report = build_serving_dashboard_from_combined_archive(archive)
    assert report.merge_gate_ok
    assert report.parity_ok
    assert len(report.rows) == 5
    payload = report.to_dict()
    assert validate_serving_dashboard(payload) == []


def test_dashboard_markdown_renders(serving):
    from yirage.serving.serving_dashboard import (
        build_serving_dashboard_from_combined_archive,
        render_serving_dashboard_markdown,
    )

    report = build_serving_dashboard_from_combined_archive(_synthetic_combined_for_dashboard())
    md = render_serving_dashboard_markdown(report)
    assert "# Serving Loop Dashboard" in md
    assert "chain_b_decode_step" in md
    assert "PASS" in md


def test_dashboard_g1_only_partial(serving):
    from yirage.serving.serving_dashboard import build_serving_dashboard_from_combined_archive

    serving.require_torch()
    g1 = serving.run_engine_g1_regression(quick=True, try_native=False, version="s36").to_dict()
    partial = {
        "serving_combined_nightly_archive": True,
        "version": "s36",
        "parity_ok": g1["parity_ok"],
        "quick": True,
        "functional_chains": ["chain_c_vllm_torch", "chain_d_sglang_torch"],
        "decode": None,
        "engine_g1": g1,
        "multistep": None,
        "engine_multistep": None,
    }
    report = build_serving_dashboard_from_combined_archive(partial, allow_partial=True)
    assert report.merge_gate_ok
    assert len(report.rows) == 1
    assert report.rows[0].section == "engine_g1"
    assert report.rows[0].parity_ok is True


def test_dashboard_json_contract(serving):
    from yirage.serving.serving_dashboard import build_serving_dashboard_from_combined_archive

    payload = build_serving_dashboard_from_combined_archive(
        _synthetic_combined_for_dashboard()
    ).to_dict()
    assert payload["serving_dashboard"] is True
    assert payload["version"] == "s50"
    json.dumps(payload)


def test_cpu_cert_manifest_s36_contract():
    from yirage.serving.cpu_cert import serving_cpu_cert_manifest

    names = [s.name for s in serving_cpu_cert_manifest(quick=True)]
    assert "s36_contract" in names


def test_dashboard_row_for_vllm_paged_sm_budget(serving):
    from yirage.serving.serving_dashboard import build_serving_dashboard_from_combined_archive

    archive = _synthetic_combined_for_dashboard()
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
    report = build_serving_dashboard_from_combined_archive(archive, allow_partial=True)
    row = next(item for item in report.rows if item.section == "vllm_paged_sm_budget")
    assert row.parity_ok is True
    assert "sm_skip_observed" in row.metrics
    assert "paged_kv_bridged" in row.metrics


def test_dashboard_validator_rejects_incomplete_payload(serving):
    from yirage.serving.serving_dashboard import (
        build_serving_dashboard_from_combined_archive,
        validate_serving_dashboard,
    )

    good = build_serving_dashboard_from_combined_archive(
        _synthetic_combined_for_dashboard()
    ).to_dict()
    assert validate_serving_dashboard(good) == []

    cases = []
    missing_marker = dict(good)
    missing_marker["serving_dashboard"] = False
    cases.append((missing_marker, "missing serving_dashboard=true marker"))

    for version in ("", 50):
        bad_version = dict(good)
        bad_version["version"] = version
        cases.append((bad_version, "missing dashboard version"))

    for archive_version in (None, 38):
        bad_archive_version = dict(good)
        bad_archive_version["archive_version"] = archive_version
        cases.append((bad_archive_version, "missing archive_version"))

    empty_rows = dict(good)
    empty_rows["rows"] = []
    cases.append((empty_rows, "rows must be a non-empty list"))
    rows_not_list = dict(good)
    rows_not_list["rows"] = {"section": "decode"}
    cases.append((rows_not_list, "rows must be a non-empty list"))

    for flag in (False, 1, "true"):
        bad_gate = dict(good)
        bad_gate["merge_gate_ok"] = flag
        cases.append(
            (bad_gate, "merge_gate_ok must be true when dashboard built from valid archive")
        )

    for payload, expected in cases:
        errors = validate_serving_dashboard(payload)
        assert expected in errors, (expected, errors)


def test_dashboard_optional_section_flags_fail_the_row(serving):
    from yirage.serving.serving_dashboard import (
        _row_from_subsection,
        build_serving_dashboard_from_combined_archive,
    )

    archive = _synthetic_combined_for_dashboard()
    archive["vllm_paged_sm_budget"] = {
        "parity_ok": True,
        "token_match_ok": True,
        "sm_skip_observed": False,
        "sm_run_observed": True,
        "paged_kv_bridged": True,
        "functional_chain": "",
        "decode_steps": 2,
    }
    report = build_serving_dashboard_from_combined_archive(archive)
    row = next(item for item in report.rows if item.section == "vllm_paged_sm_budget")
    assert report.merge_gate_ok is True
    assert row.parity_ok is False
    assert row.functional_chain == "chain_c_vllm_paged_generation_sm_budget"
    assert report.parity_ok is False

    numeric = _row_from_subsection(
        "vllm_paged_sm_budget",
        "chain_c_vllm_paged_generation_sm_budget",
        {
            "parity_ok": True,
            "token_match_ok": 1,
            "sm_skip_observed": True,
            "sm_run_observed": True,
            "paged_kv_bridged": True,
        },
        parity_keys=(
            "parity_ok",
            "token_match_ok",
            "sm_skip_observed",
            "sm_run_observed",
            "paged_kv_bridged",
        ),
    )
    assert numeric.parity_ok is False
    assert numeric.metrics["present"] is True

    absent = _row_from_subsection("decode", "chain_b_decode_step", ["not-a-section"])
    assert absent.parity_ok is False
    assert absent.metrics == {"present": False}

    named = _synthetic_combined_for_dashboard()
    named["sglang_generation"] = {
        "parity_ok": True,
        "token_match_ok": True,
        "functional_chain": "chain_custom",
    }
    named_report = build_serving_dashboard_from_combined_archive(named)
    custom = next(item for item in named_report.rows if item.section == "sglang_generation")
    assert custom.functional_chain == "chain_custom"
    assert custom.parity_ok is True
    assert named_report.parity_ok is True

    unnamed = _synthetic_combined_for_dashboard()
    unnamed["sglang_generation"] = {
        "parity_ok": True,
        "token_match_ok": True,
        "functional_chain": 0,
    }
    unnamed_report = build_serving_dashboard_from_combined_archive(unnamed)
    fallback = next(item for item in unnamed_report.rows if item.section == "sglang_generation")
    assert fallback.functional_chain == "chain_d_sglang_forward_batch_generation"


def test_dashboard_allow_partial_keeps_content_errors(serving):
    from yirage.serving.serving_dashboard import build_serving_dashboard_from_combined_archive

    partial = {
        "serving_combined_nightly_archive": True,
        "version": "s36",
        "parity_ok": True,
        "quick": True,
        "functional_chains": ["chain_c_vllm_torch"],
        "engine_g1": {
            "serving_engine_g1_regression": True,
            "parity_ok": False,
            "chains": [
                {"chain_id": "chain_c_vllm_torch"},
                {"chain_id": "chain_d_sglang_torch"},
            ],
        },
    }
    report = build_serving_dashboard_from_combined_archive(partial, allow_partial=True)
    assert report.merge_gate_ok is False
    assert report.parity_ok is False
    assert len(report.rows) == 1
    assert report.rows[0].section == "engine_g1"
    assert report.rows[0].parity_ok is False
    assert report.functional_chains == ["chain_c_vllm_torch"]
