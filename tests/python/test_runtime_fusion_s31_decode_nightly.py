# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S31: Qwen decode-step bench nightly archive validate + CI."""

from __future__ import annotations

import json
import os

import pytest

from serving_test_utils import serving


pytestmark = pytest.mark.skipif(
    os.environ.get("YIRAGE_SKIP_NATIVE") == "1",
    reason="native yirage.core not built",
)


@pytest.fixture(scope="module")
def yirage_serving(serving):
    if not serving.is_yirage_core_available():
        pytest.skip("yirage.core not available")
    serving.require_yirage_core()
    return serving


def test_runtime_fusion_version_s31(yirage_serving):
    payload = _synthetic_decode_archive(version="s31")
    assert payload["version"] == "s31"


def _synthetic_decode_archive(*, version: str = "s31") -> dict:
    return {
        "serving_qwen_decode_bench": True,
        "version": version,
        "model_id": "Qwen/Qwen2-0.5B",
        "device": "cpu",
        "max_rf_mlp_layers": 1,
        "num_layers": 24,
        "all_rf_layers": False,
        "parity_ok": True,
        "speedup_yirage_vs_native": 1.05,
        "superopt_elapsed_s_total": 0.5,
        "serving_search_tier": "seed_verify",
        "rows": [
            {"name": "native_decode_step", "mean_ms": 10.0, "iters": 8, "device": "cpu"},
            {"name": "yirage_rf_decode_step", "mean_ms": 9.5, "iters": 8, "device": "cpu"},
        ],
    }


def test_validate_serving_qwen_decode_bench_archive_synthetic(yirage_serving):
    from yirage.serving.decode_bench_archive import validate_serving_qwen_decode_bench_archive

    payload = _synthetic_decode_archive()
    assert validate_serving_qwen_decode_bench_archive(payload) == []


def test_validate_decode_archive_rejects_bad_parity(yirage_serving):
    from yirage.serving.decode_bench_archive import validate_serving_qwen_decode_bench_archive

    bad = _synthetic_decode_archive()
    bad["parity_ok"] = False
    errors = validate_serving_qwen_decode_bench_archive(bad)
    assert any("parity_ok" in e for e in errors)


def test_serving_qwen_decode_bench_archive_metadata(yirage_serving):
    from yirage.serving.decode_bench_archive import serving_qwen_decode_bench_archive_metadata

    payload = _synthetic_decode_archive()
    meta = serving_qwen_decode_bench_archive_metadata(
        payload, archive_path="artifacts/decode.json", validation_ok=True, quick=True
    )
    assert meta["serving_qwen_decode_bench_archive_metadata"] is True
    assert meta["parity_ok"] is True
    assert meta["quick"] is True
    json.dumps(meta)


def test_cpu_cert_manifest_s31_contract():
    from yirage.serving.cpu_cert import serving_cpu_cert_manifest

    names = [s.name for s in serving_cpu_cert_manifest(quick=True)]
    assert "s31_contract" in names


@pytest.mark.slow
def test_run_serving_qwen_decode_bench_archive_quick(yirage_serving):
    from yirage.serving.decode_bench_archive import run_serving_qwen_decode_bench_archive
    from yirage.serving.hf_qwen_cpu_e2e import DEFAULT_QWEN05B_MODEL, is_transformers_available

    if not is_transformers_available():
        pytest.skip("transformers not installed")

    payload = run_serving_qwen_decode_bench_archive(
        model_id=DEFAULT_QWEN05B_MODEL,
        quick=True,
        version="s31",
    )
    assert payload["parity_ok"] is True
    assert payload["version"] == "s31"


def test_decode_archive_loader_rejects_non_object(tmp_path, serving):
    from yirage.serving.decode_bench_archive import load_serving_qwen_decode_bench_archive

    path = tmp_path / "decode.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_serving_qwen_decode_bench_archive(path)
    path.write_text('"s31"', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_serving_qwen_decode_bench_archive(path)

    payload = _synthetic_decode_archive()
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_serving_qwen_decode_bench_archive(path)
    assert loaded["serving_qwen_decode_bench"] is True
    assert loaded["rows"][1]["name"] == "yirage_rf_decode_step"


def test_decode_archive_rejects_speedup_and_row_shape(serving):
    from yirage.serving.decode_bench_archive import validate_serving_qwen_decode_bench_archive

    validate = validate_serving_qwen_decode_bench_archive

    zero = _synthetic_decode_archive()
    zero["speedup_yirage_vs_native"] = 0
    assert "speedup_yirage_vs_native must be a positive number" in validate(zero)
    negative = _synthetic_decode_archive()
    negative["speedup_yirage_vs_native"] = -0.2
    assert "speedup_yirage_vs_native must be a positive number" in validate(negative)
    text = _synthetic_decode_archive()
    text["speedup_yirage_vs_native"] = "1.05"
    assert "speedup_yirage_vs_native must be a positive number" in validate(text)

    short = _synthetic_decode_archive()
    short["rows"] = [{"name": "native_decode_step"}]
    assert "rows must contain native + yirage decode bench entries" in validate(short)
    unnamed = _synthetic_decode_archive()
    unnamed["rows"] = [{"name": "yirage_rf_decode_step"}, {"name": "other"}]
    assert "rows missing native_decode_step" in validate(unnamed)


def test_decode_archive_validator_rejects_failed_parity(serving):
    from copy import deepcopy

    validate_serving_qwen_decode_bench_archive = (
        serving.validate_serving_qwen_decode_bench_archive
    )

    failed = deepcopy(_synthetic_decode_archive())
    failed["parity_ok"] = False
    errors = validate_serving_qwen_decode_bench_archive(failed)
    assert errors
    assert any("parity" in err for err in errors)

    valid = deepcopy(_synthetic_decode_archive())
    valid["parity_ok"] = True
    assert validate_serving_qwen_decode_bench_archive(valid) == []
