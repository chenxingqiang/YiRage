# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S26: multi-tier search archive validate + nightly compare."""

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


def test_runtime_fusion_version_s26(yirage_serving):
    """S26 multi-tier archive API remains callable with archive_version=s26."""
    from yirage.serving.search_tier_archive import serving_search_tier_preset_names

    assert "seed_verify" in serving_search_tier_preset_names()


def test_serving_search_tier_preset_names(yirage_serving):
    from yirage.serving.search_tier_archive import serving_search_tier_preset_names

    names = serving_search_tier_preset_names()
    assert "seed_verify" in names
    assert "full_tb_ray" in names


def test_serving_search_tier_preset_env(yirage_serving):
    from yirage.serving.search_tier_archive import serving_search_tier_preset
    from yirage.serving.yirage_exec import resolve_serving_search_tier

    with serving_search_tier_preset("seed_verify"):
        assert resolve_serving_search_tier() == "seed_verify"
    with serving_search_tier_preset("full_tb_ray"):
        assert resolve_serving_search_tier() == "full_tb_ray"


def _synthetic_archive(*, tier: str, superopt_s: float, layers: int = 1) -> dict:
    from yirage.serving.bench_archive import ServingBenchArchive, ServingBenchArchiveRow

    archive = ServingBenchArchive(
        version="s26",
        device="cpu",
        search_tier={"tier": tier, "full_tb_search": tier.startswith("full_tb")},
    )
    archive.rows.append(
        ServingBenchArchiveRow(
            name="qwen05b_yirage_e2e",
            mean_ms=12.0,
            iters=1,
            device="cpu",
            parity_ok=True,
            extras={
                "serving_search_tier": tier,
                "used_rf_mlp_layers": layers,
                "num_layers": 24,
                "all_rf_layers": layers >= 24,
                "superopt_elapsed_s_total": superopt_s,
            },
        )
    )
    for layer_id in range(layers):
        archive.rows.append(
            ServingBenchArchiveRow(
                name=f"superopt_layer_{layer_id}",
                mean_ms=superopt_s * 1000.0 / max(layers, 1),
                iters=1,
                device="cpu",
                parity_ok=True,
                extras={"layer_id": layer_id, "superopt_elapsed_s": superopt_s / max(layers, 1)},
            )
        )
    return archive.to_dict()


def test_compare_serving_search_tier_archives(yirage_serving):
    from yirage.serving.search_tier_archive import (
        compare_serving_search_tier_archives,
        extract_tier_summary,
        validate_serving_bench_archive,
    )

    baseline = _synthetic_archive(tier="seed_verify", superopt_s=0.005)
    candidate = _synthetic_archive(tier="full_tb_ray", superopt_s=18.0)
    assert validate_serving_bench_archive(baseline) == []
    base_summary = extract_tier_summary(baseline)
    assert base_summary["tier"] == "seed_verify"
    report = compare_serving_search_tier_archives(baseline, candidate)
    assert report["ok"] is True
    assert report["tier_changed"] is True
    assert report["superopt_slowdown_vs_baseline"] > 100.0


def test_build_multi_tier_bench_archive(yirage_serving):
    from yirage.serving.search_tier_archive import build_multi_tier_bench_archive

    tiers = {
        "seed_verify": _synthetic_archive(tier="seed_verify", superopt_s=0.01),
        "full_tb_ray": _synthetic_archive(tier="full_tb_ray", superopt_s=20.0),
    }
    multi = build_multi_tier_bench_archive(tiers, version="s26")
    payload = multi.to_dict()
    assert payload["serving_multi_tier_bench_archive"] is True
    assert "compare" in payload
    assert payload["compare"]["baseline"]["tier"] == "seed_verify"
    assert payload["compare"]["candidate"]["tier"] == "full_tb_ray"


def test_validate_serving_bench_archive_rejects_invalid(yirage_serving):
    from yirage.serving.search_tier_archive import validate_serving_bench_archive

    errors = validate_serving_bench_archive({"version": "s26"})
    assert errors


def test_seed_verify_tier_archive_json_contract(yirage_serving):
    from yirage.serving.exec_backend import BACKEND_YIRAGE_CPU
    from yirage.serving.hf_qwen_cpu_e2e import (
        DEFAULT_QWEN05B_MODEL,
        is_transformers_available,
    )
    from yirage.serving.search_tier_archive import (
        run_serving_search_tier_bench_archive_for_preset,
        validate_serving_bench_archive,
    )

    if not is_transformers_available():
        pytest.skip("transformers not installed")

    report, archive = run_serving_search_tier_bench_archive_for_preset(
        "seed_verify",
        model_id=DEFAULT_QWEN05B_MODEL,
        quick=True,
        mlp_backend=BACKEND_YIRAGE_CPU,
        archive_version="s26",
    )
    payload = archive.to_dict()
    assert validate_serving_bench_archive(payload) == []
    assert payload["version"] == "s26"
    assert payload["search_tier"]["tier"] == "seed_verify"
    assert report.parity_ok is True
    json.dumps(payload)


def test_cpu_cert_manifest_s26_contract():
    from yirage.serving.cpu_cert import serving_cpu_cert_manifest

    names = [s.name for s in serving_cpu_cert_manifest(quick=True)]
    assert "s26_contract" in names


def _minimal_bench_row(**overrides) -> dict:
    row = {
        "name": "qwen05b_yirage_e2e",
        "mean_ms": 12.0,
        "iters": 1,
        "device": "cpu",
        "parity_ok": True,
        "serving_search_tier": "seed_verify",
        "used_rf_mlp_layers": 1,
        "num_layers": 24,
        "superopt_elapsed_s_total": 0.01,
    }
    row.update(overrides)
    return row


def _minimal_bench_archive(**overrides) -> dict:
    payload = {
        "serving_bench_archive": True,
        "version": "s26",
        "device": "cpu",
        "rows": [_minimal_bench_row()],
        "search_tier": {"tier": "seed_verify"},
    }
    payload.update(overrides)
    return payload


def test_validate_serving_bench_archive_names_each_structural_defect(serving):
    """Nightly single-tier JSON must fail closed on each structural defect."""
    from yirage.serving.search_tier_archive import validate_serving_bench_archive

    assert validate_serving_bench_archive(_minimal_bench_archive()) == []
    optional = _minimal_bench_archive()
    optional.pop("search_tier")
    assert validate_serving_bench_archive(optional) == []

    missing_marker = _minimal_bench_archive()
    missing_marker.pop("serving_bench_archive")
    assert "missing serving_bench_archive=true marker" in validate_serving_bench_archive(
        missing_marker
    )
    for bad_version in ("", None, 26):
        errors = validate_serving_bench_archive(_minimal_bench_archive(version=bad_version))
        assert "missing version string" in errors
    assert "missing device string" in validate_serving_bench_archive(
        _minimal_bench_archive(device="")
    )

    early = validate_serving_bench_archive(_minimal_bench_archive(rows=[]))
    assert early == ["rows must be a non-empty list"]
    assert "rows must be a non-empty list" in validate_serving_bench_archive(
        _minimal_bench_archive(rows={"name": "qwen05b_yirage_e2e"})
    )

    no_e2e = _minimal_bench_archive(rows=[_minimal_bench_row(name="superopt_layer_0")])
    assert "rows must include qwen05b_yirage_e2e summary row" in validate_serving_bench_archive(
        no_e2e
    )
    assert "search_tier must be an object when present" in validate_serving_bench_archive(
        _minimal_bench_archive(search_tier="seed_verify")
    )
    assert "search_tier.tier required when search_tier present" in validate_serving_bench_archive(
        _minimal_bench_archive(search_tier={"full_tb_search": True})
    )

    mixed = _minimal_bench_archive(
        rows=[
            "not-a-row",
            {"name": "qwen05b_yirage_e2e", "mean_ms": 1.0},
        ]
    )
    errors = validate_serving_bench_archive(mixed)
    assert "rows[0] must be an object" in errors
    assert "rows[1] missing iters" in errors
    assert "rows[1] missing device" in errors
    assert "rows[1] missing parity_ok" in errors


def test_validate_multi_tier_archive_prefixes_nested_errors(serving):
    """A two-tier archive must name the bad tier and reject a non-true compare."""
    from yirage.serving.search_tier_archive import (
        validate_serving_multi_tier_bench_archive,
        validate_serving_search_tier_archive,
    )

    good = _minimal_bench_archive()
    bad_nested = {"version": "s26"}
    payload = {
        "serving_multi_tier_bench_archive": True,
        "version": "s29",
        "device": "cpu",
        "tiers": {"seed_verify": bad_nested, "full_tb_ray": good, "extra": []},
        "compare": {
            "baseline": {"tier": "seed_verify"},
            "candidate": {"tier": "full_tb_ray"},
            "ok": True,
        },
    }
    errors = validate_serving_multi_tier_bench_archive(payload)
    assert "tiers[seed_verify]: missing serving_bench_archive=true marker" in errors
    assert "tiers[extra] must be an object" in errors
    assert validate_serving_search_tier_archive(payload) == errors

    one_tier = {
        "serving_multi_tier_bench_archive": True,
        "version": "s29",
        "tiers": {"seed_verify": good},
        "compare": {"ok": False},
    }
    assert validate_serving_multi_tier_bench_archive(one_tier) == [
        "tiers must be a dict with at least 2 preset archives"
    ]
    assert "missing version string" in validate_serving_multi_tier_bench_archive(
        {"serving_multi_tier_bench_archive": True, "version": "", "tiers": "nope"}
    )

    incomplete = {
        "serving_multi_tier_bench_archive": True,
        "version": "s29",
        "tiers": {"seed_verify": good, "full_tb_ray": good},
    }
    assert "compare block required for multi-tier archive" in (
        validate_serving_multi_tier_bench_archive(incomplete)
    )
    incomplete["compare"] = {"ok": 1, "baseline": {"tier": "seed_verify"}}
    errors = validate_serving_multi_tier_bench_archive(incomplete)
    assert "compare must include baseline and candidate summaries" in errors
    assert "compare.ok must be true" in errors

    unmarked = dict(payload)
    unmarked.pop("serving_multi_tier_bench_archive")
    single_errors = validate_serving_search_tier_archive(unmarked)
    assert "missing serving_bench_archive=true marker" in single_errors
    assert "rows must be a non-empty list" in single_errors


def test_search_tier_summary_fallbacks_and_compare_guards(serving):
    """Compare must not treat a zero baseline or a failed parity as a speedup win."""
    from yirage.serving.search_tier_archive import (
        compare_serving_search_tier_archives,
        extract_tier_summary,
    )

    layer_only = {
        "version": "s26",
        "device": "cpu",
        "search_tier": {"tier": ""},
        "rows": [
            {
                "name": "qwen05b_yirage_e2e",
                "mean_ms": 4.0,
                "serving_search_tier": "full_tb",
            },
            {"name": "superopt_layer_0", "mean_ms": 1500.0},
            {"name": "superopt_layer_1", "mean_ms": 500.0},
        ],
    }
    summary = extract_tier_summary(layer_only)
    assert summary["tier"] == "full_tb"
    assert summary["parity_ok"] is False
    assert summary["used_rf_mlp_layers"] == 2
    assert summary["superopt_elapsed_s_total"] == 2.0
    assert summary["yirage_generate_ms"] == 4.0

    unknown = extract_tier_summary({"rows": []})
    assert unknown["tier"] == "unknown"
    assert unknown["parity_ok"] is False
    assert unknown["superopt_elapsed_s_total"] == 0.0
    assert unknown["used_rf_mlp_layers"] == 0

    baseline = _minimal_bench_archive(
        rows=[_minimal_bench_row(superopt_elapsed_s_total=0.0, parity_ok=True)]
    )
    candidate = _minimal_bench_archive(
        rows=[_minimal_bench_row(superopt_elapsed_s_total=2.0, parity_ok=False)]
    )
    report = compare_serving_search_tier_archives(
        baseline,
        candidate,
        baseline_label="seed",
        candidate_label="full",
    )
    assert report["ok"] is False
    assert report["tier_changed"] is False
    assert report["baseline_label"] == "seed"
    assert report["candidate_label"] == "full"
    assert report["superopt_slowdown_vs_baseline"] == pytest.approx(2.0 / 1e-9)

    same_positive = compare_serving_search_tier_archives(
        _minimal_bench_archive(),
        _minimal_bench_archive(
            search_tier={"tier": "full_tb_ray"},
            rows=[_minimal_bench_row(serving_search_tier="full_tb_ray")],
        ),
    )
    assert same_positive["ok"] is True
    assert same_positive["tier_changed"] is True


def test_load_and_build_archive_reject_incomplete_payloads(serving, tmp_path):
    """Loader, builder, and metadata must not invent a compare or a file digest."""
    import hashlib

    from yirage.serving.search_tier_archive import (
        build_multi_tier_bench_archive,
        load_serving_bench_archive,
        serving_bench_archive_metadata,
        serving_multi_tier_bench_archive_metadata,
    )

    payload = _minimal_bench_archive()
    path = tmp_path / "archive.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_serving_bench_archive(path)
    assert loaded["search_tier"]["tier"] == "seed_verify"
    meta = serving_bench_archive_metadata(
        loaded, archive_path=path, validation_ok=True, quick=True
    )
    assert meta["archive_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert meta["parity_ok"] is True
    assert meta["tier"] == "seed_verify"
    assert meta["quick"] is True

    missing = tmp_path / "missing.json"
    missing_meta = serving_bench_archive_metadata(payload, archive_path=missing)
    assert missing_meta["archive_path"] == str(missing)
    assert "archive_sha256" not in missing_meta

    array_path = tmp_path / "array.json"
    array_path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_serving_bench_archive(array_path)

    full = _minimal_bench_archive(
        device="cpu",
        search_tier={"tier": "full_tb_ray"},
        rows=[_minimal_bench_row(serving_search_tier="full_tb_ray", parity_ok=False)],
    )
    seed = _minimal_bench_archive(device="cpu-last")
    only_seed = build_multi_tier_bench_archive({"seed_verify": seed}, version="s26")
    assert "compare" not in only_seed.to_dict()

    both = build_multi_tier_bench_archive(
        {"full_tb_ray": full, "seed_verify": seed},
        version="s26",
    )
    built = both.to_dict()
    assert built["device"] == "cpu-last"
    assert built["compare"]["ok"] is False
    assert built["compare"]["tier_changed"] is True

    multi_meta = serving_multi_tier_bench_archive_metadata(
        {
            "version": "s26",
            "device": "cpu",
            "tiers": {"full_tb_ray": full, "seed_verify": seed},
            "compare": {"ok": False, "superopt_slowdown_vs_baseline": 3.0},
        }
    )
    assert multi_meta["compare_ok"] is False
    assert multi_meta["tier_names"] == ["full_tb_ray", "seed_verify"]
    assert multi_meta["superopt_slowdown_vs_baseline"] == 3.0
    empty_meta = serving_multi_tier_bench_archive_metadata(
        {"tiers": ["nope"], "compare": "bad"}
    )
    assert empty_meta["tier_names"] == []
    assert empty_meta["compare_ok"] is False
    assert empty_meta["superopt_slowdown_vs_baseline"] is None


def test_serving_search_tier_preset_restores_env_after_failure(serving):
    """An unknown preset must not touch env, and a raised body must restore it."""
    from yirage.serving.search_tier_archive import serving_search_tier_preset

    keys = (
        "YIRAGE_SERVING_FULL_TB_SEARCH",
        "YIRAGE_SERVING_USE_RAY",
        "YIRAGE_SERVING_USE_COORDINATOR",
        "YIRAGE_SERVING_ACCELFORGE_PRESCREEN",
        "YIRAGE_SERVING_KN_MATMUL_ONLY",
    )
    saved = {key: os.environ.get(key) for key in keys}
    try:
        os.environ["YIRAGE_SERVING_FULL_TB_SEARCH"] = "1"
        for key in keys:
            if key != "YIRAGE_SERVING_FULL_TB_SEARCH":
                os.environ.pop(key, None)
        with pytest.raises(KeyError, match="unknown serving search tier preset"):
            with serving_search_tier_preset("not_a_tier"):
                pass
        assert os.environ.get("YIRAGE_SERVING_FULL_TB_SEARCH") == "1"
        assert "YIRAGE_SERVING_KN_MATMUL_ONLY" not in os.environ
        assert "YIRAGE_SERVING_USE_RAY" not in os.environ

        with pytest.raises(RuntimeError, match="preset body failed"):
            with serving_search_tier_preset("full_tb_ray") as snapshot:
                assert snapshot["tier"] == "full_tb_ray"
                assert os.environ["YIRAGE_SERVING_FULL_TB_SEARCH"] == "1"
                assert os.environ["YIRAGE_SERVING_USE_RAY"] == "1"
                assert os.environ["YIRAGE_SERVING_USE_COORDINATOR"] == "1"
                assert "YIRAGE_SERVING_ACCELFORGE_PRESCREEN" not in os.environ
                assert "YIRAGE_SERVING_KN_MATMUL_ONLY" not in os.environ
                raise RuntimeError("preset body failed")
        assert os.environ.get("YIRAGE_SERVING_FULL_TB_SEARCH") == "1"
        assert "YIRAGE_SERVING_USE_RAY" not in os.environ
        assert "YIRAGE_SERVING_KN_MATMUL_ONLY" not in os.environ

        with serving_search_tier_preset("seed_verify") as snapshot:
            assert snapshot["tier"] == "seed_verify"
            assert "YIRAGE_SERVING_FULL_TB_SEARCH" not in os.environ
            assert os.environ["YIRAGE_SERVING_KN_MATMUL_ONLY"] == "1"
        assert os.environ.get("YIRAGE_SERVING_FULL_TB_SEARCH") == "1"
        assert "YIRAGE_SERVING_KN_MATMUL_ONLY" not in os.environ
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
