# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""Serving CPU superoptimize Ray opt-in contract tests."""

from __future__ import annotations

import pytest

from serving_test_utils import import_serving


@pytest.fixture(scope="module")
def yirage_exec():
    import_serving()
    from yirage.serving import yirage_exec as mod

    return mod


def test_resolve_serving_use_ray_default_off(yirage_exec, monkeypatch):
    monkeypatch.delenv("YIRAGE_SERVING_USE_RAY", raising=False)
    assert yirage_exec.resolve_serving_use_ray() is False
    assert yirage_exec.serving_superoptimize_ray_kwargs() == {"use_ray": False}


def test_resolve_serving_use_ray_env_on(yirage_exec, monkeypatch):
    monkeypatch.setenv("YIRAGE_SERVING_USE_RAY", "1")
    assert yirage_exec.resolve_serving_use_ray() is True
    assert yirage_exec.serving_superoptimize_ray_kwargs()["use_ray"] is True


def test_superoptimize_kwargs_ray_uses_auto_search_space(yirage_exec, monkeypatch):
    monkeypatch.setenv("YIRAGE_SERVING_USE_RAY", "1")
    kwargs = yirage_exec.superoptimize_kwargs(quick=True)
    assert kwargs["use_ray"] is True
    assert "griddims" not in kwargs
    assert "blockdims" not in kwargs


def test_apply_serving_tractability_ray_disables_seed_verify_env(yirage_exec, monkeypatch):
    monkeypatch.delenv("YIRAGE_SERVING_USE_RAY", raising=False)
    monkeypatch.delenv("YIRAGE_SERVING_KN_MATMUL_ONLY", raising=False)
    yirage_exec.apply_serving_kn_down_matmul_tractability(use_ray=True)
    import os

    assert os.environ.get("YIRAGE_SERVING_USE_RAY") == "1"
    assert "YIRAGE_SERVING_KN_MATMUL_ONLY" not in os.environ


def test_apply_serving_tractability_full_tb_disables_seed_verify(yirage_exec, monkeypatch):
    monkeypatch.setenv("YIRAGE_SERVING_FULL_TB_SEARCH", "1")
    monkeypatch.setenv("YIRAGE_SERVING_KN_MATMUL_ONLY", "1")
    yirage_exec.apply_serving_kn_down_matmul_tractability(use_ray=False)
    import os

    assert os.environ.get("YIRAGE_SERVING_FULL_TB_SEARCH") == "1"
    assert "YIRAGE_SERVING_KN_MATMUL_ONLY" not in os.environ


def test_apply_serving_tractability_default_sets_seed_verify_env(yirage_exec, monkeypatch):
    monkeypatch.delenv("YIRAGE_SERVING_USE_RAY", raising=False)
    monkeypatch.delenv("YIRAGE_SERVING_KN_MATMUL_ONLY", raising=False)
    yirage_exec.apply_serving_kn_down_matmul_tractability(use_ray=False)
    import os

    assert os.environ.get("YIRAGE_SERVING_KN_MATMUL_ONLY") == "1"
    assert "YIRAGE_SERVING_USE_RAY" not in os.environ


def test_resolve_serving_use_coordinator_follows_ray(yirage_exec, monkeypatch):
    monkeypatch.delenv("YIRAGE_SERVING_USE_COORDINATOR", raising=False)
    monkeypatch.setenv("YIRAGE_SERVING_USE_RAY", "1")
    assert yirage_exec.resolve_serving_use_coordinator() is True
    monkeypatch.setenv("YIRAGE_SERVING_USE_COORDINATOR", "0")
    assert yirage_exec.resolve_serving_use_coordinator() is False


def test_serving_bool_env_accepts_documented_spellings(yirage_exec, monkeypatch):
    """Non-empty strings are not truthy. Only 1/true/yes/on enable a search flag."""
    flags = (
        ("YIRAGE_SERVING_USE_RAY", yirage_exec.resolve_serving_use_ray),
        ("YIRAGE_SERVING_FULL_TB_SEARCH", yirage_exec.resolve_serving_full_tb_search),
        ("YIRAGE_SERVING_ACCELFORGE_PRESCREEN", yirage_exec.resolve_serving_accelforge_prescreen),
    )
    truthy = ("1", " true ", "YES", "On")
    falsy = ("0", "false", "NO", " off ", "maybe", "  ")
    for key, resolve in flags:
        monkeypatch.delenv(key, raising=False)
        assert resolve() is False
        for raw in truthy:
            monkeypatch.setenv(key, raw)
            assert resolve() is True, (key, raw)
        for raw in falsy:
            monkeypatch.setenv(key, raw)
            assert resolve() is False, (key, raw)


def test_coordinator_explicit_value_overrides_ray(yirage_exec, monkeypatch):
    monkeypatch.delenv("YIRAGE_SERVING_USE_RAY", raising=False)
    monkeypatch.setenv("YIRAGE_SERVING_USE_COORDINATOR", " yes ")
    assert yirage_exec.resolve_serving_use_coordinator() is True
    monkeypatch.setenv("YIRAGE_SERVING_USE_RAY", "1")
    monkeypatch.setenv("YIRAGE_SERVING_USE_COORDINATOR", "off")
    assert yirage_exec.resolve_serving_use_coordinator() is False


def test_resolve_serving_num_workers_clamps_and_rejects(yirage_exec, monkeypatch):
    monkeypatch.delenv("YIRAGE_SERVING_RAY_WORKERS", raising=False)
    assert yirage_exec.resolve_serving_num_workers() == 2
    assert yirage_exec.resolve_serving_num_workers(default=0) == 1
    monkeypatch.setenv("YIRAGE_SERVING_RAY_WORKERS", " 4 ")
    assert yirage_exec.resolve_serving_num_workers(default=9) == 4
    for raw in ("0", "-3"):
        monkeypatch.setenv("YIRAGE_SERVING_RAY_WORKERS", raw)
        assert yirage_exec.resolve_serving_num_workers() == 1
    monkeypatch.setenv("YIRAGE_SERVING_RAY_WORKERS", "   ")
    assert yirage_exec.resolve_serving_num_workers() == 2
    monkeypatch.setenv("YIRAGE_SERVING_RAY_WORKERS", "nope")
    with pytest.raises(ValueError):
        yirage_exec.resolve_serving_num_workers()


def test_ray_kwargs_hide_workers_when_ray_off_and_clamp_when_on(yirage_exec, monkeypatch):
    monkeypatch.delenv("YIRAGE_SERVING_USE_RAY", raising=False)
    monkeypatch.setenv("YIRAGE_SERVING_RAY_WORKERS", "0")
    assert yirage_exec.serving_superoptimize_ray_kwargs() == {"use_ray": False}
    monkeypatch.setenv("YIRAGE_SERVING_USE_RAY", "true")
    monkeypatch.delenv("YIRAGE_SERVING_RAY_WORKERS", raising=False)
    assert yirage_exec.serving_superoptimize_ray_kwargs() == {"use_ray": True}
    monkeypatch.setenv("YIRAGE_SERVING_RAY_WORKERS", "0")
    assert yirage_exec.serving_superoptimize_ray_kwargs() == {
        "use_ray": True,
        "num_workers": 1,
    }


def test_search_tier_ray_branch_follows_coordinator(yirage_exec, monkeypatch):
    monkeypatch.delenv("YIRAGE_SERVING_FULL_TB_SEARCH", raising=False)
    monkeypatch.delenv("YIRAGE_SERVING_ACCELFORGE_PRESCREEN", raising=False)
    monkeypatch.setenv("YIRAGE_SERVING_USE_RAY", "1")
    monkeypatch.delenv("YIRAGE_SERVING_USE_COORDINATOR", raising=False)
    assert yirage_exec.resolve_serving_search_tier() == "ray_coordinator"
    monkeypatch.setenv("YIRAGE_SERVING_USE_COORDINATOR", "false")
    assert yirage_exec.resolve_serving_search_tier() == "ray"


def test_search_tier_ignores_prescreen_and_coordinator_without_ray(yirage_exec, monkeypatch):
    monkeypatch.delenv("YIRAGE_SERVING_FULL_TB_SEARCH", raising=False)
    monkeypatch.delenv("YIRAGE_SERVING_USE_RAY", raising=False)
    monkeypatch.setenv("YIRAGE_SERVING_ACCELFORGE_PRESCREEN", "1")
    monkeypatch.setenv("YIRAGE_SERVING_USE_COORDINATOR", "on")
    assert yirage_exec.resolve_serving_search_tier() == "seed_verify"


def test_full_tb_ray_label_does_not_require_coordinator(yirage_exec, monkeypatch):
    monkeypatch.setenv("YIRAGE_SERVING_FULL_TB_SEARCH", "1")
    monkeypatch.setenv("YIRAGE_SERVING_USE_RAY", "yes")
    monkeypatch.setenv("YIRAGE_SERVING_USE_COORDINATOR", "0")
    monkeypatch.delenv("YIRAGE_SERVING_ACCELFORGE_PRESCREEN", raising=False)
    assert yirage_exec.resolve_serving_search_tier() == "full_tb_ray"
    monkeypatch.setenv("YIRAGE_SERVING_ACCELFORGE_PRESCREEN", "on")
    assert yirage_exec.resolve_serving_search_tier() == "full_tb_ray_accelforge"


def test_latency_budget_blank_parses_and_garbage_raises(yirage_exec, monkeypatch):
    monkeypatch.setenv("YIRAGE_SERVING_ACCELFORGE_LATENCY_BUDGET_MS", "   ")
    assert yirage_exec.resolve_serving_accelforge_latency_budget_ms() is None
    monkeypatch.setenv("YIRAGE_SERVING_ACCELFORGE_LATENCY_BUDGET_MS", " 2.5 ")
    assert yirage_exec.resolve_serving_accelforge_latency_budget_ms() == 2.5
    monkeypatch.setenv("YIRAGE_SERVING_ACCELFORGE_LATENCY_BUDGET_MS", "fast")
    with pytest.raises(ValueError):
        yirage_exec.resolve_serving_accelforge_latency_budget_ms()


def test_apply_serving_env_none_unsets_and_empty_is_noop(yirage_exec, monkeypatch):
    import os

    monkeypatch.setenv("YIRAGE_SERVING_USE_RAY", "1")
    monkeypatch.setenv("YIRAGE_SERVING_FULL_TB_SEARCH", "1")
    yirage_exec.apply_serving_env(None)
    yirage_exec.apply_serving_env({})
    assert os.environ["YIRAGE_SERVING_USE_RAY"] == "1"
    assert os.environ["YIRAGE_SERVING_FULL_TB_SEARCH"] == "1"
    yirage_exec.apply_serving_env(
        {
            "YIRAGE_SERVING_USE_RAY": None,
            "YIRAGE_SERVING_FULL_TB_SEARCH": "0",
        }
    )
    assert "YIRAGE_SERVING_USE_RAY" not in os.environ
    assert os.environ["YIRAGE_SERVING_FULL_TB_SEARCH"] == "0"


def test_inspect_search_tier_reports_clamped_workers(yirage_exec, monkeypatch):
    monkeypatch.setenv("YIRAGE_SERVING_USE_RAY", "1")
    monkeypatch.setenv("YIRAGE_SERVING_USE_COORDINATOR", "false")
    monkeypatch.delenv("YIRAGE_SERVING_FULL_TB_SEARCH", raising=False)
    monkeypatch.delenv("YIRAGE_SERVING_ACCELFORGE_PRESCREEN", raising=False)
    monkeypatch.setenv("YIRAGE_SERVING_RAY_WORKERS", "0")
    monkeypatch.delenv("YIRAGE_SERVING_ACCELFORGE_LATENCY_BUDGET_MS", raising=False)
    snap = yirage_exec.inspect_serving_search_tier()
    assert snap["tier"] == "ray"
    assert snap["use_coordinator"] is False
    assert snap["ray_workers"] == 1
    assert snap["accelforge_latency_budget_ms"] is None


def test_build_serving_cpu_search_config_has_blockdims(yirage_exec):
    from tests.python._yirage_test_support import native_core_available

    if not native_core_available():
        pytest.skip("yirage.core not built")
    import yirage as yr

    graph = yr.new_kernel_graph()
    a = graph.new_input(dims=(1, 32), dtype=yr.float32)
    b = graph.new_input(dims=(32, 64), dtype=yr.float32)
    graph.mark_output(graph.matmul(a, b))
    cfg = yirage_exec.build_serving_cpu_search_config(graph)
    assert cfg["griddims"]
    assert len(cfg["blockdims"]) >= 1
    assert cfg["franges"]


@pytest.mark.slow
def test_superoptimize_down_matmul_coordinator_local_smoke(yirage_exec, monkeypatch):
    from tests.python._yirage_test_support import native_core_available

    if not native_core_available():
        pytest.skip("yirage.core not built")
    monkeypatch.setenv("YIRAGE_SERVING_USE_RAY", "1")
    monkeypatch.setenv("YIRAGE_SERVING_USE_COORDINATOR", "1")
    monkeypatch.setenv("YIRAGE_SERVING_RAY_WORKERS", "2")
    import yirage as yr

    graph = yr.new_kernel_graph()
    a = graph.new_input(dims=(1, 32), dtype=yr.float32)
    b = graph.new_input(dims=(32, 64), dtype=yr.float32)
    graph.mark_output(graph.matmul(a, b))
    # Local coordinator (no Ray cluster) for contract smoke
    monkeypatch.setattr(
        yirage_exec,
        "resolve_serving_use_ray",
        lambda **_: False,
    )
    opt = yirage_exec.superoptimize_down_matmul_via_coordinator(graph, quick=True)
    assert opt is not None
    assert opt.backend == "cpu"
