# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""Audit gates that do not need the native runtime."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_unknown_hw_model_is_not_m2():
    probe = _load(
        "yirage_device_probe",
        ROOT / "python" / "yirage" / "backends" / "mps" / "device_probe.py",
    )
    assert probe.apple_gpu_family_from_hw_model("") == 0
    assert probe.apple_gpu_family_from_hw_model("MacBookPro99,1") == 0
    assert probe.apple_gpu_family_from_hw_model("Mac13,1") == 7
    assert probe.apple_gpu_family_from_hw_model("Mac14,13") == 7
    assert probe.apple_gpu_family_from_hw_model("Mac14,2") == 8
    assert probe.apple_gpu_family_from_hw_model("Mac15,4") == 8
    assert probe.apple_gpu_family_from_hw_model("Mac15,9") == 9
    assert probe.apple_gpu_family_from_hw_model("Mac16,1") == 10


def test_backend_matrix_has_no_full_support_claim():
    checker = _load(
        "check_backend_matrix",
        ROOT / "scripts" / "check_backend_matrix.py",
    )
    assert checker.full_support_errors() == []


def test_release_bench_rejects_skipped_search():
    checker = _load(
        "check_release_bench_search",
        ROOT / "scripts" / "check_release_bench_search.py",
    )
    assert checker.release_bench_search_errors(
        [{"workload": "plain", "fusion_search_skipped": True, "search_executed": False}]
    )
    assert (
        checker.release_bench_search_errors(
            [{"workload": "plain", "fusion_search_skipped": False, "search_executed": True}]
        )
        == []
    )


def test_mps_tolerances_are_tighter_than_absolute_tenth():
    numeric = _load("mps_numeric", ROOT / "tests" / "mps" / "mps_numeric.py")
    fp32 = numeric.mps_close_tolerances("torch.float32")
    fp16 = numeric.mps_close_tolerances("float16")
    assert fp32 == (1e-4, 1e-4)
    assert fp16[0] < 0.1 and fp16[1] < 0.1
