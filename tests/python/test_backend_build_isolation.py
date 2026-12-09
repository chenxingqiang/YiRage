# Copyright 2025 YiRage Project
# SPDX-License-Identifier: Apache-2.0
"""Backend flag matrix: CPU-only, CUDA-enabled, Ascend-disabled.

The CMake plan is the same file the top-level build includes. These cases
do not compile vendor SDKs; they fail if a disabled backend is selected.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "cmake" / "backend_isolation.cmake"


def _plan(defines: list[str]) -> dict[str, str]:
    cmd = ["cmake", *defines, "-P", str(_SCRIPT)]
    result = subprocess.run(cmd, cwd=_REPO, capture_output=True, text=True)
    output = result.stdout + result.stderr
    if result.returncode != 0:
        raise AssertionError(f"cmake plan failed ({result.returncode}):\n{output}")
    line = next(
        (ln for ln in output.splitlines() if "YIRAGE_BACKEND_PLAN" in ln),
        "",
    )
    assert line, output
    body = line.split("YIRAGE_BACKEND_PLAN", 1)[1].strip()
    plan: dict[str, str] = {}
    for item in body.split():
        key, value = item.split("=", 1)
        plan[key] = value
    return plan


def test_cpu_only_plan_disables_cuda_cudnn_and_ascend():
    plan = _plan([])
    assert plan["cpu"] == "ON"
    assert plan["cuda"] == "OFF"
    assert plan["cudnn"] == "OFF"
    assert plan["ascend"] == "OFF"


def test_cuda_enabled_plan_keeps_ascend_disabled():
    plan = _plan(
        ["-DUSE_CUDA=ON", "-DUSE_CUDNN=ON", "-DUSE_ASCEND=OFF", "-DUSE_CPU=ON"]
    )
    assert plan["cpu"] == "ON"
    assert plan["cuda"] == "ON"
    assert plan["cudnn"] == "ON"
    assert plan["ascend"] == "OFF"


def test_ascend_disabled_when_explicitly_off_with_cuda():
    plan = _plan(["-DUSE_CUDA=ON", "-DUSE_ASCEND=OFF", "-DUSE_CUDNN=OFF"])
    assert plan["cuda"] == "ON"
    assert plan["ascend"] == "OFF"
    assert plan["cudnn"] == "OFF"


def test_cudnn_without_cuda_is_rejected():
    result = subprocess.run(
        ["cmake", "-DUSE_CUDNN=ON", "-DUSE_CUDA=OFF", "-P", str(_SCRIPT)],
        cwd=_REPO,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "USE_CUDNN=ON requires USE_CUDA=ON" in output


def test_cmake_macros_do_not_enable_cudnn_without_cuda(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "cmake_macros", _REPO / "python" / "yirage" / "cmake_macros.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = tmp_path / "config.cmake"
    cfg.write_text("set(USE_CPU ON)\nset(USE_CUDA OFF)\nset(USE_CUDNN ON)\n")
    names = [name for name, _ in mod.macros_from_config(str(cfg))]
    assert "YIRAGE_BACKEND_CUDNN_ENABLED" not in names
    assert "YIRAGE_BACKEND_CUDA_ENABLED" not in names


def test_ascend_sources_are_omitted_unless_enabled():
    text = (_REPO / "CMakeLists.txt").read_text(encoding="utf-8")
    assert 'REGEX "/ascend|ascend_"' in text
    assert "acl/acl.h was not found" in text
    assert "USE_CUDNN=ON but cudnn.h was not found" in text


def test_isolation_script_is_what_cmake_includes():
    text = (_REPO / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "cmake/backend_isolation.cmake" in text
