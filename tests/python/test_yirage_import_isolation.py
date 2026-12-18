# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""Tests for yirage import isolation between RL shim and native runtime."""

import sys
import types

import pytest

from tests.python._yirage_test_support import (
    native_core_available,
    purge_yirage_modules,
    restore_real_yirage_if_shimmed,
)


def _install_yirage_shim() -> None:
    from pathlib import Path

    python_root = Path(__file__).resolve().parents[2] / "python"
    module = types.ModuleType("yirage")
    module.__path__ = [str(python_root / "yirage")]
    module.__package__ = "yirage"
    module._is_test_shim = True  # type: ignore[attr-defined]
    sys.modules["yirage"] = module


@pytest.mark.skipif(not native_core_available(), reason="Native yirage.core not built")
def test_restore_real_yirage_after_rl_shim():
    _install_yirage_shim()
    assert restore_real_yirage_if_shimmed() is True
    import yirage

    assert hasattr(yirage, "__version__")
    assert not getattr(yirage, "_is_test_shim", False)


def test_restore_noop_without_shim():
  purge_yirage_modules()
  try:
    import yirage  # noqa: F401
  except ImportError:
    pytest.skip("yirage not installed")
  assert restore_real_yirage_if_shimmed() is False


def test_rl_package_import_does_not_load_optional_training():
    """Hardware inspection must stay importable when RLlib is absent (#243)."""
    purge_yirage_modules()
    try:
        _install_yirage_shim()
        import yirage.rl as rl

        blocked = (
            "yirage.rl.env",
            "yirage.rl.training",
            "yirage.rl.verifier",
            "yirage.rl.models",
            "yirage.rl.hardware",
        )
        assert all(name not in sys.modules for name in blocked)
        assert set(rl.__all__) <= set(rl._EXPORTS)
        assert rl._EXPORTS["ActionMaskingModel"] == ".models"
        assert rl.is_available() in (True, False)
        assert "yirage.rl.training" not in sys.modules
        with pytest.raises(AttributeError, match="yirage.rl"):
            getattr(rl, "NotAnExport")
    finally:
        purge_yirage_modules()


def test_rl_import_error_is_swallowed_only_for_action_masking(monkeypatch):
    purge_yirage_modules()
    try:
        _install_yirage_shim()
        import yirage.rl as rl

        calls = []

        def explode(module, package=None):
            calls.append(module)
            raise ImportError(module)

        for name in ("ActionMaskingModel", "HardwareProfile"):
            rl.__dict__.pop(name, None)
        monkeypatch.setattr(rl, "import_module", explode)

        assert rl.ActionMaskingModel is None
        assert rl.ActionMaskingModel is None
        assert calls == [".models"]
        with pytest.raises(ImportError, match="hardware"):
            rl.HardwareProfile
        assert calls == [".models", ".hardware"]
    finally:
        purge_yirage_modules()
