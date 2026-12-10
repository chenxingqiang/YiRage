# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S33: HF multi-step greedy generation — native vs RF MLP (G7 chain B extension)."""

from __future__ import annotations

import json
import os

import pytest

from serving_test_utils import serving, torch  # noqa: F401


pytestmark = pytest.mark.skipif(
    os.environ.get("YIRAGE_SKIP_NATIVE") == "1",
    reason="native yirage.core not built",
)


def _synthetic_multistep_payload(*, version: str = "s33") -> dict:
    ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    return {
        "serving_qwen_multistep_generation_bench": True,
        "version": version,
        "model_id": "Qwen/Qwen2-0.5B",
        "device": "cpu",
        "max_new_tokens": 4,
        "max_rf_mlp_layers": 1,
        "parity_ok": True,
        "token_match_ok": True,
        "functional_chain": "chain_b_multistep_generation",
        "mlp_backend": "torch",
        "yirage_core_used": False,
        "native_token_ids": ids,
        "rf_token_ids": ids,
    }


@pytest.fixture(scope="module")
def hf_serving(serving):
    from yirage.serving.hf_qwen_cpu_e2e import is_transformers_available

    if not is_transformers_available():
        pytest.skip("transformers not installed")
    return serving


def test_runtime_fusion_version_s33(hf_serving):
    assert hf_serving.RuntimeFusion([]).inspect()["version"] == "s50"


def test_validate_multistep_generation_synthetic(hf_serving):
    from yirage.serving.qwen_multistep_generation_bench import (
        validate_serving_qwen_multistep_generation_bench,
    )

    payload = _synthetic_multistep_payload()
    assert validate_serving_qwen_multistep_generation_bench(payload) == []


def test_validate_multistep_rejects_token_mismatch(hf_serving):
    from yirage.serving.qwen_multistep_generation_bench import (
        validate_serving_qwen_multistep_generation_bench,
    )

    bad = _synthetic_multistep_payload()
    bad["token_match_ok"] = False
    bad["parity_ok"] = False
    errors = validate_serving_qwen_multistep_generation_bench(bad)
    assert any("token_match_ok" in e for e in errors)


def test_cpu_cert_manifest_s33_contract():
    from yirage.serving.cpu_cert import serving_cpu_cert_manifest

    names = [s.name for s in serving_cpu_cert_manifest(quick=True)]
    assert "s33_contract" in names


class _RecordingMlpHook:
    """Stand-in for ``HfQwen2MlpRfHook`` that records the tensor the capsule sees."""

    def __init__(self, backend: str):
        self.backend = backend
        self.calls = []

    def forward_mlp(self, hidden, *, rf_meta=None):
        self.calls.append((hidden.detach().clone(), rf_meta))

        class _Result:
            pass

        result = _Result()
        result.hidden = hidden + 1
        return result


def _hf_module():
    import yirage.serving.hf_qwen_cpu_e2e as hf

    return hf


def test_resolve_hf_mlp_backend_keeps_prefill_on_torch(monkeypatch):
    """Explicit torch wins, and a missing core must not become the default."""
    hf = _hf_module()
    monkeypatch.setattr(hf, "is_yirage_core_available", lambda: False)
    assert hf.resolve_hf_qwen_mlp_backend(None) == hf.BACKEND_TORCH
    assert hf.resolve_hf_qwen_mlp_backend(hf.BACKEND_TORCH) == hf.BACKEND_TORCH

    monkeypatch.setattr(hf, "is_yirage_core_available", lambda: True)
    monkeypatch.setattr(hf, "require_yirage_core", lambda: None)
    assert hf.resolve_hf_qwen_mlp_backend(None) == hf.BACKEND_YIRAGE_CPU
    assert hf.resolve_hf_qwen_mlp_backend(hf.BACKEND_TORCH) == hf.BACKEND_TORCH

    def _missing_core():
        raise RuntimeError("yirage.core is not built")

    monkeypatch.setattr(hf, "require_yirage_core", _missing_core)
    with pytest.raises(RuntimeError, match="yirage.core is not built"):
        hf.resolve_hf_qwen_mlp_backend(hf.BACKEND_YIRAGE_CPU)


def test_forward_rf_mlp_hook_flattens_prefill_and_rejects_yirage_multitoken(serving, torch):
    """Chain B: torch prefill sees [B*S, H]; yirage_cpu stays decode-only."""
    hf = _hf_module()
    meta = {"enabled": {"mlp_layer_0"}}
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    hook = _RecordingMlpHook(hf.BACKEND_TORCH)

    out = hf._forward_rf_mlp_hook(hook, hidden, rf_meta=meta, device="cpu")

    assert out.shape == (2, 3, 4)
    assert torch.equal(out, hidden + 1)
    assert len(hook.calls) == 1
    seen, seen_meta = hook.calls[0]
    assert tuple(seen.shape) == (6, 4)
    assert torch.equal(seen.reshape(2, 3, 4), hidden)
    assert seen_meta is meta

    for shape in ((2, 3, 4), (1, 4, 4), (2, 1, 4), (2, 4), (1, 0, 4)):
        rejected = _RecordingMlpHook(hf.BACKEND_YIRAGE_CPU)
        with pytest.raises(ValueError, match="yirage_cpu MLP requires"):
            hf._forward_rf_mlp_hook(
                rejected,
                torch.zeros(*shape),
                rf_meta=meta,
                device="cpu",
            )
        assert rejected.calls == []

    decode_3d = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4)
    decode_hook = _RecordingMlpHook(hf.BACKEND_YIRAGE_CPU)
    decoded = hf._forward_rf_mlp_hook(decode_hook, decode_3d, rf_meta=meta, device="cpu")
    assert decoded.shape == (1, 1, 4)
    assert tuple(decode_hook.calls[0][0].shape) == (1, 4)

    row = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    row_hook = _RecordingMlpHook(hf.BACKEND_YIRAGE_CPU)
    row_out = hf._forward_rf_mlp_hook(row_hook, row, rf_meta=meta, device="cpu")
    assert row_out.shape == (1, 4)
    assert torch.equal(row_hook.calls[0][0], row)


def test_qwen2_prefill_rejects_yirage_cpu_before_the_model():
    """Prefill must refuse yirage_cpu before embed, even for a one-token prompt."""
    pytest.importorskip("transformers")
    hf = _hf_module()
    with pytest.raises(ValueError, match="cannot run prefill"):
        hf.qwen2_forward_with_rf_mlp(
            object(),
            None,
            None,
            mlp_backend=hf.BACKEND_YIRAGE_CPU,
        )


def test_hf_mlp_hook_cache_is_per_backend_and_optional(serving, torch, monkeypatch):
    """A cached torch hook must not be reused for yirage_cpu or when cache is off."""
    hf = _hf_module()
    hf.clear_hf_qwen_rf_hook_cache()
    try:
        adapter = _tiny_hf_adapter(torch, layer_id=901)
        cached = hf.build_hf_qwen_mlp_rf_hook(adapter, backend=hf.BACKEND_TORCH)
        again = hf.build_hf_qwen_mlp_rf_hook(adapter, backend=hf.BACKEND_TORCH)
        fresh = hf.build_hf_qwen_mlp_rf_hook(
            adapter, backend=hf.BACKEND_TORCH, use_cache=False
        )
        assert again is cached
        assert fresh is not cached
        assert (
            hf.build_hf_qwen_mlp_rf_hook(adapter, backend=hf.BACKEND_TORCH) is cached
        )

        def _missing_core():
            raise RuntimeError("yirage.core is not built")

        monkeypatch.setattr(hf, "require_yirage_core", _missing_core)
        with pytest.raises(RuntimeError, match="yirage.core is not built"):
            hf.build_hf_qwen_mlp_rf_hook(adapter, backend=hf.BACKEND_YIRAGE_CPU)
        assert (
            hf.build_hf_qwen_mlp_rf_hook(adapter, backend=hf.BACKEND_TORCH) is cached
        )

        hf.clear_hf_qwen_rf_hook_cache()
        rebuilt = hf.build_hf_qwen_mlp_rf_hook(adapter, backend=hf.BACKEND_TORCH)
        assert rebuilt is not cached
    finally:
        hf.clear_hf_qwen_rf_hook_cache()


def _tiny_hf_adapter(torch, *, layer_id: int):
    class _Adapter:
        pass

    adapter = _Adapter()
    adapter.layer_id = layer_id
    adapter.hidden_size = 4
    adapter.intermediate_size = 8
    adapter.device = "cpu"
    adapter.rms_weight = torch.ones(4)
    adapter.w_gate = torch.ones(4, 8)
    adapter.w_up = torch.ones(4, 8)
    adapter.w_down = torch.ones(8, 4)
    return adapter


@pytest.mark.slow
def test_multistep_generation_torch_token_match(hf_serving):
    from yirage.serving.exec_backend import BACKEND_TORCH
    from yirage.serving.hf_qwen_cpu_e2e import DEFAULT_QWEN05B_MODEL
    from yirage.serving.qwen_multistep_generation_bench import run_qwen_multistep_generation_bench

    report = run_qwen_multistep_generation_bench(
        model_id=DEFAULT_QWEN05B_MODEL,
        max_new_tokens=4,
        max_rf_mlp_layers=1,
        mlp_backend=BACKEND_TORCH,
        quick=True,
        version="s33",
    )
    assert report.token_match_ok is True
    assert report.parity_ok is True
    assert len(report.native_token_ids) == len(report.rf_token_ids)
    json.dumps(report.to_dict())


@pytest.mark.slow
def test_multistep_generation_yirage_cpu_token_match(hf_serving):
    from yirage.serving.exec_backend import BACKEND_YIRAGE_CPU
    from yirage.serving.hf_qwen_cpu_e2e import DEFAULT_QWEN05B_MODEL
    from yirage.serving.qwen_multistep_generation_bench import run_qwen_multistep_generation_bench
    from yirage.serving.yirage_exec import is_yirage_core_available, require_yirage_core

    if not is_yirage_core_available():
        pytest.skip("yirage.core not available")
    require_yirage_core()
    report = run_qwen_multistep_generation_bench(
        model_id=DEFAULT_QWEN05B_MODEL,
        max_new_tokens=4,
        max_rf_mlp_layers=1,
        mlp_backend=BACKEND_YIRAGE_CPU,
        quick=True,
        version="s33",
    )
    assert report.yirage_core_used is True
    assert report.token_match_ok is True
    assert report.superopt_elapsed_s_total > 0.0
