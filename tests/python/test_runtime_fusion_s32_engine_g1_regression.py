# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S32: vLLM + SGLang G1 engine-cooperative regression (G7 chains C/D)."""

from __future__ import annotations

import json

import pytest

from serving_test_utils import serving


def test_runtime_fusion_version_s32(serving):
    report = serving.run_engine_g1_regression(quick=True, version="s32")
    assert report.version == "s32"


def test_engine_g1_regression_parity(serving):
    serving.require_torch()
    report = serving.run_engine_g1_regression(quick=True, version="s32")
    assert report.parity_ok
    torch_chains = [c for c in report.chains if c.engine == "torch_surrogate"]
    assert len(torch_chains) == 2
    assert all(c.parity_ok for c in torch_chains)
    ids = {c.chain_id for c in torch_chains}
    assert ids == {"chain_c_vllm_torch", "chain_d_sglang_torch"}


def test_engine_g1_regression_json_contract(serving):
    serving.require_torch()
    report = serving.run_engine_g1_regression(quick=True, version="s32")
    payload = report.to_dict()
    assert payload["serving_engine_g1_regression"] is True
    assert payload["version"] == "s32"
    assert payload["parity_ok"] is True
    assert payload["vllm_hybrid"]["parity_ok"] is True
    assert payload["sglang_hybrid"]["parity_ok"] is True
    errors = serving.validate_serving_engine_g1_regression(payload)
    assert errors == []
    json.dumps(payload)


def test_engine_g1_regression_vllm_chain_uses_paged_kv(serving):
    serving.require_torch()
    report = serving.run_engine_g1_regression(quick=True)
    vllm = report.vllm_hybrid or {}
    assert vllm.get("parity_ok") is True
    assert vllm.get("rf_layer_ids")


def test_engine_g1_regression_sglang_chain_uses_forward_batch_meta(serving):
    serving.require_torch()
    report = serving.run_engine_g1_regression(quick=True)
    sglang = report.sglang_hybrid or {}
    assert sglang.get("parity_ok") is True
    assert sglang.get("rf_layer_ids")


def test_validate_engine_g1_regression_rejects_bad_parity(serving):
    serving.require_torch()
    report = serving.run_engine_g1_regression(quick=True)
    bad = report.to_dict()
    bad["parity_ok"] = False
    errors = serving.validate_serving_engine_g1_regression(bad)
    assert any("parity_ok" in e for e in errors)


def test_g1_native_exception_stays_off_the_torch_gate(serving, monkeypatch):
    """A crashing optional native tier records an error payload and must not
    append a chain or flip the torch merge gate.

    ``native_parity_ok`` stays None: the failure happened before a native chain
    existed. Treating the exception as a failed chain, or folding it into
    ``parity_ok``, would fail CPU cert whenever the wheel cannot serve e2e.
    """
    from yirage.serving import engine_g1_regression as g1

    monkeypatch.setattr(g1, "is_vllm_available", lambda: True)
    monkeypatch.setattr(g1, "is_sglang_available", lambda: True)

    def _boom(**_kwargs):
        raise RuntimeError("native wheel cannot serve this forward")

    monkeypatch.setattr(g1, "run_vllm_qwen2_mlp_rf_e2e", _boom)
    monkeypatch.setattr(g1, "run_sglang_qwen2_mlp_rf_e2e", _boom)

    report = g1.run_engine_g1_regression(quick=True, try_native=True, version="s32")
    assert report.parity_ok is True
    assert report.native_parity_ok is None
    assert report.vllm_native_available is True
    assert report.sglang_native_available is True
    assert report.vllm_native == {"parity_ok": False, "error": "native_vllm_e2e_failed"}
    assert report.sglang_native == {"parity_ok": False, "error": "native_sglang_e2e_failed"}
    assert {c.chain_id for c in report.chains} == {
        "chain_c_vllm_torch",
        "chain_d_sglang_torch",
    }
    assert all(c.parity_ok for c in report.chains)
    assert g1.validate_serving_engine_g1_regression(report.to_dict()) == []
    assert g1.validate_serving_native_release(report.to_dict()) != []


def test_g1_native_false_parity_is_separate_from_torch_gate(serving, monkeypatch):
    """A native report with parity_ok False is recorded, and the torch gate stays true.

    The archive validator still accepts that payload. A truthy non-bool
    ``parity_ok`` (``1``) and a missing torch chain id are rejected.
    """
    from yirage.serving import engine_g1_regression as g1

    class _Native:
        def __init__(self, plugin: str) -> None:
            self.parity_ok = False
            self.plugin = plugin

        def to_dict(self):
            return {"parity_ok": False, "plugin": self.plugin}

    monkeypatch.setattr(g1, "is_vllm_available", lambda: True)
    monkeypatch.setattr(g1, "is_sglang_available", lambda: False)
    monkeypatch.setattr(
        g1,
        "run_vllm_qwen2_mlp_rf_e2e",
        lambda **_kwargs: _Native("vllm_native"),
    )

    report = g1.run_engine_g1_regression(quick=True, try_native=True, version="s32")
    assert report.parity_ok is True
    assert report.native_parity_ok is False
    assert report.sglang_native is None
    assert report.sglang_native_available is False
    native = [c for c in report.chains if c.engine == "vllm_native"]
    torch_chains = [c for c in report.chains if c.engine == "torch_surrogate"]
    assert len(native) == 1
    assert native[0].chain_id == "chain_c_vllm_native"
    assert native[0].parity_ok is False
    assert len(torch_chains) == 2
    assert all(c.parity_ok for c in torch_chains)

    payload = report.to_dict()
    assert g1.validate_serving_engine_g1_regression(payload) == []
    assert any(
        "native_parity_ok must be true" in err
        for err in g1.validate_serving_native_release(payload)
    )

    numeric = dict(payload)
    numeric["parity_ok"] = 1
    assert (
        "parity_ok must be true for G1 regression archive"
        in g1.validate_serving_engine_g1_regression(numeric)
    )

    unmarked = dict(payload)
    unmarked["serving_engine_g1_regression"] = False
    assert any(
        "marker" in err
        for err in g1.validate_serving_engine_g1_regression(unmarked)
    )

    short = dict(payload)
    short["chains"] = [c for c in payload["chains"] if c["chain_id"] == "chain_c_vllm_torch"]
    assert (
        "chains must include vLLM and SGLang torch paths"
        in g1.validate_serving_engine_g1_regression(short)
    )
    both_ids_missing_sglang = {
        "serving_engine_g1_regression": True,
        "parity_ok": True,
        "chains": [{"chain_id": "chain_c_vllm_torch"}, "not-a-chain"],
    }
    assert (
        "missing chain_d_sglang_torch"
        in g1.validate_serving_engine_g1_regression(both_ids_missing_sglang)
    )


def test_native_release_accepts_only_exact_true(serving):
    """The release gate is separate from the torch merge gate."""
    from yirage.serving.engine_g1_regression import validate_serving_native_release

    good = {
        "serving_engine_g1_regression": True,
        "parity_ok": True,
        "native_parity_ok": True,
        "vllm_native": {"parity_ok": True},
        "sglang_native": {"parity_ok": True},
        "chains": [
            {"chain_id": "chain_c_vllm_torch", "engine": "torch_surrogate", "parity_ok": True},
            {"chain_id": "chain_c_vllm_native", "engine": "vllm_native", "parity_ok": True},
        ],
    }
    assert validate_serving_native_release(good) == []
    missing = dict(good)
    missing["native_parity_ok"] = None
    assert validate_serving_native_release(missing) == [
        "native_parity_ok must be true for native certification"
    ]


def test_cpu_cert_manifest_s32_contract():
    from yirage.serving.cpu_cert import serving_cpu_cert_manifest

    names = [s.name for s in serving_cpu_cert_manifest(quick=True)]
    assert "s32_contract" in names


def test_engine_g1_quick_both_chains_parity(serving):
    serving.require_torch()
    report = serving.run_engine_g1_regression(quick=True)
    assert report.parity_ok is True
    torch_chains = {c.chain_id: c for c in report.chains if c.engine == "torch_surrogate"}
    assert torch_chains["chain_c_vllm_torch"].parity_ok is True
    assert torch_chains["chain_d_sglang_torch"].parity_ok is True
    assert (report.vllm_hybrid or {}).get("parity_ok") is True
    assert (report.sglang_hybrid or {}).get("parity_ok") is True


def test_g1_native_exception_cannot_hide_behind_success(serving, monkeypatch):
    from yirage.serving import engine_g1_regression as g1
    from types import SimpleNamespace

    def crash(**kwargs):
        raise RuntimeError("failed native execution")

    success = SimpleNamespace(plugin="test", parity_ok=True, to_dict=lambda: {"parity_ok": True})
    monkeypatch.setattr(g1, "is_vllm_available", lambda: True)
    monkeypatch.setattr(g1, "is_sglang_available", lambda: True)
    monkeypatch.setattr(g1, "run_vllm_qwen2_mlp_rf_e2e", lambda **kw: success)
    monkeypatch.setattr(g1, "run_sglang_qwen2_mlp_rf_e2e", crash)
    report = g1.run_engine_g1_regression(quick=True, try_native=True)
    assert report.parity_ok is True
    assert report.native_parity_ok is False
    assert g1.validate_serving_native_release(report.to_dict())


@pytest.mark.parametrize("quick,expected", [(True, 3), (False, 4)])
def test_g1_native_sglang_meta_matches_hidden_rows(serving, monkeypatch, quick, expected):
    from types import SimpleNamespace
    from yirage.serving import engine_g1_regression as g1

    observed = []

    def capture(*, forward_batch, batch, **kwargs):
        observed.append((batch, len(forward_batch.extend_seq_lens),
                         len(forward_batch.seq_lens), len(forward_batch.block_tables)))
        return SimpleNamespace(plugin="sglang", parity_ok=True, to_dict=lambda: {"parity_ok": True})

    monkeypatch.setattr(g1, "is_vllm_available", lambda: False)
    monkeypatch.setattr(g1, "is_sglang_available", lambda: True)
    monkeypatch.setattr(g1, "run_sglang_qwen2_mlp_rf_e2e", capture)
    report = g1.run_engine_g1_regression(quick=quick, try_native=True)
    assert observed == [(expected,) * 4]
    assert report.native_parity_ok is True
