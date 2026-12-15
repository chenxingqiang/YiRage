# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""PyTorch execution + latency measurement for RuntimeFusion (no mock)."""

from __future__ import annotations

from serving_test_utils import serving, torch  # noqa: F401


def test_torch_mlp_capsule_forward(serving, torch):
    cap = serving.MlpFusionCapsule.from_random(
        hidden_size=32,
        intermediate_size=64,
        seed=2,
        backend=serving.BACKEND_TORCH,
    )
    assert cap.plan.backend == serving.BACKEND_TORCH
    x = torch.randn(4, 32, dtype=torch.float32)
    out = cap.execute({"hidden": x})["hidden"]
    assert isinstance(out, torch.Tensor)
    assert out.shape == x.shape
    assert not torch.allclose(out, x)


def test_torch_hybrid_matches_engine_full(serving, torch):
    model = serving.TorchEngineModel(4, hidden_size=16, intermediate_size=32, seed=5)
    hybrid = serving.HybridModelOverride(model, max_rf_mlp_layers=2)
    x = torch.randn(2, 16, dtype=torch.float32, device=model.device)
    with torch.no_grad():
        result = hybrid.forward(x)
        ref = model.forward_engine_full(x)
    assert result.rf_layer_ids == [0, 1]
    assert torch.allclose(result.hidden, ref, rtol=1e-5, atol=1e-5)


def test_torch_sm_budget_skip_still_correct(serving, torch):
    model = serving.TorchEngineModel(2, hidden_size=8, intermediate_size=16, seed=1)
    hybrid = serving.HybridModelOverride(model, max_rf_mlp_layers=2)
    x = torch.randn(2, 8, dtype=torch.float32, device=model.device)
    with torch.no_grad():
        out = hybrid.forward(
            x,
            rf_meta={"sm_budget": 0, "extras": {"total_sms": 8, "reserved_aux_sms": 2}},
        )
        ref = model.forward_engine_full(x)
    assert out.rf_layer_ids == []
    assert torch.allclose(out.hidden, ref, rtol=1e-5, atol=1e-5)


def test_torch_forward_bench_runs(serving, torch):
    model = serving.TorchEngineModel(2, hidden_size=64, intermediate_size=128, seed=0)
    hybrid = serving.HybridModelOverride(model, max_rf_mlp_layers=1)
    x = torch.randn(8, 64, dtype=torch.float32, device=model.device)

    def _engine():
        model.forward_engine_full(x)

    def _hybrid():
        hybrid.forward(x)

    eng = serving.bench_forward(_engine, name="engine_full", warmup=2, iters=10)
    hyb = serving.bench_forward(_hybrid, name="hybrid_rf_k1", warmup=2, iters=10)
    assert eng.mean_ms > 0
    assert hyb.mean_ms > 0
    assert eng.device == model.device


def test_row_projection_mapping(serving, torch):
    import pytest
    from yirage.serving.torch_engine import RowProjection

    for ids in ((0,), (1, 1), (-1, 0), (0, True)):
        with pytest.raises(ValueError):
            RowProjection(ids)
    with pytest.raises(ValueError):
        RowProjection((3, 1), root=2)
    projection = RowProjection((3, 1, 0), root=1)
    x = torch.arange(35, dtype=torch.float32).view(7, 5)
    w = torch.arange(20, dtype=torch.float32).view(5, 4)
    shards = projection.shard(x)
    assert shards.shape == (3, 3, 5)
    assert torch.equal(shards[1], x[3:6])
    assert torch.equal(shards[2, 0], x[6])
    assert not shards[2, 1:].count_nonzero()
    assert torch.equal(projection(x, w), x @ w)
    with pytest.raises(ValueError):
        projection(x.double(), w)
    with pytest.raises(ValueError):
        projection(x, w.T)


def test_row_projection_engine(serving, torch):
    from yirage.serving.torch_engine import RowProjection

    projection = RowProjection((2, 0), root=1)
    kwargs = dict(hidden_size=9, intermediate_size=17, device="cpu")
    ref = serving.TorchEngineModel(2, **kwargs)
    model = serving.TorchEngineModel(2, **kwargs, row_projection=projection)
    for rows in (1, 2, 3, 7):
        x = torch.randn(rows, 9)
        torch.testing.assert_close(model.forward_engine_full(x), ref.forward_engine_full(x))
    assert projection.calls == 6
    assert model.inspect()["row_backend"] == "torch_reference"


def test_native_row_projection(serving, torch):
    import os
    import pytest
    from yirage.serving.torch_engine import RowProjection

    path = os.environ.get("YIRAGE_TEST_ROW_LIBRARY")
    if not path:
        pytest.skip("Optional NCCL row library unavailable")
    kwargs = dict(hidden_size=9, intermediate_size=17, device="cpu")
    x = torch.randn(5, 9)
    with RowProjection((1, 0), root=1, library=path, budget_bytes=1) as projection:
        model = serving.TorchEngineModel(2, **kwargs, row_projection=projection)
        with pytest.raises(RuntimeError, match="budget"):
            model.forward_engine_full(x)
        assert projection.calls == 0
    with pytest.raises(RuntimeError, match="closed"):
        model.forward_engine_full(x)
    if os.environ.get("YIRAGE_TEST_ROW_HARDWARE") == "1":
        ref = serving.TorchEngineModel(2, **kwargs)
        for root in (0, 1):
            with RowProjection((1, 0), root=root, library=path) as projection:
                model = serving.TorchEngineModel(2, **kwargs, row_projection=projection)
                for hidden in (x, -x, x[:2], x):
                    torch.testing.assert_close(model.forward_engine_full(hidden),
                                               ref.forward_engine_full(hidden))
                assert projection.calls == 8
