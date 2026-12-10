# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S1: FusionPlan / MLP FusionCapsule / RuntimeFusion.step (torch)."""

from __future__ import annotations

import pytest

from serving_test_utils import serving, torch  # noqa: F401


def test_fusion_plan_mlp_dict_has_standard_identity(serving):
    plan = serving.FusionPlan.mlp(hidden_size=32, intermediate_size=64)
    d = plan.to_dict()
    assert d["kind"] == "mlp"
    assert d["name"] == "mlp_rms_gated_residual"
    assert "mugraph_mlp" in d["legacy_aliases"]
    assert "mirage" not in plan.name.lower()
    assert plan.kind != "megakernel"


def test_mlp_capsule_matches_torch_oracle(serving, torch):
    cap = serving.MlpFusionCapsule.from_random(
        hidden_size=48, intermediate_size=96, seed=7, backend=serving.BACKEND_TORCH
    )
    x = torch.randn(4, 48, dtype=torch.float32)
    with torch.no_grad():
        out = cap.execute({"hidden": x})["hidden"]
        rms_w, w_g, w_u, w_d = cap.weights()
        ref = serving.mlp_torch(x, rms_weight=rms_w, w_gate=w_g, w_up=w_u, w_down=w_d)
    assert torch.allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_rf_step_selects_mlp_capsule(serving, torch):
    cap = serving.MlpFusionCapsule.from_random(
        hidden_size=32, intermediate_size=64, seed=3, backend=serving.BACKEND_TORCH
    )
    rf = serving.RuntimeFusion([cap])
    x = torch.randn(2, 32, dtype=torch.float32)
    result = rf.step({"hidden": x}, meta={"enabled": {cap.name}})
    assert result.ran == [cap.name]
    assert result.skipped == []
    assert tuple(result.outputs["hidden"].shape) == x.shape
    assert not torch.allclose(result.outputs["hidden"], x)


def test_rf_step_can_skip_capsule_identity(serving, torch):
    cap = serving.MlpFusionCapsule.from_random(
        hidden_size=32, intermediate_size=64, seed=3, backend=serving.BACKEND_TORCH
    )
    rf = serving.RuntimeFusion([cap])
    x = torch.randn(2, 32, dtype=torch.float32)
    result = rf.step({"hidden": x}, meta={"force_skip_all": True})
    assert result.ran == []
    assert result.skipped == [cap.name]
    assert torch.allclose(result.outputs["hidden"], x)


def test_rf_step_disabled_list(serving, torch):
    cap = serving.MlpFusionCapsule.from_random(
        hidden_size=16, intermediate_size=32, seed=1, name="mlp_a", backend=serving.BACKEND_TORCH
    )
    rf = serving.RuntimeFusion([cap])
    x = torch.zeros(1, 16, dtype=torch.float32)
    result = rf.step({"hidden": x}, meta={"disabled": {"mlp_a"}})
    assert result.skipped == ["mlp_a"]
    assert result.ran == []


def test_runtime_fusion_inspect_lists_capsule(serving):
    cap = serving.MlpFusionCapsule.from_random(hidden_size=8, intermediate_size=16, seed=0)
    rf = serving.RuntimeFusion([cap])
    info = rf.inspect()
    assert info["runtime"] == "RuntimeFusion"
    assert info["version"] == "s50"
    assert info["capsules"][0]["plan"]["backend"] == serving.BACKEND_TORCH


def test_rf_step_empty_enabled_skips_every_capsule(serving, torch):
    cap = serving.MlpFusionCapsule.from_random(
        hidden_size=16, intermediate_size=32, seed=1, name="mlp_a", backend=serving.BACKEND_TORCH
    )
    rf = serving.RuntimeFusion([cap])
    x = torch.randn(2, 16, dtype=torch.float32)
    result = rf.step({"hidden": x}, meta={"enabled": set()})
    assert result.ran == []
    assert result.skipped == ["mlp_a"]
    assert torch.equal(result.outputs["hidden"], x)


def test_rf_step_force_skip_overrides_enabled(serving, torch):
    cap = serving.MlpFusionCapsule.from_random(
        hidden_size=16, intermediate_size=32, seed=2, name="mlp_a", backend=serving.BACKEND_TORCH
    )
    rf = serving.RuntimeFusion([cap])
    x = torch.randn(2, 16, dtype=torch.float32)
    result = rf.step(
        {"hidden": x},
        meta={"force_skip_all": True, "enabled": {"mlp_a"}},
    )
    assert result.ran == []
    assert result.skipped == ["mlp_a"]
    assert torch.equal(result.outputs["hidden"], x)


def test_rf_step_enabled_overrides_disabled(serving, torch):
    a = serving.MlpFusionCapsule.from_random(
        hidden_size=16, intermediate_size=32, seed=3, name="a", backend=serving.BACKEND_TORCH
    )
    b = serving.MlpFusionCapsule.from_random(
        hidden_size=16, intermediate_size=32, seed=4, name="b", backend=serving.BACKEND_TORCH
    )
    rf = serving.RuntimeFusion([a, b])
    x = torch.randn(2, 16, dtype=torch.float32)
    result = rf.step(
        {"hidden": x},
        meta={"enabled": {"b"}, "disabled": {"a", "b"}},
    )
    assert result.ran == ["b"]
    assert result.skipped == ["a"]
    with torch.no_grad():
        expected = b.execute({"hidden": x})["hidden"]
    assert torch.allclose(result.outputs["hidden"], expected, rtol=1e-5, atol=1e-5)


def test_rf_step_disabled_leaves_sibling_capsule_running(serving, torch):
    a = serving.MlpFusionCapsule.from_random(
        hidden_size=16, intermediate_size=32, seed=5, name="a", backend=serving.BACKEND_TORCH
    )
    b = serving.MlpFusionCapsule.from_random(
        hidden_size=16, intermediate_size=32, seed=6, name="b", backend=serving.BACKEND_TORCH
    )
    rf = serving.RuntimeFusion([a, b])
    x = torch.randn(2, 16, dtype=torch.float32)
    result = rf.step({"hidden": x}, meta={"disabled": {"a"}})
    assert result.ran == ["b"]
    assert result.skipped == ["a"]
    with torch.no_grad():
        expected = b.execute({"hidden": x})["hidden"]
    assert torch.allclose(result.outputs["hidden"], expected, rtol=1e-5, atol=1e-5)


def test_runtime_fusion_rejects_duplicate_capsule_names(serving):
    first = serving.MlpFusionCapsule.from_random(
        hidden_size=8, intermediate_size=16, seed=1, name="dup"
    )
    second = serving.MlpFusionCapsule.from_random(
        hidden_size=8, intermediate_size=16, seed=2, name="dup"
    )
    with pytest.raises(ValueError, match="unique"):
        serving.RuntimeFusion([first, second])
    rf = serving.RuntimeFusion([first])
    with pytest.raises(ValueError, match="duplicate"):
        rf.register(second)


def test_mlp_capsule_rejects_bad_plan_and_weight_layout(serving, torch):
    """Wrong FusionPlan kind or weight orientation must fail before a matmul."""
    hidden, intermediate = 4, 8
    plan = serving.FusionPlan.mlp(
        hidden_size=hidden,
        intermediate_size=intermediate,
        backend=serving.BACKEND_TORCH,
    )

    def build(**overrides):
        weights = {
            "rms_weight": torch.ones(hidden),
            "w_gate": torch.ones(hidden, intermediate),
            "w_up": torch.ones(hidden, intermediate),
            "w_down": torch.ones(intermediate, hidden),
        }
        weights.update(overrides)
        return serving.MlpFusionCapsule(plan, **weights)

    attn = serving.FusionPlan(
        name="attn",
        kind="attn_tile",
        hidden_size=hidden,
        intermediate_size=intermediate,
        backend=serving.BACKEND_TORCH,
    )
    with pytest.raises(ValueError, match="plan.kind"):
        serving.MlpFusionCapsule(
            attn,
            rms_weight=torch.ones(hidden),
            w_gate=torch.ones(hidden, intermediate),
            w_up=torch.ones(hidden, intermediate),
            w_down=torch.ones(intermediate, hidden),
        )

    missing_intermediate = serving.FusionPlan(
        name="mlp",
        kind="mlp",
        hidden_size=hidden,
        intermediate_size=None,
        backend=serving.BACKEND_TORCH,
    )
    with pytest.raises(ValueError, match="intermediate_size"):
        serving.MlpFusionCapsule(
            missing_intermediate,
            rms_weight=torch.ones(hidden),
            w_gate=torch.ones(hidden, intermediate),
            w_up=torch.ones(hidden, intermediate),
            w_down=torch.ones(intermediate, hidden),
        )

    with pytest.raises(ValueError, match=r"rms_weight shape"):
        build(rms_weight=torch.ones(hidden + 1))
    with pytest.raises(ValueError, match=r"w_gate shape"):
        build(w_gate=torch.ones(intermediate, hidden))
    with pytest.raises(ValueError, match=r"w_up shape"):
        build(w_up=torch.ones(hidden, intermediate + 1))
    with pytest.raises(ValueError, match=r"w_down shape"):
        build(w_down=torch.ones(hidden, intermediate))

    cap = build()
    with pytest.raises(KeyError, match="hidden"):
        cap.execute({})
    with pytest.raises(ValueError, match="rank-2"):
        cap.execute({"hidden": torch.randn(hidden)})
    with pytest.raises(ValueError, match="rank-2"):
        cap.execute({"hidden": torch.randn(2, 3, hidden)})


def test_mlp_capsule_batch1_matches_oracle(serving, torch):
    cap = serving.MlpFusionCapsule.from_random(
        hidden_size=16, intermediate_size=32, seed=3, backend=serving.BACKEND_TORCH
    )
    x = torch.randn(1, 16, dtype=torch.float32)
    with torch.no_grad():
        out = cap.execute({"hidden": x})["hidden"]
        rms_w, w_g, w_u, w_d = cap.weights()
        ref = serving.mlp_torch(x, rms_weight=rms_w, w_gate=w_g, w_up=w_u, w_down=w_d)
    assert tuple(out.shape) == (1, 16)
    assert torch.allclose(out, ref, rtol=1e-5, atol=1e-5)
