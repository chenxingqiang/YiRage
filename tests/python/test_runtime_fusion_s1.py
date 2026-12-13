# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S1: FusionPlan / MLP FusionCapsule / RuntimeFusion.step (torch)."""

from __future__ import annotations

from dataclasses import replace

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


@pytest.fixture
def kv_state(serving):
    from yirage.serving.plan import KvAccess, KvPage, KvStatePlan

    src = KvPage(
        (7, 1),
        "prefix",
        0,
        16,
        "NHD",
        "float16",
        "input",
        "input",
        owners=(("a", "release_a"), ("b", "release_b")),
        reclaim="free",
    )
    dst = KvPage((8, 1), "prefix", 0, 16, "NHD", "float16", "reserve", "visible")
    reuse = KvPage((7, 2), "other", 16, 21, "HND", "bfloat16", "reuse", "reuse")
    return KvStatePlan(
        pages=(src, dst, reuse),
        accesses=(
            KvAccess(src.ref, "copy", "source_done", dst.ref),
            KvAccess(dst.ref, "read", "read_done"),
        ),
        events=(
            ("input", ()),
            ("reserve", ()),
            ("copy", ("input", "reserve")),
            ("visible", ("copy",)),
            ("source_done", ("copy",)),
            ("read", ("visible",)),
            ("read_done", ("read",)),
            ("release_a", ("input",)),
            ("release_b", ("input",)),
            ("free", ("release_a", "release_b", "source_done")),
            ("reuse", ("free",)),
        ),
    )


def test_kv_state_independent_fences_and_transitive_reuse(kv_state):
    # Neither visibility nor the destination read must precede source reuse.
    kv_state.verify()
    replace(kv_state, pages=kv_state.pages[::-1], accesses=kv_state.accesses[::-1]).verify()


@pytest.mark.parametrize(
    "event,missing",
    [
        ("copy", "input"),
        ("copy", "reserve"),
        ("visible", "copy"),
        ("source_done", "copy"),
        ("read", "visible"),
        ("read_done", "read"),
        ("free", "release_a"),
        ("free", "release_b"),
        ("free", "source_done"),
        ("reuse", "free"),
    ],
)
def test_kv_state_missing_edge(kv_state, event, missing):
    events = tuple(
        (name, tuple(dep for dep in deps if name != event or dep != missing))
        for name, deps in kv_state.events
    )
    with pytest.raises(ValueError, match="must precede"):
        replace(kv_state, events=events).verify()


@pytest.mark.parametrize(
    "change",
    [
        {"start": -1},
        {"stop": 0},
        {"ref": (7, True)},
        {"layout": "unknown"},
        {"dtype": "unknown"},
        {"owners": (("a", None),)},
        {"reclaim": None},
        {"owners": (("a", "release_a"), ("a", "release_b"))},
    ],
)
def test_kv_state_invalid_page(kv_state, change):
    src, dst, reuse = kv_state.pages
    with pytest.raises(ValueError):
        replace(kv_state, pages=(replace(src, **change), dst, reuse)).verify()


@pytest.mark.parametrize(
    "change",
    [
        {"stop": 15},
        {"logical_id": "other"},
        {"dtype": "int4"},
        {"layout": "HND"},
    ],
)
def test_kv_state_copy_preserves_contents(kv_state, change):
    src, dst, reuse = kv_state.pages
    with pytest.raises(ValueError, match="copy"):
        replace(kv_state, pages=(src, replace(dst, **change), reuse)).verify()


def test_kv_state_rejects_invalid_graph_and_stale_source(kv_state):
    for event in (("input", ()), ("extra", ("absent",)), ("cycle", ("cycle",))):
        with pytest.raises(ValueError):
            replace(kv_state, events=kv_state.events + (event,)).verify()
    copy, read = kv_state.accesses
    with pytest.raises(ValueError, match="unknown page"):
        replace(kv_state, accesses=(copy, replace(read, source=(8, 0)))).verify()
    with pytest.raises(ValueError, match="writer"):
        replace(kv_state, accesses=(copy, copy)).verify()


def test_kv_state_destination_reclaim_waits_for_both_fences(kv_state):
    src, dst, reuse = kv_state.pages
    plan = replace(kv_state, pages=(src, replace(dst, reclaim="drop"), reuse))
    for deps in (("read_done",), ("source_done", "visible")):
        with pytest.raises(ValueError, match="must precede"):
            replace(plan, events=plan.events + (("drop", deps),)).verify()
    replace(plan, events=plan.events + (("drop", ("read_done", "source_done")),)).verify()


def test_kv_state_matches_lifetime_trace_for_all_copy_orders(kv_state):
    from itertools import permutations

    from yirage.serving.kv_meta import KvLifetimeTrace

    src, dst, _ = kv_state.pages
    src = replace(src, owners=())
    dst = replace(dst, reclaim="drop")
    accepted = 0
    for order in permutations(("visible", "source_done", "free", "drop")):
        events = list(kv_state.events[:3])
        for name in order:
            events.append((name, (events[-1][0],)))
        plan = replace(
            kv_state, pages=(src, dst), accesses=kv_state.accesses[:1], events=tuple(events)
        )
        trace = KvLifetimeTrace()
        trace.register(src.ref)
        trace.begin_copy(src.ref, dst.ref)
        actions = {
            "visible": (trace.mark_ready, dst.ref),
            "source_done": (trace.end_source, dst.ref),
            "free": (trace.reclaim, src.ref),
            "drop": (trace.reclaim, dst.ref),
        }
        try:
            for name in order:
                action, ref = actions[name]
                action(ref)
            trace.finish()
        except ValueError:
            with pytest.raises(ValueError, match="must precede"):
                plan.verify()
        else:
            plan.verify()
            accepted += 1
    assert accepted == 5
