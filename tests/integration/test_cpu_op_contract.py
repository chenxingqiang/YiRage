# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""CPU op contract tests driven by docs/cpu_support_matrix.yaml."""

from __future__ import annotations

import os

import pytest
import torch

from tests.integration.cpu_op_builders import CUSTOMIZED_OP_BUILDERS, KN_OP_BUILDERS

pytestmark = pytest.mark.skipif(
    os.environ.get("YIRAGE_SKIP_NATIVE") == "1",
    reason="native yirage.core not built",
)


@pytest.fixture(autouse=True)
def _force_interpreter_for_unary_kn_ops(monkeypatch):
    """Exercise KN interpreter for ops that also have cpu_call fast paths."""
    monkeypatch.setenv("YIRAGE_CPU_RMS_MATMUL_FAST", "0")


@pytest.mark.parametrize(
    "op_type",
    sorted(KN_OP_BUILDERS),
)
def test_supported_kn_op_matches_torch(op_type: str):
    from yirage.backends.cpu.support_matrix import kn_op_contracts
    from yirage.search.verifier_config import runtime_verify_mugraph

    tier = kn_op_contracts()[op_type].tier
    assert tier in ("supported", "fast_path")

    kg, inputs, ref = KN_OP_BUILDERS[op_type]()
    ok, max_err, err = runtime_verify_mugraph(kg, inputs, ref, max_abs_tol=0.12)
    assert err is None, err
    assert ok, f"{op_type} max_err={max_err}"


def test_support_matrix_covers_kn_builders():
    from yirage.backends.cpu.support_matrix import kn_op_contracts

    contracts = kn_op_contracts()
    for op in KN_OP_BUILDERS:
        assert op in contracts
        assert contracts[op].tier in ("supported", "fast_path")


def test_search_explore_aligned_with_cpu_matrix():
    from yirage.backends.cpu.support_matrix import cpu_search_explore_not_supported

    gaps = cpu_search_explore_not_supported()
    assert gaps == [], f"CPU search still explores unsupported ops: {gaps}"


@pytest.mark.parametrize(
    "pattern_name",
    sorted(CUSTOMIZED_OP_BUILDERS),
)
def test_customized_op_interpreter_matches_torch(pattern_name: str):
    from yirage.search.verifier_config import runtime_verify_mugraph

    kg, inputs, ref = CUSTOMIZED_OP_BUILDERS[pattern_name]()
    ok, max_err, err = runtime_verify_mugraph(kg, inputs, ref, max_abs_tol=0.12)
    assert err is None, err
    assert ok, f"{pattern_name} max_err={max_err}"


@pytest.mark.parametrize("pattern", ["gated_mlp_3d_batch1", "gated_mlp_3d_gelu"])
def test_shared_weight_gated_mlp_rounds_only_at_output(pattern):
    _check_gated_mlp_rounding(pattern, input_rank=3)


@pytest.mark.parametrize("pattern", ["gated_mlp", "gated_mlp_batch1", "gated_mlp_gelu"])
def test_2d_gated_mlp_rounds_only_at_output(pattern):
    _check_gated_mlp_rounding(pattern, input_rank=2)


def _check_gated_mlp_rounding(pattern, input_rank):
    graph, inputs, _ = CUSTOMIZED_OP_BUILDERS[pattern]()
    x, gate, up, down = inputs
    assert x.ndim == input_rank and gate.ndim == up.ndim == down.ndim == 2
    x.fill_(1)
    gate.zero_()
    up.zero_()
    down.zero_()
    gate[0, :2] = 16
    # The two up channels produce 2049 and 2048. Rounding to FP16 before
    # subtraction erases the difference and incorrectly returns zero.
    up[0, :2] = 2048
    up[1, 0] = 1
    down[0, 0], down[1, 0] = 1, -1
    expected = torch.zeros_like(x)
    expected[..., 0] = 16
    torch.testing.assert_close(graph(inputs=inputs)[0], expected, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_kn_reduction_keeps_reduced_axis(dim):
    import yirage as yr

    g = yr.new_kernel_graph()
    x = g.new_input(dims=(8, 16, 4), dtype=yr.float32)
    reduced = g.reduction(x, dim)
    bias_shape = [8, 16, 4]
    bias_shape[dim] = 1
    bias = g.new_input(dims=tuple(bias_shape), dtype=yr.float32)
    g.mark_output(g.add(reduced, bias))
    inp = torch.randn(8, 16, 4)
    bias_t = torch.randn(*bias_shape)
    out = g(inputs=[inp, bias_t])[0]
    expected = inp.sum(dim=dim, keepdim=True) + bias_t
    assert tuple(out.shape) == tuple(expected.shape)
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-5)


def test_plain_matmul_fast_path_when_enabled():
    from yirage.kernel.graph import KNGraph, _is_plain_matmul_mugraph

    kg, inputs, ref = KN_OP_BUILDERS["kn_matmul_op"]()
    assert _is_plain_matmul_mugraph(kg.cygraph)
    out = kg(inputs=inputs)[0]
    assert torch.allclose(out, ref, rtol=0.02, atol=0.08)
