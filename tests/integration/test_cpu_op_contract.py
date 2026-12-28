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


def test_rank4_layout_ops_reject_axis_3():
    """Axis 3 collides with the next KN/TB opcode, so construction must fail.

    KN_SPLIT_0_OP + 3 == KN_CHUNK_0_OP and KN_CHUNK_0_OP + 3 ==
    KN_TRANSPOSE_01_OP. A 4-D split on the last axis was tagged as a dim-0
    chunk and the CPU interpreter returned the wrong slice.
    """
    import yirage as yr

    g = yr.new_kernel_graph()
    x = g.new_input(dims=(2, 2, 2, 8), dtype=yr.float32)
    with pytest.raises((ValueError, RuntimeError)):
        g.split(x, 3, 3)
    with pytest.raises((ValueError, RuntimeError)):
        g.chunk(x, 2, 3)

    g = yr.new_kernel_graph()
    a = g.new_input(dims=(2, 2, 2, 3), dtype=yr.float32)
    b = g.new_input(dims=(2, 2, 2, 5), dtype=yr.float32)
    with pytest.raises((ValueError, RuntimeError)):
        g.concat(a, b, 3)

    tb = yr.new_threadblock_graph(
        grid_dim=(1, 1, 1),
        block_dim=(128, 1, 1),
        forloop_range=1,
        reduction_dimx=8,
    )
    tx = tb.new_input(x, input_map=(-1, -1, -1), forloop_dim=-1)
    with pytest.raises((ValueError, RuntimeError)):
        tb.split(tx, 3, 3)
    with pytest.raises((ValueError, RuntimeError)):
        tb.chunk(tx, 2, 3)

    tb2 = yr.new_threadblock_graph(
        grid_dim=(1, 1, 1),
        block_dim=(128, 1, 1),
        forloop_range=1,
        reduction_dimx=8,
    )
    ta = tb2.new_input(a, input_map=(-1, -1, -1), forloop_dim=-1)
    tb_in = tb2.new_input(b, input_map=(-1, -1, -1), forloop_dim=-1)
    with pytest.raises((ValueError, RuntimeError)):
        tb2.concat(ta, tb_in, 3)

    # Axes 0-2 remain valid and keep a distinct opcode.
    g = yr.new_kernel_graph()
    x = g.new_input(dims=(2, 2, 8, 4), dtype=yr.float32)
    parts = g.split(x, 4, 2)
    g.mark_output(parts[0])
    g.mark_output(parts[1])
    op_types = [op["op_type"] for op in g.cygraph.get_graph_structure()]
    assert "kn_split_2_op" in op_types
    assert "kn_chunk_0_op" not in op_types


def test_plain_matmul_fast_path_when_enabled():
    from yirage.kernel.graph import KNGraph, _is_plain_matmul_mugraph

    kg, inputs, ref = KN_OP_BUILDERS["kn_matmul_op"]()
    assert _is_plain_matmul_mugraph(kg.cygraph)
    out = kg(inputs=inputs)[0]
    assert torch.allclose(out, ref, rtol=0.02, atol=0.08)
