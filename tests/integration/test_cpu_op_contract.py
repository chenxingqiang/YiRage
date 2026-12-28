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


def test_plain_matmul_fast_path_when_enabled():
    from yirage.kernel.graph import KNGraph, _is_plain_matmul_mugraph

    kg, inputs, ref = KN_OP_BUILDERS["kn_matmul_op"]()
    assert _is_plain_matmul_mugraph(kg.cygraph)
    out = kg(inputs=inputs)[0]
    assert torch.allclose(out, ref, rtol=0.02, atol=0.08)


@pytest.mark.parametrize("dim,shape,split_size", [(0, (8, 4), 3), (1, (4, 8), 3)])
def test_uneven_kn_split_matches_torch(dim, shape, split_size):
    import yirage as yr

    graph = yr.new_kernel_graph()
    x = graph.new_input(dims=shape, dtype=yr.float32)
    parts = graph.split(x, split_size, dim)
    graph.mark_output(parts[0])
    graph.mark_output(parts[1])
    inp = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
    expected = torch.split(inp, (split_size, shape[dim] - split_size), dim=dim)
    outputs = graph.cpu_call(inputs=[inp])
    assert [tuple(t.shape) for t in outputs] == [tuple(t.shape) for t in expected]
    torch.testing.assert_close(outputs[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(outputs[1], expected[1], rtol=0, atol=0)


def test_uneven_tb_split_matches_torch():
    import yirage as yr

    shape = (8, 16)
    split_size = 3
    graph = yr.new_kernel_graph()
    x = graph.new_input(dims=shape, dtype=yr.float32)
    tb = yr.new_threadblock_graph(
        grid_dim=(1, 1, 1),
        block_dim=(128, 1, 1),
        forloop_range=1,
        reduction_dimx=64,
    )
    tx = tb.new_input(dtensor=x, input_map=(-1, -1, -1), forloop_dim=1)
    parts = tb.split(tx, split_size, 0)
    tacc = tb.forloop_accum(parts[0])
    tb.new_output(stensor=tacc, output_map=(-1, -1, -1))
    out = graph.customized([x], tb)
    graph.mark_output(out[0])
    inp = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
    expected = torch.split(inp, (split_size, shape[0] - split_size), dim=0)[0]
    got = graph.cpu_call(inputs=[inp])[0]
    assert tuple(got.shape) == tuple(expected.shape)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
