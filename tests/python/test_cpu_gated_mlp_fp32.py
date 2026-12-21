# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""FP32 intermediate promotion for the CPU batched gated MLP interpreter (#243)."""

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn.functional as F

from tests.python._yirage_test_support import purge_yirage_modules


def _load_graph():
    """Import the interpreter without the native ``yirage.core`` extension."""
    purge_yirage_modules()
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "python" / "yirage"
    package = types.ModuleType("yirage")
    package.__path__ = [str(root)]
    package.__package__ = "yirage"
    sys.modules["yirage"] = package

    class _Core(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            value = type(name, (), {})
            setattr(self, name, value)
            return value

    core = _Core("yirage.core")
    core.__all__ = [
        "DTensor",
        "OpRegistry",
        "Optional",
        "STensor",
        "TBGraph",
        "dtype",
        "float16",
    ]
    sys.modules["yirage.core"] = core
    added_graphviz = False
    if "graphviz" not in sys.modules:
        try:
            import graphviz  # noqa: F401
        except ImportError:
            sys.modules["graphviz"] = types.ModuleType("graphviz")
            added_graphviz = True
    import yirage.kernel.graph as graph

    return graph, added_graphviz


@pytest.fixture
def graph():
    module, added_graphviz = _load_graph()
    yield module
    purge_yirage_modules()
    if added_graphviz:
        sys.modules.pop("graphviz", None)


def _op(op_type, inputs, outputs, **extra):
    return {
        "op_type": op_type,
        "input_tensors": [{"guid": guid} for guid in inputs],
        "output_tensors": [{"guid": guid} for guid in outputs],
        **extra,
    }


def _single_mlp(activation="kn_silu_op", product_inputs=(11, 12)):
    return [
        _op("kn_input_op", [], [1]),
        _op("kn_input_op", [], [2]),
        _op("kn_input_op", [], [3]),
        _op("kn_input_op", [], [4]),
        _op("kn_matmul_op", [1, 2], [10]),
        _op(activation, [10], [11]),
        _op("kn_matmul_op", [1, 3], [12]),
        _op("kn_mul_op", product_inputs, [13]),
        _op("kn_matmul_op", [13, 4], [14]),
        _op("kn_output_op", [14], []),
    ]


def _chunked_mlp(concat="kn_concat_0_op", concat_dim=0):
    ops = [
        _op("kn_input_op", [], [1]),
        _op("kn_input_op", [], [2]),
        _op("kn_input_op", [], [3]),
        _op("kn_input_op", [], [4]),
        _op("kn_chunk_0_op", [1], [20, 21]),
    ]
    guid = 30
    downs = []
    for part in (20, 21):
        gate, activation, up, product, down = range(guid, guid + 5)
        guid += 5
        ops.extend(
            [
                _op("kn_matmul_op", [part, 2], [gate]),
                _op("kn_gelu_op", [gate], [activation]),
                _op("kn_matmul_op", [part, 3], [up]),
                _op("kn_mul_op", [activation, up], [product]),
                _op("kn_matmul_op", [product, 4], [down]),
            ]
        )
        downs.append(down)
    ops.append(_op(concat, downs, [guid], concat_dim=concat_dim))
    ops.append(_op("kn_output_op", [guid], []))
    return ops


class _Graph:
    def __init__(self, ops):
        self._ops = ops

    def get_graph_structure(self):
        return self._ops


def test_batched_gated_mlp_matches_exact_edges(graph):
    match = graph._is_batched_gated_mlp
    assert match(_single_mlp())
    assert match(_single_mlp("kn_gelu_op"))
    assert match(_chunked_mlp())
    assert match(_chunked_mlp("kn_concat_first_op_id"))

    assert not match(_single_mlp("kn_relu_op"))
    assert not match(_single_mlp(product_inputs=(12, 11)))
    assert not match(_chunked_mlp(concat_dim=1))
    assert not match(_single_mlp()[:3])

    chunk_miss = _chunked_mlp()
    chunk_miss[4]["input_tensors"] = [{"guid": 2}]
    assert not match(chunk_miss)

    short_chunk = _chunked_mlp()
    short_chunk[4]["output_tensors"] = [{"guid": 20}]
    assert not match(short_chunk)

    wrong_output = _chunked_mlp()
    wrong_output[-1]["input_tensors"] = [{"guid": wrong_output[-2]["input_tensors"][0]["guid"]}]
    assert not match(wrong_output)


def _spy(graph):
    seen = []

    def matmul(left, right):
        seen.append(left)
        return torch.matmul(left, right)

    graph._cpu_matmul = matmul
    return seen


def test_fp16_gated_mlp_promotes_intermediates_then_casts_back(graph):
    torch.manual_seed(0)
    hidden = torch.randn(1, 3, 17)
    gate_w = torch.randn(1, 17, 9)
    up_w = torch.randn(1, 17, 9)
    down_w = torch.randn(1, 9, 17)
    tensors = [t.half() for t in (hidden, gate_w, up_w, down_w)]
    reference = (
        F.silu(tensors[0].float() @ tensors[1].float())
        * (tensors[0].float() @ tensors[2].float())
        @ tensors[3].float()
    ).half()
    assert not torch.equal(
        reference,
        (F.silu(tensors[0] @ tensors[1]) * (tensors[0] @ tensors[2])) @ tensors[3],
    )

    seen = _spy(graph)
    output = graph._interpret_mugraph_on_cpu_impl(_Graph(_single_mlp()), tensors)[0]
    assert output.dtype == torch.float16
    assert [t.dtype for t in seen] == [torch.float32] * 3
    assert all(t is not tensors[0] for t in seen)
    assert torch.equal(output, reference)

    seen.clear()
    fp32 = [t.float() for t in tensors]
    graph._interpret_mugraph_on_cpu_impl(_Graph(_single_mlp()), fp32)
    assert seen[0] is fp32[0]

    seen.clear()
    swapped = graph._interpret_mugraph_on_cpu_impl(
        _Graph(_single_mlp(product_inputs=(12, 11))), tensors
    )[0]
    assert [t.dtype for t in seen] == [torch.float16] * 3
    assert seen[0] is tensors[0]
    assert swapped.dtype == torch.float16
    assert not torch.equal(swapped, reference)


def test_chunked_fp16_gated_mlp_promotes_each_slice(graph):
    torch.manual_seed(1)
    hidden = torch.randn(2, 3, 8).half()
    gate_w = torch.randn(1, 8, 5).half()
    up_w = torch.randn(1, 8, 5).half()
    down_w = torch.randn(1, 5, 8).half()
    parts = torch.chunk(hidden.float(), 2, dim=0)
    reference = torch.cat(
        [
            (F.gelu(part @ gate_w.float()) * (part @ up_w.float())) @ down_w.float()
            for part in parts
        ],
        dim=0,
    ).half()

    seen = _spy(graph)
    output = graph._interpret_mugraph_on_cpu_impl(
        _Graph(_chunked_mlp()), [hidden, gate_w, up_w, down_w]
    )[0]
    assert output.dtype == torch.float16
    assert len(seen) == 6
    assert {t.dtype for t in seen} == {torch.float32}
    assert torch.equal(output, reference)
