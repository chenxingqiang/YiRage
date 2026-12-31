# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""FP32 intermediate promotion for the CPU batched gated MLP interpreter (#243).

Also locks FP32 reduction for CPU RMSNorm and batched RMS-matmul, which share
the same interpreter and host-BLAS path.
"""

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


def _cancel_weights():
    gate = torch.zeros(4, 3)
    up = torch.zeros(4, 3)
    down = torch.zeros(3, 4)
    gate[0, :2] = 16
    # 2049 and 2048 collapse after an early FP16 round, so the difference is lost.
    up[0, :2] = 2048
    up[1, 0] = 1
    down[0, 0], down[1, 0] = 1, -1
    return gate, up, down


@pytest.mark.parametrize("activation", ["kn_silu_op", "kn_gelu_op"])
def test_2d_fp16_gated_mlp_rounds_only_at_output(graph, activation):
    hidden = torch.ones(3, 4).half()
    gate, up, down = (w.half() for w in _cancel_weights())
    activate = F.silu if activation == "kn_silu_op" else F.gelu
    naive = (activate(hidden @ gate) * (hidden @ up)) @ down
    reference = (
        activate(hidden.float() @ gate.float())
        * (hidden.float() @ up.float())
        @ down.float()
    ).half()
    expected = torch.zeros_like(hidden)
    expected[:, 0] = 16
    assert torch.equal(naive, torch.zeros_like(hidden))
    assert torch.equal(reference, expected)

    seen = _spy(graph)
    output = graph._interpret_mugraph_on_cpu_impl(
        _Graph(_single_mlp(activation)), [hidden, gate, up, down]
    )[0]
    assert output.dtype == torch.float16
    assert [t.dtype for t in seen] == [torch.float32] * 3
    assert torch.equal(output, expected)


def test_2d_fp16_gated_mlp_promotes_then_casts_back(graph):
    torch.manual_seed(2)
    hidden = torch.randn(3, 8).half()
    gate = torch.randn(8, 5).half()
    up = torch.randn(8, 5).half()
    down = torch.randn(5, 8).half()
    reference = (
        F.silu(hidden.float() @ gate.float())
        * (hidden.float() @ up.float())
        @ down.float()
    ).half()

    seen = _spy(graph)
    output = graph._interpret_mugraph_on_cpu_impl(
        _Graph(_single_mlp()), [hidden, gate, up, down]
    )[0]
    assert output.dtype == torch.float16
    assert [t.dtype for t in seen] == [torch.float32] * 3
    assert torch.equal(output, reference)

    seen.clear()
    fp32 = [t.float() for t in (hidden, gate, up, down)]
    graph._interpret_mugraph_on_cpu_impl(_Graph(_single_mlp()), fp32)
    assert seen[0] is fp32[0]


@pytest.mark.parametrize("activation", ["kn_silu_op", "kn_gelu_op"])
def test_shared_weight_fp16_gated_mlp_rounds_only_at_output(graph, activation):
    hidden = torch.ones(2, 3, 4).half()
    gate, up, down = (w.half() for w in _cancel_weights())
    activate = F.silu if activation == "kn_silu_op" else F.gelu
    naive = (activate(hidden @ gate) * (hidden @ up)) @ down
    reference = (
        activate(hidden.float() @ gate.float())
        * (hidden.float() @ up.float())
        @ down.float()
    ).half()
    expected = torch.zeros_like(hidden)
    expected[..., 0] = 16
    assert torch.equal(naive, torch.zeros_like(hidden))
    assert torch.equal(reference, expected)

    seen = _spy(graph)
    output = graph._interpret_mugraph_on_cpu_impl(
        _Graph(_single_mlp(activation)), [hidden, gate, up, down]
    )[0]
    assert output.dtype == torch.float16
    assert [t.dtype for t in seen] == [torch.float32] * 3
    assert torch.equal(output, expected)


def test_shared_weight_fp16_gated_mlp_promotes_then_casts_back(graph):
    torch.manual_seed(3)
    hidden = torch.randn(2, 3, 8).half()
    gate = torch.randn(8, 5).half()
    up = torch.randn(8, 5).half()
    down = torch.randn(5, 8).half()
    reference = (
        F.silu(hidden.float() @ gate.float())
        * (hidden.float() @ up.float())
        @ down.float()
    ).half()
    assert not torch.equal(
        reference,
        (F.silu(hidden @ gate) * (hidden @ up)) @ down,
    )

    seen = _spy(graph)
    output = graph._interpret_mugraph_on_cpu_impl(
        _Graph(_single_mlp()), [hidden, gate, up, down]
    )[0]
    assert output.dtype == torch.float16
    assert [t.dtype for t in seen] == [torch.float32] * 3
    assert all(t is not hidden for t in seen)
    assert torch.equal(output, reference)

    seen.clear()
    fp32 = [t.float() for t in (hidden, gate, up, down)]
    graph._interpret_mugraph_on_cpu_impl(_Graph(_single_mlp()), fp32)
    assert seen[0] is fp32[0]


def test_gated_mlp_promotion_requires_supported_fp16_ranks(graph):
    hidden = torch.randn(3, 8).half()
    gate = torch.randn(8, 5).half()
    up = torch.randn(8, 5).half()
    down = torch.randn(5, 8).half()
    seen = _spy(graph)

    mixed = [hidden, gate.unsqueeze(0), up.unsqueeze(0), down.unsqueeze(0)]
    graph._interpret_mugraph_on_cpu_impl(_Graph(_single_mlp()), mixed)
    assert {t.dtype for t in seen} == {torch.float16}

    seen.clear()
    batched = torch.randn(2, 3, 8).half()
    rank3_weights = [w.unsqueeze(0) for w in (gate, up)]
    graph._interpret_mugraph_on_cpu_impl(
        _Graph(_single_mlp()), [batched, *rank3_weights, down]
    )
    assert {t.dtype for t in seen} == {torch.float16}

    seen.clear()
    bf16 = [t.bfloat16() for t in (hidden, gate, up, down)]
    output = graph._interpret_mugraph_on_cpu_impl(_Graph(_single_mlp()), bf16)[0]
    assert output.dtype == torch.bfloat16
    assert {t.dtype for t in seen} == {torch.bfloat16}


def _fp16_rms_overflow_row():
    # Squares of 300 overflow FP16, so a same-dtype reduction collapses to zero.
    return torch.tensor([[300.0, -300.0, 0.5, -0.25]], dtype=torch.float16)


def _fp32_rms_reference(x):
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)


def test_fp16_rms_norm_reduces_in_fp32(graph):
    from yirage.kernel.cpu_native import cpu_rms_norm

    row = _fp16_rms_overflow_row()
    naive = row * torch.rsqrt(row.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    reference = _fp32_rms_reference(row)
    assert torch.equal(naive, torch.zeros_like(row))
    assert not torch.equal(reference, naive)

    out = cpu_rms_norm(row)
    assert out.dtype == torch.float16
    assert torch.equal(out, reference)

    batched = torch.stack((row[0], torch.tensor([1.0, -2.0, 3.0, -4.0]).half())).unsqueeze(0)
    batched_out = cpu_rms_norm(batched)
    assert batched_out.shape == batched.shape
    assert torch.equal(batched_out, _fp32_rms_reference(batched))

    fp32 = row.float()
    assert cpu_rms_norm(fp32).dtype == torch.float32
    assert torch.equal(cpu_rms_norm(fp32), _fp32_rms_reference(fp32))

    ops = [
        _op("kn_input_op", [], [1]),
        _op("kn_rms_norm_op", [1], [2]),
        _op("kn_output_op", [2], []),
    ]
    interpreted = graph._interpret_mugraph_on_cpu_impl(_Graph(ops), [row])[0]
    assert interpreted.dtype == torch.float16
    assert torch.equal(interpreted, reference)


def test_fp16_rms_matmul_keeps_batched_rows_independent(graph):
    from yirage.kernel.cpu_native import cpu_rms_matmul

    hidden = torch.stack(
        (
            _fp16_rms_overflow_row()[0],
            torch.tensor([1.0, -2.0, 3.0, -4.0]).half(),
        )
    ).unsqueeze(0)
    weight = (torch.arange(8, dtype=torch.float32).reshape(4, 2) / 8).half()
    reference = torch.matmul(
        hidden.float() * torch.rsqrt(hidden.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6),
        weight.float(),
    ).half()

    out = cpu_rms_matmul(hidden, weight)
    assert out.shape == (1, 2, 2)
    assert out.dtype == torch.float16
    torch.testing.assert_close(out, reference, atol=1e-3, rtol=1e-3)
    flat = cpu_rms_matmul(hidden.reshape(-1, 4), weight)
    assert torch.equal(out.reshape(-1, 2), flat)
    # The overflow row must keep a nonzero projection; naive FP16 RMS would not.
    assert torch.count_nonzero(out[0, 0])


def _tb_tensor(guid, dims):
    return {"guid": guid, "num_dims": len(dims), "dim": list(dims)}


def _customized_rms_graph(*, after_accum, rows=8, hidden=32):
    """Customized RMS either inside the forloop or after accumulation."""
    tile = _tb_tensor(10, (rows, hidden))
    accum = _tb_tensor(11, (rows, hidden))
    normed = _tb_tensor(12, (rows, hidden))
    imap = {"x": -1, "y": -1, "z": -1}
    operators = [
        {
            "op_type": "tb_input_op",
            "input_tensors": [],
            "output_tensors": [tile],
            "input_map": imap,
            "forloop_dim": -1,
            "dtensor": {"guid": 1},
        },
    ]
    if after_accum:
        operators.extend(
            [
                {
                    "op_type": "tb_forloop_accum_no_red_op",
                    "input_tensors": [tile],
                    "output_tensors": [accum],
                },
                {
                    "op_type": "tb_rms_norm_op",
                    "input_tensors": [accum],
                    "output_tensors": [normed],
                },
            ]
        )
        stored = normed
    else:
        operators.append(
            {
                "op_type": "tb_rms_norm_op",
                "input_tensors": [tile],
                "output_tensors": [normed],
            }
        )
        stored = normed
    operators.append(
        {
            "op_type": "tb_output_op",
            "input_tensors": [stored],
            "output_tensors": [],
            "output_map": imap,
            "forloop_dim": -1,
            "dtensor": {"guid": 2},
        }
    )
    return {
        "op_type": "kn_customized_op",
        "input_tensors": [_tb_tensor(1, (rows, hidden))],
        "output_tensors": [_tb_tensor(2, (rows, hidden))],
        "bgraph": {
            "grid_dim": {"x": 1, "y": 1, "z": 1},
            "forloop_range": 1,
            "operators": operators,
        },
    }


def _assert_fp16_customized_rms_matches_fp32(graph, *, after_accum):
    # Squares of 300 overflow FP16. Both TB RMS dispatches must reduce in FP32.
    hidden = torch.full((8, 32), 300.0, dtype=torch.float16)
    naive = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + 1e-6)
    reference = _fp32_rms_reference(hidden)
    assert torch.equal(naive, torch.zeros_like(hidden))
    assert not torch.equal(reference, naive)

    output = graph._execute_tbgraph_on_cpu(
        _customized_rms_graph(after_accum=after_accum), {1: hidden}
    )[0]
    assert output.dtype == torch.float16
    assert torch.equal(output, reference)
    assert torch.count_nonzero(output) == output.numel()


def test_fp16_customized_rms_after_accum_reduces_in_fp32(graph):
    _assert_fp16_customized_rms_matches_fp32(graph, after_accum=True)


def test_fp16_customized_rms_in_forloop_reduces_in_fp32(graph):
    _assert_fp16_customized_rms_matches_fp32(graph, after_accum=False)


def _customized_layer_norm(rows, hidden, *, leading_batch=False):
    """Match _kn_customized_tb_layer_norm_last_dim: sum, square, then normalize."""
    tile_shape = (1, rows, hidden) if leading_batch else (rows, hidden)
    reduce_op = "tb_reduction_2_op" if leading_batch else "tb_reduction_1_op"
    reduce_shape = (1, rows, 1) if leading_batch else (rows, 1)
    imap = {"x": -1, "y": -1, "z": -1}
    scale = 1.0 / hidden
    ops = [
        {
            "op_type": "tb_input_op",
            "input_tensors": [],
            "output_tensors": [_tb_tensor(10, tile_shape)],
            "input_map": imap,
            "forloop_dim": 1,
            "dtensor": {"guid": 1},
        },
        {
            "op_type": reduce_op,
            "input_tensors": [{"guid": 10}],
            "output_tensors": [_tb_tensor(11, reduce_shape)],
        },
        {
            "op_type": "tb_mul_scalar_op",
            "input_tensors": [{"guid": 11}],
            "output_tensors": [_tb_tensor(12, reduce_shape)],
            "scalar": scale,
        },
        {
            "op_type": "tb_sub_op",
            "input_tensors": [{"guid": 10}, {"guid": 12}],
            "output_tensors": [_tb_tensor(13, tile_shape)],
        },
        {
            "op_type": "tb_square_op",
            "input_tensors": [{"guid": 13}],
            "output_tensors": [_tb_tensor(14, tile_shape)],
        },
        {
            "op_type": reduce_op,
            "input_tensors": [{"guid": 14}],
            "output_tensors": [_tb_tensor(15, reduce_shape)],
        },
        {
            "op_type": "tb_mul_scalar_op",
            "input_tensors": [{"guid": 15}],
            "output_tensors": [_tb_tensor(16, reduce_shape)],
            "scalar": scale,
        },
        {
            "op_type": "tb_sqrt_op",
            "input_tensors": [{"guid": 16}],
            "output_tensors": [_tb_tensor(17, reduce_shape)],
        },
        {
            "op_type": "tb_div_op",
            "input_tensors": [{"guid": 13}, {"guid": 17}],
            "output_tensors": [_tb_tensor(18, tile_shape)],
        },
        {
            "op_type": "tb_forloop_accum_no_red_op",
            "input_tensors": [{"guid": 18}],
            "output_tensors": [_tb_tensor(19, tile_shape)],
        },
        {
            "op_type": "tb_output_op",
            "input_tensors": [{"guid": 19}],
            "output_tensors": [],
            "output_map": imap,
            "forloop_dim": -1,
            "dtensor": {"guid": 2},
        },
    ]
    return {
        "op_type": "kn_customized_op",
        "input_tensors": [_tb_tensor(1, tile_shape)],
        "output_tensors": [_tb_tensor(2, tile_shape)],
        "bgraph": {
            "grid_dim": {"x": 1, "y": 1, "z": 1},
            "forloop_range": 1,
            "operators": ops,
        },
    }


def _fp32_layer_norm_reference(x):
    cols = x.shape[-1]
    return F.layer_norm(x.float(), (cols,), eps=0.0).to(x.dtype)


def test_fp16_customized_layer_norm_reduces_in_fp32(graph):
    # Squares of 300 overflow FP16, so a same-dtype LayerNorm zeros the row.
    # Hidden=896 also overflows the FP16 sum of squares at moderate values.
    overflow = torch.tensor(
        [[300.0, -300.0, 0.5, -0.25], [1.0, -2.0, 3.0, -4.0]],
        dtype=torch.float16,
    )
    naive_var = (overflow - overflow.mean(-1, keepdim=True)).pow(2).mean(-1)
    assert torch.isinf(naive_var[0])
    reference = _fp32_layer_norm_reference(overflow)
    output = graph._execute_tbgraph_on_cpu(
        _customized_layer_norm(2, 4), {1: overflow}
    )[0]
    assert output.dtype == torch.float16
    torch.testing.assert_close(output, reference, rtol=0, atol=1e-3)
    assert torch.count_nonzero(output[0]) == output.shape[-1]

    wide = torch.full((1, 896), 40.0, dtype=torch.float16)
    wide[0, 0] = 41.0
    wide_ref = _fp32_layer_norm_reference(wide)
    wide_out = graph._execute_tbgraph_on_cpu(
        _customized_layer_norm(1, 896), {1: wide}
    )[0]
    torch.testing.assert_close(wide_out, wide_ref, rtol=0, atol=2e-3)
    assert torch.count_nonzero(wide_out) == wide_out.numel()

    batched = overflow.unsqueeze(0)
    batched_out = graph._execute_tbgraph_on_cpu(
        _customized_layer_norm(2, 4, leading_batch=True), {1: batched}
    )[0]
    torch.testing.assert_close(
        batched_out, _fp32_layer_norm_reference(batched), rtol=0, atol=1e-3
    )


def test_customized_layer_norm_keeps_fp32_and_bfloat16(graph):
    # Promotion is FP16-only. A wider cast would rewrite FP32 graphs and
    # collapse bfloat16 outputs onto the float16 public dtype.
    values = torch.tensor(
        [[300.0, -300.0, 0.5, -0.25], [1.0, -2.0, 3.0, -4.0]],
    )
    fp32_out = graph._execute_tbgraph_on_cpu(
        _customized_layer_norm(2, 4), {1: values}
    )[0]
    assert fp32_out.dtype == torch.float32
    torch.testing.assert_close(
        fp32_out, F.layer_norm(values, (4,), eps=0.0), rtol=0, atol=1e-5
    )

    bf16 = values.bfloat16()
    bf16_out = graph._execute_tbgraph_on_cpu(
        _customized_layer_norm(2, 4), {1: bf16}
    )[0]
    assert bf16_out.dtype == torch.bfloat16
    torch.testing.assert_close(
        bf16_out, _fp32_layer_norm_reference(bf16), rtol=0, atol=2e-2
    )


def test_layer_norm_matcher_rejects_near_miss_graphs(graph):
    ops = _customized_layer_norm(2, 4)["bgraph"]["operators"]
    assert graph._is_tb_layer_norm_graph(ops)

    mixed = [dict(op) for op in ops]
    mixed[5] = {**ops[5], "op_type": "tb_reduction_2_op"}
    assert not graph._is_tb_layer_norm_graph(mixed)

    mismatched = [dict(op) for op in ops]
    mismatched[6] = {**ops[6], "scalar": 0.3}
    assert not graph._is_tb_layer_norm_graph(mismatched)

    zero_scale = [dict(op) for op in ops]
    zero_scale[2] = {**ops[2], "scalar": 0.0}
    zero_scale[6] = {**ops[6], "scalar": 0.0}
    assert not graph._is_tb_layer_norm_graph(zero_scale)

    broken = [dict(op) for op in ops]
    broken[4] = {**ops[4], "input_tensors": [{"guid": 10}]}
    assert not graph._is_tb_layer_norm_graph(broken)

    assert not graph._is_tb_layer_norm_graph(ops + [ops[-1]])


_FP_PQ = 13861
_TB_IMAP = {"x": -1, "y": -1, "z": -1}


def _kn_outputs(*guids):
    return [_op("kn_output_op", [guid], []) for guid in guids]


def _tb_input(st_guid, dt_guid, dims):
    return {
        "op_type": "tb_input_op",
        "input_tensors": [],
        "output_tensors": [_tb_tensor(st_guid, dims)],
        "input_map": _TB_IMAP,
        "forloop_dim": -1,
        "dtensor": {"guid": dt_guid},
    }


def _tb_output(st_guid, dt_guid):
    return {
        "op_type": "tb_output_op",
        "input_tensors": [{"guid": st_guid}],
        "output_tensors": [],
        "output_map": _TB_IMAP,
        "forloop_dim": -1,
        "dtensor": {"guid": dt_guid},
    }


def _customized_tb(operators, inputs, outputs):
    return {
        "op_type": "kn_customized_op",
        "input_tensors": [_tb_tensor(guid, dims) for guid, dims in inputs],
        "output_tensors": [_tb_tensor(guid, dims) for guid, dims in outputs],
        "bgraph": {
            "grid_dim": {"x": 1, "y": 1, "z": 1},
            "forloop_range": 1,
            "operators": operators,
        },
    }


def _conv2d_residues(x, weight, **kwargs):
    reference = F.conv2d(x.double(), weight.double(), **kwargs)
    assert reference.abs().max() < 2**53
    return reference.round().to(torch.int64).remainder(_FP_PQ)


def test_cpu_interpreter_conv2d_matches_fp64_residues(graph):
    # Integer-valued cross-correlation must match PyTorch, including a kernel
    # wider than the input when stride is greater than one.
    cases = (
        (
            torch.arange(1 * 2 * 5 * 5, dtype=torch.float32).reshape(1, 2, 5, 5) % 7,
            torch.arange(3 * 2 * 3 * 3, dtype=torch.float32).reshape(3, 2, 3, 3) % 5 - 2,
            dict(stride=(1, 1), padding=(1, 1), dilation=(1, 1)),
            {},
        ),
        (
            torch.arange(1 * 1 * 4 * 4, dtype=torch.float32).reshape(1, 1, 4, 4) % 5,
            torch.arange(1 * 1 * 5 * 5, dtype=torch.float32).reshape(1, 1, 5, 5) % 3 - 1,
            dict(stride=(2, 2), padding=(2, 2), dilation=(1, 1)),
            {},
        ),
        (
            torch.arange(1 * 4 * 6 * 6, dtype=torch.float32).reshape(1, 4, 6, 6) % 6,
            torch.arange(4 * 2 * 3 * 3, dtype=torch.float32).reshape(4, 2, 3, 3) % 4 - 1,
            dict(stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=2),
            {"groups": 2},
        ),
    )
    for activation, weight, kwargs, extra in cases:
        ops = [
            _op("kn_input_op", [], [1]),
            _op("kn_input_op", [], [2]),
            _op(
                "kn_conv2d_op",
                [1, 2],
                [3],
                stride_h=kwargs["stride"][0],
                stride_w=kwargs["stride"][1],
                padding_h=kwargs["padding"][0],
                padding_w=kwargs["padding"][1],
                dilation_h=kwargs["dilation"][0],
                dilation_w=kwargs["dilation"][1],
                **extra,
            ),
            *_kn_outputs(3),
        ]
        interpreted = graph._interpret_mugraph_on_cpu_impl(
            _Graph(ops), [activation, weight]
        )[0]
        expected = F.conv2d(activation, weight, **kwargs)
        torch.testing.assert_close(interpreted, expected, rtol=0, atol=0)
        residues = interpreted.round().to(torch.int64).remainder(_FP_PQ)
        assert torch.equal(residues, _conv2d_residues(activation, weight, **kwargs))


def test_cpu_interpreter_transpose_clamp_and_mul_scalar(graph):
    values = torch.tensor([[-2.0, 0.5, 3.0], [4.0, -5.0, 1.5]])
    transposed = graph._interpret_mugraph_on_cpu_impl(
        _Graph(
            [
                _op("kn_input_op", [], [1]),
                _op("kn_transpose_01_op", [1], [2]),
                *_kn_outputs(2),
            ]
        ),
        [values],
    )[0]
    assert transposed.shape == (3, 2)
    assert torch.equal(transposed, values.transpose(0, 1).contiguous())

    clamped = graph._interpret_mugraph_on_cpu_impl(
        _Graph(
            [
                _op("kn_input_op", [], [1]),
                _op("kn_clamp_op", [1], [2], min_val=-1.0, max_val=2.0),
                *_kn_outputs(2),
            ]
        ),
        [values],
    )[0]
    assert torch.equal(clamped, values.clamp(-1.0, 2.0))

    scaled = graph._interpret_mugraph_on_cpu_impl(
        _Graph(
            [
                _op("kn_input_op", [], [1]),
                _op("kn_mul_scalar_op", [1], [2], scalar=-0.5),
                *_kn_outputs(2),
            ]
        ),
        [values],
    )[0]
    assert torch.equal(scaled, values * -0.5)

    with pytest.raises(NotImplementedError, match="min_val/max_val"):
        graph._interpret_mugraph_on_cpu_impl(
            _Graph(
                [
                    _op("kn_input_op", [], [1]),
                    _op("kn_clamp_op", [1], [2], min_val=-1.0),
                    *_kn_outputs(2),
                ]
            ),
            [values],
        )
    with pytest.raises(NotImplementedError, match="scalar"):
        graph._interpret_mugraph_on_cpu_impl(
            _Graph(
                [
                    _op("kn_input_op", [], [1]),
                    _op("kn_mul_scalar_op", [1], [2]),
                    *_kn_outputs(2),
                ]
            ),
            [values],
        )

    tb_clamped = graph._execute_tbgraph_on_cpu(
        _customized_tb(
            [
                _tb_input(10, 1, (2, 3)),
                {
                    "op_type": "tb_clamp_op",
                    "input_tensors": [{"guid": 10}],
                    "output_tensors": [_tb_tensor(11, (2, 3))],
                    "min_val": -1.0,
                    "max_val": 2.0,
                },
                _tb_output(11, 2),
            ],
            [(1, (2, 3))],
            [(2, (2, 3))],
        ),
        {1: values},
    )[0]
    assert torch.equal(tb_clamped, values.clamp(-1.0, 2.0))

    tb_scaled = graph._execute_tbgraph_on_cpu(
        _customized_tb(
            [
                _tb_input(10, 1, (2, 3)),
                {
                    "op_type": "tb_mul_scalar_op",
                    "input_tensors": [{"guid": 10}],
                    "output_tensors": [_tb_tensor(11, (2, 3))],
                    "scalar": 3.0,
                },
                _tb_output(11, 2),
            ],
            [(1, (2, 3))],
            [(2, (2, 3))],
        ),
        {1: values},
    )[0]
    assert torch.equal(tb_scaled, values * 3.0)


def test_cpu_interpreter_split_and_concat_axes(graph):
    values = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

    kn_concat = graph._interpret_mugraph_on_cpu_impl(
        _Graph(
            [
                _op("kn_input_op", [], [1]),
                _op("kn_input_op", [], [2]),
                _op("kn_concat_2_op", [1, 2], [3]),
                *_kn_outputs(3),
            ]
        ),
        [values, values + 100],
    )[0]
    assert torch.equal(kn_concat, torch.cat([values, values + 100], dim=2))

    for op_type, dim in (
        ("kn_split_0_op", 0),
        ("kn_split_1_op", 1),
        ("kn_split_2_op", 2),
        ("kn_split_first_op_id", 0),
    ):
        left, right = graph._interpret_mugraph_on_cpu_impl(
            _Graph(
                [
                    _op("kn_input_op", [], [1]),
                    _op(op_type, [1], [2, 3]),
                    *_kn_outputs(2, 3),
                ]
            ),
            [values],
        )
        expected = torch.split(
            values, (values.shape[dim] // 2, values.shape[dim] - values.shape[dim] // 2), dim
        )
        assert torch.equal(left, expected[0])
        assert torch.equal(right, expected[1])

    with pytest.raises(ValueError, match="kn_chunk"):
        graph._interpret_mugraph_on_cpu_impl(
            _Graph(
                [
                    _op("kn_input_op", [], [1]),
                    _op("kn_chunk_0_op", [1], [2, 3, 4]),
                    *_kn_outputs(2, 3, 4),
                ]
            ),
            [values[:1]],
        )

    left = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    right = left + 50
    tb_concat = graph._execute_tbgraph_on_cpu(
        _customized_tb(
            [
                _tb_input(10, 1, (3, 4)),
                _tb_input(11, 2, (3, 4)),
                {
                    "op_type": "tb_concat_1_op",
                    "input_tensors": [{"guid": 10}, {"guid": 11}],
                    "output_tensors": [_tb_tensor(12, (3, 8))],
                },
                _tb_output(12, 3),
            ],
            [(1, (3, 4)), (2, (3, 4))],
            [(3, (3, 8))],
        ),
        {1: left, 2: right},
    )[0]
    assert torch.equal(tb_concat, torch.cat([left, right], dim=1))

    tb_concat_2 = graph._execute_tbgraph_on_cpu(
        _customized_tb(
            [
                _tb_input(10, 1, (2, 3, 4)),
                _tb_input(11, 2, (2, 3, 4)),
                {
                    "op_type": "tb_concat_2_op",
                    "input_tensors": [{"guid": 10}, {"guid": 11}],
                    "output_tensors": [_tb_tensor(12, (2, 3, 8))],
                },
                _tb_output(12, 3),
            ],
            [(1, (2, 3, 4)), (2, (2, 3, 4))],
            [(3, (2, 3, 8))],
        ),
        {1: values, 2: values + 7},
    )[0]
    assert torch.equal(tb_concat_2, torch.cat([values, values + 7], dim=2))

    split_src = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    for op_type, dim in (
        ("tb_split_0_op", 0),
        ("tb_split_1_op", 1),
        ("tb_split_first_op_id", 0),
    ):
        first_size = split_src.shape[dim] // 2
        second_size = split_src.shape[dim] - first_size
        first_shape = list(split_src.shape)
        second_shape = list(split_src.shape)
        first_shape[dim] = first_size
        second_shape[dim] = second_size
        first, second = graph._execute_tbgraph_on_cpu(
            _customized_tb(
                [
                    _tb_input(10, 1, (3, 4)),
                    {
                        "op_type": op_type,
                        "input_tensors": [{"guid": 10}],
                        "output_tensors": [
                            _tb_tensor(11, first_shape),
                            _tb_tensor(12, second_shape),
                        ],
                    },
                    _tb_output(11, 2),
                    _tb_output(12, 3),
                ],
                [(1, (3, 4))],
                [(2, first_shape), (3, second_shape)],
            ),
            {1: split_src},
        )
        expected = torch.split(split_src, (first_size, second_size), dim)
        assert torch.equal(first, expected[0])
        assert torch.equal(second, expected[1])


def test_cpu_interpreter_tb_reduction_to_dimx_and_max(graph):
    values = torch.tensor(
        [[1.0, 4.0, 2.0, 8.0, 0.0, 3.0], [5.0, -1.0, 7.0, 2.0, 6.0, 9.0]]
    )
    grouped = graph._execute_tbgraph_on_cpu(
        _customized_tb(
            [
                _tb_input(10, 1, (2, 6)),
                {
                    "op_type": "tb_reduction_1_to_dimx_op",
                    "input_tensors": [{"guid": 10}],
                    "output_tensors": [_tb_tensor(11, (2, 2))],
                },
                _tb_output(11, 2),
            ],
            [(1, (2, 6))],
            [(2, (2, 2))],
        ),
        {1: values},
    )[0]
    expected = values.reshape(2, 2, 3).sum(dim=-1)
    assert torch.equal(grouped, expected)

    with pytest.raises(ValueError, match="not divisible"):
        graph._cpu_reduction_to_dimx_sum(values, dim=1, reduction_dimx=4)

    reduced_max, reduced_diff = graph._execute_tbgraph_on_cpu(
        _customized_tb(
            [
                _tb_input(10, 1, (2, 6)),
                {
                    "op_type": "tb_reduction_1_max_op",
                    "input_tensors": [{"guid": 10}],
                    "output_tensors": [_tb_tensor(11, (2, 1)), _tb_tensor(12, (2, 1))],
                },
                _tb_output(11, 2),
                _tb_output(12, 3),
            ],
            [(1, (2, 6))],
            [(2, (2, 1)), (3, (2, 1))],
        ),
        {1: values},
    )
    assert torch.equal(reduced_max, values.max(dim=1, keepdim=True).values)
    assert torch.equal(reduced_diff, torch.zeros_like(reduced_max))
