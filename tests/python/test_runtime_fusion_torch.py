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


def test_row_projection_keeps_strided_and_negative_views(serving, torch):
    import pytest
    from yirage.serving.torch_engine import RowProjection

    rows = RowProjection((0, 1), root=0)
    packed = torch.arange(40, dtype=torch.float32).view(8, 5)
    tokens = packed[::2]
    weight = torch.arange(30, dtype=torch.float32).view(5, 6)[:, ::2]
    assert not tokens.is_contiguous() and not weight.is_contiguous()
    torch.testing.assert_close(rows(tokens, weight), tokens @ weight)
    negated = packed[:4].neg()
    torch.testing.assert_close(rows(negated, weight), negated @ weight)
    token_view = packed[:4]._neg_view()
    weight_view = weight._neg_view()
    assert token_view.is_neg() and weight_view.is_neg()
    assert token_view.data_ptr() == packed[:4].data_ptr()
    assert weight_view.data_ptr() == weight.data_ptr()
    torch.testing.assert_close(rows(token_view, weight), token_view.resolve_neg() @ weight)
    torch.testing.assert_close(rows(tokens, weight_view), tokens @ weight_view.resolve_neg())
    assert rows.calls == 4
    with pytest.raises(ValueError):
        RowProjection((0, 1), root=True)
    with pytest.raises(ValueError):
        rows(tokens.int(), weight)
    with pytest.raises(ValueError):
        rows(tokens, weight.to_sparse())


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
        import ctypes as c

        projection.validate_device("cuda:0")
        with pytest.raises(ValueError):
            projection.validate_device("cuda:1")
        # No device access: admission must fail before CUDA pointer inspection.
        error = c.create_string_buffer(256)
        buffers = (c.c_float * 4)()
        status = projection._lib.yirage_rows_device_v1(
            projection._handle, (c.c_int * 2)(1, 0), 2, 1, 1, 2, 2,
            buffers, 4, buffers, 4, buffers, 4, 1, 0, error, len(error),
        )
        assert status == -1 and b"budget" in error.value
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


def test_row_projection_reference_guards(serving, torch):
    import ctypes as c
    import pytest
    from yirage.serving.torch_engine import RowProjection

    limit = c.c_size_t(-1).value
    RowProjection((0, 1), capacity=limit, budget_bytes=1)
    for kwargs in (
        {"capacity": 0},
        {"capacity": -1},
        {"capacity": True},
        {"capacity": limit + 1},
        {"budget_bytes": 0},
        {"budget_bytes": False},
    ):
        with pytest.raises(ValueError):
            RowProjection((0, 1), **kwargs)

    rows = RowProjection((3, 1), root=1)
    rows.validate_device("cpu")
    rows.validate_device(torch.device("cpu"))
    for device in ("cuda:1", "cuda:0"):
        with pytest.raises(ValueError):
            rows.validate_device(device)
    with pytest.raises(ValueError, match="either TP"):
        serving.TorchEngineModel(
            1,
            hidden_size=4,
            intermediate_size=8,
            row_projection=rows,
            tp_group=object(),
        )

    x = torch.arange(20, dtype=torch.float32).view(4, 5)
    weight = torch.arange(15, dtype=torch.float32).view(5, 3)
    with rows:
        torch.testing.assert_close(rows(x, weight), x @ weight)
    with pytest.raises(RuntimeError, match="closed"):
        rows(x, weight)
    fresh = RowProjection((3, 1), root=1)
    with pytest.raises(ValueError):
        fresh(x.detach().requires_grad_(True), weight)
    with pytest.raises(ValueError):
        fresh(torch.empty(0, 5), weight)


def test_row_weight_cache_rejects_stale_layout(serving, torch):
    import gc
    import weakref
    from yirage.serving.torch_engine import RowProjection

    rows = RowProjection((0, 1), cache_weights=True)
    live = torch.arange(16, dtype=torch.float32).view(4, 4)
    slot, version = rows._weight_key(live)
    assert version == live._version
    identity, pointer = id(live), live.data_ptr()
    live.t_()
    transposed = rows._weight_key(live)
    assert id(live) == identity and live.data_ptr() == pointer
    assert transposed[0] != slot
    assert transposed[1] == live._version

    stale_slot = transposed[0]
    stale_meta = rows._weights[id(live)][1]
    gone = torch.ones(1)
    rows._weights[id(live)] = (weakref.ref(gone), stale_meta, stale_slot)
    del gone
    gc.collect()
    refreshed = rows._weight_key(live)
    assert refreshed[0] != stale_slot
    assert all(entry[0]() is not None for entry in rows._weights.values())


def test_row_projection_short_batch_matches_dense(serving, torch):
    import pytest
    from yirage.serving.torch_engine import RowProjection

    rows = RowProjection((0, 1, 2), root=2)
    weight = torch.arange(20, dtype=torch.float32).view(5, 4)
    # Fewer tokens than ranks skip padding and stay a dense product.
    short = torch.arange(10, dtype=torch.float32).view(2, 5)
    torch.testing.assert_close(rows(short, weight), short @ weight)
    with pytest.raises(ValueError, match="dimensions"):
        rows(torch.ones(4, 5), torch.ones(4, 3))
    with pytest.raises(ValueError):
        rows(torch.ones(2, 3, 5), weight)


def test_row_projection_weight_epochs(serving, torch):
    from yirage.serving.torch_engine import RowProjection

    rows = RowProjection((1, 0), root=1, cache_weights=True)
    a = torch.ones(4, 4)
    b = a.clone()
    first = rows._weight_key(a)
    other = rows._weight_key(b)
    assert first[0] != other[0] and first == rows._weight_key(a)
    a.add_(1)
    changed = rows._weight_key(a)
    assert changed[0] == first[0] and changed[1] != first[1]
    rows.invalidate_weights()
    assert rows._weight_key(a)[0] != first[0]
    with torch.inference_mode():
        assert rows._weight_key(torch.ones(4, 4)) == (0, 0)
    assert RowProjection((0, 1))._weight_key(b) == (0, 0)


def test_row_device_resident(serving, torch):
    import os
    import pytest
    from yirage.serving.torch_engine import RowProjection

    if os.environ.get("YIRAGE_TEST_ROW_HARDWARE") != "1":
        pytest.skip("Requires two CUDA devices")
    for root in (0, 1):
        device = f"cuda:{1 - root}"
        with torch.cuda.stream(torch.cuda.Stream(device=device)), RowProjection(
            (1, 0), root=root, library=os.environ["YIRAGE_TEST_ROW_LIBRARY"],
            capacity=2, cache_weights=True,
        ) as rows:
            kwargs = dict(hidden_size=9, intermediate_size=17, device=device)
            ref = serving.TorchEngineModel(2, **kwargs)
            model = serving.TorchEngineModel(2, **kwargs, row_projection=rows)
            x = torch.randn(5, 9, device=device)
            for t in (x, -x):
                torch.testing.assert_close(model.forward_engine_full(t),
                                           ref.forward_engine_full(t))
            assert rows.weight_broadcasts == 2
            for m in (model, ref):
                m.layers[0].w_down.add_(0.5)
            torch.testing.assert_close(model.forward_engine_full(x), ref.forward_engine_full(x))
            assert rows.weight_broadcasts == 3
            rows.invalidate_weights()
            torch.testing.assert_close(model.forward_engine_full(x), ref.forward_engine_full(x))
            assert rows.weight_broadcasts == 5
            # A new shape evicts both sessions at capacity two.
            for t in (x[:2], x):
                torch.testing.assert_close(model.forward_engine_full(t),
                                           ref.forward_engine_full(t))
            assert rows.weight_broadcasts == 9


def _tp_worker(rank, rendezvous, engine):
    if engine == "vllm":
        from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config

        parallel = ParallelConfig(tensor_parallel_size=2, distributed_executor_backend="mp")
        with set_current_vllm_config(VllmConfig(parallel_config=parallel)):
            return _run_tp(rank, rendezvous, engine)
    _run_tp(rank, rendezvous, engine)


def _run_tp(rank, rendezvous, engine):
    import os
    from contextlib import ExitStack
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from serving_test_utils import import_serving

    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    if engine == "sglang":
        from sglang.srt.runtime_context import SpawnRanks, publish
        from sglang.srt.server_args import ServerArgs
        from sglang.srt.distributed import parallel_state as state
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=2),
                role="test", ranks=SpawnRanks(world_rank=rank))
    elif engine == "vllm":
        from vllm.distributed import parallel_state as state
    with ExitStack() as groups:
        if engine:
            state.init_distributed_environment(
                world_size=2, rank=rank, local_rank=rank,
                distributed_init_method=rendezvous, backend="gloo",
                timeout=90 if engine == "sglang" else timedelta(seconds=90),
            )
            groups.callback(state.destroy_distributed_environment)
            if engine == "sglang":
                # SGLang 1.0 enables PyNCCL by default even for multi-rank Gloo.
                tp_group = state.init_model_parallel_group(
                    [[0, 1]], local_rank=rank, backend="gloo", use_pynccl=False,
                    use_custom_allreduce=False, group_name="tp",
                )
                groups.callback(tp_group.destroy)
                groups.enter_context(state.patch_tensor_parallel_group(tp_group, owns_attention=False))
            else:
                state.initialize_model_parallel(tensor_model_parallel_size=2, backend="gloo")
                groups.callback(state.destroy_model_parallel)
        else:
            dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                                    timeout=timedelta(seconds=45))
            groups.callback(dist.destroy_process_group)

        serving = import_serving()
        from yirage.serving.torch_engine import TensorParallelMLP
        torch.manual_seed(12)
        x = torch.randn(7, 8)
        gate, up, down = torch.randn(8, 12), torch.randn(8, 12), torch.randn(12, 8)
        if engine:
            if engine == "vllm":
                from vllm.model_executor.models.qwen2 import Qwen2MLP
            else:
                from sglang.srt.models.qwen2 import Qwen2MLP
            module = Qwen2MLP(8, 12, "silu")
            local = slice(rank * 6, (rank + 1) * 6)
            with torch.no_grad():
                module.gate_up_proj.weight.copy_(torch.cat([gate[:, local].T, up[:, local].T]))
                module.down_proj.weight.copy_(down[local].T)
            tp = TensorParallelMLP.from_engine(module, engine, tile_rows=3)
            assert tp.group is state.get_tp_group().device_group
            assert dist.get_backend(tp.group) == "gloo"
            assert dist.get_world_size(tp.group) == 2 and dist.get_rank(tp.group) == rank
            assert tp.shard.gate.shape == (8, 6)
            assert tp.shard.down.data_ptr() == module.down_proj.weight.data_ptr()
            if engine == "sglang":
                assert state.get_tp_group().pynccl_comm is None
        else:
            tp = TensorParallelMLP.from_dense(gate, up, down, dist.group.WORLD, tile_rows=3)
        expected = (torch.nn.functional.silu(x @ gate) * (x @ up)) @ down
        torch.testing.assert_close(tp(x), expected)
        assert tp.last_plan.tiles == ((0, 3), (3, 6), (6, 7))
        torch.testing.assert_close(tp(x[:1]), expected[:1])
        assert not tp.last_plan.overlap
        # Distinct rank rows and a short tail expose wrong scatter order.
        from yirage.serving.plan import TPCost
        local_x = x[rank * 3:(rank + 1) * 3]
        torch.testing.assert_close(tp.sequence(local_x), expected[rank * 3:(rank + 1) * 3])
        assert tp.last_plan.collective == "reduce_scatter"
        profile = TPCost(100, 5, 1)
        if engine:
            auto = TensorParallelMLP.from_engine(module, engine, cost=profile)
            with auto.installed(module):
                torch.testing.assert_close(module(x), expected)
                assert auto.last_plan.overlap
            assert "forward" not in vars(module)
        else:
            auto = TensorParallelMLP.from_dense(gate, up, down, tp.group, cost=profile)
        torch.testing.assert_close(auto.sequence(local_x), expected[rank * 3:(rank + 1) * 3])
        assert auto.last_plan.overlap
        assert auto.last_plan.steps[0] == ("gather", 0)
        residual = local_x.flip(1)
        before = residual.clone()
        out = auto.sequence(local_x, residual=residual)
        torch.testing.assert_close(out, expected[rank * 3:(rank + 1) * 3] + before)
        assert torch.equal(residual, before)
        assert auto.last_plan.steps[-1][0] == "residual"
        if not engine:
            kwargs = dict(hidden_size=8, intermediate_size=13, device="cpu")
            ref = serving.TorchEngineModel(2, **kwargs)
            model = serving.TorchEngineModel(2, **kwargs, tp_group=dist.group.WORLD, tile_rows=2)
            torch.testing.assert_close(model.forward_engine_full(x), ref.forward_engine_full(x))
            measurements = auto.measure_sequence(local_x, (1, 3), repeats=2)
            assert [n for n, _ in measurements["compute"]] == [2, 6]
            assert [n for n, _ in measurements["communication"]] == [32, 32, 96, 96]
            assert all(ns > 0 for points in measurements.values() for _, ns in points)
            torch.testing.assert_close(model.forward_sequence(local_x),
                                       ref.forward_engine_full(x)[rank * 3:(rank + 1) * 3])
            import pytest
            for bad_tokens, bad_sizes, bad_repeats in (
                (local_x, (1,), 2),
                (local_x, (1, 1), 2),
                (local_x, (1, 4), 2),
                (local_x, (1, 3), 0),
                (local_x, (1, 3), True),
                (local_x, (1, 3), 2.0),
                (local_x.detach().requires_grad_(True), (1, 3), 2),
            ):
                with pytest.raises(ValueError):
                    auto.measure_sequence(bad_tokens, bad_sizes, repeats=bad_repeats)


def test_tensor_parallel_process_group(tmp_path, torch):
    import os
    engine = os.environ.get("YIRAGE_TEST_TP_ENGINE", "")
    assert engine in ("", "vllm", "sglang")
    torch.multiprocessing.spawn(_tp_worker, args=((tmp_path / "store").as_uri(), engine),
                                nprocs=2, join=True)


def _single_rank_worker(rank, rendezvous):
    from datetime import timedelta
    import weakref
    import pytest
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from serving_test_utils import import_serving

    assert rank == 0
    torch.set_num_threads(1)
    import_serving()
    from yirage.serving.torch_engine import MLPShard, TensorParallelMLP

    gate, up, down = torch.randn(4, 6), torch.randn(4, 6), torch.randn(6, 4)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=1,
        timeout=timedelta(seconds=45),
    )
    try:
        tp = TensorParallelMLP.from_dense(
            gate, up, down, dist.group.WORLD, tile_rows=2
        )
        x = torch.randn(3, 4)
        expected = (F.silu(x @ gate) * (x @ up)) @ down
        torch.testing.assert_close(tp(x), expected)
        assert tp.last_plan.tiles == ((0, 2), (2, 3))
        empty = tp(x[:0])
        assert empty.shape == (0, 4) and empty.dtype == x.dtype
        with pytest.raises(ValueError, match="two ranks"):
            tp.measure_sequence(x, (1, 2))
        with pytest.raises(ValueError, match="Residual"):
            tp.sequence(x, residual=x[:1])
        for bad_residual in (
            x.double(),
            x.detach().requires_grad_(True),
            x.to_sparse(),
        ):
            with pytest.raises(ValueError, match="Residual"):
                tp.sequence(x, residual=bad_residual)
        frozen = tp.shard.gate.clone()
        gate.add_(1)
        assert torch.equal(tp.shard.gate, frozen)
        for bad in (x[0], x.double(), x[:, :3], x.detach().requires_grad_(True)):
            with pytest.raises(ValueError, match="replicated inference"):
                tp(bad)
        with pytest.raises(ValueError, match="nonnegative integer"):
            TensorParallelMLP.from_dense(
                gate, up, down, dist.group.WORLD, tile_rows=True
            )

        # installed() is the engine MLP hook. A stale adapter or a leftover
        # patch would keep serving the previous weights after a reload.
        fused = torch.randn(12, 4)
        down_w = torch.randn(4, 6)
        gate_view, up_view = fused.detach().chunk(2, dim=0)
        hooked = TensorParallelMLP(
            MLPShard(gate_view.T, up_view.T, down_w.T),
            dist.group.WORLD,
            tile_rows=2,
        )

        class _Linear:
            def __init__(self, weight):
                self.weight = weight

        class _MLP:
            def __init__(self):
                self.gate_up_proj = _Linear(fused)
                self.down_proj = _Linear(down_w)

            def forward(self, hidden, forward_batch=None):
                return hidden

        module = _MLP()
        hooked._module = weakref.ref(module)
        expected_hook = (
            F.silu(x @ gate_view.T) * (x @ up_view.T)
        ) @ down_w.T
        with hooked.installed(module):
            torch.testing.assert_close(module.forward(x), expected_hook)
            assert "forward" in vars(module)
        assert "forward" not in vars(module)
        try:
            with hooked.installed(module):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert "forward" not in vars(module)
        with pytest.raises(ValueError, match="unpatched"):
            with hooked.installed(object()):
                pass
        module.forward = lambda hidden, forward_batch=None: hidden
        with pytest.raises(ValueError, match="unpatched"):
            with hooked.installed(module):
                pass
        del module.forward
        module.gate_up_proj.weight = fused.clone()
        with pytest.raises(ValueError, match="Rebind"):
            with hooked.installed(module):
                pass
    finally:
        dist.destroy_process_group()


def test_tensor_parallel_single_rank_guards(tmp_path, torch):
    import pytest
    from serving_test_utils import import_serving

    import_serving()
    from yirage.serving.torch_engine import TensorParallelMLP

    gate, up, down = torch.randn(4, 6), torch.randn(4, 6), torch.randn(6, 4)
    with pytest.raises(ValueError, match="Initialize the TP group"):
        TensorParallelMLP.from_dense(gate, up, down, None)
    with pytest.raises(ValueError, match="vllm or sglang"):
        TensorParallelMLP.from_engine(object(), "cuda")

    # The hosted macOS contract already creates the two-rank Gloo group in
    # spawned workers. Keep this single-rank group off the pytest parent so
    # the two-minute tensor-parallel step can finish.
    torch.multiprocessing.spawn(
        _single_rank_worker,
        args=((tmp_path / "single").as_uri(),),
        nprocs=1,
        join=True,
    )


def test_tensor_parallel_shards(serving, torch):
    import pytest
    from yirage.serving.plan import compile_tp_mlp
    from yirage.serving.torch_engine import MLPShard

    x = torch.randn(7, 8, dtype=torch.float64)
    gate, up = torch.randn(2, 8, 13, dtype=x.dtype)
    down = torch.randn(13, 8, dtype=x.dtype)
    expected = (torch.nn.functional.silu(x @ gate) * (x @ up)) @ down
    for world in (1, 2, 3, 5):
        shards = [MLPShard.split(gate, up, down, r, world) for r in range(world)]
        assert sum(s.down.size(0) for s in shards) == 13
        torch.testing.assert_close(sum(s.partial(x) for s in shards), expected)
    plan = compile_tp_mlp(7, 3)
    assert plan.overlap and plan.tiles[-1] == (6, 7)
    assert plan.steps == (("compute", 0), ("sum", 0), ("compute", 1), ("wait", 0),
                          ("sum", 1), ("compute", 2), ("wait", 1), ("sum", 2), ("wait", 2))
    assert not compile_tp_mlp(7, 0).overlap
    assert compile_tp_mlp(0, 0).steps == ()
    # A tile wider than the batch is one interval that stops at the last token.
    wide = compile_tp_mlp(3, 8)
    assert wide.tiles == ((0, 3),)
    assert wide.steps == (("compute", 0), ("sum", 0))
    assert not wide.overlap
    exact = compile_tp_mlp(4, 2)
    assert exact.tiles == ((0, 2), (2, 4))
    assert exact.steps == (("compute", 0), ("sum", 0), ("compute", 1), ("wait", 0),
                           ("sum", 1), ("wait", 1))
    for bad in ((True, 1), (4, True), (1.0, 1), (-1, 1)):
        with pytest.raises(ValueError):
            compile_tp_mlp(*bad)
    with pytest.raises(ValueError):
        compile_tp_mlp(7, -1)
    with pytest.raises(ValueError):
        MLPShard.split(gate, up, down, 0, 14)
    for rank, world in ((-1, 2), (2, 2)):
        with pytest.raises(ValueError):
            MLPShard.split(gate, up, down, rank, world)

    viewed = torch.randn(13, 8, dtype=x.dtype).t()
    assert not viewed.is_contiguous()
    strided = MLPShard(viewed, up, down)
    torch.testing.assert_close(
        strided.partial(x),
        (torch.nn.functional.silu(x @ viewed) * (x @ up)) @ down,
    )
    for bad_gate, bad_up, bad_down in (
        (gate, up, gate),
        (gate, up.half(), down.half()),
        (gate.int(), up.int(), down.int()),
        (gate.flatten(), up.flatten(), down.flatten()),
        (torch.empty(8, 0), torch.empty(8, 0), torch.empty(0, 8)),
        (gate.to_sparse(), up.to_sparse(), down.to_sparse()),
        (gate.to("meta"), up, down),
    ):
        with pytest.raises(ValueError):
            MLPShard(bad_gate, bad_up, bad_down)


def test_mlp_shard_split_does_not_alias_parent_storage(serving, torch):
    from yirage.serving.torch_engine import MLPShard

    gate = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    up = gate + 1
    down = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    shard = MLPShard.split(gate, up, down, 0, 2)
    assert shard.gate.shape == (4, 3)
    assert shard.down.shape == (3, 4)
    assert shard.gate.untyped_storage().data_ptr() != gate.untyped_storage().data_ptr()
    assert shard.down.untyped_storage().data_ptr() != down.untyped_storage().data_ptr()
    frozen_gate = shard.gate.clone()
    frozen_down = shard.down.clone()
    gate.add_(4)
    down.add_(4)
    assert torch.equal(shard.gate, frozen_gate)
    assert torch.equal(shard.down, frozen_down)


def test_mlp_shard_covers_every_column_when_world_equals_width(serving, torch):
    import torch.nn.functional as F
    from yirage.serving.torch_engine import MLPShard

    gate = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    up = gate + 3
    down = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    shards = [MLPShard.split(gate, up, down, rank, 6) for rank in range(6)]
    assert [shard.down.shape[0] for shard in shards] == [1] * 6
    x = torch.randn(3, 4)
    expected = (F.silu(x @ gate) * (x @ up)) @ down
    torch.testing.assert_close(sum(shard.partial(x) for shard in shards), expected)

    bf_gate = gate.bfloat16()
    bf_up = up.bfloat16()
    bf_down = down.bfloat16()
    bf_x = x.bfloat16()
    bf = MLPShard(bf_gate, bf_up, bf_down)
    torch.testing.assert_close(
        bf.partial(bf_x),
        (F.silu(bf_x @ bf_gate) * (bf_x @ bf_up)) @ bf_down,
    )


def test_tensor_parallel_search(serving):
    import pytest
    from yirage.serving.plan import TPCost, compile_tp_mlp

    opts = dict(world=2, row_bytes=32)
    plan = compile_tp_mlp(64, cost=TPCost(100, 5, 1), **opts)
    assert plan.overlap and plan.estimated_ns < 64 * (100 + 32) + 5
    slow = compile_tp_mlp(64, cost=TPCost(1, 10000, 1), **opts)
    assert not slow.overlap
    sp = compile_tp_mlp(5, 2, sequence=True, **opts)
    assert sp.tiles == ((0, 2), (2, 4), (4, 5))
    assert sp.steps[0] == ("gather", 0)
    assert sp.steps[-1] == ("wait", 2)
    assert sp.collective == "reduce_scatter"
    assert compile_tp_mlp(0, sequence=True, **opts).steps == ()
    with pytest.raises(ValueError):
        compile_tp_mlp(7, 2, cost=TPCost(1, 2, 3), **opts)
    for bad in (float("nan"), -1, float("inf"), True):
        with pytest.raises(ValueError):
            TPCost(1, bad, 2)
    with pytest.raises(ValueError, match="positive bandwidth"):
        TPCost(1, 2, 0)
    for bad in (
        dict(world=0),
        dict(world=True),
        dict(sequence=1),
        dict(row_bytes=-1),
        dict(row_bytes=True),
    ):
        with pytest.raises(ValueError):
            compile_tp_mlp(4, **{**opts, **bad})
    with pytest.raises(ValueError, match="row bytes"):
        compile_tp_mlp(8, cost=TPCost(1, 2, 3), world=2, row_bytes=0)
    sequenced = compile_tp_mlp(8, cost=TPCost(100, 5, 1), sequence=True, **opts)
    assert sequenced.collective == "reduce_scatter"
    assert sequenced.steps[0] == ("gather", 0)
    assert sequenced.estimated_ns is not None


def test_tp_cost_requires_process_group(serving):
    import pytest
    from yirage.serving.plan import TPCost

    profile = TPCost(1, 2, 3)
    kwargs = dict(hidden_size=8, intermediate_size=16, device="cpu")
    with pytest.raises(ValueError, match="TP cost search requires a TP group"):
        serving.TorchDecoderLayer(0, tp_cost=profile, **kwargs)
    with pytest.raises(ValueError, match="TP cost search requires a TP group"):
        serving.TorchEngineModel(1, tp_cost=profile, **kwargs)


def test_forward_sequence_requires_tp_on_every_layer(serving, torch):
    import pytest

    model = serving.TorchEngineModel(2, hidden_size=8, intermediate_size=16, device="cpu")
    with pytest.raises(ValueError, match="TP on every layer"):
        model.forward_sequence(torch.randn(3, 8))


def test_tensor_parallel_pipeline(serving):
    import pytest
    from yirage.serving.plan import TPCost, compile_tp_mlp

    plan = compile_tp_mlp(9, 2, sequence=True, world=3, residual=True)
    assert plan.peak_gather_rows == 12
    assert plan.steps[:4] == (("gather", 0), ("ready", 0), ("gather", 1), ("compute", 0))
    for i in range(5):
        steps = [op for op, index in plan.steps if index == i]
        assert steps == ["gather", "ready", "compute", "reduce_scatter", "wait", "residual"]
    assert compile_tp_mlp(0, sequence=True).peak_gather_rows == 0
    with pytest.raises(ValueError):
        compile_tp_mlp(1, residual=True)
    cost = TPCost.fit([(2, 200), (4, 400)], [(32, 37), (64, 69), (128, 133)])
    assert cost == TPCost(100, 5, 1)
    chosen = compile_tp_mlp(3, cost=cost, world=2, sequence=True, row_bytes=32)
    assert chosen.estimated_ns == 674
    for samples in ([(1, 2)], [(1, 1), (1, 2)], [(1, 4), (2, 1)], [(1, 1), (2, float("nan"))]):
        with pytest.raises(ValueError):
            TPCost.fit([(1, 1)], samples)

    single = compile_tp_mlp(3, 0, sequence=True, residual=True, world=2)
    assert single.steps == (
        ("gather", 0), ("ready", 0), ("compute", 0), ("reduce_scatter", 0), ("residual", 0),
    )
    assert compile_tp_mlp(9, 2, world=3).peak_gather_rows == 0
    tail = compile_tp_mlp(9, 4, sequence=True, world=3)
    assert tail.tiles == ((0, 4), (4, 8), (8, 9))
    assert tail.peak_gather_rows == 24
    with pytest.raises(ValueError, match="Residual"):
        compile_tp_mlp(1, sequence=True, residual=1)
    clamped = TPCost.fit([(2, 200), (4, 400)], [(10, 5), (20, 25)])
    assert clamped == TPCost(100, 0, 0.5)
    for compute, communication in (
        ([], [(32, 37), (64, 69)]),
        ([(True, 1)], [(32, 37), (64, 69)]),
        ([(1, 0)], [(32, 37), (64, 69)]),
        ([(1, float("inf"))], [(32, 37), (64, 69)]),
        ([(1, 1)], []),
    ):
        with pytest.raises(ValueError):
            TPCost.fit(compute, communication)
