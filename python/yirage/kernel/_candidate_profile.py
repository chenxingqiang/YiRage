"""Measure complete trials only. A failed trial has no comparable latency."""
import math
import time


def measure_candidate(run, warmup, repeats, *, cuda=None):
    if repeats < 1 or warmup < 0:
        raise ValueError("invalid profiling iteration count")
    for _ in range(warmup):
        run()
    if cuda is None:
        start = time.perf_counter()
    else:
        begin = cuda.Event(enable_timing=True)
        end = cuda.Event(enable_timing=True)
        cuda.synchronize()
        begin.record()
    for _ in range(repeats):
        run()
    if cuda is None:
        elapsed = (time.perf_counter() - start) * 1000
    else:
        end.record()
        cuda.synchronize()
        elapsed = begin.elapsed_time(end)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("invalid measured duration")
    return elapsed / repeats


def update_best(best, graph, inputs, warmup, repeats, *, cuda=None):
    try:
        latency = measure_candidate(
            lambda: graph(inputs=inputs), warmup, repeats, cuda=cuda
        )
    except Exception as exc:
        print(f"Rejecting candidate after incomplete profiling: {exc!r}")
        return best
    print(f"Candidate latency: {latency:.6f} ms")
    return (graph, latency) if latency < best[1] else best
