# YiRage - Yield Revolutionary AGile Engine

<div align="center">

**Multi-Backend LLM Inference Optimization**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8+-green.svg)](https://www.python.org/)
[![GitHub](https://img.shields.io/badge/GitHub-YiRage-blue)](https://github.com/chenxingqiang/YiRage)

<img src="docs/yirage-architecture.drawio.svg" alt="YiRage Architecture: RuntimeFusion embedded in vLLM/SGLang with multi-backend search and execution" width="100%" />

*Architecture source (editable in [draw.io](https://app.diagrams.net/)): [`docs/yirage-architecture.drawio`](docs/yirage-architecture.drawio)*

</div>

---

## 🎯 About YiRage

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/chenxingqiang/YiRage)

**YiRage** (Yield Revolutionary AGile Engine) provides comprehensive **multi-backend support** for LLM inference optimization across diverse hardware platforms.

### Multi-Backend Optimization Focus

YiRage embeds **RuntimeFusion (RF)** into inference engines (vLLM / SGLang): the engine keeps scheduling and KV ownership; RF selects **FusionCapsule** blocks per decode step from cached **FusionPlan** search results, with same-backend search/profile/execute across CUDA, MACA, CPU, and other targets.

**[Stateful KV cache compilation](#stateful-kv-cache-compilation)** extends this work to page ownership and asynchronous access. Start with the [offline contract](#kv-state-and-lifetime-contract-v01), [delivery plan](#delivery-plan-and-acceptance-criteria) or [proposed benchmarks](#kv-serving-evaluation).

- Unified optimization workflow across CUDA, ROCm, CPU, MPS, Ascend, MACA, TPU, XPU, FPGA, Triton, NKI, and MLIR backends
- **Same-backend hardware optimization**: search, profile, cache, and execute on the **installed target** (CPU on CPU, CUDA on GPU)—not cross-backend mixes such as CPU search with CUDA execution
- Hardware-aware search, profiling, and kernel generation for deployment-focused LLM inference
- Extensible backend architecture for adding new hardware targets and compiler integrations

📖 Design rationale: **[docs/HARDWARE_OPTIMIZATION.md](docs/HARDWARE_OPTIMIZATION.md)**

---

## 🚀 Quick Start

### Installation

> 📖 For the full reference, see **[docs/INSTALLATION.md](docs/INSTALLATION.md)** and the per-backend
> **[Ascend Guide](docs/ascend_installation_guide.md)**. The sections below cover everything you need
> for typical setups.

**Native runtime (required).** `import yirage` requires the Cython extension `yirage.core` linked
against the C++ library `libyirage_runtime`. There is **no Python-only mode**. You can either
install a prebuilt wheel that already includes the native code, or build from source. Optional
PyPI extras (`yirage[cuda]`, `yirage[all]`, …) only add **Python** dependencies — they do **not**
remove the need for the native runtime.

#### 1. Prerequisites

| Requirement | Minimum | Notes |
|-------------|---------|-------|
| Python      | 3.8 – 3.12 | CPython recommended |
| CMake       | ≥ 3.24 | Used to build the C++ runtime (`pip install cmake` works) |
| C++ compiler | C++17 capable | GCC ≥ 9, Clang ≥ 10, Apple Clang ≥ 13, or MSVC 2019+ |
| Cython      | ≥ 0.29 | Installed automatically as a build requirement |
| Git         | any | Required to clone and to fetch submodules |
| Backend SDK | varies | See [Backend-specific installation](#4-backend-specific-installation) below |

After cloning, initialize git submodules (vendored third-party code lives under `deps/`):

```bash
git clone --recursive https://github.com/chenxingqiang/YiRage.git
cd YiRage

# Or, if you already cloned without --recursive:
git submodule update --init --recursive
```

#### 2. Install from PyPI

When a prebuilt wheel is available for your platform (Linux x86_64 / Linux aarch64 / macOS arm64):

```bash
# Core install (native runtime ships with the wheel when published)
pip install yirage

# With optional Python extras
pip install "yirage[cuda]"          # NVIDIA CUDA stack (torch, triton)
pip install "yirage[rocm]"          # AMD ROCm stack
pip install "yirage[mps]"           # Apple Silicon
pip install "yirage[ascend]"        # Huawei NPU (also needs torch-npu, see below)
pip install "yirage[llm]"           # transformers, accelerate, safetensors
pip install "yirage[distributed]"   # Ray distributed runtime
pip install "yirage[profiling]"     # TensorBoard
pip install "yirage[dev]"           # pytest, black, ruff, mypy, …
pip install "yirage[all]"           # Everything that can be installed via pip
```

If no wheel is published for your platform/Python/ABI combination, pip will fall back to building
from source, in which case the next section applies.

#### 3. Install from Source

The recommended path for development or when you need to pick a specific backend.

```bash
git clone --recursive https://github.com/chenxingqiang/YiRage.git
cd YiRage

# (Optional) full dev-environment requirements file
pip install -r requirements.txt

# Auto-detect hardware (CUDA / MPS / CPU) and build everything
pip install -e .

# Editable + dev tooling
pip install -e ".[dev]"
```

##### Specify a backend explicitly

```bash
# Single backend via YIRAGE_BACKEND
YIRAGE_BACKEND=cuda   pip install -e .   # NVIDIA GPU
YIRAGE_BACKEND=rocm   pip install -e .   # AMD GPU
YIRAGE_BACKEND=mps    pip install -e .   # Apple Silicon
YIRAGE_BACKEND=ascend pip install -e .   # Huawei NPU
YIRAGE_BACKEND=maca   pip install -e .   # MetaX GPU
YIRAGE_BACKEND=xpu    pip install -e .   # Intel GPU
YIRAGE_BACKEND=tpu    pip install -e .   # Google TPU
YIRAGE_BACKEND=cpu    pip install -e .   # CPU (still a full native build)

# Multiple backends in one build
YIRAGE_BACKEND=cuda,cpu pip install -e .

# Equivalent low-level toggles
USE_CUDA=ON USE_CPU=ON pip install -e .
```

#### 4. Backend-Specific Installation

##### NVIDIA CUDA

```bash
# Prerequisites: CUDA Toolkit 11.8+ or 12.x   (https://developer.nvidia.com/cuda-toolkit)
nvidia-smi && nvcc --version   # sanity check

# Optional Python extras (PyTorch + Triton)
pip install "yirage[cuda]"

# Build from source against a specific CUDA install
CUDA_HOME=/usr/local/cuda-12.1 YIRAGE_BACKEND=cuda pip install -e .
```

##### AMD ROCm

```bash
# Prerequisites: ROCm 5.x or 6.x   (https://rocm.docs.amd.com/)
rocm-smi && hipcc --version

# Install ROCm-built PyTorch first
pip install torch --index-url https://download.pytorch.org/whl/rocm6.0

# Then build YiRage
ROCM_PATH=/opt/rocm-6.0 YIRAGE_BACKEND=rocm pip install -e .
```

##### Apple Silicon (MPS)

```bash
# Prerequisites: macOS 12.3+ on M1 / M2 / M3 / M4
brew install cmake libomp           # libomp enables parallel search

pip install "yirage[mps]"           # or:
YIRAGE_BACKEND=mps pip install -e . # explicit
```

The hosted macOS contract checks arm64 and an MPS-enabled PyTorch build.
A host without Metal reports device execution as unverified. Manual Audit
gates require device access. For the hardware run, execute
`python tests/mps/run_all_mps_tests.py` on a physical Mac with YiRage installed.

##### Huawei Ascend NPU

📖 Full walk-through: **[docs/ascend_installation_guide.md](docs/ascend_installation_guide.md)**

```bash
# Prerequisites: CANN 7.0+   (https://www.hiascend.com/)
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# Install torch-npu (use Huawei mirror if the default index fails)
pip install torch-npu
# or:
pip install torch-npu -i https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/ascend-repo/simple/

# Build YiRage
YIRAGE_BACKEND=ascend pip install -e .
```

##### MetaX MACA

```bash
# Prerequisites: MACA SDK from MetaX
export MACA_PATH=/opt/maca
YIRAGE_BACKEND=maca pip install -e .
```

##### Intel XPU

```bash
# Prerequisites: Intel oneAPI   (https://www.intel.com/oneapi)
pip install intel-extension-for-pytorch
YIRAGE_BACKEND=xpu pip install -e .
```

##### Google TPU

```bash
# JAX for TPU (separate index)
pip install jax[tpu] -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
YIRAGE_BACKEND=tpu pip install -e .
```

##### CPU-only

```bash
pip install yirage                       # uses prebuilt wheel if available
# or build from source:
YIRAGE_BACKEND=cpu pip install -e .
```

#### 5. Build-Time Environment Variables

| Variable | Purpose | Example |
|----------|---------|---------|
| `YIRAGE_BACKEND` | Comma-separated list of backends to enable | `cuda`, `mps`, `cuda,cpu` |
| `USE_CUDA` / `USE_ROCM` / `USE_MPS` / `USE_ASCEND` / `USE_MACA` / `USE_CPU` | Low-level CMake toggles | `ON` / `OFF` |
| `CUDA_HOME` | Path to CUDA toolkit | `/usr/local/cuda-12.1` |
| `ROCM_PATH` | Path to ROCm install | `/opt/rocm-6.0` |
| `ASCEND_HOME` | Path to CANN toolkit | `/usr/local/Ascend/ascend-toolkit/latest` |
| `MACA_PATH` | Path to MACA SDK | `/opt/maca` |
| `SKIP_BUILD` | Skip the C++ rebuild (re-uses existing artifacts) | `1` |
| `CMAKE_BUILD_PARALLEL_LEVEL` | Parallel compile jobs | `8` |

#### 6. Docker Installation

```bash
# CUDA image
docker build -t yirage:cuda -f docker/Dockerfile.cuda .
docker run --gpus all -it yirage:cuda

# CPU image
docker build -t yirage:cpu -f docker/Dockerfile .
docker run -it yirage:cpu
```

#### 7. Verify the Installation

```python
import yirage as yr

print(f"YiRage version: {yr.__version__}")

backends = yr.get_available_backends()
print(f"Available backends: {backends}")

for name in ("cuda", "mps", "ascend", "rocm", "cpu"):
    if yr.is_backend_available(name):
        print(f"✅ {name} backend ready")
```

Run the test suite to confirm the native runtime works end-to-end:

```bash
pytest tests/python -v
```

#### 8. Troubleshooting

For FP16 gated MLPs, the CPU graph interpreter keeps SiLU or GELU and both
projection stages in FP32, then rounds the output to FP16. This applies to
2D `[tokens, hidden]` inputs and to 3D `[batch, tokens, hidden]` inputs with
either shared 2D or batched 3D weights.

Split, Concat, Chunk and Transpose01 now route dense logical fingerprints on
CPU and CUDA using the same index mapping. The host graph check in
[Build Test](.github/workflows/build-test.yml) poisons output buffers before
checking every element of an unequal split, reversed concat, three-way chunk
and rectangular transpose with a trailing dimension. It also rejects overlapping
split outputs, inconsistent sizes and negative offsets.

Conv2d fingerprints use NCHW inputs and grouped OIHW filters, with independent
stride, padding and dilation per axis. CPU and CUDA share the same modular
cross-correlation. Build Test compares a depthwise example with integer-valued
PyTorch FP64 outputs reduced modulo 13,861. It rejects inconsistent output
shapes and oversized effective kernels before launch. CUDA device parity is
pending.

CPU and CUDA fingerprints model a one-dimensional mesh of logical ranks.
AllGather concatenates in rank order, ReduceScatter sums modulo 13,861 before
selecting each rank's slice, and Broadcast copies the specified root. Build Test
checks three CPU ranks on a middle axis with distinct contributions and a
nonzero root. Verification rejects mismatched meshes, non-SUM reductions and
standalone P2P sends and receives. Each additional rank reserves one fingerprint buffer
on demand (256 MiB on CPU or 2 GiB on the selected CUDA device). Buffers are
reused until the memory manager is destroyed. This checks tensor values only.
Distributed transport, GPU parity and throughput require separate measurements.

Build Test uses the probabilistic verifier to compare two communication
reorderings on the matrix row axis M. With a common weight W broadcast from
rank 2, gathering rows before multiplying gives the same residues as
multiplying locally and gathering the products. A SUM ReduceScatter of the
products also agrees with reducing and scattering the input rows before
multiplication. The corresponding tests with distinct local weights reject
both reorderings. These examples establish modular equality on the tested
inputs only.

The C++ COMET searcher checks these orders during normal candidate
generation when configured for a matching multi-rank mesh. The default
single-device configuration keeps its existing behavior.

```cpp
yirage::search::COMETSearchConfig cfg;
cfg.num_devices = graph.gpu_dim.x;
yirage::search::COMETSearchStrategy strategy;
strategy.initialize(cfg);
auto config = strategy.optimize(graph);
auto *plan = dynamic_cast<yirage::search::CollectivePlan *>(config.get());
auto const &selected = plan ? *plan->order.graph : graph;
```

Use a standalone graph with two dense row-major inputs (X then W), a full
Broadcast of W, the two operations above, and a marked output. X may be
[M,K] or [B,M,K], W must be [K,N], and the collective must use M on a 1-D
mesh. The search supports FP16, BF16 and FP32. SUM ReduceScatter requires
explicit permission to change floating-point reduction order. Set
`cfg.allow_sum_reassociation = true` before initialization only when the
application permits it. Automatic SUM selection also requires the probe below.

Both `COMETSearchStrategy` and `COMETEnhancedStrategy` return an owning
`CollectivePlan` through the existing kernel configuration interface. Keep
the returned configuration alive while lowering the selected graph. A plan
covers the entire graph and must be lowered before kernel dispatch. If no
plan qualifies, ordinary kernel search continues on the input graph.
The explicit `search_collective_reorder(graph)` API remains available for
inspecting costs and modular equivalence without running the probe.

Set `cfg.reorder_probe` before initialization to evaluate both graphs on
identical inputs. Return a `yirage::search::ReorderSample` with all output
values flattened in rank order. The probe is optional for AllGather.
Every value must be finite and satisfy
`abs(candidate - reference) <= reorder_atol + reorder_rtol * abs(reference)`,
with both tolerances zero by default. A partial result or a probe reporting
`std::runtime_error` disqualifies the plan. A passing sample covers only
the inputs and execution backend actually evaluated.

The latency objective compares per-rank MatMul FLOPs, ring traffic and
temporary tensor writes and reads. Both estimates omit common costs and
assume no overlap. Supply sustained rates for the target via
`peak_tflops`, `noc_bandwidth_gbps` and `dram_bandwidth_gbps` (bandwidth in
GB/s). Automatic selection requires a strictly cheaper estimate, a matching
fingerprint and at least `min_reorder_savings_ns` of estimated savings.
If either probe reports `latency_ns`, both must supply finite positive
times for the same workload. Measured savings must also be positive and
meet the threshold. Timings can veto an estimated win. The search does not
fit rates or claim a measured speedup from estimates.

#### Run a row collective on the CPU

In a CPU build with CPU fingerprints, use `RowCollectiveProgram` for the
FP32 graphs described above. Pack contiguous `std::vector<float>` buffers
in rank order. X has shape `[R,B,M,K]` (omit B for matrices), W has shape
`[R,K,N]`. Only the broadcast root contributes weights.

```cpp
#include "kernel/cpu/cpu_kernel.h"
#include "search/comet/compound_search.h"

using Program = yirage::kernel::cpu::RowCollectiveProgram;
yirage::search::COMETSearchConfig policy;
policy.num_devices = graph.gpu_dim.x;
// Opt in only if the application permits this SUM error budget.
policy.allow_sum_reassociation = true;
policy.reorder_rtol = 1e-5;
if (auto program = Program::optimize(graph, policy, x, w)) {
  auto output = program->execute(x, w);
  // program->reordered() reports whether search selected a rewrite.
}
```

The helper probes eligible candidates and the original order on the same
inputs. It keeps the original order if cost, permission, fingerprint or
numerical checks reject a rewrite. Unsupported graphs, incorrect buffer
lengths and a preconfigured `reorder_probe` return an empty optional.
For custom probes, call `Program::lower(graph)` to preserve each supplied
order, then `Program::lower(*config)` on the selected CPU plan. A lowered
program retains no graph or buffer pointers. Calling `execute` with wrong
buffer lengths throws `std::invalid_argument`. Repeat optimization for new
inputs when the error budget must be checked again.

The output is rank-major with M replaced by R×M for AllGather or M/R for
SUM ReduceScatter and K replaced by N. The CPU kernel runs GEMM and
per-batch copies or sums in one process. Build Test checks 384 seeded cases
against FP64 across 2–5 logical ranks. Multi-device transport, accelerator
parity and speedups require separate measurements.

#### Probe FP32 row collectives with cuBLAS and NCCL

The optional C++ target `yirage_nccl_rows` runs one process with one visible
CUDA device per rank. It uses the same X and W packing as the CPU path.
Build with `-DUSE_CUDA=ON -DYIRAGE_ENABLE_NCCL_ROWS=ON` and set `NCCL_HOME`
to the installation containing `include/nccl.h` and `lib` or `lib64`.
Link the application to `yirage_nccl_rows`. The default build leaves NCCL
out of the runtime archive.

For a two-rank graph, keep the input buffers alive throughout search and
run both orders with the same device list and measurement settings.

```cpp
#include "kernel/cuda/cuda_kernel.h"
#include <stdexcept>

using Program = yirage::kernel::cuda::RowCollectiveProgram;
yirage::search::COMETSearchConfig cfg;
cfg.num_devices = 2;
cfg.reorder_probe = [&](yirage::kernel::Graph const &order) {
  auto p = Program::lower(order);
  if (!p)
    throw std::runtime_error("Unsupported CUDA row graph");
  return p->execute(x, w, {0, 1}, 2, 10);
};
yirage::search::COMETSearchStrategy strategy(yirage::type::BT_CUDA);
strategy.initialize(cfg);
auto selected = strategy.optimize(graph);
auto program = selected ? Program::lower(*selected) : std::nullopt;
if (!program)
  program = Program::lower(graph);
if (program) {
  yirage::kernel::cuda::RowCollectiveSession session(*program, {0, 1});
  auto schedule = session.calibrate(x, w, cfg.min_reorder_savings_ns);
  auto sample = session.run(x, w, schedule);
  // Reuse this session and schedule for subsequent buffers of the same shape.
}
```

SUM reassociation stays disabled unless the caller explicitly permits it
and supplies appropriate tolerances. Plan lowering requires a verified
CUDA rewrite and a positive measured saving. Use the real CUDA probe for
that decision. Search relies on the caller to supply comparable samples.

The one-shot `execute` path uses a temporary serial session. For repeated
calls, keep one `RowCollectiveSession` per graph order and device list.
A session owns the NCCL group, device buffers, streams, events and cuBLAS
handles. Each synchronous run refreshes X and the root weight. Use one
caller at a time and recreate the session after a device execution error.
Device IDs must be distinct and ordered by rank.

Serial execution flattens batches for one GEMM. The pipeline uses a
separate compute stream and per-batch dependencies so communication for
one batch can overlap GEMM for another. Calibration alternates the order
of three paired runs. It selects the pipeline only when all compared
outputs match exactly and are finite, and at least two pairs show positive
savings meeting the specified nanosecond threshold. Single-batch inputs
stay serial. This decision applies to the sampled inputs and fixed graph
order. It does not authorize SUM reassociation or establish a speedup.

For cross-request reuse, keep a single caller-owned cache alive across
requests. Pass the already lowered program for each request. A hit reuses
resources for that layout. Search admission remains the caller’s responsibility.

```cpp
using Cache = yirage::kernel::cuda::RowCollectiveCache;
Cache cache(4, 512ULL << 20);  // Up to four sessions and 512 MiB total.
if (program) {
  auto sample = cache.run_auto(*program, {0, 1}, x, w);
}
```

The default constructor retains one session. With explicit limits the
cache evicts least recently used sessions until both limits hold. Keys
include shape, ranks, broadcast root, collective, operation order and
ordered device IDs. A request too large for the budget fails before
eviction. The reservation counts X, W, temporary and output buffers
plus 4 MiB per rank for possible graph capture. Leave additional headroom
for CUDA contexts, library allocations, graph objects and communicators.

The first `run_auto` per resident entry calibrates serial versus pipeline
and saves the choice until eviction. Include calibration in cold request
timings. Explicit `run` bypasses tuning. Both refresh inputs and weights.
Execution errors discard the affected entry. Only successful requests
count toward hits and misses. Clearing the cache preserves the counters.

**Tensor-parallel SwiGLU on existing process groups**

Use `TorchEngineModel(..., tp_group=group, tile_rows=128)` on every
rank with the same seed and replicated token rows. This mode partitions
the intermediate dimension and is mutually exclusive with RowProjection.
Gate and up own matching output columns. Down owns the corresponding
input rows. Only the partial down results need SUM. The decoder adds
one residual after reduction. Dense weights can split unevenly as long
as each rank gets at least one intermediate channel.

For existing bias-free, unquantized Qwen2 layers, bind inside each worker
after engine initialization and weight loading. The adapter borrows the
TP device group and local parameters. It does not initialize or destroy
distributed state. Rebind after replacing parameters or changing groups.

```python
from yirage.serving.torch_engine import TensorParallelMLP

import torch
# Use "sglang" inside SGLang workers.
project = TensorParallelMLP.from_engine(layer.mlp, "vllm", tile_rows=128)
with torch.inference_mode():
    down = project(normalized_hidden)
```

Call this in place of the MLP only. The engine retains normalization,
attention and residual ownership. Do not reduce the result a second time.
Inputs must be identical [tokens, hidden] matrices across ranks, with
matching dtype, token order, tile size and invocation order. The default call
requires replicated input. Quantization, deferred reductions and CUDA
graph capture are unsupported. No engine method is patched automatically.

`compile_tp_mlp` builds a static list of compute, SUM and wait steps.
Zero tile size selects one synchronous reduction. With multiple tiles
the next local MLP is submitted before waiting for the previous SUM.
A final wait precedes consumption. This ordering permits overlap. Compare
traces and latency against the synchronous path before choosing a tile
size for deployment.

**Sequence parallelism and tile selection**

Use `project.sequence(local_tokens, residual=local_residual)` for equal
local token counts on all ranks. For each local interval the plan gathers
rows in rank order, computes the partial down projection and scatters the
SUM directly into its final local output slice. An optional residual is
added once after the corresponding reduction finishes. The residual
tensor stays unchanged. These are separate operations, without a fused
NCCL kernel.

For multiple tiles, prefetch the next AllGather before computing the
current tile. At most two gathered input tiles are live. For example,
three ranks with nine rows each and `tile_rows=2` give at most 12
gathered rows per rank versus 27 for the synchronous baseline. Inspect
`project.last_plan.peak_gather_rows` for the input bound. It excludes
transport scratch, activations, output and allocator caching. Smaller
tiles incur extra collective launches.

`TorchEngineModel.forward_sequence(local_hidden)` keeps local ownership
across its token-local attention and MLP residuals. There is no intermediate
replication of the final MLP output. This does not implement distributed
attention or KV cache sharding for a production decoder.

Pass a shared `TPCost` to search the synchronous plan and tiles targeting
two, four or eight chunks. Use the same measured coefficients on every
rank. The model estimates ring traffic and overlap with the next compute
tile, with ties favoring fewer reductions. Its estimates exclude packing,
contention and kernel-specific effects. Without a profile the explicit
tile size remains authoritative. The Torch engine accepts `tp_cost`.

```python
from yirage.serving.plan import TPCost

profile = TPCost(compute_ns_per_row, collective_launch_ns, effective_bytes_per_ns)
project = TensorParallelMLP.from_engine(layer.mlp, "vllm", cost=profile)
with torch.inference_mode(), project.installed(layer.mlp):
    down = layer.mlp(normalized_hidden)
```

For offline calibration run the following on every rank with the same
sizes, repeat count and representative model inputs. Use at least two
distinct sizes that fit each local batch.

```python
samples = project.measure_sequence(local_tokens, sizes=(32, 128, 512), repeats=7)
profile = TPCost.fit(**samples)
```

The sampler warms each operation, takes the slowest rank for each
iteration, then reports the median. The fit uses global rows for local
compute and modeled per-rank ring bytes for communication. It pools
AllGather and ReduceScatter timings. Reject a nonpositive slope and
keep the fixed schedule if measurements are inconclusive. Calibration
does not change live dispatch. Bind the shared profile explicitly after
held-out comparisons on the same topology, dtype and model.

Install only on an idle, unpatched Qwen2 worker on every TP rank.
The scope replaces that instance's forward for replicated inputs and
restores class dispatch on exit. Use the explicit sequence call outside
the scope. Neither path initializes the engine or loads a checkpoint.

Run `python -m pytest tests/python/test_runtime_fusion_torch.py -k tensor_parallel`
with `PYTHONPATH=python:tests/python` on a host permitting loopback Gloo.
Run separately with `YIRAGE_TEST_TP_ENGINE=vllm` and
`YIRAGE_TEST_TP_ENGINE=sglang` in their respective CPU environments.
The SGLang 1.0 test creates a two-rank Gloo TP group with PyNCCL and
custom all-reduce disabled. This checks CPU group and weight reuse,
not GPU transport or communication overlap.

**Opt-in serving down projection**

With the same CMake flags, build the shared target
`cmake --build build --target yirage_serving_rows`. Pass the absolute
library path to select native execution. Omitting the library selects a
sharded PyTorch reference. Omitting the projection keeps normal execution.

```python
import torch
from yirage.serving.torch_engine import RowProjection, TorchEngineModel

with RowProjection((1, 0), root=1, library="/absolute/path/libyirage_serving_rows.so") as rows:
    model = TorchEngineModel(2, device="cpu", row_projection=rows)
    with torch.inference_mode():
        output = model.forward_engine_full(torch.randn(5, 32))
```

With `device="cpu"`, the built-in Torch engine stages rank-2 FP32 inference
tensors on the host. Attention, normalization, gate/up and residual stay on CPU. A local
matmul handles fewer tokens than ranks. For larger requests, pad the
intermediate matrix at the end, split contiguous token rows in rank
order, and broadcast the full current [K,N] weight from the root rank.
In the example rank 1 owns CUDA device 0. Each device computes its
own rows before AllGather. Return one replica and trim padding before
adding the residual. This is row parallelism over tokens. There is no
split along K, reduction of partial products or checkpoint conversion.

One projection serializes access to the session cache across layers.
CPU staging refreshes weights on each call. Native failures propagate to the caller.
The fixed layout uses one flattened batch and the serial schedule.
Host copies, replicated outputs and per-call broadcasts can dominate
latency. This path does not enable multi-process vLLM or SGLang execution.

**Device-resident projection and weight reuse**

Use the native shared library and set the engine device to the CUDA ID
at the root rank. In this example both the input and result live on CUDA 0.

```python
with RowProjection((1, 0), root=1, cache_weights=True, capacity=4,
                   library="/absolute/path/libyirage_serving_rows.so") as rows:
    model = TorchEngineModel(2, device="cuda:0", row_projection=rows)
    with torch.inference_mode():
        for _ in range(2):
            output = model.forward_engine_full(torch.randn(5, 32, device="cuda:0"))
    print(rows.weight_broadcasts)
```

The caller must make inputs and weights ready on the current PyTorch
stream and keep them immutable during the call. The bridge synchronizes
that stream, copies row shards from the root using CUDA peer copies,
and returns one gathered replica to a root device tensor before returning
control. It requires peer-capable devices. No application-level CPU tensor
staging is used. Driver transport and synchronization costs need profiling.

Weight reuse is opt-in. Each live weight gets a distinct slot per
projection. A session hit skips both the weight copy and broadcast only
for the same slot and PyTorch mutation version. Changing layout, replacing
a weight or evicting the session requires another broadcast. Inference
tensors without version counters always refresh. Construct model weights
outside inference mode to enable tracking. Call `rows.invalidate_weights()`
after external writes or updates through `.data`. Old slots age out by LRU.
Size the cache for the active layer and shape set. Round-robin requests
can miss on every layer when capacity is too small.

Set `YIRAGE_TEST_ROW_LIBRARY` to the built library and run
`python -m pytest tests/python/test_runtime_fusion_torch.py -k "row_projection or row_device_resident"`.
The host checks cover reference parity and native rejection before
device allocation. Add `YIRAGE_TEST_ROW_HARDWARE=1` only for two-GPU
acceptance with reversed device order, both roots and changing inputs.

Graph mode is opt-in. It lazily captures the flattened FP32 GEMM on
each rank with a dedicated cuBLAS handle and 4 MiB workspace per rank.
Broadcast and the row collective remain outside capture on the same
stream. Calibration still compares only serial and pipeline schedules.
Capture and instantiation are excluded from device timing.

NCCL broadcasts the root weight and processes each batch separately along
M. GEMM uses FP32 pedantic compute. The returned `latency_ns` is the largest
per-rank mean event interval over the timed repetitions. It includes the
broadcast, row collective and GEMM. It excludes setup, host transfers,
warmup and teardown. It does not measure request latency.

Build Test links the real libraries and uses CPU fingerprints for the
host checks. For the hardware campaign, run the same test driver's
`"$RUNNER_TEMP/rows" --nccl` on two GPUs after compiling it with the
CUDA row step in `.github/workflows/build-test.yml`.

| Two-GPU acceptance matrix | Cases and checks |
| --- | --- |
| 24 layouts | B in {1, 2, 4} × root in {0, 1} × AllGather or SUM ReduceScatter × both GEMM orders |
| Execution | Compare serial to FP64 and compare pipeline and graph replay to serial on both ranks |
| Reuse | Change X and W, restore inputs, switch schedules, change order and clear the cache |

The default host run checks lowering and rejection paths only. The
integer fixtures check parity on hardware. For performance acceptance,
record GPU, driver, CUDA and NCCL versions, shapes and repeat counts.
Measure cold setup and warm request p50/p95, peak device memory and
paired device intervals on representative workloads separately.

MatMul fingerprints support equal batch prefixes and one additional left
batch dimension immediately before M. For example, `[P,B,M,K] × [P,K,N]`
reuses the same weight across B and advances it across P. Build Test compiles
MatMul with `NDEBUG` and keeps the test assertions enabled.

For a single synchronous exchange on a three-rank C++ graph, use
`auto y = graph.p2p_exchange(x, {2, 0, 1});`. Destination 0 receives rank 2's
whole tensor, destination 1 receives rank 0's, and destination 2 receives
rank 1's. The mapping must be a permutation of the entire one-dimensional
mesh. A rank may keep its own value. Every output has separate storage.
The graph hash and JSON include the ordered mapping. Load the graph with
the same mesh. CPU and CUDA share the fingerprint evaluator. This C++ graph
operation does not schedule network traffic or pair asynchronous messages.

On Linux, a missing versioned `libz3.so` can indicate a mismatch between
the build and import environments. Install the build requirements and
`z3-solver` in the active environment before an editable build with
`python -m pip install --no-build-isolation -e .`. The CI helper uses the
same wheel for CMake headers, linking and runtime lookup. Avoid symlinking
a different system ABI under the requested version.

<details>
<summary><strong>CMake not found</strong></summary>

```bash
brew install cmake        # macOS
sudo apt install cmake    # Debian/Ubuntu
pip install cmake         # cross-platform fallback
```
</details>

<details>
<summary><strong><code>libz3.dylib</code> not found on macOS</strong></summary>

```bash
export DYLD_LIBRARY_PATH="$(python -c 'import z3, os; print(os.path.dirname(z3.__file__) + "/lib")'):$DYLD_LIBRARY_PATH"
```
</details>

<details>
<summary><strong>CUDA not detected</strong></summary>

```bash
nvidia-smi
nvcc --version
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
```
</details>

<details>
<summary><strong>ROCm not detected</strong></summary>

```bash
rocm-smi
hipcc --version
export ROCM_PATH=/opt/rocm
export PATH=$ROCM_PATH/bin:$PATH
```
</details>

<details>
<summary><strong><code>ImportError: yirage.core</code> after install</strong></summary>

The Cython extension failed to build or load. Reinstall with a clean tree:

```bash
pip uninstall -y yirage
rm -rf build dist *.egg-info
YIRAGE_BACKEND=<your-backend> pip install -e . -v
```
</details>

#### 9. Platform Support

| Platform | Backends | Status |
|----------|----------|--------|
| Linux x86_64 | CUDA, ROCm, CPU | Partial — CPU cert only; CUDA and ROCm are not release-complete |
| Linux aarch64 | Ascend, CPU | Partial — CPU cert only; Ascend is experimental |
| macOS arm64 | MPS, CPU | Partial — MPS implementation exists; no required Apple runner |
| macOS x86_64 | CPU | Partial — CPU only |
| Windows x86_64 | CUDA, CPU | Experimental |

Tiers live in [`docs/backend_capabilities.yaml`](docs/backend_capabilities.yaml).
`python scripts/check_backend_matrix.py` rejects a "Full support" claim that the manifest does not back.
A backend is release-complete only when its tier is `complete` and `device_ci` is true. None are, today.

📖 **[Full Installation Guide](docs/INSTALLATION.md)** — all backends, options, and advanced configuration.

### Basic Usage

```python
import yirage as yr

# Query available backends
backends = yr.get_available_backends()
print(f"Available backends: {backends}")
# Output: ['cuda', 'cpu', 'mps']  # depends on your hardware

# Check specific backend
if yr.is_backend_available('mps'):
    print("Apple Silicon GPU ready!")

# Create kernel with backend selection
mpk = yr.PersistentKernel(
    mode="decode",
    backend="mps",              # Specify backend
    fallback_backends=["cpu"],  # Auto fallback
    world_size=1,
    mpi_rank=0,
    # ... other parameters
)
```

### Using Hardware-Specific Optimizers

```python
# CUDA optimization
from yirage.backends.cuda.config import CUDAArch, get_cuda_search_config

cuda_config = get_cuda_search_config(CUDAArch.AMPERE)
print(f"CUDA tile candidates: {cuda_config['block_dims_to_explore'][:3]}")

# CPU optimization
from yirage.backends.cpu.config import get_cpu_search_config

cpu_config = get_cpu_search_config()
print(f"CPU SIMD: {cpu_config['simd_type']} across {cpu_config['num_cores']} cores")
# Auto-detects: SIMD type, CPU cores, cache-aware search space

# MPS optimization (Apple Silicon)
from yirage.backends.mps.config import AppleChipFamily, get_mps_search_config

mps_config = get_mps_search_config(AppleChipFamily.M3_MAX)
print(f"MPS chip: {mps_config['chip_family']} with {mps_config['gpu_cores']} GPU cores")
# Auto-configures: GPU family, cores, memory/search limits
```

---

## 🏗️ Architecture

### Five-Layer Backend Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                              YiRage Backend Architecture                                │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│  ┌─────────────────────────────────────────────────────────────────────────────────┐    │
│  │                         Layer 1: Python API                                     │    │
│  │  yirage.new_kernel_graph() → UnifiedCompiler → CoreBridge → superoptimize()     │    │
│  │  HardwareRegistry.instance() → ChipArchitecture → detect_current_chip()         │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                        │                                                │
│  ┌─────────────────────────────────────▼───────────────────────────────────────────┐    │
│  │                         Layer 2: Backend Manager (C++)                          │    │
│  │  BackendRegistry (thread-safe) ← BackendFactory ← StrategyFactory               │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                        │                                                │
│  ┌─────────────────────────────────────▼───────────────────────────────────────────┐    │
│  │                         Layer 3: Search & Strategy                              │    │
│  │  Hardware-aware Search │ Fingerprint Verification │ Performance Profiling       │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                        │                                                │
│  ┌─────────────────────────────────────▼───────────────────────────────────────────┐    │
│  │                         Layer 4: Threadblock Operations                         │    │
│  │  MatMul │ Attention │ RMSNorm │ SwiGLU │ Softmax │ Reduce │ Elementwise         │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                        │                                                │
│  ┌─────────────────────────────────────▼───────────────────────────────────────────┐    │
│  │                         Layer 5: Persistent Kernel Runtime                      │    │
│  │  Memory Management │ Kernel Launch │ Synchronization │ JIT Compilation          │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                        │                                                │
│  ┌─────────────────────────────────────▼───────────────────────────────────────────┐    │
│  │                              Hardware Layer                                     │    │
│  │  ┌─────┐ ┌─────┐ ┌─────┐ ┌───────┐ ┌──────┐ ┌──────┐ ┌─────┐ ┌─────┐ ┌──────┐   │    │
│  │  │CUDA │ │ROCm │ │ MPS │ │Ascend │ │ MACA │ │ TPU  │ │ XPU │ │FPGA │ │ CPU  │   │    │
│  │  │NVIDA│ │ AMD │ │Apple│ │Huawei │ │MetaX │ │Google│ │Intel│ │Xilinx││x86/ARM│  │    │
│  │  └─────┘ └─────┘ └─────┘ └───────┘ └──────┘ └──────┘ └─────┘ └─────┘ └──────┘   │    │
│  │  ┌───────┐ ┌─────┐ ┌──────┐                                                     │    │
│  │  │Triton │ │ NKI │ │ MLIR │  ← Compiler Backends                                │    │
│  │  │OpenAI │ │ AWS │ │ LLVM │                                                     │    │
│  │  └───────┘ └─────┘ └──────┘                                                     │    │
│  └─────────────────────────────────────────────────────────────────────────────────┘    │
│                                                                                         │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

### Backend Support Matrix (12 Backends × 5 Layers)

| Backend | Hardware | Backend API | Strategy | Kernel | Threadblock | PK Runtime |
|---------|----------|-------------|----------|--------|-------------|------------|
| **CUDA** | NVIDIA GPU | ✅ | ✅ | ✅ | ✅ | ✅ |
| **ROCm** | AMD GPU | ✅ | ✅ | ✅ | ✅ | ✅ |
| **CPU** | x86/ARM | ✅ | ✅ | ✅ | ✅ | ✅ |
| **MPS** | Apple Silicon | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Ascend** | Huawei NPU | ✅ | ✅ | ✅ | ✅ | ✅ |
| **MACA** | MetaX GPU | ✅ | ✅ | ✅ | ✅ | ✅ |
| **TPU** | Google Cloud | ✅ | ✅ | ✅ | ✅ | ✅ |
| **XPU** | Intel GPU | ✅ | ✅ | ✅ | ✅ | ✅ |
| **FPGA** | Intel/Xilinx | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Triton** | Compiler | ✅ | ✅ | ✅ | ✅ | ✅ |
| **NKI** | AWS Neuron | ✅ | ✅ | 🚧 | 🚧 | 🚧 |
| **MLIR** | Multi-target | ✅ | ✅ | ✅ | ✅ | ✅ |

> Status note: ✅ means the YiRage interface and modeling path exist; 🚧 means
> the backend is limited to modeling/code-generation paths and is not yet
> available through the runtime execution API. Some
> vendor-specific threadblock and persistent-kernel implementations remain
> experimental and are excluded from the default CMake build until their vendor
> toolchains and interfaces are complete.

### Five-Layer Design

**Layer 1: Python API**
- Backend query and selection (`get_available_backends()`)
- **Hardware Device Registry** (`HardwareRegistry` — register/query chip architectures at runtime)
- Unified compiler interface (`UnifiedCompiler`)
- Core bridge to C++ (`CoreBridge`)
- Hardware-specific optimizers

**Layer 2: Backend Manager (C++)**
- BackendRegistry (singleton, thread-safe)
- Factory patterns for backends and strategies
- Automatic initialization on import

**Layer 3: Search & Strategy**
- Hardware-aware kernel search
- Fingerprint-based verification
- Performance profiling and modeling

**Layer 4: Threadblock Operations**
- Optimized LLM operators (MatMul, Attention, RMSNorm, SwiGLU)
- Hardware-specific implementations
- Code generation for Triton/NKI/MLIR

**Layer 5: Persistent Kernel Runtime**
- Device memory management
- Kernel launch and synchronization
- JIT compilation support

---

## Stateful KV cache compilation

**Current scope · P0, P1-A/B and P2–P8 CPU.** YiRage verifies [static KV plans](#p2-static-kv-state-ir), checks offline page lifetimes and
captures ownership changes in vLLM 0.26.0 CPU allocator and scheduler tests.
The [identity policy](#p3-identity-policy-compiler),
[quantization](#p4-cpu-kv-quantization) and [selection](#p5-cpu-kv-selection) are opt-in.
[P7](#p7-asynchronous-cpu-migration) copies immutable CPU pages between named pools.
[P8](#p8-feedback-driven-cpu-search) ranks CPU encodings under a caller-specified error limit.
Device completion and compressed attention execution remain open.

### How this fits RuntimeFusion

Today a [FusionPlan](python/yirage/serving/plan.py) describes local computation.
[RuntimeFusion](python/yirage/serving/runtime_fusion.py) selects
[capsules](python/yirage/serving/capsule.py) using per-step metadata.
The [paged KV bridge](python/yirage/serving/kv_meta.py) converts block tables and
sequence lengths into active page indices. A batch only shows some users of a page.
A prefix cache can still hold that page after the last request in the batch exits.

The proposed compiler would describe **what a policy reads, produces and retains**
independently of the engine. The engine would keep scheduling, allocation, prefix
sharing and device synchronization. Each adapter would supply the evidence needed
to check a plan before execution.

```mermaid
flowchart TD
    A["Policy"] --> B["KV state IR"]
    B --> C["Check ownership and event ordering"]
    D["Engine capabilities and page snapshot"] --> C
    C -->|Supported and safe| E["Select a plan in RuntimeFusion"]
    C -->|Missing evidence| F["Keep original engine path"]
    E --> G["Execute through engine adapter"]
    G --> H["Measure quality, memory and latency"]
    H -->|Rank eligible plans| E
```

This diagram describes the proposed execution path. The offline checker below
is a reference for testing those rules. It scans live state and should stay off
the token generation path.

### KV state and lifetime contract v0.1

Use [KvLifetimeTrace](python/yirage/serving/kv_meta.py) with a serialized stream of
events. Legacy (block, generation) pairs use an unnamed pool. P7 also accepts
(pool, block, generation) in lifetime traces and static plans.
Both are nonnegative Python integers. Generations must increase on reuse.

| Event | Required evidence |
|---|---|
| `register`, `retain`, `release` | Register readable pages. Give each reference a unique owner ID, including cached prefixes outside the current batch. |
| `begin_read`, `end_read` | Snapshot generations with the launch block table. End each ticket after its last device read, even if the request was cancelled. |
| `begin_copy` | Use a readable source and a fresh destination. Each outstanding copy independently pins its source. |
| `mark_ready`, `end_source` | Report destination visibility and final source access separately. Either event can arrive first. |
| `reclaim` | Require no owners, readers or outstanding source accesses. A copy destination also needs both completion events before reuse. |
| `finish` | Drain all reads and copies. Resident pages and prefix owners may remain. |

For example, a copied page can become readable while a source access is still
in flight. This example replays events supplied by a caller. It performs no device copy.

```python
from yirage.serving.kv_meta import KvLifetimeTrace, block_tables_to_paged_kv

trace = KvLifetimeTrace()
src, dst = (7, 1), (8, 1)
trace.register(src)
trace.retain(src, "prefix-A")
trace.begin_copy(src, dst)
trace.mark_ready(dst)
batch = block_tables_to_paged_kv([[8]], [16], page_size=16)
ticket = trace.begin_read(batch, {8: 1})
trace.release(src, "prefix-A")
# Reclaiming src here would fail because the copy still holds it.
trace.end_source(dst)
trace.reclaim(src)
trace.register((7, 2))  # A new allocation with the same block ID.
trace.end_read(ticket)
trace.finish()
```

Run the [metadata tests](tests/python/test_runtime_fusion_s4_kv.py) from a source
checkout with YiRage's Python dependencies installed.

```bash
python -m pytest -q tests/python/test_runtime_fusion_s4_kv.py -k kv_trace
```

A passing replay assumes truthful events. It cannot detect an unreported owner,
a generation snapshot taken too late or a completion event emitted too early.
Check these against independent allocator and device observations in P1.

### P2 static KV state IR

The [plan module](python/yirage/serving/plan.py) checks a proposed schedule
before lowering. P0 checks a single observed order. P2 requires each safety
constraint to follow from declared dependencies, even when two events could
execute in either order.

- `KvPage` describes one immutable logical token interval `[start, stop)`, a
  physical block and generation, layout, dtype, allocation, visibility, owners
  and optional reclamation. A retained owner with no release prevents reuse.
- `KvAccess` describes a whole-page read or a copy into a fresh destination.
  A copy preserves logical identity, range, layout and dtype. The destination
  can become visible before or after the source's final access.
- `KvStatePlan.verify()` checks a topologically declared event graph. Each event
  lists its direct predecessors. Declaration order alone creates no dependency.
  A missing or invalid dependency raises `ValueError`.

For example, a source can be reclaimed after both a reader and a prefix owner
release it. Omitting either predecessor of `free` invalidates this plan.

```python
from yirage.serving.plan import KvAccess, KvPage, KvStatePlan

page = KvPage(
    ref=(7, 1), logical_id="prefix-A", start=0, stop=16,
    layout="NHD", dtype="float16", allocated="input", ready="input",
    owners=(("prefix", "released"),), reclaim="free",
)
plan = KvStatePlan(
    pages=(page,),
    accesses=(KvAccess(page.ref, "launch", "done"),),
    events=(
        ("input", ()),
        ("launch", ("input",)),
        ("done", ("launch",)),
        ("released", ("input",)),
        ("free", ("done", "released")),
    ),
)
plan.verify()
```

Run `python -m pytest -q tests/python/test_runtime_fusion_s1.py -k kv_state`.
The [tests](tests/python/test_runtime_fusion_s1.py) compare the verifier with
P0 across all 24 orders of destination visibility, last source access and
reclamation of the two pages. Five orders satisfy both checks.

Verification assumes complete declarations for every involved pool. It cannot
discover omitted owners, validate physical capacity or prove that a device
emitted the declared events. Precision tags describe source storage. P4
uses separate output buffers. Engine dispatch remains pending.

### P3 identity policy compiler

[compile_kv_policy](python/yirage/serving/plan.py) lowers an already readable
[page table](python/yirage/serving/kv_meta.py) into P2 and verifies the result.
The execution plan preserves each row's page order and final token count.
A shared physical page with the same logical range has one read in the IR and
one reference per consuming row. Row labels describe this launch only.
The engine retains all global ownership and synchronization duties.

```python
from yirage.serving import block_tables_to_paged_kv, compile_kv_policy

batch = block_tables_to_paged_kv([[7, 2], [7, 8]], [6, 7], page_size=4)
snapshot = dict(generations={7: 1, 2: 4, 8: 2}, layout="NHD", dtype="float16")
result = compile_kv_policy("identity", batch, **snapshot)
assert result.plan is not None
assert result.plan.rows == (((7, 1), (2, 4)), ((7, 1), (8, 2)))

# A later allocator snapshot shows that block 7 has been reused.
live = dict(snapshot, generations={7: 2, 2: 4, 8: 2})
bound = result.plan.bind(batch, **live)
assert bound.plan is None and bound.fallback_reason
```

At launch, bind against **fresh** metadata from the same pool while the engine
protects the snapshot from mutation. Keep the original engine path whenever
either call returns no plan. Binding cannot pin pages or verify the origin
of the supplied generations. Only read-only NHD and HND with float16,
bfloat16 or float32 are supported. The API does not modify engine hooks,
perform cache writes, or authorize reclamation.

Run `python -m pytest -q tests/python/test_runtime_fusion_s4_kv.py -k kv_policy`.
The [CPU regression](tests/python/test_runtime_fusion_s4_kv.py) uses a seeded
one-layer Transformers Llama with random weights. It reads a non-contiguous
page order via the plan and compares logits and greedy tokens against a
contiguous cache over four decode steps. Native engine dispatch, GPU parity
and end-to-end overhead remain separate checks.

### P4 CPU KV quantization

The `int8` and `int4` policies attach a symmetric quantization specification to
the read-only [KV state plan](python/yirage/serving/plan.py). Each token and
head gets independent FP32 scales for K and V. For a nonzero vector, divide
its maximum absolute value by 127 or 7 and round scaled values to nearest.
Zero vectors use scale one. INT4 packs even channels into the low nibble and
odd channels into the high nibble in two's complement. An odd final width
gets a zero high nibble.

```python
import torch
from yirage.serving import block_tables_to_paged_kv, compile_kv_policy

batch = block_tables_to_paged_kv([[7]], [16])
opts = dict(generations={7: 1}, layout="NHD", dtype="float16")
rng = torch.Generator().manual_seed(17)
pair = tuple(torch.randn(16, 8, 128, generator=rng).half() for _ in range(2))
result = compile_kv_policy("int4", batch, **opts)
assert result.plan is not None
key, value = result.plan.quantize_cpu(batch, {(7, 1): pair}, **opts)[(7, 1)]
assert key.nbytes + value.nbytes == 17408
assert key.dequantize().shape == pair[0].shape
```

Pass a mapping from physical page references to rank-three CPU tensor pairs.
Hold the engine guard through binding and encoding. The encoder rechecks the
snapshot, ignores unused tail tokens and emits detached buffers once per unique
page. Dequantization returns FP32. If compilation returns no plan or encoding
raises `ValueError`, retain the original pages. No outputs are installed in
the engine. The caller must keep the original pages until any users finish.

**CPU reference measurements** on the example above, PyTorch 2.11.0+cpu,
one thread. The original FP16 pair takes 65,536 bytes. Byte counts include
payload, nibble padding and FP32 scales. They exclude Python objects, allocator
overhead, temporary tensors and the still-resident source. RMSE covers K and V.

| Policy | Encoded bytes | Reduction | RMSE | Median encode | Median dequantize |
|---|---:|---:|---:|---:|---:|
| INT8 | 33,792 | 48.44% | 0.00635 | 253 µs | 12.8 µs |
| INT4 | 17,408 | 73.44% | 0.11546 | 342 µs | 87.0 µs |

Timings cover 100 samples after 10 warm-ups using a precompiled plan.
Encoding includes binding. Dequantization includes both tensors. These local
wall times do not predict GPU throughput or peak memory savings.

Run `python -m pytest -q tests/python/test_runtime_fusion_s4_kv.py -k 'kv_quant or llama_greedy'`.
In the [seeded Llama test](tests/python/test_runtime_fusion_s4_kv.py), all four
greedy tokens matched the contiguous baseline for each policy. Maximum relative
L2 logit errors were 0.102% (INT8) and 1.719% (INT4). This small random model
checks the conversion path only. Evaluate trained-model quality, native attention,
peak memory and conversion overhead in the deferred hardware run.

### P5 CPU KV selection

The [policy compiler](python/yirage/serving/plan.py) supports two opt-in CPU
references. Both rank independently per request and KV head, break ties by
earlier position and return selected positions in chronological order.

| Policy | Budget per head | Selection rule |
|---|---|---|
| [SnapKV](https://arxiv.org/abs/2404.14469) | Tokens including the observation window | Sum causal attention votes from the final `window` queries over preceding tokens. Apply odd-width max pooling and retain the entire window. |
| [Quest](https://arxiv.org/abs/2406.10774) | Pages including the newest page | For each channel take the larger query product with the page's minimum or maximum key, then sum over channels. This implementation always reserves the newest page. |

Pass post-position queries as one CPU tensor per request in [KV heads,
window, head width] order. Quest takes one query. For a short SnapKV prompt
pass only the available window. Inputs may use HND or NHD. The output uses
HND and includes original positions per head. Set `quant_bits=8` or `4`
to encode the private result after selection.

```python
import torch
from yirage.serving import block_tables_to_paged_kv, compile_kv_policy

batch = block_tables_to_paged_kv([[7, 2, 5]], [6], page_size=2)
opts = dict(generations={7: 1, 2: 1, 5: 1}, layout="HND", dtype="float32")
pages = {(b, 1): (torch.full((1, 2, 4), float(b)), torch.ones(1, 2, 4))
         for b in (7, 2, 5)}
result = compile_kv_policy("quest", batch, budget=2, quant_bits=8, **opts)
assert result.plan is not None
row, = result.plan.select_cpu(batch, pages, [torch.ones(1, 1, 4)], **opts)
assert row.positions.tolist() == [[0, 1, 4, 5]]
assert row.key.dequantize().shape == (1, 4, 4)
```

Keep the snapshot protected during selection and use the engine path on
rejection. The CPU reference reads all active K/V, including for Quest, and
recomputes extrema. It creates private tensors without evicting shared blocks
or changing the engine's allocation. No bandwidth or resident-memory reduction
has been measured.

**Attention check.** Run `python -m pytest -qs tests/python/test_runtime_fusion_s4_kv.py -k kv_selection`.
The [seeded stress test](tests/python/test_runtime_fusion_s4_kv.py) uses 4,096
FP32 tokens, 8 heads, width 32 and a planted distant key per head. SnapKV uses
8 noisy observation queries and a pooling width of 3. Quest uses the current
query and 16-token pages. Each result matches dense attention masked to its
selected positions. Relative L2 below compares against unmasked full attention.

| Retained tokens per head | SnapKV relative L2 | Quest relative L2 |
|---:|---:|---:|
| 256 | 37.35% | 50.65% |
| 1,024 | 15.93% | 24.83% |
| 4,096 | 0% | 0% |

Both found the maximum-score token in all eight heads at every tested budget.
That metric misses the contribution of other tokens. A separate counterexample
also shows how a loose Quest bound can miss the maximum. These synthetic cases
do not establish trained-model accuracy or a recommended production budget.

### P6 SGLang CPU page adapter

`sglang_kv_snapshot` translates SGLang 1.0 `ForwardBatch.req_pool_indices`
and `ReqToTokenPool.req_to_token` token slots into the existing paged metadata.
It accepts CPU tables, checks each active request row against a caller-supplied
request-row generation, and rejects free rows, misaligned slots and noncontiguous
pages. Only active sequence lengths are read.

Take the snapshot under the engine's request-table and allocator guard.
Supply separately maintained **physical page generations** to
`compile_kv_policy` and repeat the snapshot and generation checks under the
same guard before any later use. SGLang request-row generations do not establish
physical page generations. When evidence is missing, keep the engine path.

The CPU regression creates actual SGLang 1.0 request-pool, allocator and
forward-batch objects. A second paged metadata table uses the same physical
page IDs in vLLM-style format. The test compares plans and selected or encoded
outputs across five policies, including a shared prefix. It rejects a freed
and reused request row, a changed physical generation and a malformed page.

Run `python -m pytest -q tests/python/test_runtime_fusion_s12_sglang_e2e.py -k paged_policy`
with SGLang installed. The vLLM-style table is an independently constructed
metadata representation. This test does not execute vLLM or SGLang attention.
GPU snapshots, actual prefix-cache lifetimes and device completion remain in
the deferred hardware validation run.

### P7 asynchronous CPU migration

[CpuKvMigration](python/yirage/serving/kv_meta.py) borrows immutable rank-three
CPU tensors in NHD or HND layout. Use one controller thread and a caller-owned
thread pool. The caller supplies fresh generations and keeps engine storage
stable while registered. Each transfer preserves the logical ID, token span,
layout and dtype across physical moves.

```python
from concurrent.futures import ThreadPoolExecutor
import torch
from yirage.serving import CpuKvMigration

src, dst = ("decode", 7, 1), ("cold", 7, 1)
k, v = [torch.randn(16, 8, 128, dtype=torch.float16) for _ in range(2)]
with ThreadPoolExecutor(max_workers=2) as workers:
    pages = CpuKvMigration(workers)
    pages.register(src, k, v, layout="NHD", logical_id="prefix", start=16)
    plan = pages.submit(src, dst)
    pages.complete(dst)
    with pages.read(dst) as (key, value):
        assert torch.equal(key, k) and torch.equal(value, v)
    pages.reclaim(src)
    pages.reclaim(dst)
    pages.finish()
```

`submit` verifies a P2 copy plan, pins the source and reserves the destination.
Workers clone K and V. Only `complete` publishes both after worker success.
The CPU controller settles both fences together. The lifetime checker accepts
either order independently. `cancel` drains running work and discards the result.
Retry with a higher destination generation. Keep all borrowed tensors immutable
and reads inside the context. Track shared owners with `retain` and `release`.
Reclaim explicitly after owners, reads and copies drain. The caller controls
engine page tables and physical allocation.

Run `python -m pytest tests/python/test_runtime_fusion_s4_kv.py -k kv_migration`.
For CPU contention measurements, time submission through completion of one and
four copies per batch with two workers. Check both tensors and reclaim outside
the timer. Device timelines, engine handoff and serving impact remain open.

### P8 feedback-driven CPU search

[search_kv_cpu](python/yirage/serving/plan.py) recommends a policy for offline
evaluation. Provide immutable, independently collected calibration and held-out
snapshots. Repeated case names and shared CPU storage are rejected. Callers must
also exclude duplicate prompts and cloned samples across splits.

For each case the compiler verifies identity and candidate plans and binds them
to live generation metadata. PyTorch compares FP32 decode attention with the
original and restored K/V tensors, using one query per head per row. A candidate
must save active bytes in every case and respect the relative L2 limit in every
row. A zero reference requires an exact match. Count shared pages once per
snapshot, including scales and odd-width padding. Rank INT8 and INT4 by total
encoded bytes, then worst error. Recheck only the winner on the held-out split.
A failed recheck returns identity without tuning on the held-out data. Reported
byte counts and error describe that winner even when the quality gate vetoes it.

```python
import torch
from yirage.serving import KvSearchCase, block_tables_to_paged_kv, search_kv_cpu


def snapshot(seed, length):
    rng = torch.Generator().manual_seed(seed)
    blocks = list(range(length // 16))
    batch = block_tables_to_paged_kv([blocks], [length], page_size=16)
    pages = {
        (i, 1): tuple(torch.randn(16, 4, 64, generator=rng).half() for _ in range(2))
        for i in blocks
    }
    query = torch.randn(4, 1, 64, generator=rng)
    return KvSearchCase(batch, pages, (query,), {i: 1 for i in blocks}, "NHD", "float16")


result = search_kv_cpu(
    {"short": snapshot(11, 512), "medium": snapshot(12, 1024)},
    {"long": snapshot(13, 4096), "longer": snapshot(14, 8192)},
    max_relative_l2=0.03,
)
print(result)
```

With PyTorch 2.11 CPU and one intra-op thread, this seeded example selected
INT8. Across the two held-out cases the active payload fell from 12,582,912 to
6,684,672 bytes with worst relative L2 of 0.00884. These random inputs exercise
the search contract. They cannot establish model accuracy, engine residency,
throughput or latency. No engine state changes. Recompile and bind against a
fresh snapshot before use. Keep the engine baseline on fallback.

Run `python -m pytest -qs tests/python/test_runtime_fusion_s4_kv.py -k kv_search`.

### Delivery plan and acceptance criteria

P0, P1-A/B and P2–P8 have CPU tests. Advance each stage with a reproducible
test or measurement linked to the revision under review.

| Stage | Deliverable | Evidence required to advance |
|---|---|---|
| P0 | Offline lifetime checker | Reject stale callbacks, premature reuse and incomplete transfers. Accept both legal completion orders. |
| P1 | Read-only vLLM capture | Reconcile shared prefixes, cancellation, overlapping reads and block reuse with the allocator. Explicitly flag missing events. |
| P2 | KV state IR | Represent logical ranges, physical generations, layout, precision, owners and completion dependencies. Reject unsafe plans before launch. |
| P3 | Policy compiler | Lower an identity policy first. Match baseline tokens under deterministic decoding and demonstrate fallback for unsupported capabilities. |
| P4 | Quantized pages | Evaluate INT8 before INT4 on fresh pages. Measure quality, storage including scales, and conversion cost. |
| P5 | Selection and eviction | Evaluate SnapKV and Quest separately on long contexts. Check retrieval quality and shared-prefix isolation. |
| P6 | SGLang adapter | Run the same policy through both engines without editing upstream source. Compare each engine with its own baseline. |
| P7 | Asynchronous migration | Extend page identity to multiple pools. Verify device timelines, safe reclamation and transfer overhead under contention. |
| P8 | Feedback-driven search | Rank only verified plans. Recheck winners on held-out workloads and retain a baseline fallback. |

### P1 allocator experiment

Use the CPU wheel pinned in [the setup script](scripts/setup_serving_vllm_cpu.sh).
Run the [allocator and scheduler regressions](tests/python/test_runtime_fusion_s13_vllm_paged_e2e.py)
from a source checkout with the serving dependencies installed.

```bash
YIRAGE_BACKEND=cpu PYTHONPATH=python:tests/python python -m pytest -q tests/python/test_runtime_fusion_s13_vllm_paged_e2e.py -k 'allocator_trace or scheduler_trace'
```

The P1-A test passes `VllmAllocatorTrace` as the metrics collector of a dedicated
`KVCacheManager` with one full-attention group. It takes an explicit checkpoint
with every active request ID after each mutation because freeing a request has
no collector callback. Use a fresh capture per pool. The collector derives
generations from allocation callbacks and checks request tables against physical
reference counts and the prefix index. It never changes the allocation policy.

Two requests share a 16-token prefix. Marking one aborted and freeing both drops
the shared page's reference count from two to one to zero. The prefix remains
cached until a 48-token request needs all three usable blocks. The test checks
eviction, generation advance, stale reads and rejection of incomplete snapshots.

### P1-B scheduler cancellation

The scheduler regression constructs a synchronous vLLM 0.26.0 `Scheduler` with
local model metadata and no weights. Attach `VllmAllocatorTrace` before admission
to a dedicated scheduler with an unused pool and no existing metrics collector.
Call `checkpoint_scheduler` after every `schedule()` and `finish_requests()`.
The observer reads the scheduler's request table and uses the block pool's
metrics slot for the scheduler lifetime. It does not change scheduling decisions.

- Two requests share a prefix within one step. A third waits. Aborting the
  waiting request or repeating an abort must leave ownership unchanged.
  Aborting a running request must preserve the other request's reference.
  After both leave, allocation pressure forces reuse under a new generation.
- A negative test skips a checkpoint and cancels one of three owners. Two
  references remain, but the initial allocation and two touches require three.
  The observer rejects the incomplete snapshot and refuses replay.

The collector cannot reconstruct every omitted transition. These tests stop at
scheduler and allocator state. They never launch attention and always report
`device_completion_observed = False`.

### Deferred hardware validation

Run the following checks together on the target GPU once the execution path
can emit launch tickets and completion events. Keep the original engine path
when evidence is missing.

| Check | Evidence to retain |
|---|---|
| P1-C cancellation during overlapping reads | Correlate scheduler IDs, block generations, device streams and completion events. Verify no reuse before the final read. |
| CUDA MatMul and collective fingerprints | Check shared and rank-local weights for AllGather and SUM ReduceScatter along M. Compare all ranks and batches against CPU, including partial thread blocks. Measure native fusion separately. |
| CUDA P2P exchange fingerprints | Compare a cycle, its inverse and a swap with a fixed point against CPU. Include an input of 13,861 elements per rank and a partial last thread block. |
| CUDA collective fingerprints | Compare all logical ranks with CPU for first, middle and last axes, nonzero roots, modular wrap and partial blocks. Record peak allocation separately from multi-GPU transport benchmarks. |
| CUDA Conv2d fingerprints | Compare every residue with the CPU result for dense, grouped and depthwise filters. Cover unequal strides, dilation, padding and partial final blocks. |
| CUDA tensor fingerprints | Compare every fingerprint element against the host graph for uneven splits, reversed concatenation, chunks and transpose. Include non-leading axes and multi-block launches. |
| P8 policy recheck | Freeze the policy before replay on independent real prompts. Compare quality, peak memory, throughput and tail latency with the engine baseline. |
| P7 migration under contention | Trace real source and destination pools, compare concurrent transfers with a no-migration baseline, and report transfer latency, serving tails and output parity. |
| Copy and reuse ordering | Collect destination visibility and last source access independently. Include a stale callback after reuse. |
| P6 integration | Validate SGLang and vLLM native execution, allocator generation snapshots and concurrent prefix lifetimes. |
| P5 selection | Sweep budgets on trained long-context workloads. Measure retrieval accuracy, output drift, shared-prefix isolation, peak memory and latency with and without quantization. |
| P4 quantization | Compare INT8 and packed INT4 to FP16 on a trained model. Measure quality, conversion time, peak pool memory and attention latency. |
| Native parity and performance | Record actual kernel dispatch, output parity and paired samples using the [evaluation protocol](#kv-serving-evaluation). |

Record the tested commit, engine and driver versions, GPU model and raw traces.
Existing [vLLM](python/yirage/serving/vllm_plugin.py) and
[SGLang](python/yirage/serving/sglang_plugin.py) MLP hooks do not supply KV fences.

### Research references

- [KVCC](https://arxiv.org/abs/2612.16243) motivates separating a policy from engine-specific lowering. [TimelyRT](https://arxiv.org/abs/2612.14413) motivates distinguishing value readiness from the end of an asynchronous access.
- [BiTonic](https://arxiv.org/abs/2612.13790) informs hardware-specific low-precision kernels. [UnifiedKV](https://arxiv.org/abs/2612.15197) motivates studying residency across prefill and decode pools.
- [FleetRSI](https://arxiv.org/abs/2612.16214) motivates separating candidate search from measurement on the target system.
- [Async Attention](https://arxiv.org/abs/2612.13771), [HiDraft](https://arxiv.org/abs/2612.14420) and [WM4VLA](https://arxiv.org/abs/2612.17132) suggest longer-term experiments in attention scheduling, draft context and execution-time prediction. These are outside the initial KV contract.

---

## ✨ Key Features

### 🚀 12 Backend Targets (Core + Experimental)

| Backend | Hardware | Key Features | Architecture |
|---------|----------|--------------|--------------|
| **CUDA** | NVIDIA GPU | Tensor Core, 32-thread Warp, cuBLAS | SM, Shared Memory |
| **ROCm** | AMD GPU | Matrix Core, 64-thread Wavefront, rocBLAS | GCN/CDNA, LDS |
| **CPU** | x86/ARM | AVX512/NEON SIMD, Cache Blocking, OpenMP | Multi-core, L1/L2/L3 |
| **MPS** | Apple Silicon | Metal, Threadgroup, Unified Memory | M1/M2/M3/M4 |
| **Ascend** | Huawei NPU | Cube Unit 16×16, AI Core, L1 Buffer | Ascend 910/310 |
| **MACA** | MetaX GPU | 64-thread Warp, CUDA-compat, Tensor Core | C500 Series |
| **TPU** | Google Cloud | MXU 128×128, BF16 Native, PJRT | TPU v2/v3/v4/v5 |
| **XPU** | Intel GPU | XMX 8×8, SYCL/oneAPI, SLM | Arc/Max/Gaudi |
| **FPGA** | Intel/Xilinx | DSP Blocks, Pipeline, BRAM/HBM | OpenCL Kernel |
| **Triton** | Compiler | Auto-tuning, Tile Fusion, MMA | PTX/HSACO |
| **NKI** | AWS Neuron | Tensor Engine 128×128, SBUF 24MB | Trainium/Inferentia |
| **MLIR** | Multi-target | JIT, Linalg, Pass Pipeline | LLVM/NVVM/SPIRV |

### 🔧 Hardware Architecture Differences

```
┌────────────────────────────────────────────────────────────────────────────────────┐
│                        Hardware Architecture Comparison                            │
├────────────┬─────────────────┬─────────────────┬───────────────────────────────────┤
│ Backend    │ Thread Model    │ Matrix Unit     │ Memory Hierarchy                  │
├────────────┼─────────────────┼─────────────────┼───────────────────────────────────┤
│ CUDA       │ 32-thread Warp  │ Tensor Core     │ Registers → Shared → L2 → HBM     │
│ ROCm       │ 64-thread Wave  │ Matrix Core     │ VGPR → LDS → L2 → HBM             │
│ MPS        │ SIMD Group      │ Apple GPU       │ Threadgroup → Device → Unified    │
│ Ascend     │ AI Core         │ Cube 16×16      │ L0 → L1 → L2 → HBM                │
│ MACA       │ 64-thread Warp  │ Tensor Core     │ Shared → L2 → HBM                 │
│ TPU        │ MXU Systolic    │ MXU 128×128     │ VMEM → HBM                        │
│ XPU        │ Xe Subgroup     │ XMX 8×8         │ SLM → L3 → HBM                    │
│ FPGA       │ Pipeline        │ DSP Block       │ BRAM/URAM → DDR/HBM               │
└────────────┴─────────────────┴─────────────────┴───────────────────────────────────┘
```

### 🎯 Hardware-Aware Kernel Optimizers

- **60+ Optimization Methods** across all 12 backends
- **Automatic Configuration** based on hardware capabilities
- **Performance Modeling** for each backend
- **Code Generation** for Triton/NKI/MLIR

#### Example: CUDA Optimizer
```python
from yirage.backends.cuda.config import CUDAArch, get_cuda_search_config

config = get_cuda_search_config(CUDAArch.AMPERE)
print(config["arch"], config["warp_size"], config["has_tensor_cores"])
# Auto-configured: Tensor Core, warps, shared memory, search space
```

#### Example: MPS Optimizer (Apple Silicon)
```python
from yirage.backends.mps.config import AppleChipFamily, get_mps_search_config

config = get_mps_search_config(AppleChipFamily.M3_MAX)
print(config["chip_family"], config["gpu_cores"], config["max_threads_per_threadgroup"])
# Auto-configures: M-series family, GPU cores, threadgroup size
```

#### Example: Ascend Optimizer (Huawei NPU)
```python
import yirage as yr

# Create and optimize for Ascend NPU
graph = yr.new_kernel_graph()
X = graph.new_input(dims=(8, 4096), dtype=yr.float16)
W = graph.new_input(dims=(4096, 4096), dtype=yr.float16)
O = graph.matmul(X, W)
graph.mark_output(O)

# Optimize using Ascend backend (via BiSheng + Triton)
optimized = graph.superoptimize(backend='ascend')
# Auto-configures: AI Core blocks, Cube unit tiles, L1 buffer
```

#### Example: MACA Optimizer (MetaX GPU)
```python
import yirage as yr

# Create and optimize for MetaX MACA GPU
graph = yr.new_kernel_graph()
X = graph.new_input(dims=(8, 4096), dtype=yr.float16)
W = graph.new_input(dims=(4096, 4096), dtype=yr.float16)
O = graph.matmul(X, W)
graph.mark_output(O)

# Optimize using MACA backend (64-thread warps!)
optimized = graph.superoptimize(backend='maca')
# Auto-configures: 64-thread warps, tile sizes, shared memory

# Environment: export MACA_HOME=/opt/maca
```

#### Example: ROCm Optimizer (AMD GPU) 🆕
```python
import yirage as yr

# Create and optimize for AMD GPU
graph = yr.new_kernel_graph()
X = graph.new_input(dims=(8, 4096), dtype=yr.float16)
W = graph.new_input(dims=(4096, 4096), dtype=yr.float16)
O = graph.matmul(X, W)
graph.mark_output(O)

# Optimize using ROCm backend
optimized = graph.superoptimize(backend='rocm')
# Auto-configures: 64-thread wavefronts, LDS, Matrix Cores (MI200/MI300)

# Environment: export ROCM_PATH=/opt/rocm
```

#### Example: TPU Optimizer (Google Cloud) 🆕
```python
import yirage as yr

# Create and optimize for Google TPU
graph = yr.new_kernel_graph()
X = graph.new_input(dims=(8, 4096), dtype=yr.bfloat16)
W = graph.new_input(dims=(4096, 4096), dtype=yr.bfloat16)
O = graph.matmul(X, W)
graph.mark_output(O)

# Optimize using TPU backend
optimized = graph.superoptimize(backend='tpu')
# Auto-configures: 128x128 MXU, BF16 native, VMEM tiling
```

#### Example: MLIR JIT Compiler 🆕
```python
from yirage.pk import MLIRPKBackend
from yirage.threadblock.mlir_ops import MLIRCodeGenerator, MLIRTileConfig

# Generate MLIR for MatMul
config = MLIRTileConfig(tile_sizes=[32, 32, 32], vectorize=True)
mlir_code = MLIRCodeGenerator.generate_matmul(1024, 1024, 1024, 
                                               dtype=yr.float16, config=config)

# JIT compile and execute
backend = MLIRPKBackend(target=MLIRPKBackend.JIT_TARGET_CPU)
backend.initialize()
backend.jit_compile(mlir_code)
backend.execute("matmul", [A_ptr, B_ptr, C_ptr], 3)
```

### 🔍 Backend-Specific Search Strategies

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                              Search & Optimization Flow                              │
├──────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  ┌──────────────┐     ┌──────────────────────────────────────────────────────────┐   │
│  │ Kernel Graph │────▶│                  Search Engine                           │   │
│  └──────────────┘     │  ┌────────────────┐  ┌───────────────┐  ┌─────────────┐  │   │
│                       │  │ Candidate Gen  │──│ Fingerprint   │──│ Performance │  │   │
│                       │  │ (µGraph Space) │  │ Verification  │  │  Profiler   │  │   │
│                       │  └────────────────┘  └───────────────┘  └─────────────┘  │   │
│                       └─────────────────────────────┬────────────────────────────┘   │
│                                                     │                                │
│  ┌──────────────────────────────────────────────────▼───────────────────────────┐    │
│  │                       Backend-Specific Strategies                            │    │
│  ├────────────┬────────────┬────────────┬────────────┬────────────┬─────────────┤    │
│  │   CUDA     │   ROCm     │   MPS      │  Ascend    │   MACA     │    TPU      │    │
│  │ TensorCore │ MatrixCore │ ThreadGrp  │  CubeUnit  │  64-Warp   │    MXU      │    │
│  │  32-Warp   │  64-Wave   │   SIMD     │  AI Core   │ TensorCore │  128×128    │    │
│  ├────────────┼────────────┼────────────┼────────────┼────────────┼─────────────┤    │
│  │    XPU     │   FPGA     │  Triton    │    NKI     │   MLIR     │    CPU      │    │
│  │    XMX     │  Pipeline  │ AutoTune   │ TensorEng  │ LinalgOpt  │  SIMD/OMP   │    │
│  │   SYCL     │    DSP     │ TileFuse   │   SBUF     │ JIT/AOT    │ CacheBlock  │    │
│  └────────────┴────────────┴────────────┴────────────┴────────────┴─────────────┘    │
│                                       │                                              │
│                         ┌─────────────▼─────────────┐                                │
│                         │    Optimized Kernel       │                                │
│                         │  (Best Configuration)     │                                │
│                         └───────────────────────────┘                                │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

- **12 Independent Search Strategies** with hardware-specific optimization
- **20+ Candidate Generation Dimensions**
- **15 Performance Evaluation Metrics**
- Auto-tuning and performance modeling
- Code generation for compiler backends (Triton, NKI, MLIR)

---

## 🔌 Hardware Device Management (New!)

YiRage provides a **unified hardware registry** that allows new chip architectures to be registered at runtime — no code changes required. This is the highest level of hardware adaptation: any new chip can be plugged into the system by describing its architecture once.

### Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                     Hardware Device Management                           │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌─────────────────────┐     ┌──────────────────────────────────────┐    │
│  │  HardwareRegistry   │     │  ChipArchitecture Dataclass          │    │
│  │  (Thread-safe       │────▶│  ┌──────────┐ ┌───────────┐          │    │
│  │   Singleton)        │     │  │MemorySpec│ │ComputeSpec│          │    │
│  │                     │     │  └──────────┘ └───────────┘          │    │
│  │  • register()       │     │  ┌────────────┐ ┌────────┐           │    │
│  │  • get()            │     │  │FeatureFlags│ │Metadata│           │    │
│  │  • list_by_vendor() │     │  └────────────┘ └────────┘           │    │
│  │  • list_by_backend()│     └──────────────────────────────────────┘    │
│  │  • import_json()    │                                                 │
│  │  • export_json()    │     ┌──────────────────────────────────────┐    │
│  │  • on_register()    │     │  Built-in: 20+ Chips Pre-registered  │    │
│  └─────────────────────┘     │  NVIDIA V100→B200 │ AMD MI250X/MI300X│    │
│                              │  Ascend 910/910B  │ MetaX C500       │    │
│  ┌─────────────────────┐     │  Apple M2–M4      │ Google TPU v4/v5e│    │
│  │  Auto-Detection     │     │  Intel PVC │ Xilinx Alveo │ AWS Trn2 │    │ 
│  │  nvidia-smi/rocm-smi│     └──────────────────────────────────────┘    │
│  │  npu-smi/mx-smi/MPS │                                                 │
│  └─────────────────────┘                                                 │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

### 20+ Built-in Chip Architectures

| Vendor | Chips | Backend | Category |
|--------|-------|---------|----------|
| **NVIDIA** | V100, T4, A100, RTX 3090, RTX 4090, H100, B200 | `cuda` | GPU |
| **AMD** | MI250X, MI300X | `rocm` | GPU |
| **Intel** | Data Center GPU Max 1550 (PVC) | `xpu` | GPU |
| **Huawei** | Ascend 910, 910B, 310P | `ascend` | NPU |
| **MetaX** | C500, C500 Pro | `maca` | GPU |
| **Apple** | M2 Ultra, M3 Max, M4 Max | `mps` | GPU |
| **Google** | TPU v4, TPU v5e | `tpu` | TPU |
| **Xilinx** | Alveo U250 | `fpga` | FPGA |
| **AWS** | Trainium2 | `nki` | DSA |

### Quick Start — Query Built-in Chips

```python
from yirage.hardware import HardwareRegistry

reg = HardwareRegistry.instance()

# Look up a chip
h100 = reg.get("nvidia_h100")
print(h100.summary())
# NVIDIA H100 SXM5 | 132 CUs | 80GB HBM3 | 989 TFLOPS FP16

# List chips by vendor / backend / category
nvidia_chips = reg.list_by_vendor("nvidia")   # 7 chips
cuda_chips   = reg.list_by_backend("cuda")    # all CUDA-mapped chips
gpu_chips    = reg.list_by_category("gpu")    # all GPUs across vendors
```

### Register a New Chip at Runtime

```python
from yirage.hardware import (
    HardwareRegistry, ChipArchitecture,
    ChipVendor, ChipCategory,
    ComputeSpec, MemorySpec, MemoryType, FeatureFlags,
)

reg = HardwareRegistry.instance()

# Define the new chip
new_chip = ChipArchitecture(
    chip_id="myvendor_x1",
    chip_name="MyVendor X1 Accelerator",
    vendor=ChipVendor.OTHER,
    category=ChipCategory.DSA,
    arch_name="X1",
    arch_code="x1_v1",
    backend="cuda",                          # maps to YiRage backend
    memory=MemorySpec(
        capacity_gb=128,
        bandwidth_gbps=6000,
        memory_type=MemoryType.HBM3E,
    ),
    compute=ComputeSpec(
        warp_size=32,
        num_compute_units=256,
        peak_tflops_fp16=2000,
    ),
    features=FeatureFlags(
        tensor_cores=True,
        fp8=True,
        bf16=True,
    ),
)

reg.register(new_chip)
print(f"Registry now has {reg.size} chips")
```

### Bulk Import / Export (JSON)

```python
# Export entire registry to a file
reg.export_json("/path/to/chips.json")

# Import chips from a JSON file (e.g. from a partner's chip catalog)
count = reg.import_json("/path/to/new_chips.json")
print(f"Imported {count} new chips")
```

### Auto-detect Current Hardware

```python
from yirage.hardware import detect_current_chip

chip = detect_current_chip()
if chip:
    print(f"Detected: {chip.summary()}")
    print(f"Backend:  {chip.backend}")
    print(f"Memory:   {chip.memory.capacity_gb} GB {chip.memory.memory_type.value}")
    print(f"FP16:     {chip.compute.peak_tflops_fp16} TFLOPS")
```

### React to New Registrations (Callback)

```python
from yirage.hardware import ChipArchitecture, HardwareRegistry

reg = HardwareRegistry.instance()

def on_new_chip(chip):
    print(f"🆕 New chip registered: {chip.chip_name} ({chip.chip_id})")

another_chip = ChipArchitecture(
    chip_id="callback_demo",
    chip_name="Callback Demo",
    backend="cpu",
)

reg.on_register(on_new_chip)
reg.register(another_chip, overwrite=True)   # triggers callback
```

### Module Structure

```
python/yirage/hardware/
├── __init__.py          # Public API — auto-populates built-in chips on import
├── chip_arch.py         # ChipArchitecture, MemorySpec, ComputeSpec, FeatureFlags
├── registry.py          # HardwareRegistry (thread-safe singleton)
├── builtin_chips.py     # 20+ pre-registered chip definitions
└── detector.py          # Runtime auto-detection (nvidia-smi, npu-smi, etc.)
```

---

## 📊 Performance

### KV serving evaluation

**Proposed targets, pending measurement.** Start on one A800 80 GB with an
unmodified engine baseline. Compare the baseline, the identity path and one
optimization at a time. Use the same model revision, engine build, sampling
settings, prefix hit rate, request arrivals and token lengths. Alternate run
order after warm-up and restore equivalent cache contents before each trial.

| Metric | Proposed target relative to baseline |
|---|---|
| Identity path overhead | At most 2% increase in median time per output token (TPOT) |
| INT8 / INT4 KV footprint | At least 40% / 65% fewer bytes for the same retained tokens, including scales and metadata |
| Long-context throughput | At least 1.3× generated tokens per second at matched load |
| Tail latency | At least 15% lower p95 TPOT at matched load |

Record commit, device, driver, model, engine version, batch concurrency, input
and output lengths, warm-up, repeat count and raw paired samples. Report
time to first token, TPOT, throughput, peak device memory and quality together.
Separate live KV bytes from preallocated pool capacity. Define the quality
tolerance before running lossy policies and report regressions alongside wins.
CPU contract tests, native engine execution and GPU speedups require separate
evidence. The M3 results below concern other workloads.

### M3 Mac Benchmarks

| Benchmark | MPS (ms) | CPU (ms) |
|-----------|----------|----------|
| gated_mlp | 0.677 | 1.268 |
| rms_norm | 0.463 | 0.115 |
| lora | 0.637 | 0.590 |
| gqa | 0.554 | - |
| norm_transformer | 1.195 | - |

*All benchmarks support CUDA, MPS, and CPU backends*

---

## 🤖 RL-Guided Kernel Search

YiRage now supports **RL-guided kernel search** using Ray/RLlib, enabling intelligent exploration of the kernel configuration space.

### Hierarchical Closed-Loop Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                  RL-YiRage Hierarchical Closed Loop                 │
│                                                                     │
│  Level 1: Config Policy                                             │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ HardwareConfig (grid_dim, block_dim, forloop) ────────────┐ │    │
│  └─────────────────────────────────────────────────────────┐ │ │    │
│                                                            │ │ │    │
│  Level 2: Graph Policy (constrained by Level 1)            │ │ │    │
│  ┌─────────────────────────────────────────────────────┐   │ │ │    │
│  │ µGraph actions ─▶ C++ Search ─▶ GPU Verify ─▶ reward│◀──┘ │ │    │
│  └─────────────────────────────────────────────────────┘     │ │    │
│         ▲                                                    │ │    │
│         └──── µGraph features (from C++) ◀───────────────────┘ │    │
│                                                                │    │
│                      policy update (RLlib)  ◀──────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
```

### Quick Start

```bash
# Run integration tests (no GPU required)
python scripts/test_rl_integration.py

# Test locally (no GPU required)
python scripts/train_rl_kernel_search.py --mode local --test-episodes 10

# Train with Ray/RLlib (requires GPU for verification)
python scripts/train_rl_kernel_search.py --mode train \
    --algorithm PPO \
    --num-workers 8 \
    --max-iterations 1000

# Search with trained policy
python scripts/train_rl_kernel_search.py --mode search \
    --checkpoint /path/to/checkpoint \
    --target-graph examples/matmul.json
```

### Python API

```python
from yirage.rl import YiRageSearchEnv, EnvConfig, train_rl_search

# Create environment
env_config = EnvConfig(
    target_graph_json=target_graph,
    backend="cuda",
    num_gpus=4,
)

# Option 1: Use as Gymnasium environment
env = YiRageSearchEnv(vars(env_config))
obs, info = env.reset()
action = env.action_space.sample()
obs, reward, done, truncated, info = env.step(action)

# Option 2: Train with RLlib
from yirage.rl import TrainingConfig

config = TrainingConfig(
    algorithm="PPO",
    num_workers=8,
    max_iterations=500,
)
results = train_rl_search(config)
```

### Hierarchical Search

```python
from yirage.rl.search import (
    HardwareConfig, SearchSpaceConstraints,
    ConstrainedGraphActionSpace, HierarchicalSearchEnv
)

# Level 1: Configure hardware parameters
config = HardwareConfig(
    grid_dim_x=4, grid_dim_y=2, grid_dim_z=1,
    block_dim_x=128, block_dim_y=1, block_dim_z=1,
    forloop_range=16,
    shared_memory_size=49152
)

# Level 2: Get constraints for graph search
constraints = SearchSpaceConstraints(config)
print(f"Valid imaps: {len(constraints.valid_imaps)}")
print(f"Max operators: {constraints.max_operators}")

# Create constrained graph action space
graph_space = ConstrainedGraphActionSpace(constraints)
```

### µGraph Feature Extraction

```python
from yirage.rl.features import MuGraphFeature, FeatureProcessor

# Features extracted from C++ layer (or simulated JSON)
features = MuGraphFeature.from_json(features_json)
print(f"Operators: {len(features.operators)}")
print(f"Graph depth: {features.graph_depth}")

# Process for neural network input
processor = FeatureProcessor()
processed = processor.process(features)
# node_features: (num_nodes, 16)
# edge_index: (2, num_edges)
# global_features: (48,)
```

### Key Features

- **Hierarchical Search**: Level 1 (config) constrains Level 2 (µGraph)
- **Complete Closed Loop**: RL decisions → C++ search → GPU verification → reward
- **AccelForge Pre-screening**: virtual-hardware latency/energy/area/power modeling before physical profiling
- **µGraph Feature Extraction**: Rich features from C++ layer for RL model input
- **Multi-objective Reward**: Balances validity, performance, efficiency, exploration
- **Ray Integration**: Distributed CPU workers + GPU verification
- **Action Masking**: Prevents invalid actions based on search state
- **Model Persistence**: Save/load trained policies, export to ONNX

### Hardware-Aware Training

```python
from yirage.rl.hardware import detect_hardware, get_optimal_config
from yirage.rl.training import GRPOConfig, GRPOTrainer

# Auto-detect hardware
hardware = detect_hardware()
print(f"Detected: {hardware.backend} - {hardware.device_name}")
print(f"Peak FP16: {hardware.peak_tflops_fp16} TFLOPS")

# Get optimal config for workload
config = get_optimal_config(hardware, workload)

# Train with GRPO (supports LoRA fine-tuning)
grpo_config = GRPOConfig(
    group_size=8,
    learning_rate=1e-4,
    use_lora=True,
    lora_rank=16,
)
```

### AccelForge Hardware Co-design

YiRage can use [AccelForge](https://github.com/Accelergy-Project/accelforge)
as a virtual hardware oracle for accelerator design-space exploration and
kernel candidate pre-screening:

```bash
pip install "yirage[accelforge]"
```

See [YiRage × AccelForge Quick Start](docs/accelforge_quick_start.md) for
availability diagnostics, µGraph workload conversion, multi-objective metrics,
pre-screening, and Pareto-front examples.

### LLM Fine-tuning with TRL

```python
from yirage.rl.training import FineTuningConfig, MuGraphPolicyTrainer

# Configure fine-tuning with TRL
config = FineTuningConfig(
    strategy="dpo",  # sft, dpo, grpo, ppo
    model_name_or_path="meta-llama/Llama-2-7b-hf",
    use_lora=True,
    use_4bit=True,  # QLoRA
    lora_r=16,
)

# Train policy model
trainer = MuGraphPolicyTrainer(config)
trainer.train(train_data)

# Generate optimal configs
configs = trainer.generate_config(target_graph, hardware)
```

### Universal Compute Optimization 

Optimize **any compute task** on **any hardware** at **any cluster scale** with a single function call:

```python
from yirage.rl.cluster import optimize_any_task

# Optimize with one line
result = optimize_any_task(
    {"type": "attention", "batch": 32, "seq_len": 2048, "num_heads": 32},
    cluster_spec={"type": "multi_node", "num_nodes": 4, "gpus_per_node": 8}
)

print(f"Strategy: {result.result.parallelism_strategy}")  # e.g., "tensor_parallel_8"
print(f"Latency: {result.result.estimated_latency_ms:.2f} ms")
print(f"Throughput: {result.result.estimated_throughput_tps:.1f} samples/sec")

# Get kernel configs for YiRage search
for op_id, config in result.kernel_configs.items():
    print(f"{op_id}: {config}")
```

**Device Registry (25+ Pre-defined Devices)**:

```python
from yirage.rl.cluster import (
    ClusterTopology, DeviceRegistry, get_device_spec, register_custom_device
)

# Create heterogeneous cluster from registry
cluster = ClusterTopology.create_from_registry([
    "H100_SXM:4",      # 4x NVIDIA H100
    "MI300X:2",        # 2x AMD MI300X
    "TPUv4:2",         # 2x Google TPU v4
    "Ascend910B:2",    # 2x Huawei Ascend
])

# Register custom hardware
register_custom_device("MyAccelerator", {
    "device_type": "custom",
    "compute_units": 128,
    "peak_tflops_fp16": 500.0,
    "memory_gb": 64.0,
    "memory_bandwidth_gbps": 2000.0,
})
```

**Supported Device Types**:

| Category | Devices |
|----------|---------|
| **NVIDIA GPU** | H100, A100, V100, RTX 4090, RTX 3090 |
| **AMD GPU** | MI300X, MI250X |
| **Intel** | Max 1550 (XPU) |
| **Google** | TPU v4, TPU v5e |
| **Huawei** | Ascend 910B, Ascend 910, Ascend 310 |
| **AWS** | Trainium2, Inferentia2 |
| **Apple** | M2 Ultra, M3 Max (MPS) |
| **MetaX** | C500 (MACA) |
| **CPU** | EPYC 9654, Xeon 8480 |
| **FPGA** | Alveo U280 |
| **Custom** | User-defined devices |

Key features:
- **Any Task**: MatMul, Attention, MLP, Transformer, or custom graphs
- **Any Hardware**: CPU, GPU, NPU, TPU, FPGA, or custom accelerators
- **Any Scale**: Single device to multi-node clusters
- **Simulation-based**: Accurate communication modeling without real cluster
- **µGraph Integration**: Generates search space for YiRage kernel optimization
- **Device Registry**: 25+ pre-defined devices with full specs

### Design Documents

- [RL Closed-Loop Design](docs/design/rl_yirage_closed_loop_design.md)
- [Hierarchical Search Design](docs/design/hierarchical_search_design.md)
- [Feature Extraction Design](docs/design/rl_model_feature_design.md)
- [Hardware-Aware Training Design](docs/design/hardware_aware_training_design.md)
- [Universal Optimization Design](docs/design/universal_optimization_design.md)

---

## 🔥 COMET: Compound Operations with Explicit Collectives

YiRage integrates the **COMET** framework for modeling and optimizing compound operation dataflows with explicit collective communication, based on the research paper:

> *"COMET: A Framework for Modeling Compound Operation Dataflows with Explicit Collectives"* (Negi et al.)

### Key Features

- **Compound Operations**: Fused execution of GEMM-Softmax, GEMM-LayerNorm, Self-Attention, Gated MLP
- **Explicit Collectives**: AllReduce, AllGather, ReduceScatter, Broadcast with accurate cost modeling
- **Data Staging Model**: Ramp-up/steady-state/ramp-down phases for memory hierarchy
- **Scheduling Strategies**: Sequential, Pipelined, Parallel execution modes
- **Energy & Latency Estimation**: Detailed breakdown for optimization decisions

### Compound Operations API

```python
import yirage as yr

# Create kernel graph
graph = yr.new_kernel_graph()

# GEMM-Softmax fusion (reduces DRAM traffic by keeping intermediate on-chip)
A = graph.new_input(dims=(1024, 512), dtype=yr.float16)
B = graph.new_input(dims=(512, 1024), dtype=yr.float16)
result = graph.gemm_softmax(A, B, dim=-1)

# GEMM-LayerNorm fusion
result_ln = graph.gemm_layernorm(A, B, normalized_shape=(1024,))

# Self-Attention (FlashAttention-style fusion)
Q = graph.new_input(dims=(8, 1024, 64), dtype=yr.float16)  # [H, S, D]
K = graph.new_input(dims=(8, 64, 1024), dtype=yr.float16)  # [H, D, S] (transposed)
V = graph.new_input(dims=(8, 1024, 64), dtype=yr.float16)  # [H, S, D]
attn_out = graph.self_attention(Q, K, V)

# Gated MLP (LLM-style with SiLU activation)
X = graph.new_input(dims=(8, 1024, 4096), dtype=yr.float16)
W_gate = graph.new_input(dims=(4096, 11008), dtype=yr.float16)
W_up = graph.new_input(dims=(4096, 11008), dtype=yr.float16)
W_down = graph.new_input(dims=(11008, 4096), dtype=yr.float16)
mlp_out = graph.gated_mlp(X, W_gate, W_up, W_down, activation="silu")

# RMSNorm + Linear (common in attention QKV projection)
norm_out = graph.rms_norm_linear(X, W_gate, normalized_shape=(4096,))

graph.mark_output(result)
optimized = graph.superoptimize(backend="cuda")
```

### COMET Cost Model

```python
from yirage.rl.cluster.simulator import (
    COMETCostModel, COMETHardwareConfig,
    SchedulingStrategy, MemoryLevel, CommunicationType
)

# Create cost model with hardware config
hw_config = COMETHardwareConfig(
    dram_bandwidth_gbps=900.0,      # HBM2e
    global_buffer_bandwidth_gbps=3000.0,  # On-chip L2
    num_compute_units=108,          # SMs on A100
    peak_tflops_fp16=312.0,
)
cost_model = COMETCostModel(hw_config=hw_config)

# Estimate compound operation latency and energy
latency, energy = cost_model.estimate_compound_operation(
    op_name="gemm_softmax",
    input_shapes=[(2048, 1024), (1024, 2048)],
    dtype_bytes=2,  # FP16
    num_devices=4,
    strategy=SchedulingStrategy.PIPELINED,
)

print(f"Total latency: {latency.total_latency_ms:.3f} ms")
print(f"  - Compute: {latency.compute_latency_ms:.3f} ms")
print(f"  - Memory: {latency.total_memory_latency_ms:.3f} ms")
print(f"  - Collective: {latency.collective_latency_ms:.3f} ms")
print(f"Total energy: {energy.total_energy_mj:.3f} mJ")

# Compare distributed variants (local vs distributed execution)
results = cost_model.compare_distributed_variants(
    op_name="gemm_softmax",
    input_shapes=[(4096, 2048), (2048, 4096)],
    num_devices=8,
)
print(f"Speedup with distribution: {results['speedup']:.2f}x")
```

### Collective Communication Cost Model

```python
from yirage.rl.cluster.simulator import CommunicationModel, CommunicationType

comm_model = CommunicationModel()

# Ring AllReduce latency (Eq. 3-4 from COMET paper)
latency_ms = comm_model.all_reduce_time_ms(
    size_bytes=100 * 1024 * 1024,  # 100 MB
    num_devices=8,
    bandwidth_gbps=200.0,  # NVLink
    latency_us=1.0,
    algorithm="ring",
)
print(f"AllReduce latency: {latency_ms:.3f} ms")

# AllGather and ReduceScatter
gather_time = comm_model.all_gather_time_ms(
    size_bytes=50 * 1024 * 1024,
    num_devices=8,
    bandwidth_gbps=200.0,
    latency_us=1.0,
)
print(f"AllGather latency: {gather_time:.3f} ms")
```

### Latency Breakdown (COMET Equations)

The cost model implements the COMET paper equations:

| Equation | Description | Formula |
|----------|-------------|---------|
| **Eq. 1** | Memory Transaction | `MemLat(T) = DV / BW` |
| **Eq. 2** | Data Staging | `TotalMem = RampUp + Steady + RampDown` |
| **Eq. 3-4** | Ring Collective | `CollLat = 2(n-1)/n × size / bw` |
| **Eq. 5-7** | Scheduling | `Stall = CS + OS + CF` |

Where:
- **DV**: Data Volume, **BW**: Bandwidth
- **CS**: Compulsory Stall (data dependency)
- **OS**: Optional Stall (resource blocking)
- **CF**: Conflict Stall (resource contention)

### COMET Search Strategy

YiRage provides a complete search strategy for COMET compound operations:

```python
from yirage.search import (
    COMETSearchStrategy,
    get_backend_config,
    detect_compound_patterns,
    optimize_compound_graph,
)

# Auto-detect compound patterns in a graph
op_types = ["matmul", "exp", "reduction", "div", "matmul"]  # Self-attention
patterns = detect_compound_patterns(op_types)
print(f"Found {len(patterns)} compound patterns: {[p.op_type.name for p in patterns]}")

# Get backend-specific configuration (15 hardware profiles)
config = get_backend_config("cuda", "a100")  # NVIDIA A100
# Or: get_backend_config("rocm", "mi300x")   # AMD MI300X
# Or: get_backend_config("tpu", "v5e")       # Google TPU v5e
# Or: get_backend_config("ascend", "910b")   # Huawei Ascend

# Run COMET search to find optimal configuration
strategy = COMETSearchStrategy(config)
result = strategy.search(
    op_types=op_types,
    problem_dims={"M": 4096, "K": 4096, "N": 4096}
)

print(f"Best tile config: M={result.tile_config.tile_m}, N={result.tile_config.tile_n}")
print(f"Scheduling: {result.scheduling.name}")
print(f"Estimated latency: {result.latency_ns:.2f} ns")
```

### Backend Hardware Profiles

| Backend | Variant | DRAM BW (GB/s) | Peak TFLOPS | Tile Sizes |
|---------|---------|----------------|-------------|------------|
| **CUDA** | H100 | 3350 | 989 | 64, 128, 256 |
| **CUDA** | A100 | 2039 | 312 | 64, 128, 256 |
| **CUDA** | V100 | 900 | 125 | 32, 64, 128 |
| **ROCm** | MI300X | 5300 | 1307 | 64, 128, 256 |
| **ROCm** | MI250X | 3200 | 383 | 64, 128, 256 |
| **XPU** | Ponte Vecchio | 3200 | 420 | 32, 64, 128, 256 |
| **Ascend** | 910B | 1600 | 320 | 64, 128, 256 |
| **TPU** | v5e | 1600 | 197 | 128, 256, 512 |
| **TPU** | v4 | 1200 | 275 | 128, 256, 512 |
| **MACA** | MXC500 | 2000 | 256 | 64, 128, 256 |
| **MPS** | M3 Max | 400 | 14.2 | 32, 64, 128 |
| **MPS** | M2 Ultra | 800 | 27.2 | 32, 64, 128 |
| **CPU** | Xeon | 200 | 4.0 | 32, 64, 128, 256 |
| **CPU** | EPYC | 460 | 5.0 | 32, 64, 128, 256 |
| **FPGA** | Alveo | 77 | 4.0 | 16, 32, 64, 128 |

---

## 🚀 Deep Ray Integration

YiRage provides production-grade distributed optimization with deep Ray integration:

### Features

| Feature | Description |
|---------|-------------|
| **C++ Binding** | Direct `search_partition()` API via Cython for native performance |
| **Object Store** | `ray.put()` for efficient large graph data sharing |
| **Placement Groups** | GPU affinity with PACK/SPREAD strategies for NVLink |
| **Fault Tolerance** | Exponential backoff retry + checkpoint/restore |
| **Collective Ops** | Efficient all-reduce for gradient synchronization |

### Quick Start

```python
from yirage.distributed import (
    RayDeepIntegration,
    DeepIntegrationConfig,
    GPUPlacementConfig,
    RetryConfig,
    RetryStrategy,
)

# Configure distributed optimization
config = DeepIntegrationConfig(
    num_workers=8,
    gpu_placement=GPUPlacementConfig(
        gpus_per_worker=1,
        strategy="PACK",  # NVLink locality
    ),
    retry=RetryConfig(
        strategy=RetryStrategy.EXPONENTIAL,
        max_retries=5,
    ),
    use_object_store=True,
)

# Create engine and optimize
engine = RayDeepIntegration(config)
result = engine.optimize(
    graph={"type": "matmul", "input_shapes": [[1024, 2048], [2048, 4096]]},
    search_space={"grid_dims": [(1,1,1), (2,1,1), (4,1,1)], "block_dims": [(128,1,1), (256,1,1)]},
)

print(f"Best latency: {result['best_latency_ms']:.3f} ms")
print(f"Workers used: {result['num_workers']}")
```

### All-Reduce for Gradients

```python
# Distributed gradient synchronization
gradients = [{"layer1": 0.1}, {"layer1": 0.3}, {"layer1": 0.2}, {"layer1": 0.4}]
reduced = engine.all_reduce_gradients(gradients, reduce_op="mean")
# reduced["layer1"] = 0.25
```

### Run Demo

```bash
python examples/cluster/deep_ray_integration_demo.py
```

---

## 📚 Documentation

- [KV cache architecture and roadmap](#stateful-kv-cache-compilation) · [Evaluation protocol](#kv-serving-evaluation)
- **[Quick Start](docs/quickstart.md)** - Get started in 5 minutes
- **[API Reference](docs/api.md)** - Complete API documentation
- **[Backend Guide](docs/mpk/backend_usage.md)** - Backend usage and configuration
- **[Architecture Design](docs/mpk/multi_backend_design.md)** - System design

### Hardware Device Management

| Module | Description |
|--------|-------------|
| `yirage.hardware` | **Hardware Registry** — register, query, and auto-detect chip architectures at runtime |
| `yirage.hardware.ChipArchitecture` | Unified dataclass for chip specs (memory, compute, features) |
| `yirage.hardware.HardwareRegistry` | Thread-safe singleton with register/query/import/export |
| `yirage.hardware.detect_current_chip()` | Auto-detect NVIDIA/AMD/Ascend/MetaX/Apple hardware |

### Hardware-Specific Guides

| Platform | Guide | Description |
|----------|-------|-------------|
| **Huawei Ascend NPU** | [Installation Guide](docs/ascend_installation_guide.md) | Complete setup, build, and test instructions |
| **Huawei Ascend NPU** | [Quick Start](docs/ascend_quick_start.md) | Quick API usage examples |
| **MetaX MACA GPU** | [Quick Start](docs/maca_quick_start.md) | MetaX GPU integration 🆕 |

- **[Contributing](CONTRIBUTING.md)** - Contribution guidelines

---

## 🎓 Examples

### Run Benchmarks

```bash
# MPS backend (Apple Silicon)
python benchmark/baselines/pytorch/gated_mlp.py -b 8 --backend mps

# CUDA backend (NVIDIA GPU)
python benchmark/baselines/pytorch/gated_mlp.py -b 8 --backend cuda

# CPU backend
python benchmark/baselines/pytorch/gated_mlp.py -b 8 --backend cpu

# Ascend backend (Huawei NPU) - requires CANN + torch_npu
python benchmark/baselines/pytorch/gated_mlp.py -b 8 --backend ascend

# MACA backend (MetaX GPU) - requires MACA SDK
python benchmark/baselines/pytorch/gated_mlp.py -b 8 --backend maca
```

### Backend Selection

```python
import yirage as yr

# Method 1: Direct specification
mpk = yr.PersistentKernel(
    backend="cpu",
    mode="decode",
    world_size=1,
    mpi_rank=0,
)

# Method 2: With fallback
mpk = yr.PersistentKernel(
    backend="cuda",
    fallback_backends=["mps", "cpu"],  # Auto fallback
    mode="decode",
    world_size=1,
    mpi_rank=0,
)

# Method 3: Query and select
backends = yr.get_available_backends()
best_backend = backends[0]  # Use first available
```

---

## 🏆 Submit Your First Kernel

YiRage lets you **validate optimization results quickly** and then submit kernels to the [gpu-mode](https://github.com/gpu-mode) leaderboard via **popcorn-cli** for community benchmarking on real hardware (A100, H100, etc.).

### Quick Validation Workflow

```bash
# 1. Validate your kernel locally (no GPU required)
python examples/submission.py --validate

# Expected output:
# ✅  NumPy kernel: shape=(256, 256), dtype=uint8
# ⏱   NumPy throughput: 0.312 ms/frame  (0.21 Gpix/s)
# ✅  Torch kernel: shape=(4, 1, 256, 256), device=cpu
# ⏱   Torch throughput: 1.234 ms/batch
# ✅  All validation steps completed.
```

### Submit to Leaderboard (4 steps)

#### 1. Install popcorn-cli

```bash
curl -fsSL https://raw.githubusercontent.com/gpu-mode/popcorn-cli/main/install.sh | bash
```

#### 2. Register your account

```bash
popcorn-cli register discord
```

#### 3. Set up your project

```bash
# Configure your project with a working example and optional agent skills
popcorn-cli setup
```

#### 4. Submit your kernel

```bash
# Submit the included grayscale example to the grayscale_v2 leaderboard on an A100
popcorn-cli submit --gpu A100 --leaderboard grayscale_v2 --mode leaderboard examples/submission.py
```

> **Tip**: Replace `examples/submission.py` with any file that exports a `solution(input_tensor)` function.  
> See the [popcorn-cli repo](https://github.com/gpu-mode/popcorn-cli) for the full list of available leaderboards and GPUs.

### Writing Your Own Submission

A valid `submission.py` must export a `solution` function with the leaderboard's expected signature:

```python
import torch

def solution(input_tensor: torch.Tensor) -> torch.Tensor:
    """Your optimized kernel implementation."""
    # Example: YiRage-optimized grayscale conversion
    coeffs = torch.tensor([0.299, 0.587, 0.114], device=input_tensor.device)
    return (input_tensor * coeffs[None, :, None, None]).sum(dim=1, keepdim=True)
```

For a complete example with local validation, benchmarking, and YiRage superoptimizer integration, see [`examples/submission.py`](examples/submission.py).

---

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

**Cloud Agent / autonomous loops:** follow [AGENTS.md](AGENTS.md) § [Agent Development Protocol](AGENTS.md#agent-development-protocolmandatory) (TDD, phased Design→Verification, real-environment validation, no mock/smoke cert paths, minimal file creation, human approval for critical changes).

### Adding a New Backend

1. Implement `BackendInterface`
2. Create `{Backend}KernelConfig`
3. Implement `{Backend}Optimizer`
4. Create `{Backend}SearchStrategy` (optional)
5. Update CMake configuration

See [Ascend Implementation Guide](docs/ascend_implementation_guide.md) for a complete example.

---

## 📄 License

YiRage is licensed under the Apache License 2.0.

**Copyright**:
- YiRage Multi-Backend Extensions: Copyright 2025 Chen Xingqiang
- Original Mirage: Copyright 2023-2024 Carnegie Mellon University

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

---

## 📚 Citation

```bibtex
@software{yirage2025,
  title={YiRage: Yield Revolutionary AGile Engine for Multi-Backend LLM Inference},
  author={Chen, Xingqiang},
  year={2025},
  note={Multi-backend extension for LLM inference optimization},
  url={https://github.com/chenxingqiang/YiRage}
}

```

---

## 🙏 Acknowledgments

YiRage acknowledges CMU Mirage and the broader open-source systems and compiler communities whose work makes multi-backend optimization possible. Comprehensive third-party attribution details are maintained in [NOTICE](NOTICE).

---

## 📞 Contact

- **Issues**: [GitHub Issues](https://github.com/chenxingqiang/YiRage/issues)
- **Author**: Chen Xingqiang
- **Email**: joy6677@outlook.com

---

**YiRage** - Yielding Maximum Performance Across All Hardware 🚀

Copyright 2025 Chen Xingqiang | Apache License 2.0
