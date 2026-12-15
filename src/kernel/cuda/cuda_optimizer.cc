/* Copyright 2025 Chen Xingqiang (YiRage Project)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * This file is part of YiRage (Yi Revolutionary AGile Engine),
 * a derivative work based on Mirage by CMU.
 * Original Mirage Copyright 2023-2024 CMU.
 */

#ifdef YIRAGE_BUILD_NCCL_ROWS
// This optional target uses host CUDA APIs only. Keep NCCL symbols out of
// yirage_runtime so its whole-archive consumers need no extra libraries.
#include "kernel/cuda/cuda_kernel.h"
#include "search/comet/compound_search.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cublas_v2.h>
#include <nccl.h>
#include <set>
#include <stdexcept>
#include <thread>

namespace yirage {
namespace kernel {
namespace cuda {
namespace {

void check(cudaError_t rc) {
  if (rc != cudaSuccess)
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(rc));
}
void check(cublasStatus_t rc) {
  if (rc != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS status " + std::to_string(rc));
}
void check(ncclResult_t rc) {
  if (rc != ncclSuccess)
    throw std::runtime_error(std::string("NCCL: ") + ncclGetErrorString(rc));
}

struct DeviceGuard {
  int previous;
  DeviceGuard() { check(cudaGetDevice(&previous)); }
  ~DeviceGuard() { cudaSetDevice(previous); }
};

constexpr size_t graph_workspace_bytes = 4 * 1024 * 1024;
struct Rank {
  int device = -1;
  cudaStream_t stream = nullptr, compute = nullptr;
  cudaEvent_t ready = nullptr;
  cudaEvent_t start = nullptr, stop = nullptr;
  cublasHandle_t blas = nullptr;
  // Capture owns a separate handle and stable workspace. Switching the
  // eager handle between streams may reset its cuBLAS workspace.
  cublasHandle_t capture_blas = nullptr;
  cudaGraphExec_t gemm = nullptr;
  void *workspace = nullptr;
  float *x = nullptr, *w = nullptr, *tmp = nullptr, *y = nullptr;
  Rank() = default;
  Rank(Rank const &) = delete;
  Rank &operator=(Rank const &) = delete;
  ~Rank() {
    if (device < 0 || cudaSetDevice(device) != cudaSuccess)
      return;
    if (gemm)
      cudaGraphExecDestroy(gemm);
    if (capture_blas)
      cublasDestroy(capture_blas);
    if (workspace)
      cudaFree(workspace);
    if (blas)
      cublasDestroy(blas);
    if (x)
      cudaFree(x);
    if (w)
      cudaFree(w);
    if (tmp)
      cudaFree(tmp);
    if (y)
      cudaFree(y);
    if (ready)
      cudaEventDestroy(ready);
    if (compute)
      cudaStreamDestroy(compute);
    if (start)
      cudaEventDestroy(start);
    if (stop)
      cudaEventDestroy(stop);
    if (stream)
      cudaStreamDestroy(stream);
  }
};

// Destroy or abort the whole clique before releasing streams and buffers.
struct Clique {
  std::vector<ncclComm_t> comms;
  bool complete = false;
  explicit Clique(int ranks) : comms(ranks, nullptr) {}
  ~Clique() {
    for (auto comm : comms)
      if (comm) {
        if (complete)
          ncclCommDestroy(comm);
        else
          ncclCommAbort(comm);
      }
  }
};

} // namespace

search::ReorderSample RowCollectiveProgram::execute(
    std::vector<float> const &inputs, std::vector<float> const &weights,
    std::vector<int> const &devices, int warmup, int repetitions) const {
  // Reject malformed host requests before creating a CUDA context.
  if (inputs.size() != ranks * input_elements() ||
      weights.size() != size_t(ranks) * k * n || warmup < 0 || repetitions <= 0)
    throw std::invalid_argument("Invalid buffers or iteration counts");
  RowCollectiveSession session(*this, devices);
  return session.run(inputs, weights, RowCollectiveSession::Schedule::Serial,
                     warmup, repetitions);
}

struct RowCollectiveSession::Impl : RowCollectiveProgram {
  std::vector<Rank> state;
  Clique group;
  Impl(RowCollectiveProgram const &p, std::vector<int> const &devices)
      : RowCollectiveProgram(p), state(ranks), group(ranks) {
    size_t weight_count = size_t(k) * n;
    int count = 0;
    check(cudaGetDeviceCount(&count));
    if (*std::max_element(devices.begin(), devices.end()) >= count)
      throw std::invalid_argument("CUDA device is outside the visible set");

    for (int r = 0; r < ranks; ++r) {
      auto &s = state[r];
      check(cudaSetDevice(devices[r]));
      s.device = devices[r];
      check(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
      check(cudaStreamCreateWithFlags(&s.compute, cudaStreamNonBlocking));
      check(cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming));
      check(cudaEventCreate(&s.start));
      check(cudaEventCreate(&s.stop));
      check(cublasCreate(&s.blas));
      check(cublasSetStream(s.blas, s.stream));
      check(cudaMalloc(&s.x, input_elements() * sizeof(float)));
      check(cudaMalloc(&s.w, weight_count * sizeof(float)));
      check(cudaMalloc(&s.tmp, temporary_elements() * sizeof(float)));
      check(cudaMalloc(&s.y, output_elements() * sizeof(float)));
    }
    check(ncclCommInitAll(group.comms.data(), ranks, devices.data()));
    group.complete = true;
  }

  cublasStatus_t multiply_local(Rank &s, cublasHandle_t handle, int first,
                                int length) const {
    int m = matmul_first ? rows : out_rows;
    float alpha = 1, beta = 0;
    size_t offset = size_t(first) * m;
    auto *src = (matmul_first ? s.x : s.tmp) + offset * k;
    auto *dst = (matmul_first ? s.tmp : s.y) + offset * n;
    // Row-major XW is the column-major product W^T X^T.
    return cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m * length, k,
                        &alpha, s.w, CUDA_R_32F, n, src, CUDA_R_32F, k, &beta,
                        dst, CUDA_R_32F, n, CUBLAS_COMPUTE_32F_PEDANTIC,
                        CUBLAS_GEMM_DEFAULT);
  }

  void capture(Rank &s) const {
    constexpr size_t bytes = graph_workspace_bytes;
    check(cublasCreate(&s.capture_blas));
    check(cublasSetStream(s.capture_blas, s.stream));
    check(cudaMalloc(&s.workspace, bytes));
    check(cublasSetWorkspace(s.capture_blas, s.workspace, bytes));
    check(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal));
    // End capture even if cuBLAS rejects submission. All device pointers
    // live for the session and scalar factors are passed in host mode.
    auto submitted = multiply_local(s, s.capture_blas, 0, batches);
    cudaGraph_t graph = nullptr;
    auto ended = cudaStreamEndCapture(s.stream, &graph);
    if (submitted != CUBLAS_STATUS_SUCCESS || ended != cudaSuccess || !graph) {
      if (graph)
        cudaGraphDestroy(graph);
      check(submitted);
      check(ended);
      throw std::runtime_error("Empty cuBLAS capture");
    }
    auto instantiated =
        cudaGraphInstantiate(&s.gemm, graph, nullptr, nullptr, 0);
    auto released = cudaGraphDestroy(graph);
    check(instantiated);
    check(released);
  }

  search::ReorderSample execute_batch(std::vector<float> const &inputs,
                                      std::vector<float> const &weights,
                                      Schedule schedule, int warmup,
                                      int repetitions,
                                      DeviceProjection *device = nullptr) {
    group.complete = false;
    bool pipeline = schedule == Schedule::Pipeline && batches > 1;
    search::ReorderSample result;
    if (!device)
      result.values.resize(ranks * output_elements());
    size_t weight_count = size_t(k) * n;
    for (int r = 0; r < ranks; ++r) {
      auto &s = state[r];
      check(cudaSetDevice(s.device));
      if (schedule == Schedule::Graph) {
        if (!s.gemm)
          capture(s);
      } else {
        check(cublasSetStream(s.blas, pipeline ? s.compute : s.stream));
      }
      if (device) {
        auto src = device->x + r * input_elements();
        size_t bytes = input_elements() * sizeof(float);
        if (r == root) {
          check(cudaMemcpyAsync(s.x, src, bytes, cudaMemcpyDeviceToDevice,
                                s.stream));
          if (device->refreshed)
            check(cudaMemcpyAsync(s.w, device->weight,
                                  weight_count * sizeof(float),
                                  cudaMemcpyDeviceToDevice, s.stream));
        } else {
          check(cudaMemcpyPeerAsync(s.x, s.device, src, state[root].device,
                                    bytes, s.stream));
        }
        continue;
      }
      check(cudaMemcpyAsync(s.x, inputs.data() + r * input_elements(),
                            input_elements() * sizeof(float),
                            cudaMemcpyHostToDevice, s.stream));
      if (r == root)
        check(cudaMemcpyAsync(s.w, weights.data() + r * weight_count,
                              weight_count * sizeof(float),
                              cudaMemcpyHostToDevice, s.stream));
    }

    // All ranks issue the same operation in one group. Always close the group
    // before throwing, even when a call fails during submission.
    auto collective = [&](int batch) {
      check(ncclGroupStart());
      ncclResult_t error = ncclSuccess;
      for (int r = 0; r < ranks; ++r) {
        auto &s = state[r];
        ncclResult_t rc;
        if (batch < 0) {
          rc = ncclBroadcast(s.w, s.w, weight_count, ncclFloat, root,
                             group.comms[r], s.stream);
        } else {
          auto *src = (matmul_first ? s.tmp : s.x) + batch * send_count();
          auto *dst = (matmul_first ? s.y : s.tmp) + batch * receive_count();
          rc = gather ? ncclAllGather(src, dst, send_count(), ncclFloat,
                                      group.comms[r], s.stream)
                      : ncclReduceScatter(src, dst, receive_count(), ncclFloat,
                                          ncclSum, group.comms[r], s.stream);
        }
        if (rc != ncclSuccess)
          error = rc;
      }
      auto end = ncclGroupEnd();
      check(error);
      check(end);
    };
    // A wait captures the current recording. Re-record only after the
    // consumer has enqueued its wait. No event crosses device boundaries.
    auto handoff = [&](bool from_compute) {
      for (auto &s : state) {
        check(cudaSetDevice(s.device));
        check(cudaEventRecord(s.ready, from_compute ? s.compute : s.stream));
        check(cudaStreamWaitEvent(from_compute ? s.stream : s.compute, s.ready,
                                  0));
      }
    };
    auto multiply = [&](int first, int length) {
      for (auto &s : state) {
        check(cudaSetDevice(s.device));
        if (schedule == Schedule::Graph)
          check(cudaGraphLaunch(s.gemm, s.stream));
        else
          check(multiply_local(s, s.blas, first, length));
      }
    };
    auto step = [&] {
      if (!device || device->refreshed)
        collective(-1);
      if (!pipeline) {
        if (matmul_first)
          multiply(0, batches);
        for (int b = 0; b < batches; ++b)
          collective(b);
        if (!matmul_first)
          multiply(0, batches);
        return;
      }
      // Batches use disjoint slices. Only a producer and its own consumer
      // need an edge. Join on the NCCL stream before reusing W or timing.
      if (matmul_first)
        handoff(false); // Broadcast -> first GEMM.
      for (int b = 0; b < batches; ++b) {
        if (matmul_first) {
          multiply(b, 1);
          handoff(true);
          collective(b);
        } else {
          collective(b);
          handoff(false);
          multiply(b, 1);
        }
      }
      if (!matmul_first)
        handoff(true);
    };
    auto wait = [&] {
      // Poll every communicator while streams are busy so a peer error can
      // abort the clique instead of blocking in a single stream synchronize.
      bool busy;
      do {
        busy = false;
        for (int r = 0; r < ranks; ++r) {
          auto &s = state[r];
          check(cudaSetDevice(s.device));
          auto status = cudaStreamQuery(s.stream);
          if (status == cudaErrorNotReady)
            busy = true;
          else
            check(status);
          ncclResult_t async_status;
          check(ncclCommGetAsyncError(group.comms[r], &async_status));
          check(async_status);
        }
        if (busy)
          std::this_thread::yield();
      } while (busy);
    };

    for (int i = 0; i < warmup; ++i)
      step();
    wait();
    for (auto &s : state) {
      check(cudaSetDevice(s.device));
      check(cudaEventRecord(s.start, s.stream));
    }
    for (int i = 0; i < repetitions; ++i)
      step();
    for (auto &s : state) {
      check(cudaSetDevice(s.device));
      check(cudaEventRecord(s.stop, s.stream));
    }
    wait();
    if (device) {
      // The gather produced identical replicas. Only the root consumes Y.
      auto &owner = state[root];
      check(cudaSetDevice(owner.device));
      check(cudaMemcpyAsync(device->out, owner.y,
                            output_elements() * sizeof(float),
                            cudaMemcpyDeviceToDevice, owner.stream));
      check(cudaStreamSynchronize(owner.stream));
      group.complete = true;
      return result;
    }
    double slowest = 0;
    for (int r = 0; r < ranks; ++r) {
      auto &s = state[r];
      check(cudaSetDevice(s.device));
      float ms = 0;
      check(cudaEventElapsedTime(&ms, s.start, s.stop));
      if (!std::isfinite(ms) || ms <= 0)
        throw std::runtime_error("Invalid CUDA event duration");
      slowest = std::max(slowest, double(ms) * 1e6 / repetitions);
      check(cudaMemcpy(result.values.data() + r * output_elements(), s.y,
                       output_elements() * sizeof(float),
                       cudaMemcpyDeviceToHost));
    }
    result.latency_ns = slowest;
    group.complete = true;
    return result;
  }
};

RowCollectiveSession::RowCollectiveSession(RowCollectiveProgram const &program,
                                           std::vector<int> const &devices) {
  if (devices.size() != size_t(program.ranks) ||
      std::set<int>(devices.begin(), devices.end()).size() != devices.size() ||
      *std::min_element(devices.begin(), devices.end()) < 0)
    throw std::invalid_argument("Expected one distinct CUDA device per rank");
  DeviceGuard guard;
  impl = std::make_unique<Impl>(program, devices);
}

RowCollectiveSession::~RowCollectiveSession() {
  if (!impl)
    return;
  int previous = 0;
  bool restore = cudaGetDevice(&previous) == cudaSuccess;
  impl.reset();
  if (restore)
    cudaSetDevice(previous);
}

search::ReorderSample
RowCollectiveSession::run(std::vector<float> const &inputs,
                          std::vector<float> const &weights, Schedule schedule,
                          int warmup, int repetitions) {
  if (!impl)
    throw std::runtime_error("CUDA row session failed and must be recreated");
  if (inputs.size() != impl->ranks * impl->input_elements() ||
      weights.size() != size_t(impl->ranks) * impl->k * impl->n || warmup < 0 ||
      repetitions <= 0 ||
      (schedule != Schedule::Serial && schedule != Schedule::Pipeline &&
       schedule != Schedule::Graph))
    throw std::invalid_argument(
        "Invalid buffers, schedule or iteration counts");
  DeviceGuard guard;
  try {
    return impl->execute_batch(inputs, weights, schedule, warmup, repetitions);
  } catch (...) {
    // Abort all ranks before their buffers are released. Never reuse a
    // communicator after a partial submission or asynchronous error.
    impl.reset();
    throw;
  }
}

bool RowCollectiveSession::prefer_pipeline(
    std::array<double, 3> const &serial, std::array<double, 3> const &pipeline,
    double min_savings_ns) {
  if (!std::isfinite(min_savings_ns) || min_savings_ns < 0)
    return false;
  int wins = 0;
  for (size_t i = 0; i < serial.size(); ++i) {
    if (!std::isfinite(serial[i]) || !std::isfinite(pipeline[i]) ||
        serial[i] <= 0 || pipeline[i] <= 0)
      return false;
    double delta = serial[i] - pipeline[i];
    if (delta > 0 && delta >= min_savings_ns)
      ++wins;
  }
  return wins >= 2;
}

RowCollectiveSession::Schedule
RowCollectiveSession::calibrate(std::vector<float> const &inputs,
                                std::vector<float> const &weights,
                                double min_savings_ns) {
  if (!impl)
    throw std::runtime_error("CUDA row session failed and must be recreated");
  if (!std::isfinite(min_savings_ns) || min_savings_ns < 0)
    throw std::invalid_argument("Invalid CUDA savings threshold");
  if (inputs.size() != impl->ranks * impl->input_elements() ||
      weights.size() != size_t(impl->ranks) * impl->k * impl->n)
    throw std::invalid_argument("Invalid calibration buffers");
  if (impl->batches == 1)
    return Schedule::Serial;
  std::array<double, 3> serial{}, pipeline{};
  for (size_t i = 0; i < serial.size(); ++i) {
    auto a =
        run(inputs, weights, i % 2 ? Schedule::Pipeline : Schedule::Serial);
    auto b =
        run(inputs, weights, i % 2 ? Schedule::Serial : Schedule::Pipeline);
    if (i % 2)
      std::swap(a, b);
    if (a.values != b.values ||
        !std::all_of(a.values.begin(), a.values.end(),
                     [](float v) { return std::isfinite(v); }))
      return Schedule::Serial;
    serial[i] = a.latency_ns.value_or(0);
    pipeline[i] = b.latency_ns.value_or(0);
  }
  return prefer_pipeline(serial, pipeline, min_savings_ns) ? Schedule::Pipeline
                                                           : Schedule::Serial;
}

RowCollectiveCache::RowCollectiveCache(size_t capacity, size_t budget_bytes)
    : limit(capacity), budget(budget_bytes) {
  if (!limit || !budget)
    throw std::invalid_argument(
        "Expected a positive cache capacity and byte budget");
}
size_t RowCollectiveCache::reservation_bytes(RowCollectiveProgram const &p) {
  size_t bytes = graph_workspace_bytes;
  constexpr size_t max_bytes = std::numeric_limits<size_t>::max();
  for (auto count : {p.input_elements(), p.output_elements(),
                     p.temporary_elements(), size_t(p.k) * p.n}) {
    if (count > (max_bytes - bytes) / sizeof(float))
      throw std::overflow_error("CUDA row allocation overflow");
    bytes += count * sizeof(float);
  }
  if (bytes > max_bytes / size_t(p.ranks))
    throw std::overflow_error("CUDA row reservation overflow");
  return bytes * p.ranks;
}
size_t RowCollectiveCache::reserved_bytes() const {
  size_t total = 0;
  for (auto const &e : entries)
    total += e.bytes;
  return total;
}
search::ReorderSample RowCollectiveCache::run_auto(
    RowCollectiveProgram const &program, std::vector<int> const &devices,
    std::vector<float> const &inputs, std::vector<float> const &weights) {
  return dispatch(program, devices, inputs, weights, std::nullopt);
}
search::ReorderSample
RowCollectiveCache::run(RowCollectiveProgram const &program,
                        std::vector<int> const &devices,
                        std::vector<float> const &inputs,
                        std::vector<float> const &weights, Schedule schedule) {
  return dispatch(program, devices, inputs, weights, schedule);
}
search::ReorderSample RowCollectiveCache::dispatch(
    RowCollectiveProgram const &program, std::vector<int> const &devices,
    std::vector<float> const &inputs, std::vector<float> const &weights,
    std::optional<Schedule> schedule, DeviceProjection *device) {
  if ((!device &&
       (inputs.size() != program.ranks * program.input_elements() ||
        weights.size() != size_t(program.ranks) * program.k * program.n)) ||
      devices.size() != size_t(program.ranks) ||
      std::set<int>(devices.begin(), devices.end()).size() != devices.size() ||
      *std::min_element(devices.begin(), devices.end()) < 0 ||
      (schedule && schedule != Schedule::Serial &&
       schedule != Schedule::Pipeline && schedule != Schedule::Graph))
    throw std::invalid_argument("Invalid CUDA row request");
  auto it = std::find_if(entries.begin(), entries.end(), [&](Entry const &e) {
    return e.slot == (device ? device->slot : 0) && e.matches(program, devices);
  });
  bool hit = it != entries.end();
  if (hit) {
    entries.splice(entries.begin(), entries, it);
  } else {
    auto bytes = reservation_bytes(program);
    if (bytes > budget)
      throw std::length_error("CUDA row request exceeds cache budget");
    auto used = reserved_bytes();
    while (entries.size() >= limit || used > budget - bytes) {
      used -= entries.back().bytes;
      entries.pop_back();
    }
    entries.push_front(
        {program, devices, bytes,
         std::make_unique<RowCollectiveSession>(program, devices), std::nullopt,
         device ? device->slot : 0, 0});
  }
  auto &entry = entries.front();
  try {
    if (device) {
      DeviceGuard guard;
      device->refreshed =
          !hit || !device->slot || entry.version != device->version;
      entry.session->impl->execute_batch({}, {}, Schedule::Serial, 0, 1,
                                         device);
      entry.version = device->version;
      if (hit)
        ++hit_count;
      else
        ++miss_count;
      return {};
    }
    if (!schedule) {
      if (!entry.tuned)
        entry.tuned = entry.session->calibrate(inputs, weights);
      schedule = entry.tuned;
    }
    auto result = entry.session->run(inputs, weights, *schedule, 0, 1);
    if (hit)
      ++hit_count;
    else
      ++miss_count;
    return result;
  } catch (...) {
    entries.pop_front();
    throw;
  }
}

void RowCollectiveCache::project(RowCollectiveProgram const &p,
                                 std::vector<int> const &ids,
                                 DeviceProjection &request) {
  if (!p.gather || !p.matmul_first || p.batches != 1 ||
      ids.size() != size_t(p.ranks) || !request.x || !request.weight ||
      !request.out)
    throw std::invalid_argument("Invalid device projection");
  if (reservation_bytes(p) > budget)
    throw std::length_error("Projection exceeds cache budget");
  DeviceGuard guard;
  int owner = ids[p.root];
  for (auto ptr :
       {request.x, request.weight, static_cast<float const *>(request.out)}) {
    cudaPointerAttributes attr{};
    check(cudaPointerGetAttributes(&attr, ptr));
    if (attr.type != cudaMemoryTypeDevice || attr.device != owner)
      throw std::invalid_argument("Projection requires root CUDA buffers");
  }
  for (int id : ids)
    if (id != owner) {
      int peer = 0;
      check(cudaDeviceCanAccessPeer(&peer, id, owner));
      if (!peer)
        throw std::runtime_error("CUDA peer access unavailable");
    }
  dispatch(p, ids, {}, {}, Schedule::Serial, &request);
}

// Fixed serving operation: local X @ broadcast(W), then AllGather on M.
// No algebraic rewrite or SUM reassociation is requested by this entry point.
RowCollectiveProgram RowCollectiveProgram::projection(int ranks, int root,
                                                      int rows, int k, int n) {
  if (ranks < 2 || root < 0 || root >= ranks || rows <= 0 || k <= 0 || n <= 0 ||
      rows > std::numeric_limits<int>::max() / ranks)
    throw std::invalid_argument("Invalid serving projection layout");
  RowCollectiveProgram p;
  p.ranks = ranks;
  p.root = root;
  p.batches = 1;
  p.rows = rows;
  p.out_rows = rows * ranks;
  p.k = k;
  p.n = n;
  p.gather = true;
  p.matmul_first = true;
  return p;
}

extern "C" void *yirage_rows_create_v1(size_t capacity,
                                       size_t budget) noexcept {
  try {
    return new RowCollectiveCache(capacity, budget);
  } catch (...) {
    return nullptr;
  }
}
extern "C" void yirage_rows_destroy_v1(void *handle) noexcept {
  delete static_cast<RowCollectiveCache *>(handle);
}

// The caller owns contiguous host buffers. Return one complete rank replica.
extern "C" int yirage_rows_project_v1(void *handle, int const *ids, int ranks,
                                      int root, int rows, int k, int n,
                                      float const *x, size_t nx, float const *w,
                                      size_t nw, float *out, size_t ny,
                                      char *error, size_t length) noexcept {
  try {
    auto p = RowCollectiveProgram::projection(ranks, root, rows, k, n);
    if (!handle || !ids || !x || !w || !out ||
        nx != size_t(ranks) * p.input_elements() || nw != size_t(k) * n ||
        ny != p.output_elements())
      throw std::invalid_argument("Invalid serving projection buffers");
    auto *cache = static_cast<RowCollectiveCache *>(handle);
    if (RowCollectiveCache::reservation_bytes(p) > cache->budget_bytes())
      throw std::length_error("Projection exceeds cache budget");
    std::vector<float> weights(nw * ranks, 0);
    std::copy_n(w, nw, weights.data() + nw * root);
    auto result = cache->run(p, std::vector<int>(ids, ids + ranks),
                             std::vector<float>(x, x + nx), weights);
    if (result.values.size() != ny * ranks)
      throw std::runtime_error("Incomplete row gather");
    std::copy_n(result.values.data(), ny, out);
    return 0;
  } catch (std::exception const &e) {
    if (error && length)
      std::snprintf(error, length, "%s", e.what());
  } catch (...) {
    if (error && length)
      std::snprintf(error, length, "Unknown CUDA projection error");
  }
  return 1;
}

extern "C" int yirage_rows_device_v1(void *handle, int const *ids, int ranks,
                                     int root, int rows, int k, int n,
                                     float const *x, size_t nx, float const *w,
                                     size_t nw, float *out, size_t ny,
                                     uint64_t slot, uint64_t version,
                                     char *error, size_t length) noexcept {
  try {
    auto p = RowCollectiveProgram::projection(ranks, root, rows, k, n);
    if (!handle || !ids || nx != size_t(ranks) * p.input_elements() ||
        nw != size_t(k) * n || ny != p.output_elements())
      throw std::invalid_argument("Invalid device projection buffers");
    DeviceProjection req{x, w, out, slot, version};
    static_cast<RowCollectiveCache *>(handle)->project(
        p, std::vector<int>(ids, ids + ranks), req);
    return req.refreshed ? 1 : 0;
  } catch (std::exception const &e) {
    if (error && length)
      std::snprintf(error, length, "%s", e.what());
  } catch (...) {
    if (error && length)
      std::snprintf(error, length, "Unknown CUDA projection error");
  }
  return -1;
}

} // namespace cuda
} // namespace kernel
} // namespace yirage

#else
#include "kernel/cuda/cuda_kernel_config.h"

#ifdef YIRAGE_BACKEND_CUDA_ENABLED

#include <algorithm>
#include <cmath>

namespace yirage {
namespace kernel {
namespace cuda {

int CUDAOptimizer::compute_optimal_warps(size_t problem_size,
                                         int compute_capability) {
  // Based on compute capability, determine optimal warp count
  int max_warps_per_sm = 0;

  if (compute_capability >= 80) {
    // Ampere and later: up to 64 warps per SM
    max_warps_per_sm = 64;
  } else if (compute_capability >= 70) {
    // Volta/Turing: up to 64 warps per SM
    max_warps_per_sm = 64;
  } else {
    // Pascal and earlier: up to 64 warps per SM
    max_warps_per_sm = 64;
  }

  // Compute based on problem size
  int warps_needed = static_cast<int>((problem_size + 1023) / 1024);

  // Choose power of 2 for better scheduling
  int optimal_warps = 1;
  while (optimal_warps < warps_needed && optimal_warps < max_warps_per_sm) {
    optimal_warps *= 2;
  }

  return std::min(optimal_warps, max_warps_per_sm);
}

size_t CUDAOptimizer::compute_optimal_smem(size_t data_size, SmemLayout layout,
                                           int padding) {
  size_t smem_size = data_size;

  // Add padding to avoid bank conflicts
  if (layout == SmemLayout::SWIZZLED) {
    // Add padding based on number of banks (32 for most GPUs)
    int num_banks = 32;
    int elements_per_row =
        static_cast<int>(std::sqrt(data_size / 4)); // Assume float32
    int padded_elements =
        ((elements_per_row + num_banks - 1) / num_banks) * num_banks + padding;
    smem_size = data_size + padding * sizeof(float);
  } else {
    smem_size += padding;
  }

  // Align to cache line (128 bytes)
  smem_size = ((smem_size + 127) / 128) * 128;

  return smem_size;
}

bool CUDAOptimizer::has_bank_conflict(SmemLayout layout, int stride,
                                      int bank_size) {
  if (layout == SmemLayout::SWIZZLED) {
    return false; // Swizzled layout avoids conflicts
  }

  // Check if stride is a multiple of number of banks
  int num_banks = 32;
  int bytes_per_bank = bank_size;

  if (stride % (num_banks * bytes_per_bank) == 0) {
    return true; // Bank conflict
  }

  return false;
}

float CUDAOptimizer::estimate_occupancy(CUDAKernelConfig const &config,
                                        int registers_per_thread) {
  int threads_per_block = config.get_total_threads();
  int warps_per_block = (threads_per_block + 31) / 32;

  // Get SM limits based on compute capability
  int max_threads_per_sm = 2048; // For Ampere
  int max_warps_per_sm = 64;
  int max_blocks_per_sm = 32;
  int max_registers_per_sm = 65536;    // For Ampere
  size_t max_smem_per_sm = 164 * 1024; // For Ampere A100

  if (config.compute_capability == 75) {
    // Turing
    max_threads_per_sm = 1024;
    max_warps_per_sm = 32;
    max_blocks_per_sm = 16;
    max_registers_per_sm = 65536;
    max_smem_per_sm = 64 * 1024;
  }

  // Calculate occupancy based on various limits
  int blocks_limited_by_threads = max_threads_per_sm / threads_per_block;
  int blocks_limited_by_warps = max_warps_per_sm / warps_per_block;
  int blocks_limited_by_registers =
      max_registers_per_sm / (registers_per_thread * threads_per_block);
  int blocks_limited_by_smem =
      static_cast<int>(max_smem_per_sm / config.shared_memory_size);

  // Take minimum
  int blocks_per_sm = std::min(
      {blocks_limited_by_threads, blocks_limited_by_warps,
       blocks_limited_by_registers, blocks_limited_by_smem, max_blocks_per_sm});

  blocks_per_sm = std::max(1, blocks_per_sm);

  // Calculate achieved occupancy
  int active_warps = blocks_per_sm * warps_per_block;
  float occupancy = static_cast<float>(active_warps) / max_warps_per_sm;

  return occupancy;
}

bool CUDAOptimizer::select_tensor_core_config(int m, int n, int k,
                                              int compute_capability,
                                              CUDAKernelConfig &config) {
  // Tensor Cores are available from Volta (SM 7.0) onwards
  if (compute_capability < 70) {
    return false;
  }

  // Check if dimensions are compatible with Tensor Core shapes
  // Volta/Turing: 16x16x16
  // Ampere: 16x8x16, 16x8x8 (FP16/BF16)
  // Hopper: Various shapes

  if (compute_capability >= 90) {
    // Hopper - use most flexible config
    config.mma_m = 16;
    config.mma_n = 8;
    config.mma_k = 16;
  } else if (compute_capability >= 80) {
    // Ampere
    config.mma_m = 16;
    config.mma_n = 8;
    config.mma_k = 16;
  } else {
    // Volta/Turing
    config.mma_m = 16;
    config.mma_n = 16;
    config.mma_k = 16;
  }

  // Check if problem size is large enough to benefit from Tensor Cores
  bool large_enough = (m >= config.mma_m * 4) && (n >= config.mma_n * 4) &&
                      (k >= config.mma_k * 4);

  config.use_tensor_core = large_enough;
  return large_enough;
}

void CUDAOptimizer::optimize_grid_block_dims(int problem_m, int problem_n,
                                             int problem_k,
                                             int compute_capability,
                                             CUDAKernelConfig &config) {
  // Determine if we should use Tensor Cores
  select_tensor_core_config(problem_m, problem_n, problem_k, compute_capability,
                            config);

  if (config.use_tensor_core) {
    // Tile sizes based on Tensor Core dimensions
    int tile_m = config.mma_m * 4; // 64 for Ampere
    int tile_n = config.mma_n * 4; // 32 for Ampere
    int tile_k = config.mma_k * 2; // 32 for Ampere

    config.grid_dim_x = (problem_n + tile_n - 1) / tile_n;
    config.grid_dim_y = (problem_m + tile_m - 1) / tile_m;
    config.grid_dim_z = 1;

    // Block dimensions for Tensor Core warps
    config.block_dim_x = 32; // Warp size
    config.block_dim_y = 4;  // 4 warps
    config.block_dim_z = 1;

    config.num_warps = 4;
  } else {
    // Traditional CUDA cores configuration
    int block_size = 256; // Common choice
    int tile_size = 32;

    config.block_dim_x = block_size;
    config.block_dim_y = 1;
    config.block_dim_z = 1;

    config.grid_dim_x = (problem_n + tile_size - 1) / tile_size;
    config.grid_dim_y = (problem_m + tile_size - 1) / tile_size;
    config.grid_dim_z = 1;

    config.num_warps = (block_size + 31) / 32;
  }
}

float CUDAOptimizer::estimate_memory_bandwidth(CUDAKernelConfig const &config,
                                               size_t bytes_accessed,
                                               float execution_time_ms) {
  if (execution_time_ms <= 0.0f) {
    return 0.0f;
  }

  // Convert to GB/s
  float seconds = execution_time_ms / 1000.0f;
  float gigabytes = bytes_accessed / (1024.0f * 1024.0f * 1024.0f);
  return gigabytes / seconds;
}

float CUDAOptimizer::estimate_compute_throughput(CUDAKernelConfig const &config,
                                                 size_t num_operations,
                                                 float execution_time_ms) {
  if (execution_time_ms <= 0.0f) {
    return 0.0f;
  }

  // Convert to TFLOPS
  float seconds = execution_time_ms / 1000.0f;
  float tflops = (num_operations / 1e12f) / seconds;
  return tflops;
}

} // namespace cuda
} // namespace kernel
} // namespace yirage

#endif // YIRAGE_BACKEND_CUDA_ENABLED

#endif // YIRAGE_BUILD_NCCL_ROWS
