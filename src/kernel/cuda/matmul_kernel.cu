/* Copyright 2023-2024 CMU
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
 */

#include "kernel/conv2d.h"
#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
#include "kernel/matmul.h"
#include "utils/cuda_helper.h"
#include "utils/fingerprint_functions.h"
#include "utils/hash_utils.h"
#include <cassert>

namespace yirage {
namespace kernel {

using namespace yirage::type;
using namespace yirage::config;
using namespace yirage::utils;

#ifdef YIRAGE_FINGERPRINT_USE_CUDA
namespace {
__global__ void conv2d_fingerprint_kernel(Conv2dFingerprint spec,
                                          FPType const *x, FPType const *w,
                                          FPType *out, size_t count) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = spec.evaluate(x, w, i);
}
} // namespace

bool launch_conv2d_fingerprint(Conv2dFingerprint spec, FPType const *x,
                               FPType const *w, FPType *out, size_t count,
                               int device) {
  if (cudaSetDevice(device) != cudaSuccess)
    return false;
  constexpr unsigned threads = 256;
  conv2d_fingerprint_kernel<<<(count + threads - 1) / threads, threads>>>(
      spec, x, w, out, count);
  return cudaGetLastError() == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess;
}

__global__ void compute_matmul_fingerprint(yirage::type::FPType *A_ptr,
                                           yirage::type::FPType *B_ptr,
                                           yirage::type::FPType *C_ptr,
                                           int num_batches, int m, int n,
                                           int k) {
  int row_idx = (threadIdx.x + blockIdx.x * blockDim.x) / n;
  int col_idx = (threadIdx.x + blockIdx.x * blockDim.x) % n;
  int mk = m * k;
  int mn = m * n;
  int nk = n * k;
  if (row_idx < m) {
    for (int b = 0; b < num_batches; b++) {
      yirage::type::FPType result = 0;
      for (int i = 0; i < k; i++) {
        yirage::type::FPType x = A_ptr[b * mk + row_idx * k + i];
        yirage::type::FPType y = B_ptr[b * nk + i * n + col_idx];
        yirage::type::FPType z = utils::compute_mul_fingerprint(x, y);
        result = utils::compute_add_fingerprint(result, z);
      }
      C_ptr[b * mn + threadIdx.x + blockIdx.x * blockDim.x] = result;
    }
  }
}

bool launch_matmul_fingerprint(FPType *a, FPType *b, FPType *c, int batches,
                               int m, int n, int k, int device) {
  if (cudaSetDevice(device) != cudaSuccess)
    return false;
  constexpr int threads = 256;
  int blocks = (m * n + threads - 1) / threads;
  compute_matmul_fingerprint<<<blocks, threads>>>(a, b, c, batches, m, n, k);
  return cudaGetLastError() == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess;
}
#endif // YIRAGE_FINGERPRINT_USE_CUDA

} // namespace kernel
} // namespace yirage
