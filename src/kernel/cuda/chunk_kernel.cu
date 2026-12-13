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

#include "kernel/chunk.h"
#include <cuda_runtime.h>

namespace yirage {
namespace kernel {

#ifdef YIRAGE_FINGERPRINT_USE_CUDA
namespace {
__global__ void copy_region_kernel(type::FPType *whole, type::FPType *part,
                                   size_t count, FingerprintRegion region,
                                   bool join) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  if (join)
    whole[region.index(i)] = part[i];
  else
    part[i] = whole[region.index(i)];
}
} // namespace

bool copy_cuda_region(type::FPType *whole, type::FPType *part, size_t count,
                      FingerprintRegion region, bool join, int device) {
  if (cudaSetDevice(device) != cudaSuccess)
    return false;
  constexpr unsigned threads = 256;
  copy_region_kernel<<<(count + threads - 1) / threads, threads>>>(
      whole, part, count, region, join);
  return cudaGetLastError() == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess;
}
#endif

} // namespace kernel
} // namespace yirage
