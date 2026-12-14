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

#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
#include "kernel/operator.h"
#include "utils/cuda_helper.h"

#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/matrix_coord.h"

namespace yirage {
namespace kernel {

using namespace yirage::type;
using namespace yirage::config;

#ifdef YIRAGE_FINGERPRINT_USE_CUDA
__global__ void init_input_fingerprint(char *fp_base_ptr, DTensor const A,
                                       size_t num_elements, type::FPType seed) {
  int idx = (threadIdx.x + blockIdx.x * blockDim.x);
  yirage::type::FPType *fp_ptr =
      (yirage::type::FPType *)(fp_base_ptr + A.fp_offset);
  if (idx < num_elements) {
    // FIXME: replace this with curand to generate random numbers
    fp_ptr[idx] = (idx + seed) % FP_PQ;
  }
}

bool KNInputOp::fingerprint(void) {
  int const num_threads_per_blk = 1024;
  yirage::kernel::DeviceMemoryManager *dmm =
      yirage::kernel::DeviceMemoryManager::get_instance();
  if (kgraph->disable_fingerprint || kgraph->gpu_dim.y != 1 ||
      kgraph->gpu_dim.z != 1 || output_tensors.size() != 1 ||
      !valid_fingerprint_buffer(output_tensors[0]) ||
      !dmm->ensure_fingerprint_ranks(kgraph->gpu_dim.x))
    return false;
  size_t count = output_tensors[0].num_elements();
  int num_blocks = (count + num_threads_per_blk - 1) / num_threads_per_blk;
  for (int gpu_id = 0; gpu_id < kgraph->gpu_dim.x; gpu_id++) {
    init_input_fingerprint<<<num_blocks, num_threads_per_blk>>>(
        dmm->fp_base_ptr[gpu_id], output_tensors[0], count,
        fingerprint_rank_seed(count, gpu_id));
    if (cudaGetLastError() != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess)
      return false;
  }
  return true;
}
#endif // YIRAGE_FINGERPRINT_USE_CUDA

} // namespace kernel
} // namespace yirage
