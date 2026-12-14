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

#include "config.h"
#include "cutlass/fast_math.h"
#include "kernel/all_reduce.h"
#include "kernel/collective.h"
#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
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
__global__ void collective_fingerprint_kernel(CollectiveFingerprint spec,
                                              size_t count) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  int dst = blockIdx.y;
  if (i < count)
    spec.outputs[dst][i] = spec.evaluate(dst, i);
}

bool launch_collective_fingerprint(CollectiveFingerprint spec, size_t count,
                                   int device) {
  if (cudaSetDevice(device) != cudaSuccess)
    return false;
  dim3 grid((count + 255) / 256, spec.ranks);
  collective_fingerprint_kernel<<<grid, 256>>>(spec, count);
  return cudaGetLastError() == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess;
}

__global__ void
compute_allreduce_fingerprint(yirage::utils::FpPointerList fp_ptr_list,
                              int num_gpus, int num_elements) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i < num_elements) {
    FPType x = 0;
    for (int k = 0; k < num_gpus; k++) {
      x = compute_add_fingerprint(x, fp_ptr_list.ptrs[k][i]);
    }
    for (int k = 0; k < num_gpus; k++) {
      fp_ptr_list.ptrs[k][i] = x;
    }
  }
}

bool KNAllReduceOp::fingerprint(void) {
  // assert a 1-D GPU mesh
  assert(kgraph->gpu_dim.y == 1);
  assert(kgraph->gpu_dim.z == 1);

  assert(input_tensors[0].num_elements() == output_tensors[0].num_elements());
  int num_elements = input_tensors[0].num_elements();
  int const num_threads_per_blk = 1024;
  int num_blocks =
      (num_elements + num_threads_per_blk - 1) / num_threads_per_blk;
  yirage::kernel::DeviceMemoryManager *dmm =
      yirage::kernel::DeviceMemoryManager::get_instance();
  // assert inplace optimization is enabled
  assert(inplace);
  // Use GPU dmm->gpu_id for computing fingerprint
  checkCUDA(cudaSetDevice(dmm->gpu_id));
  yirage::utils::FpPointerList fp_ptr_list;
  for (int gpu_id = 0; gpu_id < kgraph->gpu_dim.x; gpu_id++) {
    fp_ptr_list.ptrs[gpu_id] = reinterpret_cast<yirage::type::FPType *>(
        dmm->fp_base_ptr[gpu_id] + input_tensors[0].fp_offset);
  }
  compute_allreduce_fingerprint<<<num_blocks, num_threads_per_blk>>>(
      fp_ptr_list, kgraph->gpu_dim.x, num_elements);
  checkCUDA(cudaDeviceSynchronize());
  return true;
}
#endif

} // namespace kernel
} // namespace yirage
