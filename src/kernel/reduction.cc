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

#include "kernel/reduction.h"
#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
#include "layout.h"
#include "utils/fingerprint_functions.h"
#include "utils/hash_utils.h"
#include <cassert>

namespace yirage {
namespace kernel {

using namespace yirage::type;

DTensor Graph::reduction(DTensor const &input, int dim, int size) {
  KNOperator *op = create_reduction_op(input, dim, size);
  assert(op != nullptr);
  operators.push_back(op);
  assert(op->output_tensors.size() == 1);
  DTensor output = op->output_tensors[0];
  return output;
}

DTensor *Graph::reduction(DTensor const *input, int dim, int size) {
  KNOperator *op = create_reduction_op(*input, dim, size);
  assert(op != nullptr);
  operators.push_back(op);
  assert(op->output_tensors.size() == 1);
  return &op->output_tensors[0];
}

KNOperator *Graph::create_reduction_op(DTensor const &input, int dim,
                                       int size) {
  if (input.num_dims <= dim) {
    return nullptr;
  }
  if (input.dim[dim] % size != 0) {
    return nullptr;
  }
  if (!this->can_allocate(input)) {
    return nullptr;
  }

  KNReductionOp *op = new KNReductionOp(this, input, dim, size);
  return op;
}

KNReductionOp::KNReductionOp(Graph *_kgraph, DTensor const &input, int dim,
                             int size)
    : KNOperator(_kgraph, (KNOperatorType)(KN_REDUCTION_0_OP + dim), input),
      reduction_dim_idx(dim), reduction_dim_size(size) {
  DTensor output = input;
  assert(dim < output.num_dims);
  assert(output.dim[dim] % size == 0);
  output.dim[dim] = size;
  output.owner_op = this;
  output.owner_ts_idx = 0;
  output.guid = DTensor::next_guid++;
  kgraph->allocate(output);
  assert(output_tensors.size() == 0);
  output_tensors.push_back(output);
}

KNReductionOp::~KNReductionOp() {
  for (int i = output_tensors.size() - 1; i >= 0; i--) {
    kgraph->free(output_tensors[i]);
  }
}

KNReductionOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"output_tensors", output_tensors}};
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU)
bool KNReductionOp::fingerprint(void) {
  auto mesh = kgraph->gpu_dim;
  if (kgraph->disable_fingerprint || input_tensors.size() != 1 ||
      output_tensors.size() != 1 || !mesh.x ||
      mesh.x > config::MAX_NUM_DEVICES || mesh.y != 1 || mesh.z != 1)
    return false;
  auto const &input = input_tensors[0];
  auto const &output = output_tensors[0];
  if (reduction_dim_idx < 0 || reduction_dim_idx >= input.num_dims ||
      output.num_dims != input.num_dims ||
      !separate_fingerprint_buffers(input, output) ||
      output.dim[reduction_dim_idx] != reduction_dim_size ||
      reduction_dim_size <= 0 ||
      input.dim[reduction_dim_idx] % reduction_dim_size != 0)
    return false;
  for (int d = 0; d < input.num_dims; ++d) {
    if (d != reduction_dim_idx && input.dim[d] != output.dim[d])
      return false;
  }

  DeviceMemoryManager *dmm = DeviceMemoryManager::get_instance();
  if (!dmm->ensure_fingerprint_ranks(mesh.x))
    return false;

  size_t output_stride = 1;
  size_t input_stride = 1;
  for (int i = reduction_dim_idx; i < output.num_dims; ++i) {
    output_stride *= output.dim[i];
    input_stride *= input.dim[i];
  }
  int reduction_factor =
      input.dim[reduction_dim_idx] / output.dim[reduction_dim_idx];
  if (output_stride * static_cast<size_t>(reduction_factor) != input_stride)
    return false;

  size_t count = output.num_elements();
  for (unsigned rank = 0; rank < mesh.x; ++rank) {
    char *base = dmm->fp_base_ptr[rank];
    if (!base)
      return false;
    auto *src = reinterpret_cast<type::FPType *>(base + input.fp_offset);
    auto *dst = reinterpret_cast<type::FPType *>(base + output.fp_offset);
    for (size_t i = 0; i < count; ++i) {
      type::FPType result = 0;
      size_t n = i / output_stride;
      size_t m = i % output_stride;
      for (int k = 0; k < reduction_factor; ++k) {
        type::FPType value =
            src[n * input_stride + m + static_cast<size_t>(k) * output_stride];
        result = utils::compute_add_fingerprint(result, value);
      }
      dst[i] = result;
    }
  }
  return true;
}
#elif defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNReductionOp::fingerprint(void) {
  // Ascend keeps the historical host no-op until a real fingerprint lands.
  return true;
}
#endif

} // namespace kernel
} // namespace yirage
