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

#include "kernel/all_reduce.h"
#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
#include "layout.h"
#include "utils/fingerprint_functions.h"
#include "utils/hash_utils.h"
#include <cassert>
#include <iostream>
#include <vector>

namespace yirage {
namespace kernel {

DTensor Graph::all_reduce(DTensor const &input, bool inplace) {
  KNOperator *op = create_all_reduce_op(input, inplace);
  assert(op != nullptr);
  operators.push_back(op);
  DTensor output = op->output_tensors[0];
  return output;
}

DTensor *Graph::all_reduce(DTensor const *input, bool inplace) {
  KNOperator *op = create_all_reduce_op(*input, inplace);
  assert(op != nullptr);
  operators.push_back(op);
  return &op->output_tensors[0];
}

KNOperator *Graph::create_all_reduce_op(DTensor const &input, bool inplace) {
  // We do inplace allreduce
  KNAllReduceOp *op = new KNAllReduceOp(this, input, inplace);
  return op;
}

KNAllReduceOp::KNAllReduceOp(Graph *_kgraph, DTensor const &input,
                             bool _inplace)
    : KNOperator(_kgraph, yirage::type::KN_ALLREDUCE_OP, input),
      inplace(_inplace) {
  DTensor output;
  output = input;
  output.owner_op = this;
  output.owner_ts_idx = 0;
  output.guid = DTensor::next_guid++;
  if (inplace) {
    // Assert that the data_offset and fp_offset are
    // identical to these of the input
    assert(output.data_offset == input.data_offset);
    assert(output.fp_offset == input.fp_offset);
  } else {
    kgraph->allocate(output);
  }
  output_tensors.push_back(output);
}

KNAllReduceOp::~KNAllReduceOp() {
  if (!inplace) {
    kgraph->free(output_tensors[0]);
  }
}

KNAllReduceOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"output_tensors", output_tensors},
              {"inplace", inplace}};
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU)
bool KNAllReduceOp::fingerprint(void) {
  auto mesh = kgraph->gpu_dim;
  if (kgraph->disable_fingerprint || input_tensors.size() != 1 ||
      output_tensors.size() != 1 || !mesh.x ||
      mesh.x > config::MAX_NUM_DEVICES || mesh.y != 1 || mesh.z != 1)
    return false;
  auto const &input = input_tensors[0];
  auto const &output = output_tensors[0];
  if (input.num_elements() != output.num_elements() ||
      !valid_fingerprint_buffer(input) || !valid_fingerprint_buffer(output))
    return false;
  if (inplace) {
    if (input.fp_offset != output.fp_offset)
      return false;
  } else if (!separate_fingerprint_buffers(input, output)) {
    return false;
  }

  DeviceMemoryManager *dmm = DeviceMemoryManager::get_instance();
  if (!dmm->ensure_fingerprint_ranks(mesh.x))
    return false;

  size_t count = input.num_elements();
  std::vector<type::FPType *> inputs(mesh.x, nullptr);
  std::vector<type::FPType *> outputs(mesh.x, nullptr);
  for (unsigned rank = 0; rank < mesh.x; ++rank) {
    char *base = dmm->fp_base_ptr[rank];
    if (!base)
      return false;
    inputs[rank] = reinterpret_cast<type::FPType *>(base + input.fp_offset);
    outputs[rank] = reinterpret_cast<type::FPType *>(base + output.fp_offset);
  }
  for (size_t i = 0; i < count; ++i) {
    type::FPType sum = 0;
    for (unsigned rank = 0; rank < mesh.x; ++rank)
      sum = utils::compute_add_fingerprint(sum, inputs[rank][i]);
    for (unsigned rank = 0; rank < mesh.x; ++rank)
      outputs[rank][i] = sum;
  }
  return true;
}
#elif defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNAllReduceOp::fingerprint(void) {
  // Ascend keeps the historical host no-op until a real fingerprint lands.
  return true;
}
#endif

} // namespace kernel
} // namespace yirage
