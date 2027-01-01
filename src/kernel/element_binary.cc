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

#include "kernel/element_binary.h"
#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
#include "layout.h"
#include "utils/fingerprint_functions.h"
#include "utils/hash_utils.h"
#include <cassert>

namespace yirage {
namespace kernel {

DTensor Graph::add(DTensor const &input1, DTensor const &input2) {
  return elementbinary(input1, input2, yirage::type::KN_ADD_OP);
}

DTensor *Graph::add(DTensor const *input1, DTensor const *input2) {
  return elementbinary(input1, input2, yirage::type::KN_ADD_OP);
}

DTensor Graph::sub(DTensor const &input1, DTensor const &input2) {
  return elementbinary(input1, input2, yirage::type::KN_SUB_OP);
}

DTensor *Graph::sub(DTensor const *input1, DTensor const *input2) {
  return elementbinary(input1, input2, yirage::type::KN_SUB_OP);
}

DTensor Graph::mul(DTensor const &input1, DTensor const &input2) {
  return elementbinary(input1, input2, yirage::type::KN_MUL_OP);
}

DTensor *Graph::mul(DTensor const *input1, DTensor const *input2) {
  return elementbinary(input1, input2, yirage::type::KN_MUL_OP);
}

DTensor Graph::div(DTensor const &input1, DTensor const &input2) {
  return elementbinary(input1, input2, yirage::type::KN_DIV_OP);
}

DTensor *Graph::div(DTensor const *input1, DTensor const *input2) {
  return elementbinary(input1, input2, yirage::type::KN_DIV_OP);
}

DTensor Graph::pow(DTensor const &input1, DTensor const &input2) {
  return elementbinary(input1, input2, yirage::type::KN_POW_OP);
}

DTensor *Graph::pow(DTensor const *input1, DTensor const *input2) {
  return elementbinary(input1, input2, yirage::type::KN_POW_OP);
}

DTensor Graph::elementbinary(DTensor const &input1, DTensor const &input2,
                             yirage::type::KNOperatorType type) {
  KNOperator *op = create_elementbinary_op(input1, input2, type);
  assert(op != nullptr);
  operators.push_back(op);
  assert(op->output_tensors.size() == 1);
  DTensor output = op->output_tensors[0];
  return output;
}

DTensor *Graph::elementbinary(DTensor const *input1, DTensor const *input2,
                              yirage::type::KNOperatorType type) {
  DTensor output = elementbinary(*input1, *input2, type);
  return &(output.owner_op->output_tensors[0]);
}

KNOperator *Graph::create_elementbinary_op(DTensor const &input1,
                                           DTensor const &input2,
                                           yirage::type::KNOperatorType type) {
  // DeviceMemoryManager *dmm = DeviceMemoryManager::get_instance();
  if (input1.num_dims != input2.num_dims) {
    return nullptr;
  }
  for (int i = 0; i < input1.num_dims; i++) {
    if (input1.dim[i] != input2.dim[i] && input1.dim[i] > 1 &&
        input2.dim[i] > 1) {
      return nullptr;
    }
  }
  DTensor output = input1;
  for (int i = 0; i < output.num_dims; i++) {
    output.dim[i] = std::max(input1.dim[i], input2.dim[i]);
  }

  if (!can_allocate(output)) {
    return nullptr;
  }

  KNElementBinaryOp *op = new KNElementBinaryOp(this, input1, input2, type);
  return op;
}

KNElementBinaryOp::KNElementBinaryOp(Graph *_kgraph, DTensor const &input1,
                                     DTensor const &input2,
                                     yirage::type::KNOperatorType type)
    : yirage::kernel::KNOperator(_kgraph, type, input1, input2) {
  assert(input1.num_dims == input2.num_dims);
  for (int i = 0; i < input1.num_dims; i++) {
    if (input1.dim[i] != input2.dim[i]) {
      assert(input1.dim[i] == 1 || input2.dim[i] == 1);
    }
  }
  DTensor output = input1;
  for (int i = 0; i < output.num_dims; i++) {
    output.dim[i] = std::max(input1.dim[i], input2.dim[i]);
  }
  output.owner_op = this;
  output.owner_ts_idx = 0;
  output.guid = DTensor::next_guid++;
  kgraph->allocate(output);
  assert(output_tensors.size() == 0);
  output_tensors.push_back(output);
}

KNElementBinaryOp::~KNElementBinaryOp() {
  for (int i = output_tensors.size() - 1; i >= 0; i--) {
    kgraph->free(output_tensors[i]);
  }
}

KNElementBinaryOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"output_tensors", output_tensors}};
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU)
namespace {
size_t broadcast_fingerprint_index(DTensor const &input, DTensor const &output,
                                   size_t linear) {
  size_t index = 0;
  size_t stride = 1;
  for (int d = output.num_dims - 1; d >= 0; --d) {
    int coord = static_cast<int>(linear % output.dim[d]);
    linear /= output.dim[d];
    int src = input.dim[d] == 1 ? 0 : coord;
    index += static_cast<size_t>(src) * stride;
    stride *= input.dim[d];
  }
  return index;
}

type::FPType sub_fingerprint(type::FPType a, type::FPType b) {
  uint32_t x = a;
  uint32_t y = b % config::FP_PQ;
  return static_cast<type::FPType>((x + config::FP_PQ - y) % config::FP_PQ);
}
} // namespace

bool KNElementBinaryOp::fingerprint(void) {
  auto mesh = kgraph->gpu_dim;
  if (kgraph->disable_fingerprint || input_tensors.size() != 2 ||
      output_tensors.size() != 1 || !mesh.x ||
      mesh.x > config::MAX_NUM_DEVICES || mesh.y != 1 || mesh.z != 1)
    return false;
  auto const &lhs = input_tensors[0];
  auto const &rhs = input_tensors[1];
  auto const &out = output_tensors[0];
  if (lhs.num_dims != out.num_dims || rhs.num_dims != out.num_dims ||
      !disjoint_fingerprint_storage(lhs, out) ||
      !disjoint_fingerprint_storage(rhs, out))
    return false;
  for (int d = 0; d < out.num_dims; ++d) {
    if ((lhs.dim[d] != out.dim[d] && lhs.dim[d] != 1) ||
        (rhs.dim[d] != out.dim[d] && rhs.dim[d] != 1))
      return false;
  }

  using namespace yirage::type;
  switch (op_type) {
  case KN_ADD_OP:
  case KN_SUB_OP:
  case KN_MUL_OP:
  case KN_DIV_OP:
  case KN_POW_OP:
    break;
  default:
    return false;
  }

  DeviceMemoryManager *dmm = DeviceMemoryManager::get_instance();
  if (!dmm->ensure_fingerprint_ranks(mesh.x) ||
      dmm->div_p_lookup_table == nullptr || dmm->div_q_lookup_table == nullptr)
    return false;

  size_t count = out.num_elements();
  for (unsigned rank = 0; rank < mesh.x; ++rank) {
    char *base = dmm->fp_base_ptr[rank];
    if (!base)
      return false;
    auto *a = reinterpret_cast<FPType *>(base + lhs.fp_offset);
    auto *b = reinterpret_cast<FPType *>(base + rhs.fp_offset);
    auto *c = reinterpret_cast<FPType *>(base + out.fp_offset);
    for (size_t i = 0; i < count; ++i) {
      FPType x = a[broadcast_fingerprint_index(lhs, out, i)];
      FPType y = b[broadcast_fingerprint_index(rhs, out, i)];
      switch (op_type) {
      case KN_ADD_OP:
        c[i] = utils::compute_add_fingerprint(x, y);
        break;
      case KN_SUB_OP:
        c[i] = sub_fingerprint(x, y);
        break;
      case KN_MUL_OP:
        c[i] = utils::compute_mul_fingerprint(x, y);
        break;
      case KN_DIV_OP:
        c[i] = utils::compute_div_fingerprint(x, y, dmm->div_p_lookup_table,
                                              dmm->div_q_lookup_table);
        break;
      case KN_POW_OP:
        c[i] = utils::compute_pow_fingerprint(x, y);
        break;
      default:
        return false;
      }
    }
  }
  return true;
}
#elif defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNElementBinaryOp::fingerprint(void) {
  // Ascend keeps the historical host no-op until a real fingerprint lands.
  return true;
}
#endif

} // namespace kernel
} // namespace yirage
