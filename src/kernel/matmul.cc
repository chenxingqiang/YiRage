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

#include "kernel/matmul.h"
#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
#include "layout.h"
#include "utils/fingerprint_functions.h"
#include "utils/hash_utils.h"
#include <cassert>
#include <iostream>
#include <stdexcept>

namespace yirage {
namespace kernel {

namespace {

bool kn_matmul_output_shape(DTensor const &A, DTensor const &B, DTensor &C) {
  int const nd_a = A.num_dims;
  int const nd_b = B.num_dims;
  if (nd_a < 2 || nd_b < 2 || nd_a > config::MAX_TENSOR_DIMS ||
      nd_b > config::MAX_TENSOR_DIMS) {
    return false;
  }
  if (A.dim[nd_a - 1] != B.dim[nd_b - 2]) {
    return false;
  }
  if (nd_a == nd_b) {
    for (int i = 0; i < nd_a - 2; ++i) {
      if (A.dim[i] != B.dim[i]) {
        return false;
      }
    }
    C.num_dims = nd_a;
    for (int i = 0; i < nd_a; ++i) {
      C.dim[i] = A.dim[i];
    }
    C.dim[nd_a - 1] = B.dim[nd_b - 1];
    return true;
  }
  if (nd_a == nd_b + 1) {
    for (int i = 0; i < nd_b - 2; ++i) {
      if (A.dim[i] != B.dim[i]) {
        return false;
      }
    }
    C.num_dims = nd_a;
    for (int i = 0; i < nd_a - 1; ++i) {
      C.dim[i] = A.dim[i];
    }
    C.dim[nd_a - 1] = B.dim[nd_b - 1];
    return true;
  }
  return false;
}

} // namespace

DTensor Graph::matmul(DTensor const &A, DTensor const &B) {
  KNOperator *op = create_matmul_op(A, B);
  if (op == nullptr) {
    throw std::invalid_argument(
        "kernel::Graph::matmul: incompatible operands (inner dimension or "
        "batch "
        "shape mismatch, dtype/layout issue, or output allocation failed)");
  }
  operators.push_back(op);
  DTensor output = op->output_tensors[0];
  return output;
}

DTensor *Graph::matmul(DTensor const *A, DTensor const *B) {
  KNOperator *op = create_matmul_op(*A, *B);
  if (op == nullptr) {
    throw std::invalid_argument(
        "kernel::Graph::matmul: incompatible operands (inner dimension or "
        "batch "
        "shape mismatch, dtype/layout issue, or output allocation failed)");
  }
  operators.push_back(op);
  return &op->output_tensors[0];
}

KNOperator *Graph::create_matmul_op(DTensor const &A, DTensor const &B) {
  DTensor C;
  if (!kn_matmul_output_shape(A, B, C)) {
    return nullptr;
  }
  C.data_type = A.data_type;

  if (!can_allocate(C)) {
    return nullptr;
  }

  KNMatmulOp *op = new KNMatmulOp(this, A, B);
  return op;
}

KNMatmulOp::KNMatmulOp(Graph *_kgraph, DTensor const &A, DTensor const &B)
    : KNOperator(_kgraph, yirage::type::KN_MATMUL_OP, A, B) {
  DTensor C;
  if (!kn_matmul_output_shape(A, B, C))
    throw std::invalid_argument("Invalid MatMul operand shapes");
  // Currently only support row-major output
  // to be consistent with cutlass
  C.layout = yirage::layout::DmemRowMajor;
  C.data_type = A.data_type;
  C.owner_op = this;
  C.owner_ts_idx = 0;
  C.guid = DTensor::next_guid++;
  kgraph->allocate(C);
  assert(output_tensors.size() == 0);
  output_tensors.push_back(C);
}

KNMatmulOp::~KNMatmulOp() {
  for (int i = output_tensors.size() - 1; i >= 0; i--) {
    kgraph->free(output_tensors[i]);
  }
}

KNMatmulOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"output_tensors", output_tensors}};
}

void from_json(json const &j, KNMatmulOp &op) {
  j.at("op_type").get_to(op.op_type);
  j.at("input_tensors").get_to(op.input_tensors);
  j.at("output_tensors").get_to(op.output_tensors);
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) ||                                     \
    defined(YIRAGE_FINGERPRINT_USE_CUDA) ||                                    \
    defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNMatmulOp::fingerprint(void) {
  auto mesh = kgraph->gpu_dim;
  if (kgraph->disable_fingerprint || input_tensors.size() != 2 ||
      output_tensors.size() != 1 || !mesh.x ||
      mesh.x > config::MAX_NUM_DEVICES || mesh.y != 1 || mesh.z != 1)
    return false;
  auto const &a = input_tensors[0];
  auto const &b = input_tensors[1];
  auto const &c = output_tensors[0];
  DTensor expected;
  if (!kn_matmul_output_shape(a, b, expected) ||
      c.num_dims != expected.num_dims)
    return false;
  for (int d = 0; d < c.num_dims; ++d)
    if (c.dim[d] != expected.dim[d])
      return false;
#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
  if (!disjoint_fingerprint_storage(a, c) ||
      !disjoint_fingerprint_storage(b, c))
    return false;
#else
  if (a.fp_offset < 0 || b.fp_offset < 0 || c.fp_offset < 0)
    return false;
#endif

  // Only shared prefix dimensions advance the RHS. Fold an extra LHS
  // dimension into M so all its rows use the same weight matrix.
  int batches = 1;
  for (int d = 0; d < b.num_dims - 2; ++d)
    batches *= b.dim[d];
  int m = a.dim[a.num_dims - 2];
  if (a.num_dims == b.num_dims + 1)
    m *= a.dim[a.num_dims - 3];
  int n = b.dim[b.num_dims - 1];
  int k = a.dim[a.num_dims - 1];
  auto *manager = DeviceMemoryManager::get_instance();
  for (unsigned rank = 0; rank < mesh.x; ++rank) {
    char *base = manager->fp_base_ptr[rank];
    if (!base)
      return false;
    auto *lhs = reinterpret_cast<type::FPType *>(base + a.fp_offset);
    auto *rhs = reinterpret_cast<type::FPType *>(base + b.fp_offset);
    auto *out = reinterpret_cast<type::FPType *>(base + c.fp_offset);
#ifdef YIRAGE_FINGERPRINT_USE_CUDA
    if (!launch_matmul_fingerprint(lhs, rhs, out, batches, m, n, k,
                                   manager->gpu_id))
      return false;
#else
    utils::compute_matmul_fingerprint(lhs, rhs, out, batches, m, n, k);
#endif
  }
  return true;
}
#endif

} // namespace kernel
} // namespace yirage
