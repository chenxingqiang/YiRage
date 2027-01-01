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

#include "kernel/element_unary.h"
#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
#include "layout.h"
#include "utils/fingerprint_functions.h"
#include "utils/hash_utils.h"
#include <cassert>

namespace yirage {
namespace kernel {

DTensor Graph::exp(DTensor const &input) {
  return elementunary(input, yirage::type::KN_EXP_OP);
}

DTensor *Graph::exp(DTensor const *input) {
  return elementunary(input, yirage::type::KN_EXP_OP);
}

DTensor Graph::square(DTensor const &input) {
  return elementunary(input, yirage::type::KN_SQUARE_OP);
}

DTensor *Graph::square(DTensor const *input) {
  return elementunary(input, yirage::type::KN_SQUARE_OP);
}

DTensor Graph::sqrt(DTensor const &input) {
  return elementunary(input, yirage::type::KN_SQRT_OP);
}

DTensor *Graph::sqrt(DTensor const *input) {
  return elementunary(input, yirage::type::KN_SQRT_OP);
}

DTensor Graph::silu(DTensor const &input) {
  return elementunary(input, yirage::type::KN_SILU_OP);
}

DTensor *Graph::silu(DTensor const *input) {
  return elementunary(input, yirage::type::KN_SILU_OP);
}

DTensor Graph::gelu(DTensor const &input) {
  return elementunary(input, yirage::type::KN_GELU_OP);
}

DTensor *Graph::gelu(DTensor const *input) {
  return elementunary(input, yirage::type::KN_GELU_OP);
}

DTensor Graph::relu(DTensor const &input) {
  return elementunary(input, yirage::type::KN_RELU_OP);
}

DTensor *Graph::relu(DTensor const *input) {
  return elementunary(input, yirage::type::KN_RELU_OP);
}

DTensor Graph::sigmoid(DTensor const &input) {
  return elementunary(input, yirage::type::KN_SIGMOID_OP);
}

DTensor *Graph::sigmoid(DTensor const *input) {
  return elementunary(input, yirage::type::KN_SIGMOID_OP);
}

DTensor Graph::log(DTensor const &input) {
  return elementunary(input, yirage::type::KN_LOG_OP);
}

DTensor *Graph::log(DTensor const *input) {
  return elementunary(input, yirage::type::KN_LOG_OP);
}

DTensor Graph::clamp(DTensor const &input, float const &min_val,
                     float const &max_val) {
  type::CLAMP_MIN_MAX["min_val"] = min_val;
  type::CLAMP_MIN_MAX["max_val"] = max_val;
  return elementunary_clamp(input, min_val, max_val);
}

DTensor *Graph::clamp(DTensor const *input, float const &min_val,
                      float const &max_val) {
  type::CLAMP_MIN_MAX["min_val"] = min_val;
  type::CLAMP_MIN_MAX["max_val"] = max_val;
  return elementunary_clamp(input, min_val, max_val);
}

DTensor Graph::mul_scalar(DTensor const &input, float const &scalar) {
  KNOperator *op =
      create_elementunary_op(input, yirage::type::KN_MUL_SCALAR_OP, scalar);
  assert(op != nullptr);
  operators.push_back(op);
  assert(op->output_tensors.size() == 1);
  return op->output_tensors[0];
}

DTensor *Graph::mul_scalar(DTensor const *input, float const &scalar) {
  KNOperator *op =
      create_elementunary_op(*input, yirage::type::KN_MUL_SCALAR_OP, scalar);
  assert(op != nullptr);
  operators.push_back(op);
  assert(op->output_tensors.size() == 1);
  return &op->output_tensors[0];
}

DTensor Graph::elementunary_clamp(DTensor const &input, float const &min_val,
                                  float const &max_val) {
  KNOperator *op = create_elementunary_clamp_op(input, min_val, max_val);
  assert(op != nullptr);
  operators.push_back(op);
  assert(op->output_tensors.size() == 1);
  DTensor output = op->output_tensors[0];
  return output;
}

DTensor *Graph::elementunary_clamp(DTensor const *input, float const &min_val,
                                   float const &max_val) {
  KNOperator *op = create_elementunary_clamp_op(*input, min_val, max_val);
  assert(op != nullptr);
  operators.push_back(op);
  assert(op->output_tensors.size() == 1);
  return &op->output_tensors[0];
}

KNOperator *Graph::create_elementunary_clamp_op(DTensor const &input,
                                                float const &min_val,
                                                float const &max_val) {
  if (!can_allocate(input)) {
    return nullptr;
  }

  KNElementUnaryOp *op = new KNClampUnaryOp(this, input, min_val, max_val);

  return op;
}

DTensor Graph::elementunary(DTensor const &input,
                            yirage::type::KNOperatorType type) {
  KNOperator *op = create_elementunary_op(input, type);
  assert(op != nullptr);
  operators.push_back(op);
  assert(op->output_tensors.size() == 1);
  DTensor output = op->output_tensors[0];
  return output;
}

DTensor *Graph::elementunary(DTensor const *input,
                             yirage::type::KNOperatorType type) {
  KNOperator *op = create_elementunary_op(*input, type);
  assert(op != nullptr);
  operators.push_back(op);
  assert(op->output_tensors.size() == 1);
  return &op->output_tensors[0];
}

KNOperator *Graph::create_elementunary_op(DTensor const &input,
                                          yirage::type::KNOperatorType type,
                                          float scalar) {
  if (!can_allocate(input)) {
    return nullptr;
  }

  KNElementUnaryOp *op = new KNElementUnaryOp(this, input, type, scalar);

  return op;
}

KNClampUnaryOp::KNClampUnaryOp(Graph *_kgraph, DTensor const &input,
                               float min_val, float max_val)
    : KNElementUnaryOp(_kgraph, input, yirage::type::KN_CLAMP_OP, 0.0f),
      min_val(min_val), max_val(max_val) {}

KNClampUnaryOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"output_tensors", output_tensors},
              {"min_val", min_val},
              {"max_val", max_val}};
}

bool kn_operator_clamp_bounds(KNOperator const *op, float *min_val,
                              float *max_val) {
  if (op == nullptr || op->op_type != yirage::type::KN_CLAMP_OP) {
    return false;
  }
  auto const *cop = static_cast<KNClampUnaryOp const *>(op);
  *min_val = cop->min_val;
  *max_val = cop->max_val;
  return true;
}

bool kn_operator_mul_scalar_value(KNOperator const *op, float *scalar) {
  if (op == nullptr || op->op_type != yirage::type::KN_MUL_SCALAR_OP) {
    return false;
  }
  *scalar = static_cast<KNElementUnaryOp const *>(op)->scalar;
  return true;
}

KNElementUnaryOp::KNElementUnaryOp(Graph *_kgraph, DTensor const &input,
                                   yirage::type::KNOperatorType type,
                                   float scalar)
    : yirage::kernel::KNOperator(_kgraph, type, input), scalar(scalar) {
  DTensor output = input;
  output.owner_op = this;
  output.owner_ts_idx = 0;
  output.guid = DTensor::next_guid++;
  kgraph->allocate(output);
  assert(output_tensors.size() == 0);
  output_tensors.push_back(output);
}

KNElementUnaryOp::~KNElementUnaryOp() {
  for (int i = output_tensors.size() - 1; i >= 0; i--) {
    kgraph->free(output_tensors[i]);
  }
}

KNElementUnaryOp::operator json() const {
  json j{{"op_type", op_type},
         {"input_tensors", input_tensors},
         {"output_tensors", output_tensors}};
  if (op_type == yirage::type::KN_MUL_SCALAR_OP) {
    j["scalar"] = scalar;
  }
  return j;
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU)
bool KNElementUnaryOp::fingerprint(void) {
  auto mesh = kgraph->gpu_dim;
  if (kgraph->disable_fingerprint || input_tensors.size() != 1 ||
      output_tensors.size() != 1 || !mesh.x ||
      mesh.x > config::MAX_NUM_DEVICES || mesh.y != 1 || mesh.z != 1)
    return false;
  auto const &input = input_tensors[0];
  auto const &output = output_tensors[0];
  if (!separate_fingerprint_buffers(input, output) ||
      input.num_elements() != output.num_elements())
    return false;

  using namespace yirage::type;
  switch (op_type) {
  case KN_EXP_OP:
  case KN_SQUARE_OP:
  case KN_SQRT_OP:
  case KN_SILU_OP:
  case KN_GELU_OP:
  case KN_RELU_OP:
  case KN_CLAMP_OP:
  case KN_MUL_SCALAR_OP:
    break;
  default:
    return false;
  }

  DeviceMemoryManager *dmm = DeviceMemoryManager::get_instance();
  if (!dmm->ensure_fingerprint_ranks(mesh.x) ||
      dmm->exp_lookup_table == nullptr || dmm->sqrt_p_lookup_table == nullptr ||
      dmm->sqrt_q_lookup_table == nullptr)
    return false;

  size_t count = input.num_elements();
  FPType scalar_fp =
      static_cast<FPType>(scalar * 1000) % config::FP_PQ;
  for (unsigned rank = 0; rank < mesh.x; ++rank) {
    char *base = dmm->fp_base_ptr[rank];
    if (!base)
      return false;
    auto *src = reinterpret_cast<FPType *>(base + input.fp_offset);
    auto *dst = reinterpret_cast<FPType *>(base + output.fp_offset);
    for (size_t i = 0; i < count; ++i) {
      switch (op_type) {
      case KN_EXP_OP:
        dst[i] = utils::compute_exp_fingerprint(src[i], dmm->exp_lookup_table);
        break;
      case KN_SQUARE_OP:
        dst[i] = utils::compute_square_fingerprint(src[i]);
        break;
      case KN_SQRT_OP:
        dst[i] = utils::compute_sqrt_fingerprint(
            src[i], dmm->sqrt_p_lookup_table, dmm->sqrt_q_lookup_table);
        break;
      case KN_SILU_OP:
        dst[i] = utils::compute_silu_fingerprint(src[i], dmm->exp_lookup_table);
        break;
      case KN_GELU_OP:
        dst[i] = utils::compute_gelu_fingerprint(src[i], dmm->exp_lookup_table);
        break;
      case KN_RELU_OP:
        dst[i] = utils::compute_relu_fingerprint(src[i]);
        break;
      case KN_CLAMP_OP:
        dst[i] = utils::compute_clamp_fingerprint(src[i]);
        break;
      case KN_MUL_SCALAR_OP:
        dst[i] = utils::compute_mul_fingerprint(src[i], scalar_fp);
        break;
      default:
        return false;
      }
    }
  }
  return true;
}
#elif defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNElementUnaryOp::fingerprint(void) {
  // Ascend keeps the historical host no-op until a real fingerprint lands.
  return true;
}
#endif

} // namespace kernel
} // namespace yirage
