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

#include "kernel/customized.h"
#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
#include "threadblock/chunk.h"
#include "threadblock/concat.h"
#include "threadblock/element_unary.h"
#include "threadblock/graph.h"
#include "threadblock/operator.h"
#include "threadblock/reduction.h"
#include "threadblock/smem_tensor.h"
#include "threadblock/split.h"
#include "utils/fingerprint_functions.h"
#include "utils/hash_utils.h"
#ifdef _OPENMP
#include "omp.h"
#endif
#include <cassert>

namespace yirage {
namespace kernel {

using yirage::threadblock::STensor;

std::vector<DTensor> Graph::customized(std::vector<DTensor> const &inputs,
                                       threadblock::Graph const &bgraph) {
  KNOperator *op = create_customized_op(inputs, bgraph);
  assert(op != nullptr);
  operators.push_back(op);
  return op->output_tensors;
}

int Graph::customized(std::vector<DTensor const *> _inputs, DTensor **outputs,
                      yirage::threadblock::Graph const *bgraph) {
  std::vector<DTensor> inputs;
  for (auto const &t : _inputs) {
    inputs.push_back(t == nullptr ? DTensor::EMPTY_TENSOR : *t);
  }
  KNOperator *op = create_customized_op(inputs, *bgraph);
  assert(op != nullptr);
  operators.push_back(op);
  for (size_t i = 0; i < op->output_tensors.size(); i++) {
    outputs[i] = &op->output_tensors[i];
  }
  return op->output_tensors.size();
}

KNOperator *Graph::create_customized_op(std::vector<DTensor> const &inputs,
                                        threadblock::Graph const &_graph) {
  // Assert that _graph's dtensor inputs align with inputs
  {
    int num_inputs = 0;
    for (auto const &op : _graph.operators) {
      if (op->op_type == yirage::type::TB_INPUT_OP) {
        yirage::threadblock::TBInputOp const *input_op =
            static_cast<yirage::threadblock::TBInputOp const *>(op);
        assert(inputs[num_inputs] == input_op->dtensor);
        num_inputs++;
      }
    }
    assert(num_inputs == (int)inputs.size());
  }
  // Calculate fingerprint sizes
  size_t output_data_size = 0, output_fp_size = 0;
  for (threadblock::TBOperator *op : _graph.operators) {
    if (op->op_type == type::TBOperatorType::TB_OUTPUT_OP) {
      output_data_size +=
          static_cast<threadblock::TBOutputOp *>(op)->dtensor.data_size();
      output_fp_size += static_cast<threadblock::TBOutputOp *>(op)
                            ->dtensor.fingerprint_size();
    }
  }

  if (!can_allocate(output_data_size, output_fp_size)) {
    return nullptr;
  }

  KNCustomizedOp *op = new KNCustomizedOp(this, inputs, _graph);
  return op;
}

KNCustomizedOp::KNCustomizedOp(yirage::kernel::Graph *_kgraph,
                               std::vector<DTensor> const &_inputs,
                               yirage::threadblock::Graph const &_graph)
    : KNOperator(_kgraph, yirage::type::KN_CUSTOMIZED_OP, _inputs),
      bgraph(_graph.grid_dim, _graph.block_dim, _graph.forloop_range,
             _graph.reduction_dimx) {
  size_t input_idx = 0;
  for (auto const &op : _graph.operators) {
    std::vector<STensor> my_inputs;
    std::vector<std::pair<int, int>> indices;
    for (size_t i = 0; i < op->input_tensors.size(); i++) {
      int op_idx = -1, ts_idx = op->input_tensors[i].owner_ts_idx;
      for (size_t l = 0; l < _graph.operators.size(); l++) {
        if (_graph.operators[l] == op->input_tensors[i].owner_op) {
          assert(op_idx == -1);
          op_idx = static_cast<int>(l);
        }
      }
      assert(op_idx != -1);
      my_inputs.push_back(bgraph.operators[op_idx]->output_tensors[ts_idx]);
      indices.push_back({op_idx, ts_idx});
    }
    switch (op->op_type) {
    case yirage::type::TB_INPUT_OP: {
      assert(my_inputs.size() == 0);
      yirage::threadblock::TBInputOp *input_op =
          static_cast<yirage::threadblock::TBInputOp *>(op);
      DTensor const &dtensor = _inputs[input_idx++];
      bgraph.new_input(dtensor, input_op->input_map, input_op->forloop_dim,
                       input_op->output_tensors[0].layout,
                       input_op->output_tensors[0].store_in_dmem);
      break;
    }
    case yirage::type::TB_OUTPUT_OP: {
      assert(my_inputs.size() == 1);
      yirage::threadblock::TBOutputOp *output_op =
          static_cast<yirage::threadblock::TBOutputOp *>(op);
      DTensor dtensor =
          bgraph.mark_output(my_inputs[0], output_op->output_map,
                             output_op->forloop_dim, output_op->epilogue);
      dtensor.owner_op = this;
      dtensor.owner_ts_idx = static_cast<int>(output_tensors.size());
      dtensor.guid = DTensor::next_guid++;
      // DeviceMemoryManager *dmm = DeviceMemoryManager::get_instance();
      // dmm->allocate(dtensor);
      kgraph->allocate(dtensor);
      // Update dtensor saved by the output operator
      {
        assert(bgraph.operators.back()->op_type == yirage::type::TB_OUTPUT_OP);
        yirage::threadblock::TBOutputOp *output =
            static_cast<yirage::threadblock::TBOutputOp *>(
                bgraph.operators.back());
        output->dtensor = dtensor;
      }
      output_tensors.push_back(dtensor);
      break;
    }
    case yirage::type::TB_MATMUL_OP: {
      assert(my_inputs.size() == 2);
      bgraph.matmul(my_inputs[0], my_inputs[1]);
      break;
    }
    case yirage::type::TB_CLAMP_OP: {
      assert(my_inputs.size() == 1);
      if (auto const *clamp_op =
              dynamic_cast<yirage::threadblock::TBClampUnaryOp const *>(op)) {
        bgraph.elementunary_clamp(my_inputs[0], clamp_op->min_val,
                                  clamp_op->max_val);
      } else {
        assert(!type::CLAMP_MIN_MAX.empty());
        bgraph.elementunary_clamp(my_inputs[0],
                                  type::CLAMP_MIN_MAX.at("min_val"),
                                  type::CLAMP_MIN_MAX.at("max_val"));
      }
      break;
    }
    case yirage::type::TB_EXP_OP:
    case yirage::type::TB_SQUARE_OP:
    case yirage::type::TB_SQRT_OP:
    case yirage::type::TB_SILU_OP:
    case yirage::type::TB_GELU_OP:
    case yirage::type::TB_RELU_OP:
    case yirage::type::TB_SIGMOID_OP:
    case yirage::type::TB_LOG_OP:
    case yirage::type::TB_MUL_SCALAR_OP: {
      assert(my_inputs.size() == 1);
      yirage::threadblock::TBElementUnaryOp const *cur_op =
          dynamic_cast<yirage::threadblock::TBElementUnaryOp const *>(op);
      bgraph.elementunary(my_inputs[0], cur_op->op_type, cur_op->scalar);
      break;
    }
    case yirage::type::TB_ADD_OP:
    case yirage::type::TB_MUL_OP:
    case yirage::type::TB_DIV_OP:
    case yirage::type::TB_SUB_OP:
    case yirage::type::TB_POW_OP: {
      assert(my_inputs.size() == 2);
      bgraph.elementbinary(my_inputs[0], my_inputs[1], op->op_type);
      break;
    }
    case yirage::type::TB_REDUCTION_0_OP:
    case yirage::type::TB_REDUCTION_1_OP:
    case yirage::type::TB_REDUCTION_2_OP: {
      assert(my_inputs.size() == 1);
      int reduce_dim = op->op_type - yirage::type::TB_REDUCTION_0_OP;
      bgraph.reduction(my_inputs[0], reduce_dim);
      break;
    }
    case yirage::type::TB_REDUCTION_0_TO_DIMX_OP:
    case yirage::type::TB_REDUCTION_1_TO_DIMX_OP:
    case yirage::type::TB_REDUCTION_2_TO_DIMX_OP: {
      assert(my_inputs.size() == 1);
      int reduce_dim = op->op_type - yirage::type::TB_REDUCTION_0_TO_DIMX_OP;
      bgraph.reduction_to_dimx(my_inputs[0], reduce_dim);
      break;
    }
    case yirage::type::TB_REDUCTION_0_MAX_OP:
    case yirage::type::TB_REDUCTION_1_MAX_OP:
    case yirage::type::TB_REDUCTION_2_MAX_OP: {
      assert(my_inputs.size() == 1);
      int reduce_dim = op->op_type - yirage::type::TB_REDUCTION_0_MAX_OP;
      bgraph.reduction_max(my_inputs[0], reduce_dim);
      break;
    }
    case yirage::type::TB_RMS_NORM_OP: {
      assert(my_inputs.size() == 1);
      bgraph.rms_norm(my_inputs[0]);
      break;
    }
    case yirage::type::TB_CONCAT_0_OP:
    case yirage::type::TB_CONCAT_1_OP:
    case yirage::type::TB_CONCAT_2_OP: {
      assert(my_inputs.size() == 2);
      int concat_dim = op->op_type - yirage::type::TB_CONCAT_FIRST_OP_ID;
      bgraph.concat(my_inputs[0], my_inputs[1], concat_dim);
      break;
    }
    case yirage::type::TB_SPLIT_0_OP:
    case yirage::type::TB_SPLIT_1_OP:
    case yirage::type::TB_SPLIT_2_OP: {
      assert(my_inputs.size() == 1);
      int split_dim = op->op_type - yirage::type::TB_SPLIT_FIRST_OP_ID;
      auto const *split_op =
          dynamic_cast<yirage::threadblock::TBSplitOp const *>(op);
      assert(split_op != nullptr);
      bgraph.split(my_inputs[0], split_op->split_size, split_dim);
      break;
    }
    case yirage::type::TB_CHUNK_0_OP:
    case yirage::type::TB_CHUNK_1_OP:
    case yirage::type::TB_CHUNK_2_OP: {
      assert(my_inputs.size() == 1);
      int chunk_dim = op->op_type - yirage::type::TB_CHUNK_0_OP;
      auto const *chunk_op =
          dynamic_cast<yirage::threadblock::TBChunkOp const *>(op);
      assert(chunk_op != nullptr);
      bgraph.chunk(my_inputs[0], chunk_op->chunk_size, chunk_dim);
      break;
    }
    case yirage::type::TB_FORLOOP_ACCUM_NO_RED_OP:
    case yirage::type::TB_FORLOOP_ACCUM_RED_LD_SUM_OP:
    case yirage::type::TB_FORLOOP_ACCUM_RED_LD_MEAN_OP:
    case yirage::type::TB_FORLOOP_ACCUM_RED_LD_RMS_OP:
    case yirage::type::TB_FORLOOP_ACCUM_REDTOX_LD_SUM_OP: {
      assert(my_inputs.size() == 1);
      bgraph.forloop_accum(my_inputs[0], op->op_type);
      break;
    }
    case yirage::type::TB_FORLOOP_ACCUM_NO_RED_RESCALE_OP:
    case yirage::type::TB_FORLOOP_ACCUM_RED_LD_SUM_RESCALE_OP: {
      assert(my_inputs.size() == 2);
      bgraph.forloop_accum_rescale(my_inputs[0], my_inputs[1], op->op_type);
      break;
    }
    case yirage::type::TB_FORLOOP_ACCUM_MAX_OP: {
      assert(my_inputs.size() == 1);
      bgraph.forloop_accum_max(my_inputs[0]);
      break;
    }
    default: {
      assert(false && "Unsupported threadblock operator");
    }
    }
  }
}

void KNCustomizedOp::get_bgraph(yirage::threadblock::Graph **bgraph_) {
  *bgraph_ = &(this->bgraph);
}

KNCustomizedOp::~KNCustomizedOp() {
  for (int i = output_tensors.size() - 1; i >= 0; i--) {
    kgraph->free(output_tensors[i]);
  }
}

KNCustomizedOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"output_tensors", output_tensors},
              {"bgraph", bgraph}};
}

namespace {
size_t hash_stensor_owner_independent(threadblock::STensor const &tensor) {
  size_t ret = std::hash<int>()(static_cast<int>(tensor.data_type));
  hash_combine(ret, static_cast<int>(tensor.layout));
  hash_combine(ret, tensor.num_dims);
  for (int i = 0; i < tensor.num_dims; ++i) {
    hash_combine(ret, tensor.dim[i]);
  }
  hash_combine(ret, tensor.after_accum);
  return ret;
}
} // namespace

size_t KNCustomizedOp::get_owner_independent_hash() const {
  size_t ret = KNOperator::get_owner_independent_hash();
  hash_combine(ret, bgraph.grid_dim);
  hash_combine(ret, bgraph.block_dim);
  hash_combine(ret, bgraph.cluster_dim);
  hash_combine(ret, bgraph.forloop_range);
  hash_combine(ret, bgraph.reduction_dimx);
  hash_combine(ret, bgraph.operators.size());
  for (threadblock::TBOperator const *op : bgraph.operators) {
    hash_combine(ret, static_cast<int>(op->op_type));
    hash_combine(ret, op->input_tensors.size());
    for (threadblock::STensor const &tensor : op->input_tensors) {
      hash_combine(ret, hash_stensor_owner_independent(tensor));
    }
    hash_combine(ret, op->output_tensors.size());
    for (threadblock::STensor const &tensor : op->output_tensors) {
      hash_combine(ret, hash_stensor_owner_independent(tensor));
    }
    if (auto const *input =
            dynamic_cast<threadblock::TBInputOp const *>(op)) {
      hash_combine(ret, input->input_map);
      hash_combine(ret, input->forloop_dim);
    } else if (auto const *output =
                   dynamic_cast<threadblock::TBOutputOp const *>(op)) {
      hash_combine(ret, output->output_map);
      hash_combine(ret, output->forloop_dim);
      hash_combine(ret, static_cast<int>(output->epilogue));
    } else if (auto const *clamp =
                   dynamic_cast<threadblock::TBClampUnaryOp const *>(op)) {
      hash_combine(ret, clamp->min_val);
      hash_combine(ret, clamp->max_val);
    } else if (auto const *unary =
                   dynamic_cast<threadblock::TBElementUnaryOp const *>(op)) {
      if (op->op_type == type::TB_MUL_SCALAR_OP) {
        hash_combine(ret, unary->scalar);
      }
    } else if (auto const *split =
                   dynamic_cast<threadblock::TBSplitOp const *>(op)) {
      hash_combine(ret, split->split_size);
      hash_combine(ret, split->split_dim);
    } else if (auto const *concat =
                   dynamic_cast<threadblock::TBConcatOp const *>(op)) {
      hash_combine(ret, concat->concat_dim);
    } else if (auto const *chunk =
                   dynamic_cast<threadblock::TBChunkOp const *>(op)) {
      hash_combine(ret, chunk->chunk_size);
      hash_combine(ret, chunk->chunk_dim);
    }
  }
  return ret;
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) ||                                     \
    defined(YIRAGE_FINGERPRINT_USE_ASCEND)

bool KNCustomizedOp::fingerprint(void) {
  using threadblock::STensor;
  using threadblock::TBOperator;
  using type::FPType;

  kernel::DeviceMemoryManager *dmm =
      kernel::DeviceMemoryManager::get_instance();

  auto nd_idx_to_linear = [](std::vector<size_t> const &indices, int num_dims,
                             int const *dim) {
    size_t linear_idx = 0;
    for (int d = 0; d < num_dims; ++d) {
      assert(indices[d] < dim[d]);
      linear_idx = linear_idx * dim[d] + indices[d];
    }
    return linear_idx;
  };

  auto linear_idx_to_nd = [](size_t idx, int num_dims, int const *dim) {
    std::vector<size_t> indices(num_dims, 0);
    for (int d = num_dims - 1; d >= 0; --d) {
      indices[d] = idx % dim[d];
      idx /= dim[d];
    }
    return indices;
  };

  auto compute_operator = [&](TBOperator const *op, char *smem_buffer,
                              bool is_first_iteration, bool is_last_iteration) {
    assert(op->op_type != yirage::type::TB_INPUT_OP &&
           op->op_type != yirage::type::TB_OUTPUT_OP);
    // Operators after accumulation are only performed on the last iteration
    if (!is_last_iteration && op->input_tensors[0].after_accum) {
      return;
    }
    // Prepare input and output buffers
    std::vector<FPType *> input_buffers, output_buffers;
    for (STensor const &input : op->input_tensors) {
      input_buffers.push_back(
          reinterpret_cast<FPType *>(smem_buffer + input.smem_offset));
    }
    for (STensor const &output : op->output_tensors) {
      output_buffers.push_back(
          reinterpret_cast<FPType *>(smem_buffer + output.smem_offset));
    }
    // Perform the operation
    switch (op->op_type) {
    case type::TB_MATMUL_OP: {
      int M = op->input_tensors[0].dim[0];
      int N = op->input_tensors[1].dim[1];
      int K = op->input_tensors[0].dim[1];
      utils::compute_matmul_fingerprint(input_buffers[0], input_buffers[1],
                                        output_buffers[0], 1, M, N, K);
      break;
    }
    case type::TB_DIV_OP: {
      for (int i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        int input1_stride = 1, input1_idx = 0;
        int input2_stride = 1, input2_idx = 0;
        {
          int idx = i;
          for (int d = op->input_tensors[0].num_dims - 1; d >= 0; --d) {
            input1_idx += (idx % op->input_tensors[0].dim[d]) * input1_stride;
            input1_stride *= op->input_tensors[0].dim[d];
            input2_idx += (idx % op->input_tensors[1].dim[d]) * input2_stride;
            input2_stride *= op->input_tensors[1].dim[d];
            idx /= op->input_tensors[0].dim[d];
          }
        }
        output_buffers[0][i] = utils::compute_div_fingerprint(
            input_buffers[0][input1_idx], input_buffers[1][input2_idx],
            dmm->div_p_lookup_table, dmm->div_q_lookup_table);
      }
      break;
    }
    case type::TB_FORLOOP_ACCUM_NO_RED_OP: {
      if (is_first_iteration) {
        memset(output_buffers[0], 0,
               sizeof(FPType) * op->output_tensors[0].num_elements());
      }
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] = utils::compute_add_fingerprint(
            output_buffers[0][i], input_buffers[0][i]);
      }
      break;
    }
    case type::TB_FORLOOP_ACCUM_RED_LD_RMS_OP: {
      if (is_first_iteration) {
        memset(output_buffers[0], 0,
               sizeof(FPType) * op->output_tensors[0].num_elements());
      }
      size_t reduction_degree =
          op->input_tensors[0].dim[op->input_tensors[0].num_dims - 1];
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        FPType partial_accum_result = 0;
        for (size_t j = 0; j < reduction_degree; ++j) {
          utils::accum_square_fingerprint(
              partial_accum_result, input_buffers[0][i * reduction_degree + j]);
        }
        utils::accum_fingerprint(output_buffers[0][i], partial_accum_result);
      }
      if (is_last_iteration) {
        FPType n = reduction_degree * bgraph.forloop_range % config::FP_PQ;
        for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
          output_buffers[0][i] = utils::compute_div_fingerprint(
              output_buffers[0][i], n, dmm->div_p_lookup_table,
              dmm->div_q_lookup_table);
          output_buffers[0][i] = utils::compute_sqrt_fingerprint(
              output_buffers[0][i], dmm->sqrt_p_lookup_table,
              dmm->sqrt_q_lookup_table);
        }
      }
      break;
    }
    // Element-wise unary operations
    case type::TB_SQUARE_OP: {
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] =
            utils::compute_square_fingerprint(input_buffers[0][i]);
      }
      break;
    }
    case type::TB_SQRT_OP: {
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] = utils::compute_sqrt_fingerprint(
            input_buffers[0][i], dmm->sqrt_p_lookup_table,
            dmm->sqrt_q_lookup_table);
      }
      break;
    }
    case type::TB_EXP_OP: {
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] = utils::compute_exp_fingerprint(
            input_buffers[0][i], dmm->exp_lookup_table);
      }
      break;
    }
    case type::TB_SILU_OP: {
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] = utils::compute_silu_fingerprint(
            input_buffers[0][i], dmm->exp_lookup_table);
      }
      break;
    }
    case type::TB_GELU_OP: {
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] = utils::compute_gelu_fingerprint(
            input_buffers[0][i], dmm->exp_lookup_table);
      }
      break;
    }
    case type::TB_RELU_OP: {
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] =
            utils::compute_relu_fingerprint(input_buffers[0][i]);
      }
      break;
    }
    case type::TB_CLAMP_OP: {
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] =
            utils::compute_clamp_fingerprint(input_buffers[0][i]);
      }
      break;
    }
    // Element-wise binary operations
    case type::TB_ADD_OP: {
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] = utils::compute_add_fingerprint(
            input_buffers[0][i], input_buffers[1][i]);
      }
      break;
    }
    case type::TB_MUL_OP: {
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] = utils::compute_mul_fingerprint(
            input_buffers[0][i], input_buffers[1][i]);
      }
      break;
    }
    // Reduction operations
    case type::TB_REDUCTION_0_OP:
    case type::TB_REDUCTION_1_OP:
    case type::TB_REDUCTION_2_OP: {
      int reduce_dim = op->op_type - type::TB_REDUCTION_0_OP;
      int num_dims = op->input_tensors[0].num_dims;
      int reduce_size = op->input_tensors[0].dim[reduce_dim];
      int outer_size = 1, inner_size = 1;
      for (int d = 0; d < reduce_dim; ++d) {
        outer_size *= op->input_tensors[0].dim[d];
      }
      for (int d = reduce_dim + 1; d < num_dims; ++d) {
        inner_size *= op->input_tensors[0].dim[d];
      }
      for (int outer = 0; outer < outer_size; ++outer) {
        for (int inner = 0; inner < inner_size; ++inner) {
          FPType sum = 0;
          for (int r = 0; r < reduce_size; ++r) {
            int in_idx =
                outer * reduce_size * inner_size + r * inner_size + inner;
            sum = utils::compute_add_fingerprint(sum, input_buffers[0][in_idx]);
          }
          int out_idx = outer * inner_size + inner;
          output_buffers[0][out_idx] = sum;
        }
      }
      break;
    }
    // RMS Norm operation
    case type::TB_RMS_NORM_OP: {
      int num_elements = op->output_tensors[0].num_elements();
      int norm_size =
          op->input_tensors[0].dim[op->input_tensors[0].num_dims - 1];
      int num_samples = num_elements / norm_size;
      utils::compute_rms_norm_fingerprint(
          input_buffers[0], output_buffers[0], dmm->div_p_lookup_table,
          dmm->div_q_lookup_table, dmm->sqrt_p_lookup_table,
          dmm->sqrt_q_lookup_table, num_samples, norm_size);
      break;
    }
    // MUL_SCALAR operation
    case type::TB_MUL_SCALAR_OP: {
      threadblock::TBElementUnaryOp const *unary_op =
          dynamic_cast<threadblock::TBElementUnaryOp const *>(op);
      FPType scalar_fp =
          static_cast<FPType>(unary_op->scalar * 1000) % config::FP_PQ;
      for (size_t i = 0; i < op->output_tensors[0].num_elements(); ++i) {
        output_buffers[0][i] =
            utils::compute_mul_fingerprint(input_buffers[0][i], scalar_fp);
      }
      break;
    }
    default: {
      // CPU fingerprint for unsupported threadblock operator - skip
      // No return needed for void lambda
    }
    }
  };

  auto compute_input_operator = [&](threadblock::TBInputOp const *op,
                                    char *smem_buffer, char *dmem_buffer,
                                    std::vector<int> block_idx,
                                    int forloop_iteration) {
    DTensor const &dtensor = op->dtensor;
    STensor const &stensor = op->output_tensors[0];
    FPType *dtensor_ptr =
        reinterpret_cast<FPType *>(dmem_buffer + dtensor.fp_offset);
    FPType *stensor_ptr =
        reinterpret_cast<FPType *>(smem_buffer + stensor.smem_offset);
    std::vector<size_t> offsets(dtensor.num_dims, 0);

    for (int d = 0; d < 3; d++) {
      int dim_idx = to_vector(op->input_map)[d];
      int dim_div = to_vector(bgraph.grid_dim)[d];
      if (dim_idx >= 0) {
        offsets[dim_idx] = block_idx[d];
      }
    }

    if (op->forloop_dim >= 0) {
      offsets[op->forloop_dim] =
          offsets[op->forloop_dim] * bgraph.forloop_range + forloop_iteration;
    }

    for (size_t i = 0; i < stensor.num_dims; ++i) {
      offsets[i] *= stensor.dim[i];
    }

    for (size_t stensor_idx = 0; stensor_idx < stensor.num_elements();
         ++stensor_idx) {
      std::vector<size_t> stensor_indices =
          linear_idx_to_nd(stensor_idx, op->output_tensors[0].num_dims,
                           op->output_tensors[0].dim);
      std::vector<size_t> dtensor_indices =
          elementwise_add(offsets, stensor_indices);
      size_t dtensor_idx =
          nd_idx_to_linear(dtensor_indices, dtensor.num_dims, dtensor.dim);
      assert(dtensor_idx < dtensor.num_elements());
      stensor_ptr[stensor_idx] = dtensor_ptr[dtensor_idx];
    }
  };

  auto compute_output_operator = [&](threadblock::TBOutputOp const *op,
                                     char *smem_buffer, char *dmem_buffer,
                                     std::vector<int> block_idx) {
    DTensor const &dtensor = op->dtensor;
    STensor const &stensor = op->input_tensors[0];
    FPType *dtensor_ptr =
        reinterpret_cast<FPType *>(dmem_buffer + dtensor.fp_offset);
    FPType *stensor_ptr =
        reinterpret_cast<FPType *>(smem_buffer + stensor.smem_offset);
    std::vector<size_t> offsets(dtensor.num_dims, 0);

    for (int d = 0; d < 3; d++) {
      int dim_idx = to_vector(op->output_map)[d];
      int dim_div = to_vector(bgraph.grid_dim)[d];
      if (dim_idx >= 0) {
        offsets[dim_idx] = block_idx[d];
      }
    }

    for (size_t i = 0; i < stensor.num_dims; ++i) {
      offsets[i] *= stensor.dim[i];
    }

    for (size_t stensor_idx = 0; stensor_idx < stensor.num_elements();
         ++stensor_idx) {
      std::vector<size_t> stensor_indices = linear_idx_to_nd(
          stensor_idx, op->input_tensors[0].num_dims, op->input_tensors[0].dim);
      std::vector<size_t> dtensor_indices =
          elementwise_add(offsets, stensor_indices);
      size_t dtensor_idx =
          nd_idx_to_linear(dtensor_indices, dtensor.num_dims, dtensor.dim);
      assert(dtensor_idx < dtensor.num_elements());
      dtensor_ptr[dtensor_idx] = stensor_ptr[stensor_idx];
    }
  };

#pragma omp parallel
  {
    for (int device_id = 0; device_id < kgraph->gpu_dim.x; ++device_id) {
      char *dmem_buffer = dmm->fp_base_ptr[device_id];
#pragma omp for collapse(3)
      for (int block_idx_x = 0; block_idx_x < bgraph.grid_dim.x;
           ++block_idx_x) {
        for (int block_idx_y = 0; block_idx_y < bgraph.grid_dim.y;
             ++block_idx_y) {
          for (int block_idx_z = 0; block_idx_z < bgraph.grid_dim.z;
               ++block_idx_z) {
            int thread_block_idx =
                block_idx_x * bgraph.grid_dim.y * bgraph.grid_dim.z +
                block_idx_y * bgraph.grid_dim.z + block_idx_z;
            char *smem_buffer = dmm->stensor_fp_base_ptr +
                                thread_block_idx * config::MAX_SMEM_FP_SIZE;
            for (int forloop_iteration = 0;
                 forloop_iteration < bgraph.forloop_range;
                 ++forloop_iteration) {
              for (TBOperator const *op : bgraph.operators) {
                if (op->op_type == yirage::type::TB_INPUT_OP) {
                  compute_input_operator(
                      static_cast<yirage::threadblock::TBInputOp const *>(op),
                      smem_buffer, dmem_buffer,
                      {block_idx_x, block_idx_y, block_idx_z},
                      forloop_iteration);
                } else if (op->op_type == yirage::type::TB_OUTPUT_OP) {
                  compute_output_operator(
                      static_cast<yirage::threadblock::TBOutputOp const *>(op),
                      smem_buffer, dmem_buffer,
                      {block_idx_x, block_idx_y, block_idx_z});
                } else {
                  compute_operator(op, smem_buffer, forloop_iteration == 0,
                                   forloop_iteration ==
                                       bgraph.forloop_range - 1);
                }
              }
            }
          }
        }
      }
    }
  }
  return true;
}
#endif

} // namespace kernel
} // namespace yirage
