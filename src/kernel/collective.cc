/* Copyright 2023-2024 CMU
 * Copyright 2025 Chen Xingqiang (YiRage Project)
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

#include "kernel/collective.h"
#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
#include "layout.h"
#include "utils/hash_utils.h"
#include <cassert>
#include <climits>
#include <iostream>
#include <stdexcept>

namespace yirage {
namespace kernel {
namespace {
bool valid_exchange(Graph const &graph, DTensor const &input,
                    std::vector<int> const &sources) {
  auto mesh = graph.gpu_dim;
  if (!mesh.x || mesh.x > config::MAX_NUM_DEVICES || mesh.y != 1 ||
      mesh.z != 1 || sources.size() != mesh.x || !input.owner_op ||
      input.owner_op->kgraph != &graph)
    return false;
  bool seen[config::MAX_NUM_DEVICES]{};
  for (int source : sources) {
    if (source < 0 || static_cast<size_t>(source) >= sources.size() ||
        seen[source])
      return false;
    seen[source] = true;
  }
  return true;
}

bool valid_collective(DTensor const &x, int ranks, int param,
                      type::KNOperatorType op) {
  if (ranks < 1 || ranks > config::MAX_NUM_DEVICES || param < 0 ||
      x.num_dims < 1 || x.num_dims > config::MAX_TENSOR_DIMS)
    return false;
  for (int d = 0; d < x.num_dims; ++d)
    if (x.dim[d] <= 0)
      return false;
  if (op == type::KN_BROADCAST_OP)
    return param < ranks;
  if (param >= x.num_dims)
    return false;
  if (op == type::KN_ALLGATHER_OP)
    return x.dim[param] <= INT_MAX / ranks;
  return op == type::KN_REDUCE_SCATTER_OP && x.dim[param] % ranks == 0;
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
bool fingerprint_collective(KNOperator const &op, int ranks, int param,
                            std::vector<int> const *sources = nullptr) {
  auto mesh = op.kgraph->gpu_dim;
  if (op.kgraph->disable_fingerprint || mesh.x != ranks || mesh.y != 1 ||
      mesh.z != 1 || op.input_tensors.size() != 1 ||
      op.output_tensors.size() != 1)
    return false;
  auto const &x = op.input_tensors[0];
  auto const &y = op.output_tensors[0];
  if (op.op_type == type::KN_P2P_EXCHANGE_OP) {
    if (!sources || !valid_exchange(*op.kgraph, x, *sources))
      return false;
  } else if (sources || !valid_collective(x, ranks, param, op.op_type)) {
    return false;
  }
  if (!separate_fingerprint_buffers(x, y) || x.layout != y.layout)
    return false;

  CollectiveFingerprint spec{};
  spec.op = op.op_type;
  spec.ranks = ranks;
  spec.root = param;
  spec.width = 1;
  for (int d = 0; d < x.num_dims; ++d) {
    int expected = x.dim[d];
    if (d == param && spec.op == type::KN_ALLGATHER_OP)
      expected *= ranks;
    if (d == param && spec.op == type::KN_REDUCE_SCATTER_OP)
      expected /= ranks;
    if (y.dim[d] != expected)
      return false;
    if (d >= param && (spec.op == type::KN_ALLGATHER_OP ||
                       spec.op == type::KN_REDUCE_SCATTER_OP))
      spec.width *= spec.op == type::KN_ALLGATHER_OP ? x.dim[d] : y.dim[d];
  }
  auto *manager = DeviceMemoryManager::get_instance();
  for (int r = 0; r < ranks; ++r) {
    char *base = manager->fp_base_ptr[r];
    char *source = sources ? manager->fp_base_ptr[(*sources)[r]] : base;
    if (!base || !source)
      return false;
    spec.inputs[r] =
        reinterpret_cast<type::FPType const *>(source + x.fp_offset);
    spec.outputs[r] = reinterpret_cast<type::FPType *>(base + y.fp_offset);
  }
  size_t count = y.num_elements();
#ifdef YIRAGE_FINGERPRINT_USE_CUDA
  return launch_collective_fingerprint(spec, count, manager->gpu_id);
#else
  for (int dst = 0; dst < ranks; ++dst)
    for (size_t i = 0; i < count; ++i)
      spec.outputs[dst][i] = spec.evaluate(dst, i);
  return true;
#endif
}
#endif
} // namespace

// =============================================================================
// AllGather Implementation
// =============================================================================

DTensor Graph::all_gather(DTensor const &input, int num_participants,
                          int gather_dim) {
  KNOperator *op = create_all_gather_op(input, num_participants, gather_dim);
  assert(op != nullptr);
  operators.push_back(op);
  return op->output_tensors[0];
}

KNOperator *Graph::create_all_gather_op(DTensor const &input,
                                        int num_participants, int gather_dim) {
  if (!valid_collective(input, num_participants, gather_dim,
                        type::KN_ALLGATHER_OP))
    return nullptr;
  KNAllGatherOp *op =
      new KNAllGatherOp(this, input, num_participants, gather_dim);
  return op;
}

KNAllGatherOp::KNAllGatherOp(Graph *_kgraph, DTensor const &input,
                             int _num_participants, int _gather_dim)
    : KNOperator(_kgraph, yirage::type::KN_ALLGATHER_OP, input),
      num_participants(_num_participants), gather_dim(_gather_dim) {

  // Output has expanded dimension at gather_dim
  DTensor output;
  output.num_dims = input.num_dims;
  for (int i = 0; i < input.num_dims; i++) {
    if (i == gather_dim) {
      output.dim[i] = input.dim[i] * num_participants;
    } else {
      output.dim[i] = input.dim[i];
    }
  }
  output.data_type = input.data_type;
  output.layout = input.layout;
  output.owner_op = this;
  output.owner_ts_idx = 0;
  output.guid = DTensor::next_guid++;

  // Allocate memory for output
  kgraph->allocate(output);
  output_tensors.push_back(output);
}

KNAllGatherOp::~KNAllGatherOp() { kgraph->free(output_tensors[0]); }

KNAllGatherOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"output_tensors", output_tensors},
              {"num_participants", num_participants},
              {"gather_dim", gather_dim}};
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
bool KNAllGatherOp::fingerprint(void) {
  return fingerprint_collective(*this, num_participants, gather_dim);
}
#elif defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNAllGatherOp::fingerprint(void) { return true; }
#endif

// =============================================================================
// ReduceScatter Implementation
// =============================================================================

DTensor Graph::reduce_scatter(DTensor const &input, int num_participants,
                              int scatter_dim,
                              yirage::type::CollectiveReduceOp reduce_op) {
  KNOperator *op =
      create_reduce_scatter_op(input, num_participants, scatter_dim, reduce_op);
  assert(op != nullptr);
  operators.push_back(op);
  return op->output_tensors[0];
}

KNOperator *
Graph::create_reduce_scatter_op(DTensor const &input, int num_participants,
                                int scatter_dim,
                                yirage::type::CollectiveReduceOp reduce_op) {
  if (!valid_collective(input, num_participants, scatter_dim,
                        type::KN_REDUCE_SCATTER_OP))
    return nullptr;
  KNReduceScatterOp *op = new KNReduceScatterOp(this, input, num_participants,
                                                scatter_dim, reduce_op);
  return op;
}

KNReduceScatterOp::KNReduceScatterOp(
    Graph *_kgraph, DTensor const &input, int _num_participants,
    int _scatter_dim, yirage::type::CollectiveReduceOp _reduce_op)
    : KNOperator(_kgraph, yirage::type::KN_REDUCE_SCATTER_OP, input),
      num_participants(_num_participants), scatter_dim(_scatter_dim),
      reduce_op(_reduce_op) {

  // Output has reduced dimension at scatter_dim
  DTensor output;
  output.num_dims = input.num_dims;
  for (int i = 0; i < input.num_dims; i++) {
    if (i == scatter_dim) {
      assert(input.dim[i] % num_participants == 0);
      output.dim[i] = input.dim[i] / num_participants;
    } else {
      output.dim[i] = input.dim[i];
    }
  }
  output.data_type = input.data_type;
  output.layout = input.layout;
  output.owner_op = this;
  output.owner_ts_idx = 0;
  output.guid = DTensor::next_guid++;

  kgraph->allocate(output);
  output_tensors.push_back(output);
}

KNReduceScatterOp::~KNReduceScatterOp() { kgraph->free(output_tensors[0]); }

KNReduceScatterOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"output_tensors", output_tensors},
              {"num_participants", num_participants},
              {"scatter_dim", scatter_dim},
              {"reduce_op", reduce_op}};
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
bool KNReduceScatterOp::fingerprint(void) {
  return reduce_op == type::REDUCE_SUM &&
         fingerprint_collective(*this, num_participants, scatter_dim);
}
#elif defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNReduceScatterOp::fingerprint(void) { return true; }
#endif

// =============================================================================
// Broadcast Implementation
// =============================================================================

DTensor Graph::broadcast(DTensor const &input, int num_participants,
                         int source_rank) {
  KNOperator *op = create_broadcast_op(input, num_participants, source_rank);
  assert(op != nullptr);
  operators.push_back(op);
  return op->output_tensors[0];
}

KNOperator *Graph::create_broadcast_op(DTensor const &input,
                                       int num_participants, int source_rank) {
  if (!valid_collective(input, num_participants, source_rank,
                        type::KN_BROADCAST_OP))
    return nullptr;
  KNBroadcastOp *op =
      new KNBroadcastOp(this, input, num_participants, source_rank);
  return op;
}

KNBroadcastOp::KNBroadcastOp(Graph *_kgraph, DTensor const &input,
                             int _num_participants, int _source_rank)
    : KNOperator(_kgraph, yirage::type::KN_BROADCAST_OP, input),
      num_participants(_num_participants), source_rank(_source_rank) {

  // Output has same shape as input
  DTensor output;
  output = input;
  output.owner_op = this;
  output.owner_ts_idx = 0;
  output.guid = DTensor::next_guid++;

  kgraph->allocate(output);
  output_tensors.push_back(output);
}

KNBroadcastOp::~KNBroadcastOp() { kgraph->free(output_tensors[0]); }

KNBroadcastOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"output_tensors", output_tensors},
              {"num_participants", num_participants},
              {"source_rank", source_rank}};
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
bool KNBroadcastOp::fingerprint(void) {
  return fingerprint_collective(*this, num_participants, source_rank);
}
#elif defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNBroadcastOp::fingerprint(void) { return true; }
#endif

DTensor Graph::p2p_exchange(DTensor const &input,
                            std::vector<int> const &sources) {
  auto *op = create_p2p_exchange_op(input, sources);
  if (!op)
    throw std::invalid_argument(
        "P2P exchange requires a local tensor and a permutation of the mesh");
  operators.push_back(op);
  return op->output_tensors[0];
}

KNOperator *Graph::create_p2p_exchange_op(DTensor const &input,
                                          std::vector<int> const &sources) {
  if (!valid_exchange(*this, input, sources) || !can_allocate(input))
    return nullptr;
  return new KNP2PExchangeOp(this, input, sources);
}

KNP2PExchangeOp::KNP2PExchangeOp(Graph *graph, DTensor const &input,
                                 std::vector<int> const &sources)
    : KNOperator(graph, type::KN_P2P_EXCHANGE_OP, input),
      source_by_destination(sources) {
  DTensor output = input;
  output.owner_op = this;
  output.owner_ts_idx = 0;
  output.guid = DTensor::next_guid++;
  kgraph->allocate(output);
  output_tensors.push_back(output);
}

KNP2PExchangeOp::~KNP2PExchangeOp() { kgraph->free(output_tensors[0]); }

KNP2PExchangeOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"output_tensors", output_tensors},
              {"source_by_destination", source_by_destination}};
}

size_t KNP2PExchangeOp::get_owner_independent_hash() const {
  size_t seed = KNOperator::get_owner_independent_hash();
  hash_combine(seed, source_by_destination);
  return seed;
}

bool KNP2PExchangeOp::fingerprint() {
#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
  return fingerprint_collective(*this, kgraph->gpu_dim.x, 0,
                                &source_by_destination);
#else
  return false;
#endif
}

// =============================================================================
// P2P Send Implementation
// =============================================================================

void Graph::p2p_send(DTensor const &input, int dest_rank) {
  KNOperator *op = create_p2p_send_op(input, dest_rank);
  assert(op != nullptr);
  operators.push_back(op);
}

KNOperator *Graph::create_p2p_send_op(DTensor const &input, int dest_rank) {
  KNP2PSendOp *op = new KNP2PSendOp(this, input, dest_rank);
  return op;
}

KNP2PSendOp::KNP2PSendOp(Graph *_kgraph, DTensor const &input, int _dest_rank)
    : KNOperator(_kgraph, yirage::type::KN_P2P_SEND_OP, input),
      dest_rank(_dest_rank) {
  // Send has no output tensor
}

KNP2PSendOp::~KNP2PSendOp() {}

KNP2PSendOp::operator json() const {
  return json{{"op_type", op_type},
              {"input_tensors", input_tensors},
              {"dest_rank", dest_rank}};
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
bool KNP2PSendOp::fingerprint(void) { return false; }
#elif defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNP2PSendOp::fingerprint(void) { return true; }
#endif

// =============================================================================
// P2P Recv Implementation
// =============================================================================

DTensor Graph::p2p_recv(std::vector<int> const &dims,
                        yirage::type::DataType dtype, int source_rank) {
  KNOperator *op = create_p2p_recv_op(dims, dtype, source_rank);
  assert(op != nullptr);
  operators.push_back(op);
  return op->output_tensors[0];
}

KNOperator *Graph::create_p2p_recv_op(std::vector<int> const &dims,
                                      yirage::type::DataType dtype,
                                      int source_rank) {
  KNP2PRecvOp *op = new KNP2PRecvOp(this, dims, dtype, source_rank);
  return op;
}

KNP2PRecvOp::KNP2PRecvOp(Graph *_kgraph, std::vector<int> const &dims,
                         yirage::type::DataType dtype, int _source_rank)
    : KNOperator(_kgraph, yirage::type::KN_P2P_RECV_OP),
      source_rank(_source_rank) {

  DTensor output;
  output.num_dims = dims.size();
  for (size_t i = 0; i < dims.size(); i++) {
    output.dim[i] = dims[i];
  }
  output.data_type = dtype;
  output.owner_op = this;
  output.owner_ts_idx = 0;
  output.guid = DTensor::next_guid++;

  kgraph->allocate(output);
  output_tensors.push_back(output);
}

KNP2PRecvOp::~KNP2PRecvOp() { kgraph->free(output_tensors[0]); }

KNP2PRecvOp::operator json() const {
  return json{{"op_type", op_type},
              {"output_tensors", output_tensors},
              {"source_rank", source_rank}};
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
bool KNP2PRecvOp::fingerprint(void) { return false; }
#elif defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNP2PRecvOp::fingerprint(void) { return true; }
#endif

} // namespace kernel
} // namespace yirage
