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

#pragma once

#include "cutlass/cutlass.h"
#include "kernel/operator.h"
#include "type.h"

namespace yirage {
namespace kernel {

#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
struct CollectiveFingerprint {
  type::KNOperatorType op;
  int ranks, root;
  size_t width; // Elements in a local slice, including all trailing dimensions.
  type::FPType const *inputs[config::MAX_NUM_DEVICES];
  type::FPType *outputs[config::MAX_NUM_DEVICES];

  CUTLASS_HOST_DEVICE type::FPType evaluate(int dst, size_t i) const {
    if (op == type::KN_P2P_EXCHANGE_OP)
      return inputs[dst][i]; // Pointers are already in destination order.
    if (op == type::KN_BROADCAST_OP)
      return inputs[root][i];
    size_t slice = i / width;
    size_t offset = i % width;
    if (op == type::KN_ALLGATHER_OP)
      return inputs[slice % ranks][slice / ranks * width + offset];
    size_t index = (slice * ranks + dst) * width + offset;
    uint32_t sum = 0;
    for (int r = 0; r < ranks; ++r)
      sum += inputs[r][index];
    return sum % config::FP_PQ;
  }
};
#ifdef YIRAGE_FINGERPRINT_USE_CUDA
bool launch_collective_fingerprint(CollectiveFingerprint spec, size_t count,
                                   int device);
#endif
#endif

// =============================================================================
// COMET Collective Operations
// =============================================================================
// These classes implement explicit collective operations following the COMET
// paper's representation for compound operation dataflows.
//
// Reference: "COMET: A Framework for Modeling Compound Operation Dataflows
// with Explicit Collectives" (Negi et al.)

/**
 * AllGather collective operation.
 *
 * Gathers data from all participants and distributes the complete result
 * to all participants. Output size = input_size * num_participants.
 */
class KNAllGatherOp : public yirage::kernel::KNOperator {
public:
  KNAllGatherOp(Graph *_graph, DTensor const &input, int num_participants,
                int gather_dim);
  ~KNAllGatherOp();
  bool fingerprint(void) override;

  operator json() const override;

public:
  int num_participants; // Number of devices participating
  int gather_dim;       // Dimension to gather along
};

void from_json(json const &j, KNAllGatherOp &op);

/**
 * ReduceScatter collective operation.
 *
 * Reduces data across all participants and scatters the result.
 * Each participant gets a portion of the reduced result.
 * Output size = input_size / num_participants.
 */
class KNReduceScatterOp : public yirage::kernel::KNOperator {
public:
  KNReduceScatterOp(Graph *_graph, DTensor const &input, int num_participants,
                    int scatter_dim,
                    yirage::type::CollectiveReduceOp reduce_op);
  ~KNReduceScatterOp();
  bool fingerprint(void) override;

  operator json() const override;

public:
  int num_participants;
  int scatter_dim;
  yirage::type::CollectiveReduceOp reduce_op;
};

void from_json(json const &j, KNReduceScatterOp &op);

/**
 * Broadcast collective operation.
 *
 * Broadcasts data from one source to all other participants.
 */
class KNBroadcastOp : public yirage::kernel::KNOperator {
public:
  KNBroadcastOp(Graph *_graph, DTensor const &input, int num_participants,
                int source_rank);
  ~KNBroadcastOp();
  bool fingerprint(void) override;

  operator json() const override;

public:
  int num_participants;
  int source_rank; // Source device for broadcast
};

void from_json(json const &j, KNBroadcastOp &op);

class KNP2PExchangeOp : public KNOperator {
public:
  KNP2PExchangeOp(Graph *graph, DTensor const &input,
                  std::vector<int> const &sources);
  ~KNP2PExchangeOp() override;
  bool fingerprint() override;
  operator json() const override;
  size_t get_owner_independent_hash() const override;

private:
  std::vector<int> const source_by_destination;
};

/**
 * Point-to-point send operation.
 */
class KNP2PSendOp : public yirage::kernel::KNOperator {
public:
  KNP2PSendOp(Graph *_graph, DTensor const &input, int dest_rank);
  ~KNP2PSendOp();
  bool fingerprint(void) override;

  operator json() const override;

public:
  int dest_rank;
};

void from_json(json const &j, KNP2PSendOp &op);

/**
 * Point-to-point receive operation.
 */
class KNP2PRecvOp : public yirage::kernel::KNOperator {
public:
  KNP2PRecvOp(Graph *_graph, std::vector<int> const &dims,
              yirage::type::DataType dtype, int source_rank);
  ~KNP2PRecvOp();
  bool fingerprint(void) override;

  operator json() const override;

public:
  int source_rank;
};

void from_json(json const &j, KNP2PRecvOp &op);

} // namespace kernel
} // namespace yirage
