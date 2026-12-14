/* Copyright 2025 Chen Xingqiang (YiRage Project)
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

#include "search/comet/compound_search.h"
#include "kernel/collective.h"
#ifdef YIRAGE_BACKEND_CPU_ENABLED
#include "kernel/cpu/cpu_kernel.h"
#endif
#ifdef YIRAGE_BACKEND_CUDA_ENABLED
#include "kernel/cuda/cuda_kernel.h"
#endif
#include "kernel/matmul.h"
#include "search/verification/probabilistic_verifier.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>

namespace yirage {
namespace search {

// =============================================================================
// COMETSearchStrategy Implementation
// =============================================================================

COMETSearchStrategy::COMETSearchStrategy()
    : target_backend_(type::BT_CUDA), best_comet_candidate_(nullptr),
      patterns_detected_(0), fusion_candidates_generated_(0),
      tile_configs_evaluated_(0) {}

COMETSearchStrategy::COMETSearchStrategy(type::BackendType target_backend)
    : target_backend_(target_backend), best_comet_candidate_(nullptr),
      patterns_detected_(0), fusion_candidates_generated_(0),
      tile_configs_evaluated_(0) {}

COMETSearchStrategy::~COMETSearchStrategy() = default;

bool COMETSearchStrategy::initialize(SearchConfig const &config) {
  config_ = config;

  // Check if config is COMET-specific
  auto const *comet_cfg = dynamic_cast<COMETSearchConfig const *>(&config);
  if (comet_cfg) {
    comet_config_ = *comet_cfg;
  } else {
    // Use defaults
    comet_config_ = COMETSearchConfig();
    comet_config_.max_iterations = config.max_iterations;
    comet_config_.timeout_seconds = config.timeout_seconds;
    comet_config_.random_seed = config.random_seed;
  }

  // Reset state
  best_score_ = 0;
  comet_candidates_.clear();
  best_comet_candidate_ = nullptr;
  patterns_detected_ = 0;
  fusion_candidates_generated_ = 0;
  tile_configs_evaluated_ = 0;

  return true;
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
namespace {
using kernel::DTensor;

bool dense_unmapped(DTensor const &t, std::vector<size_t> const &strides,
                    int3 map) {
  if (map.x != -1 || map.y != -1 || map.z != -1 ||
      strides.size() != static_cast<size_t>(t.num_dims))
    return false;
  size_t stride = 1;
  for (int i = t.num_dims - 1; i >= 0; --i) {
    if (strides[i] != stride)
      return false;
    stride *= t.dim[i];
  }
  return true;
}

bool same_edge(DTensor const &a, DTensor const &b) {
  return a.guid == b.guid && a.fp_offset == b.fp_offset &&
         a.data_offset == b.data_offset && a == b;
}

struct RowMatch {
  kernel::KNInputOp const *lhs, *rhs;
  kernel::KNBroadcastOp const *bc;
  kernel::KNOutputOp const *out;
  bool gather, matmul_first;
};

std::optional<RowMatch> match_row_graph(kernel::Graph const &graph) {
  auto const &ops = graph.operators;
  auto mesh = graph.gpu_dim;
  if (graph.disable_fingerprint || !graph.io_config.empty() ||
      !graph.task_config.empty() || mesh.x < 2 ||
      mesh.x > config::MAX_NUM_DEVICES || mesh.y != 1 || mesh.z != 1 ||
      ops.size() != 6)
    return std::nullopt;

  // Match a complete single-output graph, including tensor edges. No
  // inference of replication from matching shapes or fingerprint values.
  for (size_t i = 0; i < ops.size(); ++i) {
    auto *op = ops[i];
    if (!op || op->kgraph != &graph ||
        op->output_tensors.size() != (i == 5 ? 0u : 1u))
      return std::nullopt;
    if (i == 5)
      continue;
    auto const &t = op->output_tensors[0];
    if (t.owner_op != op || t.owner_ts_idx != 0 ||
        !kernel::valid_fingerprint_buffer(t) ||
        t.layout != layout::DmemRowMajor ||
        t.data_type != ops[0]->output_tensors[0].data_type)
      return std::nullopt;
    if (i && static_cast<size_t>(t.fp_offset) <
                 ops[i - 1]->output_tensors[0].fp_offset +
                     ops[i - 1]->output_tensors[0].fingerprint_size())
      return std::nullopt;
  }
  auto *lhs = dynamic_cast<kernel::KNInputOp *>(ops[0]);
  auto *rhs = dynamic_cast<kernel::KNInputOp *>(ops[1]);
  auto *bc = dynamic_cast<kernel::KNBroadcastOp *>(ops[2]);
  bool matmul_first = dynamic_cast<kernel::KNMatmulOp *>(ops[3]) != nullptr;
  auto *collective = ops[matmul_first ? 4 : 3];
  auto *ag = dynamic_cast<kernel::KNAllGatherOp *>(collective);
  auto *rs = dynamic_cast<kernel::KNReduceScatterOp *>(collective);
  auto *mm = dynamic_cast<kernel::KNMatmulOp *>(ops[matmul_first ? 3 : 4]);
  auto *out = dynamic_cast<kernel::KNOutputOp *>(ops[5]);
  if (!lhs || !rhs || !bc || !mm || !out || (!!ag == !!rs) ||
      !lhs->input_tensors.empty() || !rhs->input_tensors.empty() ||
      bc->input_tensors.size() != 1 || mm->input_tensors.size() != 2 ||
      out->input_tensors.size() != 1 || collective->input_tensors.size() != 1)
    return std::nullopt;
  auto const &x = lhs->output_tensors[0];
  auto const &w = rhs->output_tensors[0];
  auto const &y = ops[4]->output_tensors[0];
  int axis = x.num_dims - 2;
  int ranks = mesh.x;
  if (axis < 0 || axis > 1 || w.num_dims != 2 || x.dim[axis + 1] != w.dim[0] ||
      (x.data_type != type::DT_FLOAT16 && x.data_type != type::DT_BFLOAT16 &&
       x.data_type != type::DT_FLOAT32) ||
      !dense_unmapped(x, lhs->input_strides, lhs->input_map) ||
      !dense_unmapped(w, rhs->input_strides, rhs->input_map) ||
      !dense_unmapped(y, out->output_strides, out->output_map) ||
      bc->num_participants != ranks || bc->source_rank < 0 ||
      bc->source_rank >= ranks || !same_edge(w, bc->input_tensors[0]) ||
      !same_edge(bc->output_tensors[0], mm->input_tensors[1]) ||
      !same_edge(x, ops[3]->input_tensors[0]) ||
      !same_edge(ops[3]->output_tensors[0], ops[4]->input_tensors[0]) ||
      !same_edge(y, out->input_tensors[0]))
    return std::nullopt;
  auto const &mid = ops[3]->output_tensors[0];
  auto const &shared = bc->output_tensors[0];
  if (shared.num_dims != 2 || shared.dim[0] != w.dim[0] ||
      shared.dim[1] != w.dim[1] || mid.num_dims != x.num_dims ||
      y.num_dims != x.num_dims ||
      (ag && (ag->gather_dim != axis || ag->num_participants != ranks)) ||
      (rs && (rs->scatter_dim != axis || rs->num_participants != ranks ||
              rs->reduce_op != type::REDUCE_SUM || x.dim[axis] % ranks)))
    return std::nullopt;
  for (int d = 0; d < x.num_dims; ++d) {
    int64_t dim = x.dim[d];
    if (d == axis)
      dim = ag ? dim * ranks : dim / ranks;
    if (d == axis + 1)
      dim = w.dim[1];
    bool changed_first = d == (matmul_first ? axis + 1 : axis);
    if (mid.dim[d] != (changed_first ? dim : x.dim[d]) || y.dim[d] != dim)
      return std::nullopt;
  }
  return RowMatch{lhs, rhs, bc, out, ag != nullptr, matmul_first};
}
} // namespace
#endif

CollectiveReorder COMETSearchStrategy::search_collective_reorder(
    kernel::Graph const &graph) const {
  CollectiveReorder result;
#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
  auto const &cfg = comet_config_;
  auto mesh = graph.gpu_dim;
  if (!cfg.optimize_collectives ||
      cfg.objective != COMETSearchConfig::Objective::MINIMIZE_LATENCY ||
      cfg.num_devices != static_cast<int>(mesh.x))
    return result;
  auto match = match_row_graph(graph);
  // Lowering accepts both orders. Search moves work to local rows only.
  if (!match || match->gather == match->matmul_first)
    return result;
  auto [lhs, rhs, bc, out, ag, matmul_first] = *match;
  auto const &x = lhs->output_tensors[0];
  auto const &w = rhs->output_tensors[0];
  auto const &y = graph.operators[4]->output_tensors[0];
  int axis = x.num_dims - 2;
  int ranks = cfg.num_devices;
  if (!ag && !cfg.allow_sum_reassociation) {
    result.status = ReorderStatus::RequiresReassociation;
    return result;
  }

  for (double rate :
       {cfg.peak_tflops, cfg.dram_bandwidth_gbps, cfg.noc_bandwidth_gbps})
    if (!(rate > 0) || !std::isfinite(rate)) {
      result.status = ReorderStatus::InvalidConfig;
      return result;
    }

  // Per-rank differential cost. Input, output and weight broadcast are common.
  COMETCostModel model(cfg);
  size_t local_rows = x.num_elements() / w.dim[0] / (ag ? 1 : ranks);
  auto estimate = [&](bool moved) {
    ReorderCost cost;
    size_t rows = local_rows * (moved ? 1 : ranks);
    cost.flops = 2.0 * rows * w.dim[0] * w.dim[1];
    // Gather moves K before the rewrite and N afterwards. Scatter is reversed.
    bool communicates_output = ag ? moved : !moved;
    size_t width = w.dim[communicates_output ? 1 : 0];
    size_t shard = local_rows * width * type::get_datatype_size(x.data_type);
    cost.network_bytes = shard * (ranks - 1);
    cost.temporary_bytes = shard * (moved ? 1 : ranks);
    cost.latency_ns =
        cost.flops / (cfg.peak_tflops * 1000.0) +
        2.0 * cost.temporary_bytes / cfg.dram_bandwidth_gbps +
        model.estimate_collective_latency_ns(ag ? type::COLL_ALL_GATHER
                                                : type::COLL_REDUCE_SCATTER,
                                             ag ? shard : shard * ranks, ranks);
    return cost;
  };
  result.original = estimate(false);
  result.reordered = estimate(true);
  if (!std::isfinite(result.original.latency_ns) ||
      !std::isfinite(result.reordered.latency_ns)) {
    result.status = ReorderStatus::InvalidConfig;
    return result;
  }
  if (result.reordered.latency_ns >= result.original.latency_ns) {
    result.status = ReorderStatus::NotCheaper;
    return result;
  }

  // Include all separately allocated tensors, with the graph allocator's
  // per-tensor alignment. A rejected candidate must not enter allocation.
  auto align16 = [](size_t bytes) { return (bytes + 15) & ~size_t(15); };
  size_t data = 0, fp = 0;
  for (auto const *tensor : {&x, &w, &w, &y}) {
    data += align16(tensor->data_size());
    fp += align16(tensor->fingerprint_size());
  }
  auto tmp = result.reordered.temporary_bytes;
  if (data + align16(tmp) > config::MAX_DMEM_SIZE ||
      fp + align16(tmp / type::get_datatype_size(x.data_type) *
                   sizeof(type::FPType)) >
          config::MAX_DMEM_FP_SIZE)
    return result;
  auto candidate = std::make_unique<kernel::Graph>(mesh);
  auto clone_input = [&](kernel::KNInputOp const &op) {
    auto const &t = op.output_tensors[0];
    return candidate->new_input(std::vector<int>(t.dim, t.dim + t.num_dims),
                                op.input_strides, t.data_type, t.layout);
  };
  auto a = clone_input(*lhs);
  auto weight = candidate->broadcast(clone_input(*rhs), ranks, bc->source_rank);
  auto value =
      ag ? candidate->all_gather(candidate->matmul(a, weight), ranks, axis)
         : candidate->matmul(candidate->reduce_scatter(a, ranks, axis), weight);
  // The verifier discovers candidate outputs by zero consumer count.
  ProbabilisticVerifier verifier(graph);
  if (!verifier.verify(*candidate).is_valid()) {
    result.status = ReorderStatus::VerificationFailed;
    return result;
  }
  candidate->mark_output(value, out->output_strides);
  result.graph = std::move(candidate);
  result.status = ReorderStatus::Verified;
#endif
  return result;
}

std::vector<CompoundPattern>
COMETSearchStrategy::detect_patterns(kernel::Graph const &graph) {
  std::vector<CompoundPattern> patterns;

  // Get operator count
  auto const &operators = graph.operators;
  int num_ops = static_cast<int>(operators.size());

  // Track which ops have been consumed by a pattern
  std::set<int> used_ops;

  // Scan for compound operation patterns
  // Priority order: Self-Attention > GEMM-Softmax > GEMM-LayerNorm > Gated-MLP
  // (more complex patterns first to avoid partial matches)
  for (int i = 0; i < num_ops; ++i) {
    if (used_ops.count(i) > 0) {
      continue; // Skip already consumed ops
    }

    // Try Self-Attention FIRST (most complex, includes GEMM-Softmax)
    if (is_self_attention_pattern(graph, i)) {
      CompoundPattern pattern;
      pattern.type = type::COMP_SELF_ATTENTION;
      int end_idx = std::min(i + 5, num_ops);
      for (int j = i; j < end_idx; ++j) {
        pattern.op_indices.push_back(j);
        used_ops.insert(j);
      }
      pattern.memory_reduction_ratio = 0.7;
      pattern.latency_reduction_ratio = 0.4;
      patterns.push_back(pattern);
      continue;
    }

    // Try GEMM-Softmax
    if (is_gemm_softmax_pattern(graph, i)) {
      CompoundPattern pattern;
      pattern.type = type::COMP_GEMM_SOFTMAX;
      int end_idx = std::min(i + 4, num_ops);
      for (int j = i; j < end_idx; ++j) {
        pattern.op_indices.push_back(j);
        used_ops.insert(j);
      }
      pattern.memory_reduction_ratio = 0.5;
      pattern.latency_reduction_ratio = 0.3;
      patterns.push_back(pattern);
      continue;
    }

    // Try GEMM-LayerNorm
    if (is_gemm_layernorm_pattern(graph, i)) {
      CompoundPattern pattern;
      pattern.type = type::COMP_GEMM_LAYERNORM;
      int end_idx = std::min(i + 5, num_ops);
      for (int j = i; j < end_idx; ++j) {
        pattern.op_indices.push_back(j);
        used_ops.insert(j);
      }
      pattern.memory_reduction_ratio = 0.5;
      pattern.latency_reduction_ratio = 0.25;
      patterns.push_back(pattern);
      continue;
    }

    // Try Gated MLP
    if (is_gated_mlp_pattern(graph, i)) {
      CompoundPattern pattern;
      pattern.type = type::COMP_GATED_MLP;
      int end_idx = std::min(i + 4, num_ops);
      for (int j = i; j < end_idx; ++j) {
        pattern.op_indices.push_back(j);
        used_ops.insert(j);
      }
      pattern.memory_reduction_ratio = 0.4;
      pattern.latency_reduction_ratio = 0.2;
      patterns.push_back(pattern);
      continue;
    }
  }

  patterns_detected_ = static_cast<int>(patterns.size());
  return patterns;
}

std::vector<COMETCandidate>
COMETSearchStrategy::generate_comet_candidates(kernel::Graph const &graph) {
  std::vector<COMETCandidate> candidates;

  // Detect patterns
  auto patterns = detect_patterns(graph);

  if (patterns.empty()) {
    best_comet_candidate_ = nullptr;
    comet_candidates_.clear();
    return candidates;
  }

  // Generate tile size candidates
  auto tile_candidates = generate_tile_candidates();

  // For each pattern, generate candidates with different configurations
  for (auto const &pattern : patterns) {
    for (auto const &tiles : tile_candidates) {
      for (auto scheduling : comet_config_.scheduling_options) {
        COMETCandidate candidate;

        // Build compound graph for this pattern
        auto compound_graph = std::make_shared<kernel::CompoundGraph>();

        // Configure based on pattern type
        std::vector<int> tile_vec = tiles;
        switch (pattern.type) {
        case type::COMP_GEMM_SOFTMAX:
          compound_graph->build_gemm_softmax({tiles[0], tiles[1]},
                                             {tiles[1], tiles[2]}, tile_vec);
          break;
        case type::COMP_GEMM_LAYERNORM:
          compound_graph->build_gemm_layernorm({tiles[0], tiles[1]},
                                               {tiles[1], tiles[2]}, tile_vec);
          break;
        case type::COMP_SELF_ATTENTION:
          compound_graph->build_self_attention(1, 8, tiles[0], tiles[1],
                                               tile_vec);
          break;
        case type::COMP_GATED_MLP:
          compound_graph->build_gated_mlp(1, tiles[0], tiles[1], tiles[2],
                                          tile_vec);
          break;
        default:
          continue;
        }

        compound_graph->set_scheduling_strategy(scheduling);

        candidate.compound_graph = compound_graph;
        candidate.tile_dims = tiles;
        candidate.scheduling = scheduling;

        // Evaluate candidate
        evaluate_comet_candidate(candidate);

        candidates.push_back(std::move(candidate));
        ++fusion_candidates_generated_;
        ++tile_configs_evaluated_;
      }
    }
  }

  best_comet_candidate_ = nullptr;
  comet_candidates_ = candidates;
  return candidates;
}

double
COMETSearchStrategy::evaluate_comet_candidate(COMETCandidate &candidate) {
  if (!candidate.compound_graph) {
    candidate.score = 0.0;
    return 0.0;
  }

  // Use COMET cost model
  COMETCostModel cost_model(comet_config_);

  // Estimate latency and energy
  candidate.latency_ns =
      cost_model.estimate_latency_ns(*candidate.compound_graph);
  candidate.energy_pj =
      cost_model.estimate_energy_pj(*candidate.compound_graph);
  candidate.memory_bytes =
      static_cast<double>(candidate.compound_graph->get_total_memory_bytes());

  // Compute score
  candidate.score = cost_model.compute_score(
      candidate.latency_ns, candidate.energy_pj, comet_config_.objective,
      comet_config_.energy_weight);

  return candidate.score;
}

std::vector<int> COMETSearchStrategy::search_tile_sizes(
    kernel::CompoundGraph const &compound_graph,
    std::vector<int> const &problem_dims) {

  std::vector<int> best_tiles;
  double best_latency = std::numeric_limits<double>::max();

  COMETCostModel cost_model(comet_config_);

  // Search through tile size combinations
  for (int tile_m : comet_config_.tile_sizes) {
    for (int tile_n : comet_config_.tile_sizes) {
      for (int tile_k : comet_config_.tile_sizes) {
        // Check if tile sizes are valid for problem dims
        bool valid = true;
        if (problem_dims.size() >= 3) {
          valid = (tile_m <= problem_dims[0] && tile_n <= problem_dims[1] &&
                   tile_k <= problem_dims[2]);
        }

        if (!valid)
          continue;

        // Create temporary compound graph with these tiles
        kernel::CompoundGraph temp_graph = compound_graph;
        // (In a full implementation, we'd reconfigure the graph with new tiles)

        double latency = cost_model.estimate_latency_ns(temp_graph);

        if (latency < best_latency) {
          best_latency = latency;
          best_tiles = {tile_m, tile_n, tile_k};
        }

        ++tile_configs_evaluated_;
      }
    }
  }

  return best_tiles;
}

void COMETSearchStrategy::optimize_collective_placement(
    kernel::CompoundGraph &compound_graph) {

  if (comet_config_.num_devices <= 1) {
    return; // No collective optimization needed
  }

  // Analyze data dependencies and insert collectives
  // This follows COMET's explicit collective representation

  auto root = compound_graph.get_root();
  if (!root)
    return;

  // For distributed execution, we need to:
  // 1. Determine which tiles need communication
  // 2. Insert appropriate collective ops (All-Reduce, All-Gather, etc.)
  // 3. Minimize communication volume

  // Simplified: Mark root node as needing All-Reduce for reduction ops
  if (root->collective_type != type::COLL_NONE) {
    // Already has collective, update participants
    root->collective_participants = comet_config_.num_devices;
  }

  // Recursively check children
  for (auto &child : root->children) {
    if (child->collective_type == type::COLL_NONE) {
      // Check if this tile's output is used across devices
      // If so, insert appropriate collective
      if (child->op_type == type::KN_REDUCTION_0_OP ||
          child->op_type == type::KN_REDUCTION_1_OP ||
          child->op_type == type::KN_REDUCTION_2_OP) {
        child->collective_type = type::COLL_ALL_REDUCE;
        child->collective_participants = comet_config_.num_devices;
      }
    }
  }
}

yirage::type::SchedulingStrategy
COMETSearchStrategy::select_scheduling_strategy(
    kernel::CompoundGraph const &compound_graph) {

  COMETCostModel cost_model(comet_config_);

  double best_latency = std::numeric_limits<double>::max();
  yirage::type::SchedulingStrategy best_strategy =
      yirage::type::SCHED_PIPELINED;

  for (auto strategy : comet_config_.scheduling_options) {
    // Create copy with different scheduling
    kernel::CompoundGraph temp_graph = compound_graph;
    temp_graph.set_scheduling_strategy(strategy);

    double latency = cost_model.estimate_latency_ns(temp_graph);

    if (latency < best_latency) {
      best_latency = latency;
      best_strategy = strategy;
    }
  }

  return best_strategy;
}

COMETCandidate const *COMETSearchStrategy::get_best_comet_candidate() const {
  return best_comet_candidate_;
}

namespace {
std::unique_ptr<CollectivePlan>
automatic_plan(COMETSearchStrategy const &strategy,
               COMETSearchConfig const &cfg, kernel::Graph const &source) {
  if (!cfg.optimize_collectives || cfg.num_devices < 2)
    return nullptr;
  for (double value :
       {cfg.reorder_atol, cfg.reorder_rtol, cfg.min_reorder_savings_ns})
    if (!std::isfinite(value) || value < 0)
      return nullptr;

  // Avoid running both fingerprints if the required probe is missing.
  if (!cfg.reorder_probe && source.operators.size() == 6 &&
      dynamic_cast<kernel::KNReduceScatterOp *>(source.operators[4]))
    return nullptr;
  auto order = strategy.search_collective_reorder(source);
  if (!order.graph || order.original.latency_ns - order.reordered.latency_ns <
                          cfg.min_reorder_savings_ns)
    return nullptr;

  auto plan = std::make_unique<CollectivePlan>();
  plan->backend_type = strategy.get_backend_type();
  if (cfg.reorder_probe) {
    ReorderSample original, candidate;
    try {
      original = cfg.reorder_probe(source);
      candidate = cfg.reorder_probe(*order.graph);
    } catch (std::runtime_error const &) {
      // A failed execution probe is not evidence for changing order.
      return nullptr;
    }
    size_t expected = source.operators.back()->input_tensors[0].num_elements() *
                      source.gpu_dim.x;
    if (original.values.size() != expected ||
        candidate.values.size() != expected)
      return nullptr;
    for (size_t i = 0; i < expected; ++i) {
      double ref = original.values[i], value = candidate.values[i];
      double error = std::abs(value - ref);
      double limit = cfg.reorder_atol + cfg.reorder_rtol * std::abs(ref);
      if (!std::isfinite(error) || !std::isfinite(limit) || error > limit)
        return nullptr;
      plan->max_abs_error = std::max(plan->max_abs_error, error);
    }
    if (original.latency_ns || candidate.latency_ns) {
      auto before = original.latency_ns.value_or(0);
      auto after = candidate.latency_ns.value_or(0);
      if (!std::isfinite(before) || !std::isfinite(after) || after <= 0 ||
          before <= after || before - after < cfg.min_reorder_savings_ns)
        return nullptr;
      plan->measured_savings_ns = before - after;
    }
    plan->probed = true;
  }
  plan->order = std::move(order);
  return plan;
}
} // namespace

// SearchStrategy interface implementation

std::vector<CandidateConfig>
COMETSearchStrategy::generate_candidates(kernel::Graph const &graph) {
  // A whole-graph order and a tile configuration have different cost scopes.
  // Keep them in separate searches and invalidate any previous tile winner.
  best_comet_candidate_ = nullptr;
  best_score_ = 0;
  if (auto plan = automatic_plan(*this, comet_config_, graph)) {
    comet_candidates_.clear();
    patterns_detected_ = 0;
    num_candidates_generated_ = 1;
    auto score = COMETCostModel(comet_config_)
                     .compute_score(plan->order.reordered.latency_ns, 0,
                                    comet_config_.objective,
                                    comet_config_.energy_weight);
    std::vector<CandidateConfig> result;
    result.emplace_back(std::move(plan), static_cast<float>(score));
    return result;
  }
  // Generate COMET candidates
  auto comet_cands = generate_comet_candidates(graph);

  // Convert to base CandidateConfig
  std::vector<CandidateConfig> candidates;
  for (auto const &cc : comet_cands) {
    CandidateConfig config;
    // Create kernel config from COMET candidate
    config.config = std::make_unique<kernel::KernelConfig>();
    config.score = static_cast<float>(cc.score);
    candidates.push_back(std::move(config));
  }

  num_candidates_generated_ = static_cast<int>(candidates.size());
  return candidates;
}

float COMETSearchStrategy::evaluate_candidate(CandidateConfig &candidate,
                                              kernel::Graph const &graph) {
  // Already evaluated during generation
  return candidate.score;
}

kernel::KernelConfig *COMETSearchStrategy::select_best_config(
    std::vector<CandidateConfig> &candidates) {

  if (candidates.empty()) {
    return nullptr;
  }

  // Find best by score
  auto best_it =
      std::max_element(candidates.begin(), candidates.end(),
                       [](CandidateConfig const &a, CandidateConfig const &b) {
                         return a.score < b.score;
                       });

  if (best_it != candidates.end()) {
    best_score_ = best_it->score;
    return best_it->config.get();
  }

  return nullptr;
}

std::unique_ptr<kernel::KernelConfig>
COMETSearchStrategy::optimize(kernel::Graph const &graph) {
  // Generate candidates
  auto candidates = generate_candidates(graph);

  if (candidates.empty()) {
    return nullptr;
  }

  // Select best
  auto *best = select_best_config(candidates);

  if (best) {
    // Find and update best COMET candidate
    if (!comet_candidates_.empty()) {
      auto best_cc = std::max_element(
          comet_candidates_.begin(), comet_candidates_.end(),
          [](COMETCandidate const &a, COMETCandidate const &b) {
            return a.score < b.score;
          });
      best_comet_candidate_ = &(*best_cc);
    }

    for (auto &candidate : candidates)
      if (candidate.config.get() == best)
        return std::move(candidate.config);
  }

  return nullptr;
}

type::BackendType COMETSearchStrategy::get_backend_type() const {
  return target_backend_;
}

std::string COMETSearchStrategy::get_statistics() const {
  std::stringstream ss;
  ss << "COMET Search Statistics:\n";
  ss << "  Patterns detected: " << patterns_detected_ << "\n";
  ss << "  Fusion candidates: " << fusion_candidates_generated_ << "\n";
  ss << "  Tile configs evaluated: " << tile_configs_evaluated_ << "\n";
  ss << "  Best score: " << best_score_ << "\n";

  if (best_comet_candidate_) {
    ss << "  Best latency: " << best_comet_candidate_->latency_ns << " ns\n";
    ss << "  Best energy: " << best_comet_candidate_->energy_pj << " pJ\n";
  }

  return ss.str();
}

// Pattern detection helpers

bool COMETSearchStrategy::is_gemm_softmax_pattern(kernel::Graph const &graph,
                                                  int start_idx) {

  auto const &ops = graph.operators;
  if (start_idx + 1 >= static_cast<int>(ops.size())) {
    return false;
  }

  // Check for MATMUL followed by SOFTMAX-like ops (EXP, REDUCTION, DIV)
  auto *op1 = ops[start_idx];
  if (op1->op_type != type::KN_MATMUL_OP) {
    return false;
  }

  // Look for softmax pattern in following ops
  auto *op2 = ops[start_idx + 1];
  if (op2->op_type == type::KN_EXP_OP) {
    return true; // Simplified check
  }

  return false;
}

bool COMETSearchStrategy::is_gemm_layernorm_pattern(kernel::Graph const &graph,
                                                    int start_idx) {

  auto const &ops = graph.operators;
  if (start_idx + 1 >= static_cast<int>(ops.size())) {
    return false;
  }

  auto *op1 = ops[start_idx];
  if (op1->op_type != type::KN_MATMUL_OP) {
    return false;
  }

  // Look for layernorm pattern (reduction, sub, mul, add)
  auto *op2 = ops[start_idx + 1];
  if (op2->op_type == type::KN_REDUCTION_0_OP ||
      op2->op_type == type::KN_REDUCTION_1_OP ||
      op2->op_type == type::KN_REDUCTION_2_OP) {
    return true; // Simplified check
  }

  return false;
}

bool COMETSearchStrategy::is_self_attention_pattern(kernel::Graph const &graph,
                                                    int start_idx) {

  auto const &ops = graph.operators;
  if (start_idx + 4 >= static_cast<int>(ops.size())) {
    return false;
  }

  // Self-attention: Q*K^T, scale, softmax, *V
  // Simplified: look for two matmuls with softmax-like ops between
  auto *op1 = ops[start_idx];
  if (op1->op_type != type::KN_MATMUL_OP) {
    return false;
  }

  // Look for second matmul
  for (int i = start_idx + 1;
       i < std::min(start_idx + 5, static_cast<int>(ops.size())); ++i) {
    if (ops[i]->op_type == type::KN_MATMUL_OP) {
      return true; // Found pattern
    }
  }

  return false;
}

bool COMETSearchStrategy::is_gated_mlp_pattern(kernel::Graph const &graph,
                                               int start_idx) {

  auto const &ops = graph.operators;
  if (start_idx + 3 >= static_cast<int>(ops.size())) {
    return false;
  }

  // Gated MLP: Two parallel matmuls, activation, element-wise multiply, matmul
  auto *op1 = ops[start_idx];
  if (op1->op_type != type::KN_MATMUL_OP) {
    return false;
  }

  // Look for SiLU/GELU and multiply
  for (int i = start_idx + 1;
       i < std::min(start_idx + 4, static_cast<int>(ops.size())); ++i) {
    if (ops[i]->op_type == type::KN_SILU_OP ||
        ops[i]->op_type == type::KN_MUL_OP) {
      return true;
    }
  }

  return false;
}

double
COMETSearchStrategy::compute_fusion_benefit(CompoundPattern const &pattern) {
  // Estimate benefit based on memory reduction and compute overlap
  double memory_benefit = pattern.memory_reduction_ratio * 0.6;
  double latency_benefit = pattern.latency_reduction_ratio * 0.4;
  return memory_benefit + latency_benefit;
}

std::vector<std::vector<int>> COMETSearchStrategy::generate_tile_candidates() {
  std::vector<std::vector<int>> candidates;

  // Generate common tile size combinations
  for (int m : comet_config_.tile_sizes) {
    for (int n : comet_config_.tile_sizes) {
      for (int k : comet_config_.tile_sizes) {
        candidates.push_back({m, n, k});
      }
    }
  }

  // Limit to reasonable number
  if (candidates.size() > 100) {
    candidates.resize(100);
  }

  return candidates;
}

// =============================================================================
// COMETCostModel Implementation
// =============================================================================

COMETCostModel::COMETCostModel()
    : dram_bandwidth_gbps_(900.0), onchip_bandwidth_gbps_(3000.0),
      noc_bandwidth_gbps_(600.0), peak_tflops_(312.0), noc_latency_ns_(100.0) {}

COMETCostModel::COMETCostModel(COMETSearchConfig const &config)
    : dram_bandwidth_gbps_(config.dram_bandwidth_gbps),
      onchip_bandwidth_gbps_(config.onchip_bandwidth_gbps),
      noc_bandwidth_gbps_(config.noc_bandwidth_gbps),
      peak_tflops_(config.peak_tflops), noc_latency_ns_(100.0) {}

double
COMETCostModel::estimate_latency_ns(kernel::CompoundGraph const &graph) const {

  // Use the compound graph's built-in estimation
  return graph.estimate_latency_ns();
}

double COMETCostModel::estimate_memory_latency_ns(int64_t data_bytes,
                                                  type::MemoryLevel src,
                                                  type::MemoryLevel dst,
                                                  int num_tiles) const {

  // COMET Eq. 4: Memory latency = bytes / bandwidth
  double bandwidth_gbps;

  if (src == type::MEM_DRAM || dst == type::MEM_DRAM) {
    bandwidth_gbps = dram_bandwidth_gbps_;
  } else {
    bandwidth_gbps = onchip_bandwidth_gbps_;
  }

  // Convert: GB/s to bytes/ns
  double bandwidth_bytes_per_ns = bandwidth_gbps * 1e9 / 1e9;

  double latency = static_cast<double>(data_bytes) / bandwidth_bytes_per_ns;

  // Add per-tile overhead
  latency += num_tiles * 10.0; // 10ns per tile overhead

  return latency;
}

double
COMETCostModel::estimate_collective_latency_ns(type::CollectiveOpType coll_type,
                                               int64_t data_bytes,
                                               int num_participants) const {

  if (num_participants <= 1) {
    return 0.0;
  }

  // COMET Eq. 5: Collective latency
  double bytes_per_ns = noc_bandwidth_gbps_ * 1e9 / 1e9;

  double alpha = noc_latency_ns_;   // Startup latency
  double beta = 1.0 / bytes_per_ns; // Transfer time per byte

  double data_size = static_cast<double>(data_bytes);
  int n = num_participants;

  double latency;
  switch (coll_type) {
  case type::COLL_ALL_REDUCE:
    // Ring all-reduce: 2 * (n-1)/n * data * beta
    latency = alpha + 2.0 * (n - 1.0) / n * data_size * beta;
    break;
  case type::COLL_ALL_GATHER:
    // Ring all-gather: (n-1)/n * data * beta
    latency = alpha + (n - 1.0) / n * data_size * n * beta;
    break;
  case type::COLL_REDUCE_SCATTER:
    // Reduce-scatter: (n-1)/n * data * beta
    latency = alpha + (n - 1.0) / n * data_size * beta;
    break;
  case type::COLL_BROADCAST:
    // Broadcast: log2(n) * alpha + (n-1)/n * data * beta
    latency = std::log2(n) * alpha + (n - 1.0) / n * data_size * beta;
    break;
  case type::COLL_P2P:
    // Point-to-point: alpha + data * beta
    latency = alpha + data_size * beta;
    break;
  default:
    latency = 0.0;
  }

  return latency;
}

double COMETCostModel::estimate_scheduling_overhead_ns(
    type::SchedulingStrategy strategy, int num_ops) const {

  // COMET scheduling overhead estimation
  double base_overhead;

  switch (strategy) {
  case type::SCHED_SEQUENTIAL:
    base_overhead = 50.0; // Minimal overhead
    break;
  case type::SCHED_PIPELINED:
    base_overhead = 200.0; // Pipeline setup cost
    break;
  case type::SCHED_PARALLEL:
    base_overhead = 500.0; // Parallel dispatch cost
    break;
  default:
    base_overhead = 100.0;
  }

  return base_overhead + num_ops * 5.0;
}

double
COMETCostModel::estimate_energy_pj(kernel::CompoundGraph const &graph) const {

  return graph.estimate_energy_pj();
}

double COMETCostModel::compute_score(double latency_ns, double energy_pj,
                                     COMETSearchConfig::Objective objective,
                                     double energy_weight) const {

  // Normalize metrics (lower is better, so invert for score)
  double latency_score = 1.0 / (1.0 + latency_ns / 1e6);
  double energy_score = 1.0 / (1.0 + energy_pj / 1e9);

  switch (objective) {
  case COMETSearchConfig::Objective::MINIMIZE_LATENCY:
    return latency_score;
  case COMETSearchConfig::Objective::MINIMIZE_ENERGY:
    return energy_score;
  case COMETSearchConfig::Objective::BALANCE:
    return (1.0 - energy_weight) * latency_score + energy_weight * energy_score;
  default:
    return latency_score;
  }
}

} // namespace search
} // namespace yirage

#ifdef YIRAGE_BACKEND_CPU_ENABLED
namespace yirage {
namespace kernel {
namespace cpu {

std::optional<RowCollectiveProgram>
RowCollectiveProgram::lower(Graph const &graph) {
#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
  auto match = search::match_row_graph(graph);
  if (!match)
    return std::nullopt;
  auto const &x = match->lhs->output_tensors[0];
  auto const &w = match->rhs->output_tensors[0];
  if (x.data_type != type::DT_FLOAT32)
    return std::nullopt;
  RowCollectiveProgram p;
  p.ranks = graph.gpu_dim.x;
  p.root = match->bc->source_rank;
  p.batches = x.num_dims == 3 ? x.dim[0] : 1;
  p.rows = x.dim[x.num_dims - 2];
  p.k = w.dim[0];
  p.n = w.dim[1];
  p.gather = match->gather;
  p.matmul_first = match->matmul_first;
  return p;
#else
  return std::nullopt;
#endif
}

std::optional<RowCollectiveProgram>
RowCollectiveProgram::lower(KernelConfig const &config) {
  auto *plan = dynamic_cast<search::CollectivePlan const *>(&config);
  if (!plan || config.backend_type != type::BT_CPU ||
      plan->order.status != search::ReorderStatus::Verified ||
      !plan->order.graph)
    return std::nullopt;
  auto p = lower(*plan->order.graph);
  if (!p || p->gather != p->matmul_first || (!p->gather && !plan->probed))
    return std::nullopt;
  p->selected_rewrite = true;
  return p;
}

std::optional<RowCollectiveProgram> RowCollectiveProgram::optimize(
    Graph const &graph, search::COMETSearchConfig const &policy,
    std::vector<float> const &inputs, std::vector<float> const &weights) {
  auto original = lower(graph);
  if (!original || !original->accepts(inputs.size(), weights.size()) ||
      policy.reorder_probe)
    return std::nullopt;

  auto cfg = policy;
  cfg.reorder_probe = [&](Graph const &order) {
    search::ReorderSample sample;
    auto program = lower(order);
    if (program && program->accepts(inputs.size(), weights.size()))
      sample.values = program->execute(inputs, weights);
    return sample;
  };
  search::COMETSearchStrategy strategy(type::BT_CPU);
  if (!strategy.initialize(cfg))
    return original;
  auto config = strategy.optimize(graph);
  if (config) {
    if (auto selected = lower(*config))
      return selected;
  }
  return original;
}
} // namespace cpu
} // namespace kernel
} // namespace yirage
#endif

#ifdef YIRAGE_BACKEND_CUDA_ENABLED
namespace yirage {
namespace kernel {
namespace cuda {

std::optional<RowCollectiveProgram>
RowCollectiveProgram::lower(Graph const &graph) {
#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
  auto match = search::match_row_graph(graph);
  if (!match)
    return std::nullopt;
  auto const &x = match->lhs->output_tensors[0];
  auto const &w = match->rhs->output_tensors[0];
  if (x.data_type != type::DT_FLOAT32)
    return std::nullopt;
  RowCollectiveProgram p;
  p.ranks = graph.gpu_dim.x;
  p.root = match->bc->source_rank;
  p.batches = x.num_dims == 3 ? x.dim[0] : 1;
  p.rows = x.dim[x.num_dims - 2];
  p.k = w.dim[0];
  p.n = w.dim[1];
  p.gather = match->gather;
  p.matmul_first = match->matmul_first;
  p.out_rows = p.gather ? p.rows * p.ranks : p.rows / p.ranks;
  return p;
#else
  return std::nullopt;
#endif
}

std::optional<RowCollectiveProgram>
RowCollectiveProgram::lower(KernelConfig const &config) {
  auto *plan = dynamic_cast<search::CollectivePlan const *>(&config);
  if (!plan || config.backend_type != type::BT_CUDA ||
      plan->order.status != search::ReorderStatus::Verified ||
      !plan->order.graph || !plan->probed || !plan->measured_savings_ns ||
      !std::isfinite(*plan->measured_savings_ns) ||
      *plan->measured_savings_ns <= 0)
    return std::nullopt;
  auto p = lower(*plan->order.graph);
  if (!p || p->gather != p->matmul_first)
    return std::nullopt;
  return p;
}
} // namespace cuda
} // namespace kernel
} // namespace yirage
#endif
