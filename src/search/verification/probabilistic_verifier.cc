#include "search/verification/probabilistic_verifier.h"
#include "search/op_utils.h"
#include <cstdlib>

namespace yirage {
namespace search {

std::mutex ProbabilisticVerifier::fp_mutex;

ProbabilisticVerifier::ProbabilisticVerifier(kernel::Graph const &input_graph) {
  std::lock_guard<std::mutex> lock(fp_mutex);
  reference_ranks = input_graph.gpu_dim.x;
  if (!reference_ranks || reference_ranks > config::MAX_NUM_DEVICES ||
      input_graph.gpu_dim.y != 1 || input_graph.gpu_dim.z != 1)
    return;
  for (auto const &op : input_graph.operators) {
    // Unsupported operators must never leave a usable partial reference.
    if (!op->fingerprint()) {
      return;
    }
  }

  for (kernel::KNOperator *op : input_graph.operators) {
    if (op->op_type == type::KNOperatorType::KN_OUTPUT_OP) {
      input_graph_fingerprints.push_back(
          op->input_tensors[0].copy_fingerprint_to_ctensor());
    }
  }
  reference_valid = true;
}

ProbabilisticVerifier::~ProbabilisticVerifier() {
  // CTensor is a non-owning view. This verifier owns its reference copies.
  for (auto const &tensor : input_graph_fingerprints)
    for (auto *ptr : tensor.fp_ptr) {
#if defined(YIRAGE_FINGERPRINT_USE_CUDA) || defined(YIRAGE_FINGERPRINT_USE_MACA)
      std::free(ptr);
#else
      delete[] ptr;
#endif
    }
}

OutputMatch ProbabilisticVerifier::verify(kernel::Graph const &graph) {

  if (!reference_valid || graph.gpu_dim.x != reference_ranks ||
      graph.gpu_dim.y != 1 || graph.gpu_dim.z != 1) {
    return OutputMatch::invalid_match();
  }

  int num_outputs = 0;

  for (auto const &op : graph.operators) {
    for (auto const &tensor : op->output_tensors) {
      if (get_num_consumers(graph, tensor) == 0) {
        num_outputs++;
      }
    }
  }

  OutputMatch result_match(num_outputs);

  // Protect fingerprint operations with mutex - fingerprint memory is shared
  // across all threads and must be serialized
  {
    std::lock_guard<std::mutex> lock(fp_mutex);

    std::vector<kernel::DTensor> fingerprints;

    for (auto const &op : graph.operators) {
      if (!op->fingerprint()) {
        // Fingerprint failed, return invalid match
        return OutputMatch::invalid_match();
      }
    }

    for (auto const &op : graph.operators) {
      for (auto const &tensor : op->output_tensors) {
        if (get_num_consumers(graph, tensor) == 0) {
          fingerprints.push_back(tensor);
        }
      }
    }

    if (fingerprints.size() != input_graph_fingerprints.size()) {
      return OutputMatch::invalid_match();
    }

    auto verify_with_match = [&](OutputMatch const &match) {
      for (size_t i = 0; i < match.size(); i++) {
        if (!fingerprints[match[i]].has_same_fingerprint(
                input_graph_fingerprints[i])) {
          return false;
        }
      }
      return true;
    };

    OutputMatch match(fingerprints.size());
    do {
      if (verify_with_match(match)) {
        assert(match.is_valid());
        result_match = match;
        return result_match;
      }
    } while (match.next());
  }

  return OutputMatch::invalid_match();
}

} // namespace search
} // namespace yirage
