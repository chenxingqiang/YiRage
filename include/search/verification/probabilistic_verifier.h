#pragma once

#include "search/verification/verifier.h"

#include <mutex>

namespace yirage {
namespace search {

class ProbabilisticVerifier : public Verifier {
public:
  ProbabilisticVerifier(kernel::Graph const &input_graph);
  ~ProbabilisticVerifier() override;
  ProbabilisticVerifier(ProbabilisticVerifier const &) = delete;
  ProbabilisticVerifier &operator=(ProbabilisticVerifier const &) = delete;
  virtual OutputMatch verify(kernel::Graph const &graph) override;

  static std::mutex fp_mutex;

private:
  unsigned reference_ranks = 0;
  bool reference_valid = false;
  std::vector<cpu::CTensor> input_graph_fingerprints;
};

} // namespace search
} // namespace yirage