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

#pragma once

#include "kernel/operator.h"

namespace yirage {
namespace kernel {

#ifdef YIRAGE_FINGERPRINT_USE_CUDA
bool launch_matmul_fingerprint(type::FPType *a, type::FPType *b,
                               type::FPType *c, int batches, int m, int n,
                               int k, int device);
#endif

class KNMatmulOp : public yirage::kernel::KNOperator {
public:
  KNMatmulOp(Graph *_graph, DTensor const &A, DTensor const &B);
  ~KNMatmulOp();
  bool fingerprint(void) override;

  operator json() const override;
};

void from_json(json const &j, KNMatmulOp &op);

} // namespace kernel
} // namespace yirage
