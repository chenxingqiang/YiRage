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

#include "cutlass/cutlass.h"
#include "kernel/operator.h"

namespace yirage {
namespace kernel {

// A partition indexes a dense logical fingerprint, independent of data strides.
// Transpose01 keeps the trailing slab intact and swaps the two outer axes.
struct FingerprintRegion {
  size_t inner, width, extent, start;
  bool transpose;

  CUTLASS_HOST_DEVICE size_t index(size_t i) const {
    size_t block = i / inner;
    size_t row = block / width;
    size_t col = block % width;
    size_t mapped = transpose ? col * extent + row : row * extent + start + col;
    return mapped * inner + i % inner;
  }
};

bool fingerprint_partition(KNOperator const &op, int axis, bool join);
bool fingerprint_transpose01(KNOperator const &op);
#ifdef YIRAGE_FINGERPRINT_USE_CUDA
bool copy_cuda_region(type::FPType *whole, type::FPType *part, size_t count,
                      FingerprintRegion region, bool join, int device);
#endif

class KNChunkOp : public yirage::kernel::KNOperator {
public:
  KNChunkOp(Graph *_graph, DTensor const &input, int chunk_size, int dim);
  ~KNChunkOp();
  bool fingerprint(void) override;

  operator json() const override;

public:
  int chunk_size, chunk_dim;
};

void from_json(json const &j, KNChunkOp &op);

} // namespace kernel
} // namespace yirage
