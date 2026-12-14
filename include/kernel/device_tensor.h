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

#include "config.h"
#include "cpu/cmem_tensor.h"
#include "layout.h"
#include "type.h"
#include "utils/json_utils.h"
#include <atomic>
#include <cstddef>
#include <functional>

namespace yirage {
namespace kernel {

class KNOperator;

struct alignas(16) DTensor {
  DTensor(void);
  inline bool operator==(DTensor const &b) const {
    if (data_type != b.data_type) {
      return false;
    }
    if (layout != b.layout) {
      return false;
    }
    if (num_dims != b.num_dims) {
      return false;
    }
    for (int i = 0; i < num_dims; i++) {
      if (dim[i] != b.dim[i]) {
        return false;
      }
      // if (stride[i] != b.stride[i]) {
      //   return false;
      // }
    }
    if (owner_op != b.owner_op) {
      return false;
    }
    if (owner_ts_idx != b.owner_ts_idx) {
      return false;
    }
    assert(data_offset == b.data_offset);
    return true;
  }
  inline bool operator!=(DTensor const &b) const {
    if (data_type != b.data_type) {
      return true;
    }
    if (layout != b.layout) {
      return true;
    }
    if (num_dims != b.num_dims) {
      return true;
    }
    for (int i = 0; i < num_dims; i++) {
      if (dim[i] != b.dim[i]) {
        return true;
      }
      // if (stride[i] != b.stride[i]) {
      //   return true;
      // }
    }
    if (owner_op != b.owner_op) {
      return true;
    }
    if (owner_ts_idx != b.owner_ts_idx) {
      return true;
    }
    assert(data_offset == b.data_offset);
    return false;
  }

  inline size_t num_elements() const {
    size_t num = 1;
    for (int i = 0; i < num_dims; i++) {
      num *= dim[i];
    }
    return num;
  }

  inline size_t data_size() const {
    using namespace yirage::type;
    size_t data_type_size = get_datatype_size(data_type);
    return num_elements() * data_type_size;
  }

  inline size_t fingerprint_size() const {
    using namespace yirage::type;
    size_t data_type_size = sizeof(FPType);
    return num_elements() * data_type_size;
  }

  static const DTensor EMPTY_TENSOR;

  // hash related functions
  size_t get_owner_independent_hash() const;

  bool has_same_fingerprint(yirage::cpu::CTensor const &ref) const;
  yirage::cpu::CTensor copy_fingerprint_to_ctensor() const;

public:
  yirage::type::DataType data_type;
  yirage::layout::DmemLayout layout;
  int num_dims;
  int dim[yirage::config::MAX_TENSOR_DIMS];
  type::GuidType guid;
  // int stride[MAX_TENSOR_DIMS];
  //  DTensor fields
  KNOperator *owner_op;
  int owner_ts_idx;
  // pointer to data
  // void *data_ptr;
  // offset in device memory
  int64_t data_offset;
  // pointer to fingerprint
  // yirage::type::FPType *fp_ptr;
  // offset in device memory in bytes
  int64_t fp_offset;

  static std::atomic<int64_t> next_guid;
};

// A whole number of residue periods would otherwise seed every rank at zero.
inline type::FPType fingerprint_rank_seed(size_t elements, unsigned rank) {
  size_t step = elements % config::FP_PQ;
  return (step ? step : 1) * rank % config::FP_PQ;
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
inline bool valid_fingerprint_buffer(DTensor const &t) {
  if (t.num_dims < 1 || t.num_dims > config::MAX_TENSOR_DIMS ||
      t.fp_offset < 0 || t.fp_offset % sizeof(type::FPType) != 0 ||
      static_cast<size_t>(t.fp_offset) >= config::MAX_DMEM_FP_SIZE)
    return false;
  size_t remaining =
      (config::MAX_DMEM_FP_SIZE - t.fp_offset) / sizeof(type::FPType);
  for (int d = 0; d < t.num_dims; ++d) {
    if (t.dim[d] <= 0)
      return false;
    remaining /= t.dim[d];
  }
  return remaining != 0;
}

inline bool disjoint_fingerprint_storage(DTensor const &a, DTensor const &b) {
  return valid_fingerprint_buffer(a) && valid_fingerprint_buffer(b) &&
         a.data_type == b.data_type &&
         (a.fp_offset + a.fingerprint_size() <=
              static_cast<size_t>(b.fp_offset) ||
          b.fp_offset + b.fingerprint_size() <=
              static_cast<size_t>(a.fp_offset));
}

inline bool separate_fingerprint_buffers(DTensor const &a, DTensor const &b) {
  return a.num_dims == b.num_dims && disjoint_fingerprint_storage(a, b);
}
#endif

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(DTensor, data_type, layout, num_dims, dim,
                                   guid)

} // namespace kernel
} // namespace yirage

namespace std {
template <> struct hash<yirage::kernel::DTensor> {
  size_t operator()(yirage::kernel::DTensor const &) const;
};
}; // namespace std
