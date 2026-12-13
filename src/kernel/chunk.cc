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

#include "kernel/chunk.h"
#include "kernel/device_memory_manager.h"
#include "kernel/graph.h"
#include "utils/hash_utils.h"
#include <cassert>

namespace yirage {
namespace kernel {

std::vector<DTensor> Graph::chunk(DTensor const &input, int chunk_size,
                                  int dim) {
  KNOperator *op = create_chunk_op(input, chunk_size, dim);
  assert(op != nullptr);
  operators.push_back(op);
  assert(op->output_tensors.size() > 0);
  return op->output_tensors;
}

int Graph::chunk(DTensor const *input, int chunk_size, int dim) {
  return (int)chunk(*input, chunk_size, dim).size();
}

KNOperator *Graph::create_chunk_op(DTensor const &input, int chunk_size,
                                   int dim) {
  if (dim < 0 || dim >= input.num_dims || chunk_size <= 0) {
    return nullptr;
  }
  if (input.dim[dim] % chunk_size != 0) {
    return nullptr;
  }
  if (!this->can_allocate(input)) {
    return nullptr;
  }

  KNChunkOp *op = new KNChunkOp(this, input, chunk_size, dim);
  return op;
}

KNChunkOp::KNChunkOp(Graph *_graph, DTensor const &input, int chunk_size,
                     int dim)
    : KNOperator(_graph, (type::KNOperatorType)(type::KN_CHUNK_0_OP + dim),
                 input),
      chunk_size(chunk_size), chunk_dim(dim) {
  assert(input.dim[dim] % chunk_size == 0);

  for (size_t i = 0; i < chunk_size; ++i) {
    DTensor output_i = input;
    output_i.dim[dim] /= chunk_size;
    output_i.owner_op = this;
    output_i.owner_ts_idx = i;
    output_i.guid = DTensor::next_guid++;
    kgraph->allocate(output_i);
    output_tensors.push_back(output_i);
  }
}

KNChunkOp::~KNChunkOp() {
  for (auto it = output_tensors.rbegin(); it != output_tensors.rend(); ++it) {
    kgraph->free(*it);
  }
}

KNChunkOp::operator json() const {
  return {
      {"op_type", op_type},
      {"input_tensors", input_tensors},
      {"output_tensors", output_tensors},
      {"chunk_size", chunk_size},
      {"chunk_dim", chunk_dim},
  };
}

void from_json(json const &j, KNChunkOp &op) {
  j.at("op_type").get_to(op.op_type);
  j.at("input_tensors").get_to(op.input_tensors);
  j.at("output_tensors").get_to(op.output_tensors);
  j.at("chunk_size").get_to(op.chunk_size);
  j.at("chunk_dim").get_to(op.chunk_dim);
}

#if defined(YIRAGE_FINGERPRINT_USE_CPU) || defined(YIRAGE_FINGERPRINT_USE_CUDA)
namespace {
bool valid_buffer(DTensor const &t) {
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

bool copy_region(Graph const &graph, DTensor const &whole, DTensor const &part,
                 FingerprintRegion region, bool join) {
  auto mesh = graph.gpu_dim;
  if (graph.disable_fingerprint || mesh.x == 0 || mesh.y != 1 || mesh.z != 1 ||
      mesh.x > config::MAX_NUM_DEVICES)
    return false;
  auto *manager = DeviceMemoryManager::get_instance();
  if (!manager || manager->num_gpus < static_cast<int>(mesh.x))
    return false;
  for (unsigned rank = 0; rank < mesh.x; ++rank) {
    char *base = manager->fp_base_ptr[rank];
    if (!base)
      return false;
    auto *a = reinterpret_cast<type::FPType *>(base + whole.fp_offset);
    auto *b = reinterpret_cast<type::FPType *>(base + part.fp_offset);
#ifdef YIRAGE_FINGERPRINT_USE_CUDA
    if (!copy_cuda_region(a, b, part.num_elements(), region, join,
                          manager->gpu_id))
      return false;
#else
    for (size_t i = 0; i < part.num_elements(); ++i) {
      if (join)
        a[region.index(i)] = b[i];
      else
        b[i] = a[region.index(i)];
    }
#endif
  }
  return true;
}

bool compatible(DTensor const &a, DTensor const &b) {
  return valid_buffer(b) && a.num_dims == b.num_dims &&
         a.data_type == b.data_type &&
         (a.fp_offset + a.fingerprint_size() <=
              static_cast<size_t>(b.fp_offset) ||
          b.fp_offset + b.fingerprint_size() <=
              static_cast<size_t>(a.fp_offset));
}
} // namespace

bool fingerprint_partition(KNOperator const &op, int axis, bool join) {
  auto const &full = join ? op.output_tensors : op.input_tensors;
  auto const &parts = join ? op.input_tensors : op.output_tensors;
  if (full.size() != 1 || parts.empty() || !valid_buffer(full.front()))
    return false;
  auto const &whole = full.front();
  if (axis < 0 || axis >= whole.num_dims)
    return false;
  int remaining = whole.dim[axis];
  size_t output_end = 0;
  for (auto const &part : parts) {
    if (!compatible(whole, part) || part.dim[axis] > remaining)
      return false;
    for (int d = 0; d < whole.num_dims; ++d)
      if (d != axis && whole.dim[d] != part.dim[d])
        return false;
    // Split and chunk allocate outputs in order. Concat may read one input
    // twice.
    if (!join) {
      if (static_cast<size_t>(part.fp_offset) < output_end)
        return false;
      output_end = part.fp_offset + part.fingerprint_size();
    }
    remaining -= part.dim[axis];
  }
  if (remaining != 0)
    return false;
  size_t inner = 1;
  for (int d = axis + 1; d < whole.num_dims; ++d)
    inner *= whole.dim[d];
  size_t start = 0;
  for (auto const &part : parts) {
    FingerprintRegion region{inner, static_cast<size_t>(part.dim[axis]),
                             static_cast<size_t>(whole.dim[axis]), start,
                             false};
    if (!copy_region(*op.kgraph, whole, part, region, join))
      return false;
    start += region.width;
  }
  return true;
}

bool fingerprint_transpose01(KNOperator const &op) {
  if (op.input_tensors.size() != 1 || op.output_tensors.size() != 1)
    return false;
  auto const &src = op.input_tensors.front();
  auto const &dst = op.output_tensors.front();
  if (!valid_buffer(src) || src.num_dims < 2 || !compatible(src, dst))
    return false;
  for (int d = 0; d < src.num_dims; ++d)
    if (dst.dim[d] != src.dim[d < 2 ? 1 - d : d])
      return false;
  FingerprintRegion region{src.num_elements() / src.dim[0] / src.dim[1],
                           static_cast<size_t>(src.dim[0]),
                           static_cast<size_t>(src.dim[1]), 0, true};
  return copy_region(*op.kgraph, src, dst, region, false);
}

bool KNChunkOp::fingerprint(void) {
  return chunk_size > 0 &&
         output_tensors.size() == static_cast<size_t>(chunk_size) &&
         fingerprint_partition(*this, chunk_dim, false);
}
#elif defined(YIRAGE_FINGERPRINT_USE_ASCEND)
bool KNChunkOp::fingerprint(void) { return true; }
#endif

} // namespace kernel
} // namespace yirage
