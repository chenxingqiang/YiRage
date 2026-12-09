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

#if defined(YIRAGE_BACKEND_USE_CUDA) ||                                        \
    defined(YIRAGE_FINGERPRINT_USE_MACA) ||                                    \
    defined(YIRAGE_FINGERPRINT_USE_ASCEND)

#include "kernel/device_tensor.h"
#include "threadblock/operator.h"
#include "threadblock/smem_tensor.h"

namespace yirage {
namespace threadblock {

struct alignas(16) NewKernelParams {
  const static int MAX_NUM_OPERATORS = 16;
  const static int MAX_NUM_PARAMETERS = 160;
  const static int MAX_NUM_DMEM_INPUTS = 4;
  const static int MAX_NUM_DMEM_OUTPUTS = 4;
  int num_operators, num_parameters, num_dmem_inputs, num_dmem_outputs;
  int parameters[MAX_NUM_PARAMETERS];
  yirage::type::TBOperatorType operator_types[MAX_NUM_OPERATORS];
  int64_t dmem_input_offsets[MAX_NUM_DMEM_INPUTS];
  int64_t dmem_output_offsets[MAX_NUM_DMEM_OUTPUTS];
  bool operator_after_accum[MAX_NUM_OPERATORS];
};

struct alignas(16) KernelParams {
  const static int MAX_NUM_OPERATORS = 10;
  const static int MAX_TOTAL_SMEM_INPUTS = 16;
  const static int MAX_TOTAL_SMEM_OUTPUTS = 10;
  const static int MAX_NUM_DMEM_INPUTS = 4;
  const static int MAX_NUM_DMEM_OUTPUTS = 4;
  int forloop_range;
  int num_operators, num_smem_inputs, num_smem_outputs;
  int operator_num_inputs[MAX_NUM_OPERATORS],
      operator_num_outputs[MAX_NUM_OPERATORS];
  yirage::type::TBOperatorType operator_types[MAX_NUM_OPERATORS];
  yirage::threadblock::STensor smem_inputs[MAX_TOTAL_SMEM_INPUTS];
  yirage::threadblock::STensor smem_outputs[MAX_TOTAL_SMEM_OUTPUTS];
  // input dtensors in device memory
  int num_dmem_inputs, num_dmem_outputs;
  yirage::kernel::DTensor dmem_inputs[MAX_NUM_DMEM_INPUTS];
  yirage::kernel::DTensor dmem_outputs[MAX_NUM_DMEM_INPUTS];
  // mappings between input dtensors and stensors
  int3 input_map[MAX_NUM_DMEM_INPUTS];
  int forloop_dim[MAX_NUM_DMEM_INPUTS];
  // mappings between output dtensors and their stensors
  int3 output_map;
};

} // namespace threadblock
} // namespace yirage
#endif
