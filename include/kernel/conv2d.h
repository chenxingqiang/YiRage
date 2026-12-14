/* Copyright 2025 Chen Xingqiang (YiRage Project)
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "cutlass/cutlass.h"
#include "kernel/operator.h"

namespace yirage {
namespace kernel {

// Dense NCHW input and grouped OIHW filters. Use logical tensor order.
struct Conv2dFingerprint {
  int channels, height, width, filters, kernel_h, kernel_w, out_h, out_w;
  int stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups;

  CUTLASS_HOST_DEVICE type::FPType
  evaluate(type::FPType const *x, type::FPType const *w, size_t i) const {
    int ox = i % out_w;
    i /= out_w;
    int oy = i % out_h;
    i /= out_h;
    int filter = i % filters;
    size_t batch = i / filters;
    int depth = channels / groups;
    int first = (filter / (filters / groups)) * depth;
    int64_t top = int64_t(oy) * stride_h - pad_h;
    int64_t left = int64_t(ox) * stride_w - pad_w;
    uint32_t sum = 0;
    for (int c = 0; c < depth; ++c) {
      for (int r = 0; r < kernel_h; ++r) {
        int64_t y = top + int64_t(r) * dilation_h;
        if (y < 0 || y >= height)
          continue;
        for (int s = 0; s < kernel_w; ++s) {
          int64_t col = left + int64_t(s) * dilation_w;
          if (col < 0 || col >= width)
            continue;
          size_t input =
              ((batch * channels + first + c) * height + y) * width + col;
          size_t weight =
              ((size_t(filter) * depth + c) * kernel_h + r) * kernel_w + s;
          // Reduce every term so a uint16 product plus the residue fits uint32.
          sum = (sum + uint32_t(x[input]) * w[weight]) % config::FP_PQ;
        }
      }
    }
    return static_cast<type::FPType>(sum);
  }
};

#ifdef YIRAGE_FINGERPRINT_USE_CUDA
bool launch_conv2d_fingerprint(Conv2dFingerprint spec, type::FPType const *x,
                               type::FPType const *w, type::FPType *out,
                               size_t count, int device);
#endif

class KNConv2dOp : public yirage::kernel::KNOperator {
public:
  KNConv2dOp(Graph *_graph, DTensor const &input, DTensor const &weight,
             int stride_h, int stride_w, int padding_h, int padding_w,
             int dilation_h, int dilation_w, int groups = 1);
  ~KNConv2dOp();
  bool fingerprint(void) override;

  operator json() const override;

public:
  int stride_h;
  int stride_w;
  int padding_h;
  int padding_w;
  int dilation_h;
  int dilation_w;
  int groups;
};

void from_json(json const &j, KNConv2dOp &op);

bool kn_operator_conv2d_params(KNOperator const *op, int *stride_h,
                               int *stride_w, int *padding_h, int *padding_w,
                               int *dilation_h, int *dilation_w, int *groups);

} // namespace kernel
} // namespace yirage
