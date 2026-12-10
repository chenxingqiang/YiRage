# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""Dtype-specific numeric tolerances for MPS correctness checks."""

from __future__ import annotations


def mps_close_tolerances(dtype_name: str) -> tuple[float, float]:
    """Return ``(rtol, atol)`` for a torch dtype name.

    fp16 and bf16 use a relative tolerance. fp32 stays much tighter than the
    old absolute ``max_diff < 0.1`` gate.
    """
    name = dtype_name.replace("torch.", "")
    if name in {"float16", "half", "bfloat16"}:
        return 1e-2, 1e-2
    return 1e-4, 1e-4
