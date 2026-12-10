# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""Apple ``hw.model`` to GPU family.

This table matches ``apple_gpu_family_from_hw_model`` in
``src/kernel/mps/mps_optimizer.cc``. Unknown models return 0. They are not
reported as M2.
"""

from __future__ import annotations

UNKNOWN_GPU_FAMILY = 0


def apple_gpu_family_from_hw_model(model: str) -> int:
    """Return 7 (M1), 8 (M2), 9 (M3), 10 (M4), or 0 when the model is unknown."""
    if not model:
        return UNKNOWN_GPU_FAMILY
    if any(token in model for token in ("Mac14,13", "Mac14,14", "Mac14,15")):
        return 7
    if "Mac15,4" in model or "Mac15,5" in model:
        return 8
    if "Mac16" in model:
        return 10
    if "Mac15" in model:
        return 9
    if "Mac14" in model:
        return 8
    if "Mac13" in model:
        return 7
    return UNKNOWN_GPU_FAMILY
