#!/usr/bin/env python3
# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""Validate a serving report.

``--require-native`` is the release gate. Torch ``parity_ok`` can stay true
when the native tier fails; this flag makes that payload exit 1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_validator():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "python"))
    from yirage.serving.engine_g1_regression import (
        validate_serving_engine_g1_regression,
        validate_serving_native_release,
    )
    from yirage.serving.engine_native_multistep_bench import (
        validate_serving_engine_native_multistep_bench,
    )

    return (
        validate_serving_engine_g1_regression,
        validate_serving_engine_native_multistep_bench,
        validate_serving_native_release,
    )


def cert_errors(payload: dict, *, require_native: bool) -> list[str]:
    g1, multistep, native = _load_validator()
    errors: list[str] = []
    if payload.get("serving_engine_g1_regression") is True:
        errors.extend(g1(payload))
    elif payload.get("serving_engine_native_multistep_bench") is True:
        errors.extend(multistep(payload))
    else:
        errors.append("report is not a G1 or native-multistep serving payload")
    if require_native:
        errors.extend(native(payload))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--require-native", action="store_true")
    args = parser.parse_args(argv)
    payload = json.loads(Path(args.report).read_text(encoding="utf-8"))
    errors = cert_errors(payload, require_native=args.require_native)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("serving cert ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
