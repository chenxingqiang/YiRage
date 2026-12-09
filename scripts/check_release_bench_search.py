#!/usr/bin/env python3
# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""Reject a performance report that skipped fusion search."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def release_bench_search_errors(rows: list[dict]) -> list[str]:
    """Return errors when a row did not actually run superoptimize."""
    errors: list[str] = []
    if not rows:
        return ["release benchmark has no rows"]
    for index, row in enumerate(rows):
        name = row.get("workload", index)
        skipped = row.get("fusion_search_skipped")
        executed = row.get("search_executed")
        if skipped is True or executed is False or (skipped is not False and executed is not True):
            errors.append(
                f"{name}: release perf requires fusion_search_skipped false "
                "and search_executed true"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: check_release_bench_search.py REPORT.json", file=sys.stderr)
        return 2
    payload = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    rows = payload.get("results", payload if isinstance(payload, list) else None)
    if not isinstance(rows, list):
        print("report must be a list or an object with results", file=sys.stderr)
        return 2
    errors = release_bench_search_errors(rows)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(f"release search gate ok ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
