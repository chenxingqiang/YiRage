#!/usr/bin/env python3
# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""Fail if README or INSTALLATION claim Full support the manifest does not."""

from __future__ import annotations

import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # PyYAML is not a runtime dependency of the serving tests.
    yaml = None


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "backend_capabilities.yaml"
DOCS = (
    ROOT / "README.md",
    ROOT / "docs" / "INSTALLATION.md",
    ROOT / "NOTICE",
)


def load_manifest(path: Path = MANIFEST) -> dict:
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text)
    else:
        data = _minimal_yaml_platforms(text)
    if not isinstance(data, dict) or "backends" not in data or "platforms" not in data:
        raise ValueError(f"{path} must define backends and platforms")
    return data


def _minimal_yaml_platforms(text: str) -> dict:
    """Read the platform status lines without PyYAML."""
    backends: dict[str, dict] = {}
    platforms: dict[str, dict] = {}
    section = None
    current = None
    bucket: dict | None = None
    for raw in text.splitlines():
        if raw.startswith("backends:"):
            section, current, bucket = "backends", None, backends
            continue
        if raw.startswith("platforms:"):
            section, current, bucket = "platforms", None, platforms
            continue
        if not raw.startswith("  ") or raw.startswith("    "):
            if raw[:1].isalpha() and raw.endswith(":"):
                section = None
            continue
        if raw.startswith("  ") and not raw.startswith("    ") and raw.rstrip().endswith(":"):
            current = raw.strip()[:-1]
            if bucket is not None:
                bucket[current] = {}
            continue
        if current and bucket is not None and raw.startswith("    ") and ":" in raw:
            key, value = raw.strip().split(":", 1)
            parsed = value.strip().strip('"')
            if parsed.startswith("[") and parsed.endswith("]"):
                parsed = [item.strip() for item in parsed[1:-1].split(",") if item.strip()]
            elif parsed == "true":
                parsed = True
            elif parsed == "false":
                parsed = False
            bucket[current][key] = parsed
    return {"backends": backends, "platforms": platforms}


def full_support_errors(manifest: dict | None = None) -> list[str]:
    manifest = manifest or load_manifest()
    errors: list[str] = []
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    install = (ROOT / "docs" / "INSTALLATION.md").read_text(encoding="utf-8")
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    for label, text in (("README.md", readme), ("docs/INSTALLATION.md", install)):
        if "✅ Full support" in text:
            errors.append(f"{label} still contains a Full support row")
    if "complete backends:" in notice:
        errors.append("NOTICE still lists complete backends")
    for name, spec in manifest["backends"].items():
        tier = str(spec.get("tier", ""))
        if tier == "complete" and spec.get("device_ci") is not True:
            errors.append(f"{name} is tier complete without device_ci")
    for name, spec in manifest["platforms"].items():
        status = str(spec.get("readme_status", ""))
        if "Full support" in status:
            errors.append(f"platform {name} readme_status says Full support")
        if status not in readme or status not in install:
            errors.append(f"platform {name} status is missing from README or INSTALLATION")
        for backend in spec.get("backends", []):
            if backend not in manifest["backends"]:
                errors.append(f"platform {name} references unknown backend {backend}")
    return errors


def main() -> int:
    errors = full_support_errors()
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("backend capability manifest matches the support claims")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
