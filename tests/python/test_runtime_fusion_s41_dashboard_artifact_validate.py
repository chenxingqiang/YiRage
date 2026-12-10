# Copyright 2025 Chen Xingqiang (YiRage Project)
# SPDX-License-Identifier: Apache-2.0
"""S41: Serving dashboard artifact validate CLI (JSON + HTML + markdown bundle)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from serving_test_utils import serving
from test_runtime_fusion_s36_serving_dashboard import _synthetic_combined_for_dashboard


def test_runtime_fusion_version_s41(serving):
    assert serving.RuntimeFusion([]).inspect()["version"] == "s50"


def test_validate_dashboard_artifact_bundle(serving):
    from yirage.serving.serving_dashboard import (
        build_serving_dashboard_from_combined_archive,
        render_serving_dashboard_html,
        render_serving_dashboard_markdown,
        validate_serving_dashboard_artifact_bundle,
    )

    report = build_serving_dashboard_from_combined_archive(_synthetic_combined_for_dashboard())
    payload = report.to_dict()
    html_doc = render_serving_dashboard_html(report)
    md_doc = render_serving_dashboard_markdown(report)
    errors = validate_serving_dashboard_artifact_bundle(
        json_payload=payload,
        html_document=html_doc,
        markdown_document=md_doc,
    )
    assert errors == []


def test_dashboard_artifact_metadata(serving):
    from yirage.serving.serving_dashboard import (
        build_serving_dashboard_from_combined_archive,
        serving_dashboard_artifact_metadata,
    )

    payload = build_serving_dashboard_from_combined_archive(
        _synthetic_combined_for_dashboard()
    ).to_dict()
    meta = serving_dashboard_artifact_metadata(
        payload,
        json_path="artifacts/serving-dashboard.json",
        validation_ok=True,
        html_path="artifacts/serving-dashboard.html",
        markdown_path="artifacts/serving-dashboard.md",
        html_ok=True,
        markdown_ok=True,
    )
    assert meta["serving_dashboard_artifact_metadata"] is True
    assert meta["row_count"] == 5
    assert meta["merge_gate_ok"] is True
    json.dumps(meta)


def test_validate_dashboard_markdown_contract(serving):
    from yirage.serving.serving_dashboard import (
        build_serving_dashboard_from_combined_archive,
        render_serving_dashboard_markdown,
        validate_serving_dashboard_markdown,
    )

    report = build_serving_dashboard_from_combined_archive(_synthetic_combined_for_dashboard())
    md = render_serving_dashboard_markdown(report)
    assert validate_serving_dashboard_markdown(md) == []


def test_validate_dashboard_script_cli(tmp_path: Path):
    from yirage.serving.serving_dashboard import (
        build_serving_dashboard_from_combined_archive,
        render_serving_dashboard_html,
        render_serving_dashboard_markdown,
    )

    report = build_serving_dashboard_from_combined_archive(_synthetic_combined_for_dashboard())
    json_path = tmp_path / "dashboard.json"
    html_path = tmp_path / "dashboard.html"
    md_path = tmp_path / "dashboard.md"
    meta_path = tmp_path / "dashboard.meta.json"
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    html_path.write_text(render_serving_dashboard_html(report), encoding="utf-8")
    md_path.write_text(render_serving_dashboard_markdown(report), encoding="utf-8")

    repo = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts" / "validate_serving_dashboard.py"),
            str(json_path),
            "--html",
            str(html_path),
            "--markdown",
            str(md_path),
            "--metadata-output",
            str(meta_path),
        ],
        cwd=str(repo),
        env={"PYTHONPATH": "python", "YIRAGE_BACKEND": "cpu"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["validation_ok"] is True
    assert meta["html_ok"] is True


def test_cpu_cert_manifest_s41_contract():
    from yirage.serving.cpu_cert import serving_cpu_cert_manifest

    names = [s.name for s in serving_cpu_cert_manifest(quick=True)]
    assert "s41_contract" in names


def test_dashboard_validate_accepts_archive_without_sm_budget_row(serving):
    from yirage.serving.serving_dashboard import (
        build_serving_dashboard_from_combined_archive,
        render_serving_dashboard_html,
        render_serving_dashboard_markdown,
        validate_serving_dashboard_artifact_bundle,
    )

    archive = _synthetic_combined_for_dashboard()
    assert "vllm_paged_sm_budget" not in archive
    report = build_serving_dashboard_from_combined_archive(archive)
    payload = report.to_dict()
    assert all(row.get("section") != "vllm_paged_sm_budget" for row in payload["rows"])
    html_doc = render_serving_dashboard_html(report)
    md_doc = render_serving_dashboard_markdown(report)
    errors = validate_serving_dashboard_artifact_bundle(
        json_payload=payload,
        html_document=html_doc,
        markdown_document=md_doc,
    )
    assert errors == []


def test_dashboard_artifact_bundle_rejects_sibling_drift(serving):
    import html as html_lib

    from yirage.serving.serving_dashboard import (
        build_serving_dashboard_from_combined_archive,
        render_serving_dashboard_html,
        render_serving_dashboard_markdown,
        validate_serving_dashboard_artifact_bundle,
    )

    report = build_serving_dashboard_from_combined_archive(_synthetic_combined_for_dashboard())
    payload = report.to_dict()
    html_doc = render_serving_dashboard_html(report)
    md_doc = render_serving_dashboard_markdown(report)

    stale_version = validate_serving_dashboard_artifact_bundle(
        json_payload=payload,
        html_document=html_doc.replace(report.version, "s0", 1),
    )
    assert "html version mismatch with dashboard json" in stale_version
    assert "html archive_version mismatch with dashboard json" not in stale_version

    stale_archive = validate_serving_dashboard_artifact_bundle(
        json_payload=payload,
        html_document=html_doc.replace(report.archive_version, "s0", 1),
    )
    assert "html archive_version mismatch with dashboard json" in stale_archive
    assert "html version mismatch with dashboard json" not in stale_archive

    stale_markdown = validate_serving_dashboard_artifact_bundle(
        json_payload=payload,
        markdown_document=md_doc.replace(f"`{report.version}`", "`s0`", 1),
    )
    assert "markdown version mismatch with dashboard json" in stale_markdown

    missing_table = validate_serving_dashboard_artifact_bundle(
        json_payload=payload,
        markdown_document=md_doc.replace("| Section |", "| Section"),
    )
    assert "markdown.markdown missing marker: '| Section |'" in missing_table
    assert "markdown version mismatch with dashboard json" not in missing_table

    empty = validate_serving_dashboard_artifact_bundle(
        json_payload=payload,
        html_document="   ",
        markdown_document="\n",
    )
    assert "html.html document is empty" in empty
    assert "html version mismatch with dashboard json" in empty
    assert "html archive_version mismatch with dashboard json" in empty
    assert "markdown.markdown document is empty" in empty
    assert "markdown version mismatch with dashboard json" in empty
    assert not any("missing marker" in item for item in empty)

    escaped_payload = dict(payload)
    escaped_payload["version"] = "s50<script>"
    escaped_payload["archive_version"] = "s38&amp;"
    shell = (
        "<!DOCTYPE html> Serving Loop Dashboard <table> "
        'class="badge pass" Functional chains '
    )
    escaped_html = shell + (
        f"{html_lib.escape(escaped_payload['version'])} "
        f"{html_lib.escape(escaped_payload['archive_version'])}"
    )
    assert (
        validate_serving_dashboard_artifact_bundle(
            json_payload=escaped_payload,
            html_document=escaped_html,
        )
        == []
    )
    raw_html = shell + f"{escaped_payload['version']} {escaped_payload['archive_version']}"
    raw_errors = validate_serving_dashboard_artifact_bundle(
        json_payload=escaped_payload,
        html_document=raw_html,
    )
    assert "html version mismatch with dashboard json" in raw_errors
    assert "html archive_version mismatch with dashboard json" in raw_errors


def test_load_combined_archive_rejects_non_object(tmp_path, serving):
    from yirage.serving.serving_dashboard import load_combined_archive

    path = tmp_path / "archive.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="combined archive root must be a JSON object"):
        load_combined_archive(str(path))
    path.write_text('"s50"', encoding="utf-8")
    with pytest.raises(ValueError, match="combined archive root must be a JSON object"):
        load_combined_archive(str(path))

    payload = _synthetic_combined_for_dashboard()
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_combined_archive(str(path))
    assert loaded["serving_combined_nightly_archive"] is True
    assert loaded["version"] == payload["version"]
