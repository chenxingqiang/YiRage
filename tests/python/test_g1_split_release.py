"""Independent CPU engine environments. Never present these as a joint process."""
import json
import os
from pathlib import Path

import pytest
from serving_test_utils import serving


@pytest.mark.skipif(not os.getenv("G1_ENGINE"), reason="requires the two CPU cert environments")
def test_split_release(serving):
    from yirage.serving import engine_g1_regression as g1

    engine = os.environ["G1_ENGINE"]
    assert engine in ("vllm", "sglang")
    stamp = [os.environ[k] for k in ("GITHUB_SHA", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")]
    report = g1.run_engine_g1_regression(quick=True, try_native=True).to_dict()
    evidence = {"source": stamp, "engine": engine, "report": report}
    Path(f"g1-{engine}.json").write_text(json.dumps(evidence, indent=2))

    def check(item, name):
        assert item["source"] == stamp and item["engine"] == name
        data = item["report"]
        assert not g1.validate_serving_engine_g1_regression(data)
        key = name + "_native"
        assert data[key + "_available"] is True
        assert data["native_parity_ok"] is True
        assert data[key]["parity_ok"] is True and not data[key].get("error")
        if name == "sglang":
            assert data[key]["batch"] == data["sglang_hybrid"]["batch"] == 3
            assert data[key]["radix_partial"] is True
            assert data[key]["used_rf_mlp"] is True
        rows = [row for row in data["chains"] if row["engine"] == key]
        assert len(rows) == 1 and rows[0]["parity_ok"] is True
        return rows[0]

    row = check(evidence, engine)
    if engine == "sglang":
        prior = json.loads(Path("g1-vllm.json").read_text())
        other = check(prior, "vllm")
        merged = dict(report, execution_mode="split_cpu", source=stamp,
                      vllm_native=prior["report"]["vllm_native"], vllm_native_available=True,
                      chains=[c for c in report["chains"] if c["engine"] == "torch_surrogate"]
                      + [other, row])
        assert not g1.validate_serving_engine_g1_regression(merged)
        assert not g1.validate_serving_native_release(merged)
        Path("g1-split-release.json").write_text(json.dumps(merged, indent=2))
