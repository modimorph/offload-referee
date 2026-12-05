import json
from pathlib import Path

import pytest

from oref_py import score as sc

FX = Path(__file__).resolve().parents[2] / "fixtures" / "demo"


@pytest.fixture(scope="module")
def data():
    manifest, sha, meas = sc.load(FX / "manifest.json", FX / "measurements.jsonl")
    return manifest, sha, meas


def jsonl(name):
    return [json.loads(x) for x in (FX / name).read_text().splitlines() if x.strip()]


def test_settle_equals_rust(data):
    manifest, sha, meas = data
    mine = sc.settle(manifest, sha, meas)
    rust = jsonl("expected-results.jsonl")
    assert len(mine) == len(rust) == 32
    for a, b in zip(mine, rust):
        for k in a:
            assert a[k] == b[k], (a["row_id"], k, a[k], b[k])


def test_score_equals_rust(data):
    manifest, sha, meas = data
    mine = sc.score(manifest, sc.settle(manifest, sha, meas))
    rust = json.loads((FX / "expected-score.json").read_text())
    assert mine["n_scored"] == rust["n_scored"] == 20
    for g in rust["groups"]:
        k = (g["predictor"], g["metric"], g["regime"], g["label"], g["split"])
        for f in ("n", "mdape_pct", "p90_ape_pct", "median_signed_pct"):
            assert mine["groups"][k][f] == pytest.approx(g[f], abs=1e-6), (k, f)
    assert len(mine["groups"]) == len(rust["groups"])
    for c in rust["checks"]:
        m = mine["checks"][c["id"]]
        assert (m["n"], m["statistic_pct"], m["holds"]) == (c["n"], c["statistic_pct"], c["holds"])


def test_hand_values(data):
    manifest, sha, meas = data
    checks = sc.score(manifest, sc.settle(manifest, sha, meas))["checks"]
    assert checks["large_error.as_shipped.v1.1.20.offload"]["statistic_pct"] == 68.75
    assert checks["fits_15.as_shipped.v1.1.22.offload"]["statistic_pct"] == 31.25


def test_sha_mismatch_raises(data):
    manifest, _, meas = data
    with pytest.raises(ValueError):
        sc.settle(manifest, "0" * 64, meas)


def test_cli_prints_json(capsys):
    assert sc.main(["--manifest", str(FX / "manifest.json"), "--measurements", str(FX / "measurements.jsonl")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_scored"] == 20
