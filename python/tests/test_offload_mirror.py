import json
from pathlib import Path

from oref_py import offload_mirror

ROOT = Path(__file__).resolve().parents[2]
FX = ROOT / "fixtures" / "offload-rows"


def test_mirror_matches_rust_v1_predictions(capsys):
    rc = offload_mirror.main(["--rows", str(FX / "rows.jsonl"), "--geometry", str(ROOT / "data" / "geometry"),
                              "--params", str(ROOT / "predictors" / "offload_budget-v1.json"),
                              "--predictions", str(FX / "expected-predict-v1.jsonl")])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["rows"] == 16 and out["max_rel_diff"] < 1e-12
