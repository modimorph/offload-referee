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


def test_thread_tag_matches_the_rust_rule():
    def row(threads, extra):
        return {"flags": {"threads": threads, "extra": extra}}
    assert offload_mirror.thread_tag(row(None, [])) == "t24"
    assert offload_mirror.thread_tag(row(8, [])) == "t8"
    assert offload_mirror.thread_tag(row(16, ["-C", "0xFF", "--cpu-strict", "1"])) == "t16P"
    assert offload_mirror.thread_tag(row(16, ["-C", "0xFF"])) == "t16"


def test_mirror_matches_rust_v2_and_v3_predictions(capsys):
    for v in ("v2", "v3"):
        rc = offload_mirror.main(["--rows", str(FX / "rows.jsonl"), "--geometry", str(ROOT / "data" / "geometry"),
                                  "--params", str(ROOT / "predictors" / f"offload_budget-{v}.json"),
                                  "--predictions", str(FX / f"expected-predict-{v}.jsonl")])
        out = json.loads(capsys.readouterr().out)
        assert rc == 0 and out["rows"] == 16 and out["max_rel_diff"] < 1e-12, v
