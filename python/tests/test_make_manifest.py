import json
import shutil
import subprocess
from pathlib import Path

import pytest

from oref_py import make_manifest

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "fixtures" / "offload-rows" / "rows.jsonl"
PREDS = ROOT / "fixtures" / "offload-rows" / "expected-predict-v1.jsonl"


def oref_bin():
    found = [shutil.which("oref")] + [str(ROOT / "target" / k / "oref") for k in ("release", "debug")]
    return next((c for c in found if c and Path(c).exists()), None)


def test_manifest_is_accepted_by_freeze_and_never_rewritten(tmp_path):
    out = tmp_path / "freeze" / "manifest.json"
    assert make_manifest.main(["--rows", str(ROWS), "--predictions", str(PREDS), "--freeze-id", "t.v1", "--out", str(out)]) == 0
    m = json.loads(out.read_text())
    assert len(m["rows"]) == 16 and len(m["predictions"]) == 32
    assert make_manifest.main(["--rows", str(ROWS), "--predictions", str(PREDS), "--freeze-id", "t.v1", "--out", str(out)]) == 4
    oref = oref_bin()
    if oref is None:
        pytest.skip("build the oref binary first: cargo build --locked")
    subprocess.run([oref, "freeze", "--manifest", str(out)], check=True, capture_output=True)
    checked = subprocess.run([oref, "freeze", "--check", "--manifest", str(out)], check=True, capture_output=True, text=True)
    assert json.loads(checked.stdout)["verified"] is True
