import hashlib
import json
import sys
from pathlib import Path

import pytest

from oref_py import llmfit


@pytest.fixture
def fake_exe(tmp_path):
    script = tmp_path / "fake_llmfit.py"
    script.write_text('import json,sys\nprint(json.dumps({"models":[{"name":"x","estimated_tps":1.5}],"argv":sys.argv[1:]}))\n')
    return script


def test_run_keeps_raw_and_sidecar(tmp_path, fake_exe):
    out = tmp_path / "out"
    side = llmfit.run(Path(sys.executable), [str(fake_exe), "info", "x", "--json"], out, "x")
    raw = (out / "x.json").read_bytes()
    assert side["raw_sha256"] == hashlib.sha256(raw).hexdigest()
    assert side["exit_code"] == 0 and side["json_ok"]
    assert json.loads(raw)["argv"] == ["info", "x", "--json"]
    assert json.loads((out / "x.run.json").read_text())["schema"] == "oref.llmfit_run/v1"


def test_share_is_refused(tmp_path, fake_exe):
    with pytest.raises(ValueError):
        llmfit.run(Path(sys.executable), [str(fake_exe), "bench", "--share"], tmp_path, "y")
    rc = llmfit.main(["--exe", sys.executable, "--out-dir", str(tmp_path), "--name", "z", "--", str(fake_exe), "--share"])
    assert rc == 4
