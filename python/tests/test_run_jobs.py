import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from oref_py import run_jobs

ROOT = Path(__file__).resolve().parents[2]
FX = ROOT / "fixtures" / "demo"
ENGINE = ROOT / "fixtures" / "measure-fake-queue" / "oref.fixture.demo.fx.dense8b.q4.ctx4k.20261205T120000Z"


def script(path, body):
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_runner_output_is_collected(tmp_path):
    found = [shutil.which("oref")] + [str(ROOT / "target" / k / "oref") for k in ("release", "debug")]
    oref = next((c for c in found if c and Path(c).exists()), None)
    if oref is None:
        pytest.skip("build the oref binary first: cargo build --locked")
    smi_text = (ENGINE / "smi-before.txt").read_text()
    smi = script(tmp_path / "nvidia-smi", f"import sys\nif any(a.startswith('--query-gpu') for a in sys.argv):\n    print('NVIDIA GeForce RTX 4090, 400, 0')\nelse:\n    sys.stdout.write({smi_text!r})\n")
    bench = script(tmp_path / "llama-bench", f"import sys\nsys.stdout.write({(ENGINE / 'engine.json').read_text()!r})\n")
    q, res = tmp_path / "q", tmp_path / "res"
    subprocess.run([oref, "measure", "plan", "--manifest", str(FX / "manifest.json"), "--queue-dir", str(q), "--owner", "t",
                    "--rows", "fx.dense8b.q4.ctx4k", "--binary", str(bench)], check=True)
    assert run_jobs.main(["--queue-dir", str(q), "--results-dir", str(res), "--nvidia-smi", str(smi), "--allow-non-linux"]) == 0
    out = tmp_path / "m.jsonl"
    subprocess.run([oref, "measure", "collect", "--manifest", str(FX / "manifest.json"), "--results-dir", str(res), "--out", str(out)], check=True)
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert {(m["metric"], m["flags"]["failed"], m["flags"]["contaminated"], m["flags"]["spill"]) for m in lines} == {
        ("tg128", False, False, False), ("pp512", False, False, False)}
    assert run_jobs.main(["--queue-dir", str(q), "--results-dir", str(res), "--nvidia-smi", str(smi), "--allow-non-linux"]) == 0
