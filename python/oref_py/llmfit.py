from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SIDECAR_SCHEMA = "oref.llmfit_run/v1"
FORBIDDEN = ("--share",)


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def run(exe: Path, args: list[str], out_dir: Path, name: str, timeout_s: float = 600.0) -> dict:
    bad = [a for a in args if a in FORBIDDEN]
    if bad:
        raise ValueError(f"refused: {bad} would publish results")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(exe), *args]
    start = now_utc()
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
    end = now_utc()
    raw = out_dir / f"{name}.json"
    raw.write_bytes(proc.stdout)
    side = {
        "schema": SIDECAR_SCHEMA,
        "command": cmd,
        "exit_code": proc.returncode,
        "start_utc": start,
        "end_utc": end,
        "raw_path": raw.name,
        "raw_sha256": hashlib.sha256(proc.stdout).hexdigest(),
        "stderr_tail": proc.stderr.decode("utf-8", "replace")[-2000:],
        "json_ok": _is_json(proc.stdout),
    }
    (out_dir / f"{name}.run.json").write_text(json.dumps(side, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return side


def _is_json(b: bytes) -> bool:
    try:
        json.loads(b)
        return True
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oref_py.llmfit")
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    args = a.args[1:] if a.args[:1] == ["--"] else a.args
    try:
        side = run(a.exe, args, a.out_dir, a.name, a.timeout_s)
    except ValueError as e:
        print(f"oref_py.llmfit: {e}", file=sys.stderr)
        return 4
    print(json.dumps({k: side[k] for k in ("exit_code", "raw_path", "raw_sha256", "json_ok")}, sort_keys=True))
    return 0 if side["exit_code"] == 0 and side["json_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
