import argparse
import datetime
import json
import sys
from pathlib import Path

DEFAULT_BAR = {
    "statistic": "mdape",
    "checks": [
        {"id": "offload.tg128", "predictor_mode": "roofline", "predictor_version": None, "metric": "tg128",
         "regimes": ["static_offload", "moe_cache"], "split": "held_out", "headline_only": True, "op": "<=",
         "threshold_pct": 20.0, "min_n": 5, "meaning": "offload decode MdAPE at most 20 %"},
    ],
    "routes": {},
    "text": None,
}


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def build(rows, predictions, freeze_id, bar, frozen_utc):
    return {"schema": "oref.manifest/v1", "freeze_id": freeze_id, "frozen_utc": frozen_utc, "bar": bar,
            "rows": rows, "predictions": predictions}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m oref_py.make_manifest")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--predictions", required=True, nargs="+")
    ap.add_argument("--freeze-id", required=True)
    ap.add_argument("--bar")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        print(f"make_manifest: {out} exists; a frozen manifest is never rewritten", file=sys.stderr)
        return 4
    bar = json.loads(Path(a.bar).read_text()) if a.bar else DEFAULT_BAR
    preds = [p for f in a.predictions for p in jsonl(f)]
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(jsonl(a.rows), preds, a.freeze_id, bar, now), indent=1, sort_keys=True) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
