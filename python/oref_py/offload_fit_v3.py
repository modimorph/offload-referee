import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def predict(binary, geometry, params, rows, replay, out_dir, tag):
    pred, feat = Path(out_dir) / f"{tag}.pred.jsonl", Path(out_dir) / f"{tag}.feat.jsonl"
    subprocess.run([binary, "predict", "--predictor", "offload_budget@2", "--params", str(params), "--geometry", geometry, "--rows", rows,
                    "--cache-replay", replay, "--command", "offload_fit_v3", "--features-out", str(feat), "--out", str(pred)], check=True, capture_output=True)
    tg = {p["row_id"]: p["value_tok_s"] for p in jl(pred) if p["metric"] == "tg128"}
    return tg, {f["row_id"]: f["decode"] for f in jl(feat)}


def solve(x, y):
    sxx = [[sum(a[i] * a[j] for a in x) for j in range(2)] for i in range(2)]
    sxy = [sum(a[i] * b for a, b in zip(x, y)) for i in range(2)]
    det = sxx[0][0] * sxx[1][1] - sxx[0][1] * sxx[1][0]
    return [(sxy[0] * sxx[1][1] - sxy[1] * sxx[0][1]) / det, (sxx[0][0] * sxy[1] - sxx[1][0] * sxy[0]) / det]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fit offload_budget v3: the v2 coefficients unchanged plus cache_pcie and cache_island_s, least squares on the relative decode-time residual of share-0 moe_cache rows.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--params-v2", required=True)
    ap.add_argument("--set", nargs=3, action="append", metavar=("ROWS", "REPLAY", "MEASURED"), required=True)
    ap.add_argument("--fit-rows", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args(argv)
    v2 = json.loads(Path(a.params_v2).read_text())
    base = json.loads(json.dumps(v2))
    base["decode"].update(cache_pcie=0.0, cache_island_s=0.0)
    meas, t0, feats, rows_of = {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as td:
        bp = Path(td) / "base.json"
        bp.write_text(json.dumps(base))
        for i, (rows, replay, measured) in enumerate(a.set):
            m = json.loads(Path(measured).read_text())
            meas.update({k: v["tg128"] for k, v in m.items()})
            tg, f = predict(a.binary, a.geometry, bp, rows, replay, td, f"s{i}")
            t0.update({k: 1.0 / v for k, v in tg.items() if v})
            feats.update(f)
            rows_of.update({r["row_id"]: r for r in jl(rows)})
    fit = [r for r in a.fit_rows if r in meas and r in t0]
    x = [[feats[r].get("cache_up_s", 0.0) / (1 / meas[r]), feats[r].get("cache_islands", 0.0) / (1 / meas[r])] for r in fit]
    y = [((1 / meas[r]) - t0[r]) / (1 / meas[r]) for r in fit]
    a_up, b_isl = solve(x, y)
    v3 = json.loads(json.dumps(v2))
    v3["version"] = "0.3.0"
    v3["decode"].update(cache_pcie=a_up, cache_island_s=b_isl)
    v3["notes"] = v2.get("notes", []) + [
        "v3 changes only the moe_cache decode term: replayed upload bytes get their own coefficient cache_pcie (v2 used pcie), and each cached layer adds cache_island_s per host-op island (gpt-oss: 3 expert-bias ops; any arch: 1 when --moe-cache-cpu-share > 0); every other coefficient is v2's",
        f"least squares on the relative decode-time residual of {len(fit)} share-0 moe_cache rows: {', '.join(fit)}",
    ]
    Path(a.out).write_text(json.dumps(v3, indent=1, sort_keys=True) + "\n")
    rep = []
    for r in sorted(t0):
        if r not in meas or rows_of[r].get("regime") != "moe_cache":
            continue
        t3 = t0[r] + a_up * feats[r].get("cache_up_s", 0.0) + b_isl * feats[r].get("cache_islands", 0.0)
        rep.append({"row_id": r, "in_fit": r in fit, "measured_tok_s": meas[r], "v3_tok_s": 1 / t3, "ape_pct": abs(1 / t3 - meas[r]) / meas[r] * 100,
                    "cache_islands": feats[r].get("cache_islands", 0.0), "cache_up_ms": feats[r].get("cache_up_s", 0.0) * 1e3})
    Path(a.report).write_text(json.dumps({"label": "in-sample", "cache_pcie": a_up, "cache_island_s": b_isl, "fit_rows": fit, "rows": rep}, indent=1) + "\n")
    print(json.dumps({"cache_pcie": a_up, "cache_island_s": b_isl, "n_fit": len(fit)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
