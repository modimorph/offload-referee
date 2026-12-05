import argparse
import json
import sys

from oref_py.offload_fit import PREFILL, PP_TOKENS, PRIOR_SCALE, map_fit, prefill_x, sha256_file

DECODE_V2 = ("vram", "gpu_layer_s", "recurrent_layer_s", "conv_layer_s", "moe_layer_s", "ram", "sync_s", "pcie", "cpu_expert")
FEATURE = {
    "vram": "vram_s", "gpu_layer_s": "gpu_layers", "recurrent_layer_s": "gpu_recurrent_layers", "conv_layer_s": "gpu_conv_layers",
    "moe_layer_s": "gpu_moe_layers", "ram": "ram_s", "sync_s": "syncs", "pcie": "pcie_s", "cpu_expert": "cpu_expert_s",
}
SCALE_V2 = dict(PRIOR_SCALE, conv_layer_s=50e-6, cpu_expert=0.5)
FORBIDDEN_PREFIXES = ("BG-",)


def decode_x(f):
    x = {n: f["decode"].get(FEATURE[n], 0.0) for n in DECODE_V2}
    x["cpu_expert"] += f["decode"].get("cache_cpu_s", 0.0)
    return x


def predict_tg(f, coef):
    return 1.0 / sum(coef[n] * v for n, v in decode_x(f).items())


def fit(features, measured, prior, sigma):
    feats = {f["row_id"]: f for f in features}
    missing = sorted(set(measured) - set(feats))
    if missing:
        raise ValueError(f"no features for measured rows {missing}")
    tg = [(r, 1.0 / m["tg128"]) for r, m in sorted(measured.items()) if m.get("tg128")]
    pp = [(r, PP_TOKENS / m["pp512"]) for r, m in sorted(measured.items()) if m.get("pp512")]
    dprior = {n: prior["decode"].get(n, 0.0) for n in DECODE_V2}
    dcoef = map_fit([decode_x(feats[r]) for r, _ in tg], [t for _, t in tg], DECODE_V2, dprior, sigma, scales=SCALE_V2)
    pcoef = map_fit([prefill_x(feats[r]) for r, _ in pp], [t for _, t in pp], PREFILL, prior["prefill"], sigma)
    resid = [{"row_id": r, "metric": "tg128", "measured_tok_s": 1 / t, "fit_tok_s": predict_tg(feats[r], dcoef),
              "ape_pct": abs(predict_tg(feats[r], dcoef) * t - 1) * 100} for r, t in tg]
    for r, t in pp:
        p = sum(pcoef[n] * v for n, v in prefill_x(feats[r]).items())
        resid.append({"row_id": r, "metric": "pp512", "measured_tok_s": PP_TOKENS / t, "fit_tok_s": PP_TOKENS / p, "ape_pct": abs(t / p - 1) * 100})
    return dcoef, pcoef, resid


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--measured", required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--sigma", type=float, default=0.10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args(argv)
    with open(a.measured, encoding="utf-8") as f:
        measured = json.load(f)
    bad = sorted(r for r in measured if r.startswith(FORBIDDEN_PREFIXES))
    if bad:
        print(f"offload_fit_v2: refusing blind-grid rows {bad}", file=sys.stderr)
        return 4
    with open(a.features, encoding="utf-8") as f:
        features = [json.loads(x) for x in f if x.strip()]
    with open(a.prior, encoding="utf-8") as f:
        prior = json.load(f)
    dcoef, pcoef, resid = fit(features, measured, prior, a.sigma)
    out = dict(prior)
    out["version"] = a.version
    out["decode"] = {n: dcoef[n] for n in DECODE_V2}
    out["prefill"] = {n: pcoef[n] for n in PREFILL}
    out["fitted_on"] = sorted(measured)
    out["notes"] = [
        f"MAP fit, one stage: relative time residual sigma {a.sigma}, Gaussian prior around the pure roofline with scales {SCALE_V2}",
        "cache rows: uploaded and CPU-computed expert bytes per token come from replaying a captured routing trace (moe_cache_replay.py), not from a fitted hit rate",
        f"measured file sha256 {sha256_file(a.measured)}; features file sha256 {sha256_file(a.features)}; prior sha256 {sha256_file(a.prior)}",
    ]
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    with open(a.report, "w", encoding="utf-8") as f:
        f.write(json.dumps({"schema": "oref.offload_fit_report/v2", "version": a.version, "label": "in-sample", "residuals": resid}, indent=1, sort_keys=True) + "\n")
    for r in resid:
        print(f"{r['row_id']} {r['metric']} measured {r['measured_tok_s']:.2f} fit {r['fit_tok_s']:.2f} ape {r['ape_pct']:.1f}% (in-sample)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
