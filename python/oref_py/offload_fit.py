import argparse
import hashlib
import json
import sys

DECODE = ("vram", "gpu_layer_s", "recurrent_layer_s", "moe_layer_s", "ram", "sync_s", "pcie")
DECODE_FEATURE = {
    "vram": "vram_s", "gpu_layer_s": "gpu_layers", "recurrent_layer_s": "gpu_recurrent_layers",
    "moe_layer_s": "gpu_moe_layers", "ram": "ram_s", "sync_s": "syncs", "pcie": "pcie_s",
}
PREFILL = ("flops", "layer_s", "expert_gemm_s", "upload", "upload_dense")
PREFILL_FEATURE = {"flops": "flops_s", "layer_s": "layers", "expert_gemm_s": "expert_gemms", "upload": "upload_s", "upload_dense": "upload_dense_s"}
PRIOR_SCALE = {
    "vram": 0.5, "gpu_layer_s": 50e-6, "recurrent_layer_s": 50e-6, "moe_layer_s": 50e-6, "ram": 0.5, "sync_s": 50e-6,
    "pcie": 0.5, "flops": 0.5, "layer_s": 200e-6, "expert_gemm_s": 50e-6, "upload": 0.5, "upload_dense": 0.5,
}
PP_TOKENS = 512.0


def solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-300:
            raise ValueError("singular normal equations")
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


HW_DECODE = ("ram", "sync_s", "pcie")
HW_PREFILL = ("upload", "upload_dense")
NUISANCE_SCALE = 1.0


def map_fit(xs, ts, names, prior, sigma, scales=None, fixed=None, may_be_negative=()):
    scales = scales or PRIOR_SCALE
    free = list(names)
    fixed = dict(fixed or {})
    while True:
        k = len(free)
        a = [[0.0] * k for _ in range(k)]
        b = [0.0] * k
        for x, t in zip(xs, ts):
            off = sum(v * x.get(n, 0.0) for n, v in fixed.items())
            row = [x.get(n, 0.0) / t for n in free]
            target = 1.0 - off / t
            for i in range(k):
                b[i] += row[i] * target / sigma**2
                for j in range(k):
                    a[i][j] += row[i] * row[j] / sigma**2
        for i, n in enumerate(free):
            w = 1.0 / scales[n] ** 2
            a[i][i] += w
            b[i] += w * prior.get(n, 0.0)
        sol = dict(zip(free, solve(a, b))) if free else {}
        neg = [n for n, v in sol.items() if v < 0 and n not in may_be_negative]
        if not neg:
            out = dict(fixed)
            out.update(sol)
            return out
        for n in neg:
            fixed[n] = 0.0
            free.remove(n)


def decode_x(f, card, alpha):
    d, bd = f["decode"], f["breakdown"]
    x = {n: d[DECODE_FEATURE[n]] for n in DECODE}
    if bd.get("cache_ratio") is not None:
        h = min(1.0, bd["cache_ratio"]) ** alpha
        x["pcie"] = (1 - h) * bd["cache_active_bytes"] / (card["pcie_pageable_small_gb_s"] * 1e9) + bd["bytes_spill"] / (card["pcie_pinned_gb_s"] * 1e9)
    return x


def prefill_x(f):
    return {n: f["prefill"][PREFILL_FEATURE[n]] for n in PREFILL}


def hardware_fit(xs, ts, models, stage1, hw_names, prior, sigma):
    nuis = sorted({f"offset:{m}" for m in models})
    xs = [dict(x, **{f"offset:{m}": 1.0}) for x, m in zip(xs, models)]
    fixed = {n: v for n, v in stage1.items() if n not in hw_names}
    scales = dict(PRIOR_SCALE, **{n: NUISANCE_SCALE for n in nuis})
    out = map_fit(xs, ts, list(hw_names) + nuis, prior, sigma, scales=scales, fixed=fixed, may_be_negative=nuis)
    return {n: out[n] for n in stage1}, {n: out[n] for n in nuis}


def fit(features, measured, prior_params, sigma, hardware_only=(), model_of=None):
    card = prior_params["card"]
    model_of = model_of or {}
    feats = {f["row_id"]: f for f in features}
    missing = sorted(set(measured) - set(feats))
    if missing:
        raise ValueError(f"no features for measured rows {missing}")
    hw = set(hardware_only)
    tg = [(rid, 1.0 / m["tg128"]) for rid, m in sorted(measured.items()) if m.get("tg128")]
    pp = [(rid, PP_TOKENS / m["pp512"]) for rid, m in sorted(measured.items()) if m.get("pp512")]
    alpha = prior_params["cache_alpha"]
    tg1 = [(r, t) for r, t in tg if r not in hw]
    pp1 = [(r, t) for r, t in pp if r not in hw]
    dcoef = map_fit([decode_x(feats[r], card, alpha) for r, _ in tg1], [t for _, t in tg1], DECODE, prior_params["decode"], sigma)
    pcoef = map_fit([prefill_x(feats[r]) for r, _ in pp1], [t for _, t in pp1], PREFILL, prior_params["prefill"], sigma)
    tg2 = [(r, t) for r, t in tg if r in hw]
    pp2 = [(r, t) for r, t in pp if r in hw]
    offsets = {"decode": {}, "prefill": {}}
    if tg2:
        dcoef, offsets["decode"] = hardware_fit([decode_x(feats[r], card, alpha) for r, _ in tg2], [t for _, t in tg2],
                                                [model_of.get(r, r) for r, _ in tg2], dcoef, HW_DECODE, prior_params["decode"], sigma)
    if pp2:
        pcoef, offsets["prefill"] = hardware_fit([prefill_x(feats[r]) for r, _ in pp2], [t for _, t in pp2],
                                                 [model_of.get(r, r) for r, _ in pp2], pcoef, HW_PREFILL, prior_params["prefill"], sigma)
    resid = []
    for r, t in tg:
        p = sum(dcoef[n] * v for n, v in decode_x(feats[r], card, alpha).items())
        off = offsets["decode"].get(f"offset:{model_of.get(r, r)}", 0.0) if r in hw else 0.0
        resid.append({"row_id": r, "metric": "tg128", "stage": "hardware" if r in hw else "all", "measured_tok_s": 1 / t,
                      "fit_tok_s": 1 / (p + off), "ape_pct": abs(t / (p + off) - 1) * 100})
    for r, t in pp:
        p = sum(pcoef[n] * v for n, v in prefill_x(feats[r]).items())
        off = offsets["prefill"].get(f"offset:{model_of.get(r, r)}", 0.0) if r in hw else 0.0
        resid.append({"row_id": r, "metric": "pp512", "stage": "hardware" if r in hw else "all", "measured_tok_s": PP_TOKENS / t,
                      "fit_tok_s": PP_TOKENS / (p + off), "ape_pct": abs(t / (p + off) - 1) * 100})
    return dcoef, pcoef, alpha, resid, offsets


def sha256_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--measured", required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--sigma", type=float, default=0.10)
    ap.add_argument("--forbid-split", default="held_out")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--hardware-only-prefix", default="S1-")
    a = ap.parse_args(argv)
    with open(a.rows, encoding="utf-8") as f:
        rows = {r["row_id"]: r for r in (json.loads(x) for x in f if x.strip())}
    with open(a.measured, encoding="utf-8") as f:
        measured = json.load(f)
    bad = sorted(r for r in measured if rows.get(r, {}).get("split") == a.forbid_split)
    if bad:
        print(f"offload_fit: refusing rows in split {a.forbid_split}: {bad}", file=sys.stderr)
        return 4
    with open(a.features, encoding="utf-8") as f:
        features = [json.loads(x) for x in f if x.strip()]
    with open(a.prior, encoding="utf-8") as f:
        prior = json.load(f)
    hw = [r for r in measured if r.startswith(a.hardware_only_prefix)]
    model_of = {r: rows.get(r, {}).get("model", r) for r in measured}
    dcoef, pcoef, alpha, resid, offsets = fit(features, measured, prior, a.sigma, hardware_only=hw, model_of=model_of)
    out = dict(prior)
    out["version"] = a.version
    out["decode"] = {n: dcoef[n] for n in DECODE}
    out["prefill"] = {n: pcoef[n] for n in PREFILL}
    out["cache_alpha"] = alpha
    out["fitted_on"] = sorted(measured)
    out["notes"] = [
        f"MAP fit: relative time residual sigma {a.sigma}, Gaussian prior around the pure roofline with scales {PRIOR_SCALE}",
        f"stage 1 (all coefficients): rows not starting with {a.hardware_only_prefix!r}; stage 2 (hardware only: decode {HW_DECODE}, prefill {HW_PREFILL}) on {len(hw)} rows with per-model nuisance offsets that are fitted and discarded",
        f"measured file sha256 {sha256_file(a.measured)}; rows file sha256 {sha256_file(a.rows)}; prior sha256 {sha256_file(a.prior)}",
    ]
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    with open(a.report, "w", encoding="utf-8") as f:
        f.write(json.dumps({"schema": "oref.offload_fit_report/v1", "version": a.version, "residuals": resid, "cache_alpha": alpha, "discarded_offsets_s": offsets}, indent=1, sort_keys=True) + "\n")
    print(f"discarded per-model offsets (s): {json.dumps(offsets)}")
    for r in resid:
        print(f"{r['row_id']} {r['metric']} {r['stage']} measured {r['measured_tok_s']:.2f} fit {r['fit_tok_s']:.2f} ape {r['ape_pct']:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
