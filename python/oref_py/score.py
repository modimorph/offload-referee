from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path


def utc(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def usable_value(m: dict) -> float | None:
    v = m.get("value_tok_s")
    return v if isinstance(v, (int, float)) and v > 0 else None


def pick(cands: list[dict], frozen: datetime) -> tuple[dict | None, str | None]:
    if not cands:
        return None, "not measured"
    cands = sorted(cands, key=lambda c: utc(c["start_utc"]))
    early = [c for c in cands if utc(c["start_utc"]) < frozen]
    if early:
        return early[0], "measured before freeze"
    ok = [c for c in cands if not c["flags"]["failed"] and c.get("value_tok_s") is not None]
    if not ok:
        last = cands[-1]
        return last, f"measurement failed: {last.get('failure') or 'no value'}"
    if len(ok) > 1:
        return ok[0], f"duplicate measurement ({len(ok)} successful runs)"
    c = ok[0]
    if c["flags"]["contaminated"]:
        return c, "contaminated"
    if c["flags"]["spill"]:
        return c, "spill into shared GPU memory"
    if usable_value(c) is None:
        return c, "measured value not positive"
    return c, None


def settle(manifest: dict, manifest_sha: str, measurements: list[dict]) -> list[dict]:
    rows = {r["row_id"]: r for r in manifest["rows"]}
    frozen = utc(manifest["frozen_utc"])
    by_key: dict[tuple[str, str], list[dict]] = {}
    for m in measurements:
        if m["freeze_id"] != manifest["freeze_id"]:
            continue
        if m["freeze_sha"] != manifest_sha:
            raise ValueError(f"{m['job_id']}: freeze_sha mismatch")
        by_key.setdefault((m["row_id"], m["metric"]), []).append(m)
    out = []
    for p in manifest["predictions"]:
        row = rows[p["row_id"]]
        chosen, reason = pick(by_key.get((p["row_id"], p["metric"]), []), frozen)
        measured = chosen.get("value_tok_s") if chosen else None
        pv = p["value_tok_s"]
        if reason is None:
            if p["label"] == "unsupported":
                reason = "no prediction: label unsupported"
            elif pv is None:
                reason = "no prediction: value missing"
            elif not pv > 0:
                reason = "no prediction: value not positive"
        ape = signed = None
        if reason is None:
            signed = round((pv - measured) / measured * 100.0, 6)
            ape = round(abs((pv - measured) / measured * 100.0), 6)
        out.append({
            "row_id": p["row_id"], "metric": p["metric"], "regime": row["regime"], "split": row["split"],
            "predictor": p["predictor"], "label": p["label"], "excluded_from_headline": p["excluded_from_headline"],
            "predicted_tok_s": pv, "measured_tok_s": measured, "ape_pct": ape, "signed_err_pct": signed,
            "status": "scored" if reason is None else "unscored", "reason": reason,
            "job_id": chosen["job_id"] if chosen else None,
        })
    return out


def pkey(p: dict) -> str:
    return f"{p['name']}@{p['version']}:{p['mode']}"


def headline(r: dict) -> bool:
    return not r["excluded_from_headline"] and r["label"] not in ("measured_local", "measured_community")


def p90(xs: list[float]) -> float:
    if len(xs) == 1:
        return xs[0]
    return statistics.quantiles(xs, n=10, method="inclusive")[8]


def score(manifest: dict, results: list[dict]) -> dict:
    scored = [r for r in results if r["status"] == "scored"]
    groups: dict[tuple, list[dict]] = {}
    for r in scored:
        groups.setdefault((pkey(r["predictor"]), r["metric"], r["regime"], r["label"], r["split"]), []).append(r)
    gout = {}
    for k, rs in groups.items():
        ape = [r["ape_pct"] for r in rs]
        gout[k] = {
            "n": len(ape),
            "mdape_pct": round(statistics.median(ape), 6),
            "p90_ape_pct": round(p90(ape), 6),
            "median_signed_pct": round(statistics.median([r["signed_err_pct"] for r in rs]), 6),
        }
    checks = {}
    for c in manifest["bar"]["checks"]:
        ape = [
            r["ape_pct"] for r in scored
            if r["predictor"]["mode"] == c["predictor_mode"]
            and (c.get("predictor_version") is None or r["predictor"]["version"] == c["predictor_version"])
            and r["metric"] == c["metric"] and r["regime"] in c["regimes"] and r["split"] == c["split"]
            and (not c["headline_only"] or headline(r))
        ]
        if not ape or len(ape) < (c.get("min_n") or 1):
            checks[c["id"]] = {"n": len(ape), "statistic_pct": None, "holds": None}
            continue
        stat = round(statistics.median(ape), 6)
        t = c["threshold_pct"]
        holds = {">": stat > t, ">=": stat >= t, "<": stat < t, "<=": stat <= t}[c["op"]]
        checks[c["id"]] = {"n": len(ape), "statistic_pct": stat, "holds": holds}
    return {"n_scored": len(scored), "n_unscored": len(results) - len(scored), "groups": gout, "checks": checks}


def load(manifest_path: Path, meas_path: Path) -> tuple[dict, str, list[dict]]:
    raw = manifest_path.read_bytes()
    meas = [json.loads(line) for line in meas_path.read_text().splitlines() if line.strip()]
    return json.loads(raw), hashlib.sha256(raw).hexdigest(), meas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m oref_py.score")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--measurements", type=Path, required=True)
    a = ap.parse_args(argv)
    manifest, sha, meas = load(a.manifest, a.measurements)
    s = score(manifest, settle(manifest, sha, meas))
    s["groups"] = [{"key": list(k), **v} for k, v in sorted(s["groups"].items())]
    json.dump(s, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
