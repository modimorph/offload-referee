import argparse
import json
import sys
from pathlib import Path

TG = 128.0
KV_ELEM = 2.0
TIED_MAX = 1 << 20


def layout(g):
    out = []
    for il in range(len(g["layers"])):
        if g["n_head_kv"][il] == 0:
            out.append(("rec", 0))
        elif g.get("full_attention_interval"):
            out.append(("full", 0) if (il + 1) % g["full_attention_interval"] == 0 else ("rec", 0))
        elif g.get("sliding_window") and g["arch"] == "gemma3":
            out.append(("full", 0) if (il + 1) % 6 == 0 else ("win", g["sliding_window"]))
        elif g.get("sliding_window") and g["arch"] == "gpt-oss":
            out.append(("win", g["sliding_window"]) if il % 2 == 0 else ("full", 0))
        elif g.get("sliding_window"):
            out.append(("win", g["sliding_window"]))
        else:
            out.append(("full", 0))
    return out


def keys(a, pos):
    kind, w = a
    return 0.0 if kind == "rec" else (min(pos, w) if kind == "win" else pos)


def depth(row):
    ex = row["flags"].get("extra") or []
    return int(ex[ex.index("-d") + 1]) if "-d" in ex else 0


def host_ops(g):
    return 3 if g["arch"] == "gpt-oss" else 0


def share_of(row):
    ex = row["flags"].get("extra") or []
    return float(ex[ex.index("--moe-cache-cpu-share") + 1]) if "--moe-cache-cpu-share" in ex else 0.0


def thread_tag(row):
    ex = row["flags"].get("extra") or []
    after = lambda k: ex[ex.index(k) + 1] if k in ex and ex.index(k) + 1 < len(ex) else None
    pinned = (after("-C") or after("--cpu-mask")) is not None and after("--cpu-strict") == "1"
    return f"t{row['flags'].get('threads') or 24}{'P' if pinned else ''}"


def decode_seconds(row, g, p, replay=None, overlap=False):
    card, co = p["card"], p["decode"]
    split_cache = co.get("cache_pcie") is not None or co.get("cache_island_s") is not None
    islands_per_layer = max(host_ops(g), 1 if share_of(row) > 0 else 0) if split_cache and row["regime"] == "moe_cache" else 0
    islands = 0
    n = len(g["layers"])
    ngl = row["flags"]["n_gpu_layers"]
    ncm = row["flags"].get("n_cpu_moe") or 0
    gpu_start = max(n + 1 - max(ngl, 0), 0)
    cache = row["regime"] == "moe_cache"
    split_tier = card.get("cpu_expert_gb_s") is not None
    split_conv = co.get("conv_layer_s") is not None and g["arch"].startswith("lfm2")
    k = g["n_expert_used"] / g["n_expert"] if g["n_expert"] else 0.0
    pos = depth(row) + (TG + 1) / 2
    att = layout(g)
    vram = ram = cpu_exp = syncs = 0.0
    n_gpu = n_rec = n_conv = n_moe = 0
    cache_w = cache_active = 0.0
    for il, l in enumerate(g["layers"]):
        kv = g["n_head_kv"][il] * (g["head_dim_k"] + g["head_dim_v"]) * KV_ELEM * keys(att[il], pos)
        act = l["expert_bytes"] * k
        nonexp = l["dense_bytes"] + l["shexp_bytes"]
        if il < gpu_start:
            ram += nonexp + act + kv
            continue
        n_gpu += 1
        if att[il][0] == "rec":
            if split_conv:
                n_conv += 1
            else:
                n_rec += 1
        vram += nonexp + kv
        has = l["expert_bytes"] > 0
        cpu_e = il < gpu_start or il < ncm
        if has and (not cpu_e or cache):
            n_moe += 1
        if has and cpu_e:
            if cache:
                vram += act
                syncs += 1
                islands += islands_per_layer
                cache_w += l["expert_bytes"]
                cache_active += act
            else:
                syncs += 2
                if split_tier:
                    cpu_exp += act
                else:
                    ram += act
        else:
            vram += act
    gl = g["globals"]
    head = gl["token_embd_bytes"] if gl["output_bytes"] < TIED_MAX else gl["output_bytes"]
    if n >= gpu_start:
        vram += head
    else:
        ram += head
    up = cache_cpu = 0.0
    if cache_w > 0:
        if replay is not None:
            up = replay["up_bytes_per_token"]
            cache_cpu = replay["cpu_bytes_per_token"]
        else:
            ratio = (row["flags"]["moe_cache_mib"] * 1048576.0) / cache_w
            up = (1 - min(ratio, 1.0) ** p["cache_alpha"]) * cache_active
    gb = 1e9
    t = co["vram"] * vram / (card["vram_gb_s"] * gb)
    t += co["gpu_layer_s"] * n_gpu + co["recurrent_layer_s"] * n_rec + co["moe_layer_s"] * n_moe
    cpu_bw = (card.get("cpu_expert_gb_s") or card["ram_read_gb_s"]) * gb * (card.get("cpu_thread_scale") or {}).get(thread_tag(row), 1.0)
    cpu_co = co.get("cpu_expert") or 0.0
    up_co = co["cache_pcie"] if split_cache else co["pcie"]
    up_t = (up_co or 0.0) * up / (card["pcie_pageable_small_gb_s"] * gb)
    cpu_t = cpu_co * cache_cpu / cpu_bw
    t += co["ram"] * ram / (card["ram_read_gb_s"] * gb) + co["sync_s"] * syncs + (max(up_t, cpu_t) if overlap else up_t + cpu_t)
    t += (co.get("conv_layer_s") or 0.0) * n_conv
    t += cpu_co * cpu_exp / cpu_bw
    t += (co.get("cache_island_s") or 0.0) * islands
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--cache-replay")
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--overlap", action="store_true")
    a = ap.parse_args(argv)
    geoms = {json.loads(p.read_text())["model"]: json.loads(p.read_text()) for p in Path(a.geometry).glob("*.json")}
    params = json.loads(Path(a.params).read_text())
    rows = [json.loads(x) for x in Path(a.rows).read_text().splitlines() if x.strip()]
    reps = {}
    if a.cache_replay:
        reps = {r["row_id"]: r for r in (json.loads(x) for x in Path(a.cache_replay).read_text().splitlines() if x.strip())}
    preds = {p["row_id"]: p["value_tok_s"] for p in (json.loads(x) for x in Path(a.predictions).read_text().splitlines() if x.strip()) if p["metric"] == "tg128"}
    worst, n = 0.0, 0
    for r in rows:
        if r["model"] not in geoms or preds.get(r["row_id"]) is None:
            continue
        mine = 1.0 / decode_seconds(r, geoms[r["model"]], params, reps.get(r["row_id"]), a.overlap)
        rel = abs(mine / preds[r["row_id"]] - 1)
        worst = max(worst, rel)
        n += 1
    print(json.dumps({"rows": n, "max_rel_diff": worst, "tol": a.tol, "ok": worst <= a.tol}))
    return 0 if worst <= a.tol and n > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
