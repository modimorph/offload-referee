import json
import struct

import pytest

from oref_py import gguf_geometry, offload_fit


def gguf_bytes(kv, tensors):
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    for k, (t, v) in kv.items():
        out += s(k) + struct.pack("<I", t)
        if t == 8:
            out += s(v)
        elif t == 4:
            out += struct.pack("<I", v)
        elif t == 9:
            out += struct.pack("<IQ", 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)
    for name, dims, tid in tensors:
        out += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", tid, 0)
    return out


def test_geometry_buckets_bytes_and_params(tmp_path):
    kv = {
        "general.architecture": (8, "toy"),
        "toy.block_count": (4, 3),
        "toy.nextn_predict_layers": (4, 1),
        "toy.embedding_length": (4, 256),
        "toy.attention.head_count": (4, 4),
        "toy.attention.head_count_kv": (9, [0, 2, 2]),
        "toy.expert_count": (4, 8),
        "toy.expert_used_count": (4, 2),
    }
    tensors = [
        ("token_embd.weight", [256, 1000], 12),
        ("output_norm.weight", [256], 0),
        ("blk.0.attn_q.weight", [256, 256], 1),
        ("blk.0.ffn_gate_exps.weight", [256, 512, 8], 12),
        ("blk.1.ffn_up_shexp.weight", [256, 512], 8),
        ("blk.2.attn_q.weight", [256, 256], 1),
    ]
    p = tmp_path / "toy.gguf"
    p.write_bytes(gguf_bytes(kv, tensors))
    g = gguf_geometry.geometry("toy", [str(p)])
    assert g["nextn_layers_dropped"] == 1 and len(g["layers"]) == 2 and g["n_head_kv"] == [0, 2]
    assert g["layers"][0]["dense_bytes"] == 256 * 256 * 2
    assert g["layers"][0]["expert_bytes"] == 256 * 512 * 8 // 256 * 144
    assert g["layers"][0]["expert_params"] == 256 * 512 * 8
    assert g["layers"][1]["shexp_bytes"] == 256 * 512 // 32 * 34
    assert g["globals"]["token_embd_bytes"] == 256 * 1000 // 256 * 144
    assert g["globals"]["output_bytes"] == 256 * 4
    assert g["head_dim_k"] == 64 and g["n_expert"] == 8 and g["n_expert_used"] == 2


def test_geometry_refuses_unknown_tensor_type(tmp_path):
    kv = {"general.architecture": (8, "toy"), "toy.block_count": (4, 1), "toy.embedding_length": (4, 8), "toy.attention.head_count": (4, 1)}
    p = tmp_path / "bad.gguf"
    p.write_bytes(gguf_bytes(kv, [("blk.0.x.weight", [8], 99)]))
    with pytest.raises(ValueError, match="unknown type"):
        gguf_geometry.geometry("bad", [str(p)])


def feature(rid, vram_s, layers, ram_s=0.0, syncs=0.0, flops_s=0.01):
    return {"row_id": rid,
            "decode": {"vram_s": vram_s, "gpu_layers": layers, "gpu_recurrent_layers": 0.0, "gpu_moe_layers": 0.0,
                       "ram_s": ram_s, "syncs": syncs, "pcie_s": 0.0},
            "prefill": {"flops_s": flops_s, "layers": layers, "expert_gemms": 0.0, "upload_s": 0.0, "upload_dense_s": 0.0},
            "breakdown": {"cache_ratio": None, "cache_active_bytes": 0.0, "bytes_spill": 0.0}}


def prior():
    return {"card": {"pcie_pageable_small_gb_s": 7.0, "pcie_pinned_gb_s": 12.0}, "cache_alpha": 1.0,
            "decode": {"vram": 1.0, "gpu_layer_s": 0.0, "recurrent_layer_s": 0.0, "moe_layer_s": 0.0, "ram": 1.0, "sync_s": 0.0, "pcie": 1.0},
            "prefill": {"flops": 1.0, "layer_s": 0.0, "expert_gemm_s": 0.0, "upload": 1.0, "upload_dense": 1.0}}


def test_fit_recovers_vram_efficiency_and_layer_cost():
    true_vram, true_layer = 1.2, 30e-6
    feats = [feature("a", 0.001, 28), feature("b", 0.003, 32), feature("c", 0.005, 32), feature("d", 0.002, 60)]
    measured = {f["row_id"]: {"tg128": 1 / (true_vram * f["decode"]["vram_s"] + true_layer * f["decode"]["gpu_layers"])} for f in feats}
    d, p, alpha, resid, _ = offload_fit.fit(feats, measured, prior(), sigma=0.001)
    assert d["vram"] == pytest.approx(true_vram, rel=0.02)
    assert d["gpu_layer_s"] == pytest.approx(true_layer, rel=0.05)
    assert d["ram"] == pytest.approx(1.0) and d["sync_s"] == 0.0
    assert max(r["ape_pct"] for r in resid) < 1.0


def test_fit_keeps_coefficients_without_data_at_the_prior():
    feats = [feature("a", 0.001, 28)]
    d, p, alpha, resid, _ = offload_fit.fit(feats, {"a": {"tg128": 900.0}}, prior(), sigma=0.1)
    assert d["ram"] == pytest.approx(1.0) and d["pcie"] == pytest.approx(1.0) and p["upload"] == pytest.approx(1.0)


def test_fit_cli_refuses_held_out_rows(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"row_id": "r1", "split": "held_out"}) + "\n")
    meas = tmp_path / "m.json"
    meas.write_text(json.dumps({"r1": {"tg128": 10.0}}))
    rc = offload_fit.main(["--features", str(meas), "--measured", str(meas), "--prior", str(meas), "--version", "x",
                           "--rows", str(rows), "--out", str(tmp_path / "o"), "--report", str(tmp_path / "r")])
    assert rc == 4


def test_hardware_stage_moves_only_hardware_constants_and_absorbs_model_terms():
    cal = [feature("c1", 0.001, 28), feature("c2", 0.004, 32)]
    measured = {f["row_id"]: {"tg128": 1 / (1.1 * f["decode"]["vram_s"] + 30e-6 * f["decode"]["gpu_layers"])} for f in cal}
    sweep = [feature(f"S1-q-{i}", 0.002, 40, ram_s=0.002 * i, syncs=2.0 * i * i) for i in range(1, 6)]
    for f in sweep:
        d = f["decode"]
        measured[f["row_id"]] = {"tg128": 1 / (1.1 * d["vram_s"] + 30e-6 * 40 + 0.003 + 1.2 * d["ram_s"] + 40e-6 * d["syncs"])}
    model_of = {f["row_id"]: "q" for f in sweep}
    d1, _, _, _, _ = offload_fit.fit(cal, {k: v for k, v in measured.items() if not k.startswith("S1-")}, prior(), sigma=0.01)
    d2, _, _, resid, off = offload_fit.fit(cal + sweep, measured, prior(), sigma=0.01, hardware_only=list(model_of), model_of=model_of)
    for n in ("vram", "gpu_layer_s", "recurrent_layer_s", "moe_layer_s"):
        assert d2[n] == d1[n]
    assert d2["ram"] == pytest.approx(1.2, rel=0.05)
    assert d2["sync_s"] == pytest.approx(40e-6, rel=0.1)
    assert off["decode"]["offset:q"] == pytest.approx(0.003, rel=0.1)
    assert all(r["stage"] == "hardware" for r in resid if r["row_id"].startswith("S1-"))
