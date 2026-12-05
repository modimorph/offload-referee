import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}
BLOCK = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8), "I8": (1, 1), "I16": (1, 2), "I32": (1, 4), "I64": (1, 8),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ1_S": (256, 50), "IQ4_NL": (32, 18),
    "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136), "IQ1_M": (256, 56), "TQ1_0": (256, 54),
    "TQ2_0": (256, 66), "MXFP4": (32, 17),
}
BLK = re.compile(r"^blk\.(\d+)\.")
SUFFIXES = (
    "block_count", "embedding_length", "expert_count", "expert_used_count", "attention.head_count",
    "attention.head_count_kv", "attention.key_length", "attention.value_length", "full_attention_interval",
    "attention.sliding_window",
)


class HashingReader:
    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        self.h.update(b)
        return b


def rd(r, fmt):
    return struct.unpack("<" + fmt, r.read(struct.calcsize("<" + fmt)))[0]


def rstr(r):
    return r.read(rd(r, "Q")).decode("utf-8", "replace")


def rval(r, t):
    if t in SCALARS:
        return rd(r, SCALARS[t])
    if t == 8:
        return rstr(r)
    if t == 9:
        et, n = rd(r, "I"), rd(r, "Q")
        vals = [rval(r, et) for _ in range(n)]
        return vals if n <= 1024 else None
    raise ValueError(f"unknown gguf value type {t}")


def bucket(name):
    if "_exps" in name or ".experts." in name:
        return "expert"
    if "_shexp" in name:
        return "shexp"
    if "per_layer_token_embd" in name:
        return "other"
    if "token_embd" in name:
        return "token_embd"
    if name.startswith("output"):
        return "output"
    if BLK.match(name):
        return "dense"
    return "other"


def scan(path, meta, layers, globals_, digests):
    with open(path, "rb") as f:
        r = HashingReader(f)
        if r.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version = rd(r, "I")
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        nt, nkv = rd(r, "Q"), rd(r, "Q")
        for _ in range(nkv):
            k = rstr(r)
            v = rval(r, rd(r, "I"))
            meta.setdefault(k, v)
        for _ in range(nt):
            name = rstr(r)
            dims = [rd(r, "Q") for _ in range(rd(r, "I"))]
            tid = rd(r, "I")
            rd(r, "Q")
            tname = GGML_TYPES.get(tid)
            if tname is None or tname not in BLOCK:
                raise ValueError(f"{path}: tensor {name} has unknown type id {tid}")
            n = 1
            for d in dims:
                n *= d
            be, bb = BLOCK[tname]
            nbytes = n // be * bb
            b = bucket(name)
            m = BLK.match(name)
            if m:
                layer = layers.setdefault(int(m.group(1)), {})
                layer[b + "_bytes"] = layer.get(b + "_bytes", 0) + nbytes
                layer[b + "_params"] = layer.get(b + "_params", 0) + n
            else:
                key = b if b in ("token_embd", "output") else "other"
                globals_[key + "_bytes"] = globals_.get(key + "_bytes", 0) + nbytes
                if key != "other":
                    globals_[key + "_params"] = globals_.get(key + "_params", 0) + n
        digests.append(r.h.hexdigest())


def arch_key(meta, arch, suffix):
    return meta.get(f"{arch}.{suffix}")


def geometry(model, paths):
    meta, layers, globals_, digests = {}, {}, {}, []
    for p in paths:
        scan(p, meta, layers, globals_, digests)
    arch = meta["general.architecture"]
    nextn = int(arch_key(meta, arch, "nextn_predict_layers") or 0)
    n_layers = int(arch_key(meta, arch, "block_count")) - nextn
    n_embd = int(arch_key(meta, arch, "embedding_length"))
    n_head = arch_key(meta, arch, "attention.head_count")
    n_head = int(max(n_head) if isinstance(n_head, list) else n_head)
    kv = arch_key(meta, arch, "attention.head_count_kv")
    kv = [int(x) for x in kv][:n_layers] if isinstance(kv, list) else [int(n_head if kv is None else kv)] * n_layers
    hk = arch_key(meta, arch, "attention.key_length") or n_embd // n_head
    hv = arch_key(meta, arch, "attention.value_length") or hk
    keys = ("dense", "expert", "shexp")
    per = []
    for i in range(n_layers):
        src = layers.get(i, {})
        per.append({f"{k}_{u}": int(src.get(f"{k}_{u}", 0)) for k in keys for u in ("bytes", "params")})
    g = {k: int(globals_.get(k, 0)) for k in ("token_embd_bytes", "token_embd_params", "output_bytes", "output_params", "other_bytes")}
    fai = arch_key(meta, arch, "full_attention_interval")
    sw = arch_key(meta, arch, "attention.sliding_window")
    return {
        "schema": "oref.geometry/v1",
        "model": model,
        "arch": arch,
        "source_sha256": hashlib.sha256("".join(digests).encode()).hexdigest(),
        "nextn_layers_dropped": nextn,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_head_kv": kv,
        "head_dim_k": int(hk),
        "head_dim_v": int(hv),
        "n_expert": int(arch_key(meta, arch, "expert_count") or 0),
        "n_expert_used": int(arch_key(meta, arch, "expert_used_count") or 0),
        "full_attention_interval": int(fai) if fai else None,
        "sliding_window": int(sw) if sw else None,
        "layers": per,
        "globals": g,
    }


def model_shards(path):
    match = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", path.name, re.IGNORECASE)
    if not match:
        return [path]
    prefix, index, count = match.groups()
    if not 1 <= int(index) <= int(count):
        raise ValueError(f"invalid GGUF shard index in {path.name}")
    return [path.with_name(f"{prefix}-{i:05d}-of-{count}{path.suffix}") for i in range(1, int(count) + 1)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    try:
        paths = model_shards(Path(a.paths[0])) if len(a.paths) == 1 else a.paths
        g = geometry(a.model, paths)
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 1
    except (ValueError, KeyError, ArithmeticError, TypeError) as exc:
        print(f"invalid GGUF header: {exc}", file=sys.stderr)
        return 4
    if a.out == "-":
        print(json.dumps(g))
        return 0
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps(g, sort_keys=True, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
