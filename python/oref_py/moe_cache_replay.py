import argparse
import hashlib
import json
import math
import os
import struct
import sys
from dataclasses import dataclass, field

MAX_BATCH = 32
SMALL_IDS_PER_USED = 8
UPSTREAM = "ggml-org/llama.cpp b12977 scripts/moe-cache-tune.py + src/llama-moe-cache.cpp (MIT)"


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def pad(x, n):
    return (x + n - 1) // n * n


@dataclass
class Group:
    n_expert: int
    layers: list
    split: float
    split_sum: float
    host_bytes: int
    dev_host_bytes: int
    alignment: int
    nb2: list
    expert_bytes: int = 0


@dataclass
class Trace:
    n_layer: int
    n_expert_used: int
    groups: list
    records: list = field(default_factory=list)
    sha256: str = ""


def read_trace(path):
    data = open(path, "rb").read()
    if data[:4] != b"MCT1":
        raise ValueError(f"{path}: not an MCT1 trace")
    pos = 4

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return v

    n_layer, n_expert_used, n_group = take("3I")
    groups = []
    for _ in range(n_group):
        _, n_expert, n_layers = take("3I")
        layers = list(take(f"{n_layers}I"))
        split, split_sum = take("2d")
        host_bytes, dev_host_bytes, alignment = take("3Q")
        (n_tensors,) = take("I")
        nb2 = list(take(f"{n_tensors}Q"))
        groups.append(Group(n_expert, layers, split, split_sum, host_bytes, dev_host_bytes, alignment, nb2, sum(nb2)))
    records = []
    while pos < len(data):
        il, n_used, n_ids = struct.unpack_from("<3i", data, pos)
        pos += 12
        records.append((il, n_used, struct.unpack_from(f"<{n_ids}i", data, pos)))
        pos += 4 * n_ids
    return Trace(n_layer, n_expert_used, groups, records, hashlib.sha256(data).hexdigest())


def n_slots_of(g, size_mib, n_zero, n_expert_used):
    budget = int(float(size_mib * 1024 * 1024) * g.split / g.split_sum * float(g.host_bytes) / float(g.dev_host_bytes))

    def alloc(n):
        return sum(pad(nb2 * (n + n_zero + 1), g.alignment) for nb2 in g.nb2)

    if alloc(0) > budget:
        return 0
    lo, hi = 0, len(g.layers) * g.n_expert
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if alloc(mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo if lo >= n_expert_used else 0


class ClassLRU:
    N_CLASS = 8
    CRF_HALF_LIFE = 128.0

    def __init__(self, layers, n_expert, n_slots):
        self.n_expert = n_expert
        self.n_slots = n_slots
        self.slot_map = {il: [n_slots] * n_expert for il in layers}
        self.key_of = [-1] * n_slots
        self.prev = [s - 1 for s in range(n_slots)]
        self.next = [s + 1 if s + 1 < n_slots else -1 for s in range(n_slots)]
        self.head = [0] + [-1] * (self.N_CLASS - 1)
        self.tail = [n_slots - 1] + [-1] * (self.N_CLASS - 1)
        self.list_of = [0] * n_slots
        self.n_filled = 0
        self.crf = {}
        self.last_use = {}
        self.clock = {il: 0 for il in layers}
        self.seen = [0] * n_expert
        self.seen_gen = 0

    def move(self, s, c):
        frm = self.list_of[s]
        if frm == c and s == self.tail[frm]:
            return
        prev, nxt, head, tail = self.prev, self.next, self.head, self.tail
        if prev[s] >= 0:
            nxt[prev[s]] = nxt[s]
        else:
            head[frm] = nxt[s]
        if nxt[s] >= 0:
            prev[nxt[s]] = prev[s]
        else:
            tail[frm] = prev[s]
        prev[s] = tail[c]
        nxt[s] = -1
        if tail[c] >= 0:
            nxt[tail[c]] = s
        else:
            head[c] = s
        tail[c] = s
        self.list_of[s] = c

    def class_of(self, key):
        return min(self.N_CLASS - 1, int(f32(math.log2(self.crf[key]))))

    def decayed_crf(self, il, key):
        crf = self.crf.get(key, 0.0)
        if crf == 0.0:
            return 0.0
        x = f32(f32(-(self.clock[il] - self.last_use[key])) / self.CRF_HALF_LIFE)
        return f32(crf * f32(2.0**x))

    def use(self, il, key):
        self.crf[key] = f32(self.decayed_crf(il, key) + 1.0)
        self.last_use[key] = self.clock[il]

    def is_selected(self, il, key):
        return key >= 0 and key // self.n_expert == il and self.seen[key % self.n_expert] == self.seen_gen

    def victim(self, il):
        res, res_score = -1, -1.0
        for c in range(self.N_CLASS):
            s = self.head[c]
            while s >= 0 and self.is_selected(il, self.key_of[s]):
                s = self.next[s]
            if s < 0:
                continue
            key = self.key_of[s]
            if key < 0:
                return s
            score = math.ldexp(float(self.clock[key // self.n_expert] - self.last_use[key]), -c)
            if score > res_score:
                res, res_score = s, score
        if res < 0:
            raise RuntimeError("no MoE cache victim")
        return res

    def plan(self, il, ids, n_used, n_zero, n_cpu):
        self.seen_gen += 1
        seen, gen = self.seen, self.seen_gen
        uniq = []
        for e in ids:
            if seen[e] != gen:
                seen[e] = gen
                uniq.append(e)
        if len(uniq) > self.n_slots:
            raise RuntimeError(f"layer {il}: {len(uniq)} experts for {self.n_slots} slots")
        slots = self.slot_map[il]
        n_slots = self.n_slots
        n_tokens = len(ids) // n_used
        misses = []
        n_hit = 0
        for e in uniq:
            key = il * self.n_expert + e
            self.use(il, key)
            if slots[e] < n_slots:
                self.move(slots[e], self.class_of(key))
                n_hit += 1
            else:
                misses.append(e)
        n_c = min(n_cpu(len(misses)), len(misses))
        n_cpu_done = 0
        if n_c > 0:
            misses.sort(key=lambda e: (self.crf[il * self.n_expert + e], e))
            token_zero = [0] * n_tokens
            n_keep = n_c
            i = 0
            while i < n_keep:
                e = misses[i]
                toks = [it for it in range(n_tokens) if e in ids[it * n_used:(it + 1) * n_used]]
                used = 0
                for it in toks:
                    used |= token_zero[it]
                z = ((~used) & (used + 1)).bit_length() - 1
                if z >= n_zero:
                    n_keep -= 1
                    misses[i], misses[n_keep] = misses[n_keep], misses[i]
                    continue
                for it in toks:
                    token_zero[it] |= 1 << z
                slots[e] = n_slots + z
                n_cpu_done += 1
                i += 1
            del misses[:n_keep]
        misses.sort()
        for e in misses:
            s = self.victim(il)
            key = self.key_of[s]
            if key >= 0:
                self.slot_map[key // self.n_expert][key % self.n_expert] = n_slots
            else:
                self.n_filled += 1
            key = il * self.n_expert + e
            self.key_of[s] = key
            slots[e] = s
            self.move(s, self.class_of(key))
        self.clock[il] += n_tokens
        return n_hit, len(misses), n_cpu_done


def first_layer_tokens(trace):
    first = min(il for il, _, _ in trace.records)
    return [(i, len(ids) // n_used) for i, (il, n_used, ids) in enumerate(trace.records) if il == first]


def decode_runs(firsts):
    runs = []
    for j, n in firsts:
        if n != 1:
            continue
        if runs and runs[-1][-1] == j - 1:
            runs[-1].append(j)
        else:
            runs.append([j])
    return runs


def split_single_run(run, requests, n_predict):
    for per in (n_predict, n_predict - 1):
        extra = len(run) - requests * per
        if 0 <= extra < SMALL_IDS_PER_USED:
            return [run[:extra + per]] + [run[extra + k * per:extra + (k + 1) * per] for k in range(1, requests)]
    raise ValueError(f"{len(run)} decode tokens do not split into {requests} requests of {n_predict} or {n_predict - 1}")


def request_runs(trace, requests, n_predict):
    firsts = first_layer_tokens(trace)
    runs = [[firsts[j][0] for j in r] for r in decode_runs([(j, n) for j, (_, n) in enumerate(firsts)])]
    if len(runs) == 1 and requests > 1:
        runs = split_single_run(runs[0], requests, n_predict)
    if len(runs) != requests:
        raise ValueError(f"trace has {len(runs)} decode runs, expected {requests}")
    bad = [len(r) for r in runs[1:] if len(r) not in (n_predict, n_predict - 1)]
    if bad:
        raise ValueError(f"decode runs of {bad} tokens, expected {n_predict} or {n_predict - 1}")
    return runs


def counted_records(trace, runs, skip_requests):
    owner = {i: k for k, run in enumerate(runs) for i in run}
    first = min(il for il, _, _ in trace.records)
    counted, cur = [], None
    for i, (il, _, _) in enumerate(trace.records):
        if il == first:
            cur = owner.get(i)
        counted.append(cur is not None and cur >= skip_requests)
    return counted


def replay(trace, size_mib, share, requests, n_predict, skip_requests=1):
    share = f32(share)
    share_q = int(math.floor(f32(share * 65536.0) + 0.5))
    n_zero = min(trace.n_expert_used, 64) if share > 0.0 else 0
    caches, group_of = [], {}
    for ig, g in enumerate(trace.groups):
        n = n_slots_of(g, size_mib, n_zero, trace.n_expert_used)
        caches.append(ClassLRU(g.layers, g.n_expert, n) if n > 0 else None)
        group_of.update((il, ig) for il in g.layers)
    runs = request_runs(trace, requests, n_predict)
    counted_of = counted_records(trace, runs, skip_requests)
    total = sum(len(r) for r in runs)
    tokens = sum(len(r) for r in runs[skip_requests:])
    acc = [0] * trace.n_layer
    all_hits = all_miss = all_cpu = all_up = 0
    up = cpu = hits = misses = 0
    for (il, n_used, ids), counted in zip(trace.records, counted_of):
        n_tokens = len(ids) // n_used
        g, c = trace.groups[group_of[il]], caches[group_of[il]]
        if c is None or n_tokens > MAX_BATCH or min(n_tokens * n_used, g.n_expert) > c.n_slots:
            if counted:
                cpu += len(set(ids)) * g.expert_bytes
            continue

        def n_cpu(n_miss, c=c, il=il):
            v = n_miss * (share_q if c.n_filled == c.n_slots else 0) + acc[il]
            acc[il] = v & 0xFFFF
            return v >> 16

        n_hit, n_fill, n_c = c.plan(il, ids, n_used, n_zero, n_cpu)
        all_hits += n_hit
        all_miss += n_fill + n_c
        all_cpu += n_c
        all_up += n_fill * g.expert_bytes
        if counted:
            hits += n_hit
            misses += n_fill + n_c
            up += n_fill * g.expert_bytes
            cpu += n_c * g.expert_bytes
    return {
        "cache_mib": size_mib, "share": float(share), "tokens_counted": tokens, "decode_tokens_total": total,
        "decode_run_lengths": [len(r) for r in runs],
        "up_bytes_per_token": up / tokens, "cpu_bytes_per_token": cpu / tokens,
        "hit_rate": hits / max(hits + misses, 1),
        "n_slots": [c.n_slots if c else 0 for c in caches],
        "whole_trace": {"hits": all_hits, "misses": all_miss, "cpu": all_cpu, "uploaded_mib": all_up / 2**20},
    }


def row_depth(row):
    ex = row["flags"].get("extra") or []
    return int(ex[ex.index("-d") + 1]) if "-d" in ex else 0


def row_share(row):
    ex = row["flags"].get("extra") or []
    return float(ex[ex.index("--moe-cache-cpu-share") + 1]) if "--moe-cache-cpu-share" in ex else 0.0


def trace_for(row, index):
    want = 512 + row_depth(row)
    hits = [t for t in index["traces"] if t["model"] == row["model"] and t["prompt_tokens"] == want]
    return hits[0] if hits else None


def replay_rows(rows, index, index_dir):
    out, missing, cache = [], [], {}
    for row in rows:
        if row.get("regime") != "moe_cache":
            continue
        t = trace_for(row, index)
        if t is None:
            missing.append(row["row_id"])
            continue
        path = f"{index_dir}/{t['file']}"
        if path not in cache:
            cache[path] = read_trace(path)
            if cache[path].sha256 != t["sha256"]:
                raise ValueError(f"{path}: sha256 {cache[path].sha256} differs from the index {t['sha256']}")
        traced = sum(len(g.layers) for g in cache[path].groups)
        if int(row["flags"].get("n_cpu_moe") or 0) < traced:
            raise ValueError(f"{row['row_id']}: n_cpu_moe {row['flags'].get('n_cpu_moe')} keeps some traced layers on the GPU; the trace covers {traced} layers")
        r = replay(cache[path], int(row["flags"]["moe_cache_mib"]), row_share(row), t["requests"], t["n_predict"], t.get("skip_requests", 1))
        out.append({"schema": "oref.cache_replay/v1", "row_id": row["row_id"], "cache_mib": float(r["cache_mib"]), "share": r["share"],
                    "up_bytes_per_token": r["up_bytes_per_token"], "cpu_bytes_per_token": r["cpu_bytes_per_token"],
                    "hit_rate": r["hit_rate"], "tokens_counted": r["tokens_counted"], "trace_sha256": t["sha256"]})
    return out, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description="replay an MCT1 routing trace for cache sizes and CPU shares")
    ap.add_argument("--trace")
    ap.add_argument("--requests", type=int, default=4)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--skip-requests", type=int, default=1)
    ap.add_argument("--mib", type=int, nargs="+")
    ap.add_argument("--share", type=float, nargs="+", default=[0.0])
    ap.add_argument("--rows")
    ap.add_argument("--index")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.rows:
        with open(a.index, encoding="utf-8") as f:
            index = json.load(f)
        with open(a.rows, encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
        out, missing = replay_rows(rows, index, os.path.dirname(os.path.abspath(a.index)))
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in out)
        print(json.dumps({"replayed": len(out), "no_trace": missing}))
        return 0
    t = read_trace(a.trace)
    for mib in a.mib:
        for share in a.share:
            r = replay(t, mib, share, a.requests, a.n_predict, a.skip_requests)
            r["trace_sha256"] = t.sha256
            print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
