# offload_budget: the bundled predictor

`offload_budget` predicts llama.cpp decode (`tg128`) and prefill (`pp512`) speed on one GPU from the bytes and FLOPs that each token or ubatch moves over each memory tier. It is linear in a few coefficients. The coefficients are fitted only on rows that are not held out.

## Tiers

```mermaid
flowchart LR
  subgraph GPU["GPU"]
    V["VRAM<br/>non-expert weights, GPU experts,<br/>expert cache, KV, lm head"]
  end
  subgraph Host["Host"]
    R["RAM<br/>experts of the first n_cpu_moe layers,<br/>layers below -ngl"]
  end
  R -- "PCIe<br/>cache misses (decode), op-offload uploads (prefill)" --> V
```

Bandwidths come from the card (`cards/*.json`): VRAM bandwidth and peak TFLOP/s from the GPU specification, RAM and PCIe from measurements on the host.

## Formula

Per token (decode), with `k/E` = experts used / experts per layer, `L_cpu` = layers whose experts stay in RAM:

```
t_tok = c_vram * B_vram / BW_vram
      + c_layer * n_gpu_layers + c_rec * n_gpu_recurrent_layers + c_moe * n_gpu_moe_layers
      + c_ram * B_ram / BW_ram
      + c_sync * n_syncs
      + c_pcie * B_up / BW_pcie_pageable
tg128 = 1 / t_tok
```

- `B_vram` = non-expert bytes of GPU layers + active expert bytes (`expert_bytes * k/E`) of GPU-expert and cached layers + KV read + lm head.
- `B_ram` = active expert bytes of `L_cpu` (the CPU computes them) + whole layers below `-ngl` + their KV.
- `n_syncs` = 2 per static CPU-expert layer, 1 per cached layer.
- `B_up` = `(1 - h) * active expert bytes of cached layers`, `h = min(1, C / W)^alpha`, `C` = `--moe-cache-mib`, `W` = expert bytes held in RAM. `alpha = 1` is uniform routing with LRU.
- KV read per attention layer = `2 bytes * n_kv * (d_k + d_v) * keys`, keys = `depth + 64.5` (mean over 128 generated tokens), capped by a sliding window; recurrent layers read none.
- Resident bytes over VRAM capacity minus the reserve are read over PCIe at the pinned speed (spill).

Per 512-token ubatch (prefill):

```
t_ub = c_flops * (matmul FLOPs + attention FLOPs) / peak FLOP/s
     + c_player * n_layers + c_egemm * sum over MoE layers of E * u
     + c_up * expert bytes uploaded / BW_pcie + c_updense * CPU-layer bytes uploaded / BW_pcie
pp512 = 512 / t_ub,   u = 1 - (1 - k/E)^512
```

## Versions

| Key | Adds |
|---|---|
| `offload_budget@1` | the formula above |
| `offload_budget@2` | a CPU-expert tier (`card.cpu_expert_gb_s`) for static CPU experts; cache uploads and CPU-computed misses from a replayed routing trace (`--cache-replay`); an own constant for LFM2 short-conv layers |
| `offload_budget@3` | v2 with a corrected `moe_cache` decode term (below); every other coefficient and feature is v2's |

Coefficients: `predictors/offload_budget-v1.json`, `-v2.json` and `-v3.json`, fitted on one RTX 4090 host (Windows 11, llama.cpp b12977). The pure roofline priors are `data/offload/params-prior*.json`. Without `--cache-replay`, v2 and v3 fall back to the uniform hit rate and say so in the prediction note.

## v3 cache term

v3 changes only the decode time of `moe_cache` rows. `offload_budget@2` output stays byte-identical (`crates/oref-cli/tests/offload_v3.rs` checks it against `fixtures/offload-rows/expected-predict-v2.jsonl`).

- Cache misses: replayed upload bytes get their own coefficient `decode.cache_pcie`. VRAM spill keeps `decode.pcie`.
- Host-op islands: some architectures keep small expert ops in host memory, so a cached layer runs part of its work on the CPU at batch 1. `cache_islands` = sum over cached layers of max(host expert ops, 1 if `--moe-cache-cpu-share` > 0). gpt-oss has 3 host expert ops (expert biases); other architectures have 0. Each island costs `decode.cache_island_s`.

```
t_tok(v3) = t_tok(v2 without the cache upload term)
          + c_cache_pcie * B_up / BW_pcie_pageable
          + c_island * cache_islands
```

Fit: `python -m oref_py.offload_fit_v3` keeps the v2 coefficients and fits the two cache coefficients by least squares on the relative decode-time residual of share-0 cache rows. The rows should come with routing traces, so that the hit rate is replayed and the fit sees only the time per miss and per island.

## CPU thread scale (opt-in)

`card.cpu_thread_scale` maps a thread tag to a factor on the CPU-expert rate of v2 and v3: `t<threads>`, plus `P` when the row pins threads with `-C`/`--cpu-mask` and `--cpu-strict 1`. Missing tags use 1.0, and the bundled card sets no factor. Measure the factors on your own host with your own thread and mask flags: the best setting depends on the CPU's core layout.

## llama.cpp semantics used

- `-ngl N`: layers `il >= n_layer + 1 - N` run on the GPU; the output layer is on the GPU when `N >= 1`.
- `--n-cpu-moe K`: expert tensors of layers `0..K-1` stay in RAM. Decode computes them on the CPU; prefill uploads them to the GPU.
- `--moe-cache-mib N`: hits run on the GPU; misses are uploaded (`--moe-cache-cpu-share` 0, the default).
- Multi-token-prediction layers are dropped from the geometry: decode never runs them.

## Fit

`python -m oref_py.offload_fit` minimises `sum ((t_pred - t_meas) / t_meas / 0.10)^2 + sum ((c - c_prior) / s)^2`: a MAP fit with a Gaussian prior around the pure roofline. Coefficients without data stay at the prior. Negative coefficients are clamped to 0 and the rest refitted. The fit refuses held-out rows.

## Known gaps

- Tier times add; llama.cpp waits for each CPU layer before the next GPU layer, so there is no overlap term in v1.
- `k/E` assumes the average token reads `k` distinct experts per layer of equal size.
- The cache hit rate ignores routing skew unless a replayed trace is given. The cache regime is not validated. The v3 cache coefficients were fitted with replayed hit rates; their accuracy without a trace is untested.
- The coefficients describe one host. On other hardware, refit them or treat the predictions as a roofline estimate.
