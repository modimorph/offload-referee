# Changelog

## 0.2.0 (2026-12-06)

Added
- `offload_budget@3` (`predictors/offload_budget-v3.json`): v2 with a corrected `moe_cache` decode term. Replayed cache uploads get their own coefficient, and each host-op island of a cached layer adds a fixed cost (docs/OFFLOAD-MODEL.md). Every other output equals v2.
- `python -m oref_py.offload_fit_v3`: fits the two v3 cache coefficients on top of fixed v2 coefficients.
- Optional card field `cpu_thread_scale`: a per-thread-setting factor on the CPU-expert rate. Opt-in; the bundled card does not set it, so default predictions do not change.
- `schemas/card.schema.json` accepts the optional `cpu_expert_gb_s` and `cpu_thread_scale` fields.
- Tests: `offload_budget@2` output is byte-identical to 0.1.0 on the example rows; v3 changes only cache decode; the Python mirror matches the Rust v2 and v3 predictions; thread tags match between Rust and Python.

Not changed
- The default predictor of `oref predict` and `oref recommend` stays `offload_budget@1`. `oref recommend` still labels cache rows as not reliable.

## 0.1.0 (2026-12-05)

- First public release.
