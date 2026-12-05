# oref interfaces (contract v1)

This file is the contract. Code follows it. A change here needs a version bump of the schema id it touches.

## Files and schemas

| Schema id | File | Written by | Read by |
|---|---|---|---|
| `oref.row/v1` | `schemas/row.schema.json` | you (one line per benchmark configuration) | every subcommand through the manifest |
| `oref.prediction/v1` | `schemas/prediction.schema.json` | `oref predict` | `oref freeze`, `oref settle` |
| `oref.manifest/v1` | `schemas/manifest.schema.json` (row and prediction inlined under `$defs`) | `python -m oref_py.make_manifest` | `freeze`, `settle`, `report`, `recommend`, `measure` |
| `oref.measurement/v1` | `schemas/measurement.schema.json` | `oref measure collect` | `settle`, `report`, `recommend` |
| `oref.result/v1` | `schemas/result.schema.json` | `oref settle` | `oref report` |
| `oref.score/v1` | `schemas/score.schema.json` | `oref report --format json` | you |
| `oref.card/v1` | `schemas/card.schema.json` | measurement curator | `predict`, `recommend` |
| `oref.candidates/v1` | `schemas/candidates.schema.json` | `recommend --model --format json` | CLI consumers |
| `oref.recommend/v1` | `schemas/recommend.schema.json` | `oref recommend` | you |
| `oref.llmfit_run/v1` | sidecar `<name>.run.json` | `python -m oref_py.llmfit` | `oref predict` caller |
| `oref.geometry/v1` | `data/geometry/<model>.json` (fields: `crates/oref-core/src/offload.rs` `Geometry`) | `python -m oref_py.gguf_geometry` | `oref predict --model offload_budget` |
| `oref.offload_params/v1` | `data/offload/params-*.json`, `predictors/*.json` (`offload.rs` `Params`) | by hand (prior), `python -m oref_py.offload_fit` | `oref predict --model offload_budget` |
| `oref.offload_features/v1` | `--features-out` JSON Lines (`offload.rs` `Features`) | `oref predict --model offload_budget` | `python -m oref_py.offload_fit` |

Rules for every file:
- JSON Lines files hold one object per line. Lines written by `oref` are canonical: keys sorted, no spaces (`crates/oref-core/src/canon.rs`).
- Speeds are tokens per second (`*_tok_s`). Errors are percent (`*_pct`).
- The manifest `freeze_sha` is the sha256 of the manifest file's exact bytes. Nobody re-serialises a frozen manifest.
- `metric`: `tg128` (decode tok/s, llama-bench `-n 128`) or `pp512` (prompt tok/s, `-p 512`).
- `regime`: `dense` (all weights in VRAM), `static_offload` (needs `flags.n_cpu_moe`), `moe_cache` (needs `flags.moe_cache_mib`).
- `label` copies llmfit's `estimate_confidence` code: `measured_local`, `measured_community`, `calibrated`, `estimated`, `unsupported`. Rows with a `measured_*` label are never in a headline number.

## Exit codes (all subcommands)

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | I/O error (file missing, unreadable, unwritable) |
| 2 | usage error (bad or missing flag; printed by clap) |
| 3 | not implemented yet (the step's contract is below) |
| 4 | invalid input: a file breaks its schema or a manifest rule |
| 5 | integrity failure: a sha256 differs, or a sidecar does not match |

Errors go to stderr as one line `oref: <reason>`. Data goes to stdout or to `--out`.

## oref predict

```
oref predict --llmfit-json FILE --rows ROWS.jsonl --version V [--mode as_shipped] --command "CMD" [--out PRED.jsonl]
```
- In: llmfit JSON with a top-level `models` array (`llmfit ... --json`, any of its fit commands); rows as `oref.row/v1` JSON Lines.
- Match: `row.llmfit_name == models[].name`. No match gives `value_tok_s: null`, `label: unsupported`, note "row not in llmfit output".
- Values: `tg128` <- `estimated_tps`; `pp512` <- `prefill_tps`. Zero, negative or null values become null.
- Label from `estimate_confidence`. An unknown code is exit 4. `measured_*` sets `excluded_from_headline: true`. A non-null `measured_tps` goes into `note`.
- `raw_sha256` = sha256 of the llmfit file bytes. `assumed_quant` = `best_quant`.
- Out: one `oref.prediction/v1` per row x metric, in row order, then metric order.

### oref predict --model offload_budget

```
oref predict --model offload_budget --rows ROWS.jsonl --geometry DIR --params PARAMS.json --command "CMD" [--mode roofline] [--features-out F.jsonl] [--out PRED.jsonl]
```
- Model and formula: `docs/OFFLOAD-MODEL.md`. `--model llmfit` (the default) is the command above.
- Match: `row.model == geometry.model` over every `*.json` in DIR. No match gives `value_tok_s: null`, `label: unsupported`, note "no geometry for model M". Two geometries for one model, a bad schema id or a negative coefficient: exit 4.
- Values: `tg128` = 1 / decode seconds per token; `pp512` = 512 / prefill seconds per ubatch. Label `estimated`, `excluded_from_headline: false`, predictor `offload_budget@<params.version>:<mode>`, `raw_sha256` = sha256 of the params file bytes, `assumed_quant` = `row.quant`.
- `--features-out`: one `oref.offload_features/v1` line per matched row (the fit input).

### Select a registered predictor

```
oref predict --predictor offload_budget@1 --rows ROWS.jsonl --command CMD [--card cards/rtx4090.json] [--geometry DIR] [--mode roofline] [--features-out F.jsonl] [--out PRED.jsonl]
```

The registry key selects a backend and its frozen coefficients. The default geometry directory is `data/geometry` relative to the working directory. The default card is the bundled `cards/rtx4090.json`. An unknown key is invalid input (exit 4). The v1 alias emits the frozen prediction identity `offload_budget@0.1.0:roofline` and preserves the original parameter-file hash for identical card inputs. A changed card hashes the effective parameters as canonical JSON. The legacy `--model offload_budget --params FILE` interface remains available for fitting.

Keys: `offload_budget@1` (frozen v1), `offload_budget@2` (v2: CPU-expert tier, LFM2 conv layers, replayed MoE cache) and `offload_budget@3` (v3: v2 with a corrected `moe_cache` decode term, see docs/OFFLOAD-MODEL.md; every other output equals v2). `--params FILE` replaces the key's bundled coefficients (the fit and the freeze use it); `raw_sha256` is then the hash of FILE. A card without `cpu_expert_gb_s` keeps the params value. `--cache-replay R.jsonl` (v2 and v3; `oref.cache_replay/v1` lines from `python -m oref_py.moe_cache_replay --rows`) gives uploaded and CPU-computed expert bytes per decode token for cache rows; without it a cache row falls back to a uniform hit rate (`breakdown.cache_source`), and its prediction `note` says so. `recommend --predictor offload_budget@2` has no replay, so each cache candidate carries that fallback statement as its evidence. `--mode roofline_overlap` (v2 and v3) takes the max, not the sum, of the upload and CPU paths of cache misses.

## oref freeze

```
oref freeze --manifest MANIFEST.json [--check]
```
- Validates the manifest (exit 4 on any rule break: schema ids, duplicate row ids, a prediction for an unknown row or metric, a duplicate prediction, regime flags, `frozen_utc` form).
- Without `--check`: writes `MANIFEST.json.sha256` (`<sha256>  <file name>`, sha256sum format).
- With `--check`: compares with the existing `.sha256`; a difference is exit 5.
- Stdout: one canonical JSON line `{checks, freeze_id, frozen_utc, predictions, rows, sha256, verified}`.
- Time stamping (RFC 3161) is outside `oref`: stamp the manifest bytes with any RFC 3161 authority and keep the receipt next to the manifest (see `docs/REPRODUCE.md`).

## oref measure

`oref measure` never starts GPU work. A job runner executes the job files: `python -m oref_py.run_jobs` (one job at a time) or your own runner that writes the same result directory.

```
oref measure plan --manifest M --queue-dir DIR --owner NAME [--rows id,id,...]
```
- Writes one job file per selected row (all rows when `--rows` is absent) into DIR, named `<freeze_id>.<row_id>.job.json`, in the `oref.job/v1` format.
- The job carries: `job_id` (`<freeze_id>.<row_id>.<utc compact>`), `owner`, `freeze_id`, `freeze_sha`, `row_id`, the engine argv built from `row.flags` (llama-bench: `-m <gguf> -ngl <n_gpu_layers> [-ncmoe <n_cpu_moe>] [-fa 1] [-b] [-ub] [-t] -p 512 -n 128 -r 3 -o json`; `moe_cache` rows: the llama-server argv with `--moe-cache-mib`), `timeout_s`, and the result directory.
- Refuses (exit 4) a row whose `gguf_file` is empty or a manifest that fails `freeze --check`.
- Stdout: one line per job file written, or `skipped (job exists): PATH`. A job file that already exists is never rewritten (idempotent).
- Order (`seq` in each job): calibration rows first, then held-out rows; inside each split, rows grouped by model file in manifest order.
- `moe_cache` rows: argv is `PYTHON WRAPPER --reps 3 -- <llama-server argv>`; the wrapper (`python/oref_py/server_bench.py`) starts the server, reads `timings` from `/completion`, prints llama-bench-style JSON and stops the server. Flags `--server-binary`, `--wrapper-python` (default `python3`), `--wrapper` (default `python/oref_py/server_bench.py`).
- Extra flags: `--binary PATH` replaces argv[0]; `--timeout-s N` (default 1800); `--results-root DIR` prefixes `result_dir`.
- Refusal also covers a missing or non-matching `<manifest>.sha256` sidecar (exit 4) and `--rows` naming an unfrozen row (exit 4).

```
oref measure collect --manifest M --results-dir DIR --out MEAS.jsonl
```
- Reads each finished job's result directory (engine JSON, `nvidia-smi -q -d PERFORMANCE,CLOCK,POWER,TEMPERATURE` before and after, dedicated and shared VRAM, wall time, exit code) and writes one `oref.measurement/v1` line per row x metric.
- `value_tok_s` = median of llama-bench `samples_ts`; `iqr_tok_s` = type-7 quartiles of the same samples; `reps` = number of samples; `warmup` = 1.
- `flags.contaminated` = the queue's pre-job gate saw foreign load (over 1536 MiB or 10 % util). `flags.spill` = shared GPU memory rose during the job. `flags.failed` + `failure` = non-zero exit, OOM, load error or no JSON.
- `raw_sha256` = sha256 of the engine JSON in the result directory; `raw_path` defaults to `<job_id>/<file>`.
- Result directory read by `collect` (`<results-dir>/<job_id>/`, `oref.queue_result/v1`): `result.json` (job_id, row_id, freeze_id, start_utc, end_utc, exit_code; optional freeze_sha, command, failure, stderr_tail, gpu_name, gate{contaminated, pre_gpu_util, pre_mem_used_mib}, vram{shared_before_mib, shared_after_mib, spill}, cpu_quiet, raw_path, engine_sha256), `engine.json` (llama-bench JSON array with `n_prompt`, `n_gen`, `samples_ts`), `smi-before.txt`, `smi-after.txt`. A directory without `result.json` is unfinished and is skipped. A result of another `freeze_id` is ignored and counted. A `result.json` with a null or absent `freeze_id` (jobs of other tools sharing the queue) is skipped and named on stderr. A `freeze_sha` or `engine_sha256` mismatch is exit 5.
- Expert-cache rows (`moe_cache`) whose result directory holds `moe_cache_raw.json` (`oref.moe_cache_raw/v1`, llama-server timings per run): samples come from `runs[].timings` (`prompt_per_second` for pp512, `predicted_per_second` for tg128), `raw_sha256` and `raw_path` name that file. The server command must match the frozen row (`-m` file name, `-ngl`, `-c`, `--n-cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share`), else exit 5. A checked flag given twice is exit 5 (llama-server takes the last copy). The CPU share compares as a number. A raw file with a run count other than 3 fails both metrics of the row with that reason. tg128 needs `n_predict` 128 after `depth + 512` prompt tokens (decode starts 512 tokens later than llama-bench `-d`); pp512 needs depth 0 and a 512-token prompt, otherwise it is a failed measurement with the reason.
- Failure text: `failure` from result.json, else `OOM`, `load error`, `generation error: exit N`, `no engine JSON`. Failed rows carry `value_tok_s: null`, `reps: 0`.
- `spill` uses `vram.spill` from the job runner (shared memory max during the job over 256 MiB above before). Only when that key is absent: `shared_after_mib - shared_before_mib` over 64 (untested fallback). `contaminated` falls back to `pre_mem_used_mib` over 1536 or `pre_gpu_util` over 10.

## oref settle

```
```
- Measurements of another `freeze_id` are ignored and counted on stderr.
- Exit 4: a measurement breaks its schema, names a row or metric that is not frozen, or has a bad time form.
- Exit 5: a measurement of this freeze carries a `freeze_sha` that differs from the manifest bytes' sha256.
- One `oref.result/v1` per frozen prediction, in manifest order. Status `unscored` with a reason, in this order:
  1. `not measured`;
  2. `measured before freeze` (any start time before `frozen_utc`);
  3. `measurement failed: <failure>` (no successful run);
  4. `duplicate measurement (n successful runs)` (more than one successful run; the earliest is named);
  5. `contaminated`, `spill into shared GPU memory`, `measured value not positive`;
  6. `no prediction: ...` (label unsupported, value null or not positive).
- `ape_pct = |p - m| / m * 100`, `signed_err_pct = (p - m) / m * 100`, both rounded to 6 decimals.
- Stderr: `settled N predictions: S scored, U unscored; K measurements of other freezes ignored`.

## oref report

```
oref report --manifest M (--results RESULTS.jsonl | --measurements MEAS.jsonl) [--format md|json] [--out FILE]
```
- `--measurements` settles in memory first (same rules and exit codes as `settle`).
- A result of another freeze is exit 4.
- Groups: scored results by predictor (`name@version:mode`) x metric x regime x label x split, with n, MdAPE, P90 APE (type 7) and median signed error.
- Bar checks: each `bar.checks[]` entry filters scored results by mode, optional version, metric, regimes, split and (if `headline_only`) the headline rule, then compares the MdAPE with `threshold_pct` by `op`. Fewer than `min_n` results gives `holds: null` and a reason. The tool reports; you pick the route.
- `json` = `oref.score/v1`, canonical. `md` = the same numbers as tables.

## oref recommend

```
oref recommend --manifest M --measurements MEAS.jsonl [--out REC.jsonl]
```
- Uses measurements of this freeze that are not failed, contaminated or spilled; the earliest per row and metric.
- One `oref.recommend/v1` line per model x quant x ctx x metric: fastest row, its regime and flags, the runner-up, `margin_pct`, and `separated` (best IQR low above runner-up IQR high; null without IQRs).

### Rank candidate configurations for one model

```
oref recommend --model MODEL.gguf --card CARD.json [--predictor offload_budget@1] [--format text|json] [--out FILE]
```

The CLI reads each GGUF shard header with the bundled Python 3 reader. Shard filenames use the standard `-00001-of-00002.gguf` pattern. A missing input exits 1. A malformed GGUF exits 4. A card records the host's RAM and PCIe bandwidths and the GPU's specification, capacity and reserve, each with a source and a date. The bundled `cards/rtx4090.json` holds one Windows 11 reference host; measure your own host and write your own card. Two optional card fields affect the CPU-expert tier of v2 and v3: `cpu_expert_gb_s` (the CPU-expert rate; default: the params value) and `cpu_thread_scale`, a map from a thread tag to a factor on that rate. The tag is `t<threads>` (the row's `flags.threads`, llama.cpp `-t`, default 24), with a `P` suffix when the row also sets `-C` or `--cpu-mask` together with `--cpu-strict 1`, for example `t16P`. A row whose tag is not in the map uses 1.0. The bundled card sets neither field, so the default output does not change. Each field you add needs a `provenance` entry like the others.

The workload uses 512 prompt tokens, 128 generated tokens, depth 4096, context 4736, 24 threads, batch 2048, ubatch 512 and flash attention. Enumerate in-VRAM placement and, for MoE models, `--n-cpu-moe` through the layer count. Each static configuration also tries mmap off. Cache configurations use all CPU expert layers, 1024/4096/8192 MiB and CPU shares 0.00/0.50 with llama-server. Keep candidates with predicted resident bytes at or below capacity minus reserve. An empty list means none fit.

Static candidates rank by descending predicted tg128, then smaller CPU layer count and default load mode. Cache candidates follow, ordered by their own predicted tg128. Frozen v1 has no load-mode or CPU-share term. The measured mmap evidence never rescales its predictions. The text and JSON include the fixed cache validation statement, repeated on each cache candidate.

JSON is one `oref.candidates/v1` document. Each candidate has separate `predicted` and `measured` tg128/pp512 rates in tok/s. Observations in a card are your own llama.cpp benchmark means; the bundled card has none. Matching requires the model header fingerprint (all shards) and the complete workload flags, including depth and load mode. An empty measured array means the card has no match. Each measured observation names its source and job. The evidence text on `-lm none` candidates is a fixed note and applies independently of whether those exact flags have a measurement.

## Python side (`python/`)

- `python -m oref_py.llmfit --exe PATH --out-dir DIR --name NAME -- <llmfit args>`: runs one pinned llmfit, writes `NAME.json` (raw stdout) and `NAME.run.json` (`oref.llmfit_run/v1`: command, exit code, UTC times, sha256, stderr tail). Refuses `--share` (exit 4). Exit 1 if llmfit failed or printed no JSON.
- `python -m oref_py.score --manifest M --measurements MEAS.jsonl`: an independent stdlib recompute of settle and score. Tests compare it with the Rust golden files.
- `python -m oref_py.gguf_geometry --model NAME --out FILE <gguf shards>`: reads GGUF headers only and writes `oref.geometry/v1`.
- `python -m oref_py.make_manifest --rows ROWS.jsonl --predictions P.jsonl [P2.jsonl ...] --freeze-id ID [--bar BAR.json] --out DIR/manifest.json`: writes an `oref.manifest/v1` with `frozen_utc` = now. Without `--bar` it writes one check: offload decode MdAPE at most 20 % on at least 5 held-out rows. Refuses an existing file (exit 4).
- `python -m oref_py.run_jobs --queue-dir Q --results-dir R [--nvidia-smi PATH]`: runs each job file once in `seq` order, writes `result.json`, `engine.json`, `smi-before.txt` and `smi-after.txt` per job, and skips jobs that already have a `result.json`. It records the GPU memory and utilization seen before each job as the contamination gate. Linux only by default: there is no shared GPU memory, so `vram.spill` is false. On Windows, spill into shared memory is not detected; `--allow-non-linux` runs anyway.
- `python -m oref_py.server_bench --reps 3 -- <llama-server argv>`: starts the server, times `/completion` requests and prints llama-bench-style JSON.
- `python -m oref_py.offload_fit ...` and `python -m oref_py.offload_fit_v2 ...`: MAP fit of the `offload_budget` coefficients from `--features-out` lines and measured values. `offload_fit` refuses rows whose split is `held_out` (exit 4).
- `python -m oref_py.moe_cache_replay ...`: replays a llama.cpp `LLAMA_MOE_CACHE_TRACE` routing trace through a copy of llama.cpp's expert-cache policy and writes `oref.cache_replay/v1` lines for `oref predict --cache-replay`.
- `python -m oref_py.offload_mirror ...`: independent Python recompute of `offload_budget` decode, compared row by row with Rust predictions.

## Fixture

Fixtures are synthetic. `fixtures/demo/`: 8 rows, 3 families, 2 predictor versions, 32 predictions, 18 measurements that hit every unscored reason. Golden outputs `expected-*.{jsonl,json,md}` are checked by `cargo test` and by `pytest`. Hand check: v1.1.20 offload tg128 headline APEs are 25, 50, 87.5, 140, so MdAPE = 68.75 %.

`fixtures/measure-fake-queue/` and `fixtures/cache-demo/` are fake job result directories for `measure collect`. `fixtures/offload-rows/` holds 16 example rows over the models in `data/geometry` and their v1 predictions.
