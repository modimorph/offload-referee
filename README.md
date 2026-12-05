# offload-referee

A referee for llama.cpp speed predictions on MoE models whose experts do not fit in VRAM.

Tools that tell you how fast a model will run with `--n-cpu-moe` or `--moe-cache-mib` are easy to write and hard to check. `oref` makes the check strict: predictions are frozen and timestamped before anything is measured, measurements come from llama.cpp's own benchmark under a gate, and the score is computed against the frozen file only.

Status: working research tool, not production software. Linux and macOS for the CLI; measurement on a Linux host with an NVIDIA GPU.

## Method

1. **Predict**: `oref predict` writes one prediction per row (configuration) and metric: `tg128` decode and `pp512` prefill tok/s. Predictors: the bundled `offload_budget` roofline or llmfit output.
2. **Freeze**: the rows, predictions and pass rule go into one manifest. Its sha256 is the freeze id. An RFC 3161 timestamp on the manifest bytes proves that the predictions existed before the measurements.
3. **Measure**: `oref measure plan` writes one llama-bench job per row; a runner executes them one at a time on an idle GPU; `oref measure collect` reads the results, with GPU state, contamination and VRAM spill flags.
4. **Settle**: `oref settle` and `oref report` score each frozen prediction against its measurement (APE, MdAPE, P90) and evaluate the frozen pass rule. Anything measured before the freeze, failed, duplicated, contaminated or spilled is unscored, with the reason.

## Install

Needs Rust 1.98 or newer. Python 3.10+ with [uv](https://docs.astral.sh/uv/) for the GGUF reader, the job runner and the Python tests.

```sh
git clone https://github.com/modimorph/offload-referee.git
cd offload-referee
```

## Quickstart

Four commands, one per method step, on synthetic fixtures. They run on CPU with no GPU and no model.

```sh
cargo run -q --locked --bin oref -- predict --predictor offload_budget@1 --rows fixtures/offload-rows/rows.jsonl --command quickstart --out predicted.jsonl
cargo run -q --locked --bin oref -- freeze --check --manifest fixtures/demo/manifest.json
cargo run -q --locked --bin oref -- measure collect --manifest fixtures/demo/manifest.json --results-dir fixtures/measure-fake-queue --out measured.jsonl
cargo run -q --locked --bin oref -- report --manifest fixtures/demo/manifest.json --measurements measured.jsonl
```

1. `predicted.jsonl` holds 32 predictions for 16 example rows.
2. `freeze --check` prints `"verified":true`: the demo manifest still matches its sha256.
3. `collect` reads four fake job directories and writes 8 measurements.
4. `report` prints the bar checks and an error table: 4 predictions scored, 28 unscored with reasons (not measured, failed, contaminated, spill).

`scripts/quickstart.sh` runs the same four commands. CI runs it on every push.

To rank flag sets for one of your GGUF files with the bundled predictor: `cargo run -q --locked --bin oref -- recommend --model /path/to/model.gguf --card cards/rtx4090.json`.

## Run the tests

```sh
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo build --locked --release --bin oref
cd python && uv run --locked pytest -q
```

## Docs

- [docs/REPRODUCE.md](docs/REPRODUCE.md): the full method on your own GPU, from GGUF to report.
- [docs/INTERFACES.md](docs/INTERFACES.md): every command, file format, schema and exit code.
- [docs/OFFLOAD-MODEL.md](docs/OFFLOAD-MODEL.md): the `offload_budget` predictor (v1, v2, v3).
- [CHANGELOG.md](CHANGELOG.md): changes per release.
- `schemas/`: JSON Schemas of every file.

## Limits

- The bundled coefficients (`predictors/`) and card (`cards/rtx4090.json`) describe one RTX 4090 host on Windows 11 with llama.cpp b12977. On other hardware, write your own card and treat the predictions as a roofline estimate until you have measured them.
- The expert-cache regime (`--moe-cache-mib`) is not validated. `oref recommend` labels cache rows as not reliable. `offload_budget@3` corrects the cache decode term; give it a routing trace (`--cache-replay`), because its accuracy without one is untested.
- `card.cpu_thread_scale` is opt-in and empty in the bundled card. Fill it only with factors measured on your own host.
- `python -m oref_py.run_jobs` detects VRAM spill only on Linux, where there is no shared GPU memory. On Windows, spill into shared memory is not detected.
- The timestamp proves when the predictions existed, not that no one saw a measurement before. Freeze before you measure.
- `oref` never starts GPU work itself. Run one GPU job at a time.

## License

MIT, see [LICENSE](LICENSE). Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md).
