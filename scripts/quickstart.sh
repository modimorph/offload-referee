#!/bin/sh
set -eu
cargo run -q --locked --bin oref -- predict --predictor offload_budget@1 --rows fixtures/offload-rows/rows.jsonl --command quickstart --out predicted.jsonl
cargo run -q --locked --bin oref -- freeze --check --manifest fixtures/demo/manifest.json
cargo run -q --locked --bin oref -- measure collect --manifest fixtures/demo/manifest.json --results-dir fixtures/measure-fake-queue --out measured.jsonl
cargo run -q --locked --bin oref -- report --manifest fixtures/demo/manifest.json --measurements measured.jsonl
