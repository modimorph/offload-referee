# Reproduce on your own GPU

This runs the full method on one Linux host with an NVIDIA GPU: predict, freeze with an RFC 3161 timestamp, measure, settle. Paths below are examples. Run every command from the repository root.

## 0. Build

```sh
cargo build --locked --release --bin oref
(cd python && uv sync --locked)
export PATH="$PWD/target/release:$PATH"
PY="python/.venv/bin/python"
```

Build llama.cpp yourself (`llama-bench`, and `llama-server` for expert-cache rows). Then check the host:

```sh
oref doctor --local --binary /opt/llama.cpp/build/bin/llama-bench --model /models/model.gguf --python "$PY"
```

## 1. Describe the host and the models

- Card: copy `cards/rtx4090.json` and set your GPU's VRAM bandwidth, peak TFLOP/s, VRAM capacity and reserve, and your measured RAM read and host-to-device PCIe speeds. Each value needs a `provenance` entry (kind, source, date).
- Geometry: one file per model, read from the GGUF header only.

```sh
"$PY" -m oref_py.gguf_geometry --model my-moe --out geometry/my-moe.json /models/my-moe-00001-of-00002.gguf /models/my-moe-00002-of-00002.gguf
```

- Rows: one `oref.row/v1` line per configuration (`schemas/row.schema.json`). Start from `fixtures/offload-rows/rows.jsonl`. Set `model` to the geometry name, `gguf_file` to the path on the measurement host, and `split` to `held_out` for every row you will score.

## 2. Predict

```sh
oref predict --predictor offload_budget@1 --rows rows.jsonl --geometry geometry --card my-card.json --command "oref predict offload_budget@1" --out pred-v1.jsonl
```

Add more predictors as more prediction files: `--predictor offload_budget@2`, or llmfit output with `oref predict --llmfit-json`.

## 3. Freeze and timestamp, before any measurement

```sh
"$PY" -m oref_py.make_manifest --rows rows.jsonl --predictions pred-v1.jsonl --freeze-id my.v1 --bar bar.json --out freeze/my.v1/manifest.json
oref freeze --manifest freeze/my.v1/manifest.json
openssl ts -query -data freeze/my.v1/manifest.json -sha256 -cert -no_nonce -out freeze/my.v1/manifest.json.tsq
curl -sS -H 'Content-Type: application/timestamp-query' --data-binary @freeze/my.v1/manifest.json.tsq https://freetsa.org/tsr -o freeze/my.v1/manifest.json.tsr
curl -sS -O https://freetsa.org/files/cacert.pem
openssl ts -verify -data freeze/my.v1/manifest.json -in freeze/my.v1/manifest.json.tsr -CAfile cacert.pem
```

- `bar.json` is your pass rule, written now (format: `bar` in `schemas/manifest.schema.json`). Without `--bar` you get one check: offload decode MdAPE at most 20 % on at least 5 held-out rows.
- The receipt proves the predictions existed at that time. Publish the manifest and the receipt before you measure. Never edit the manifest after this step: its sha256 is the freeze id that every measurement carries.
- Any RFC 3161 authority works. freetsa.org is one free example.

## 4. Measure

```sh
oref measure plan --manifest freeze/my.v1/manifest.json --queue-dir queue --owner me --binary /opt/llama.cpp/build/bin/llama-bench --server-binary /opt/llama.cpp/build/bin/llama-server --wrapper-python "$PY"
"$PY" -m oref_py.run_jobs --queue-dir queue --results-dir results
oref measure collect --manifest freeze/my.v1/manifest.json --results-dir results --out measured.jsonl
```

- Keep the GPU idle: one job at a time, nothing else on the GPU. `run_jobs` records GPU memory and utilization before each job; `collect` marks a job contaminated when another process used over 1536 MiB or 10 % of the GPU.
- Each job runs once with 3 repetitions (`-r 3`). Do not rerun a job to get a better number; settle counts a second successful run as a duplicate.

## 5. Settle and report

```sh
oref settle --manifest freeze/my.v1/manifest.json --measurements measured.jsonl --out results.jsonl
oref report --manifest freeze/my.v1/manifest.json --results results.jsonl
```

The report gives MdAPE, P90 APE and median signed error per predictor, metric, regime and split, then evaluates each frozen bar check. Measurements that started before `frozen_utc`, failed, spilled or were contaminated are listed as unscored with the reason.
