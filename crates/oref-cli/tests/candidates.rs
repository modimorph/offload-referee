use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn oref(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_oref"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn registered_cli_goldens() {
    for (args, expected) in [
        (
            vec![
                "predict",
                "--predictor",
                "offload_budget@1",
                "--rows",
                "fixtures/demo/row.jsonl",
                "--geometry",
                "fixtures/demo/geometry",
                "--command",
                "fixture",
                "--card",
                "cards/rtx4090.json",
            ],
            "expected-predict-budget.jsonl",
        ),
        (
            vec![
                "recommend",
                "--model",
                "fixtures/demo/Fix-8B.gguf",
                "--card",
                "cards/rtx4090.json",
                "--format",
                "json",
            ],
            "expected-candidates.json",
        ),
        (
            vec![
                "predict",
                "--predictor",
                "offload_budget@1",
                "--rows",
                "fixtures/offload-rows/rows.jsonl",
                "--command",
                "fixture",
            ],
            "../offload-rows/expected-predict-v1.jsonl",
        ),
    ] {
        let out = oref(&args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            out.stdout,
            fs::read(root().join("fixtures/demo").join(expected)).unwrap()
        );
    }
}

#[test]
fn matched_measurements_and_capacity_filter() {
    let fixture = root().join("fixtures/demo");
    let g: Value =
        serde_json::from_slice(&fs::read(fixture.join("geometry/Fix-8B.json")).unwrap()).unwrap();
    let mut card: Value =
        serde_json::from_slice(&fs::read(root().join("cards/rtx4090.json")).unwrap()).unwrap();
    let sample = serde_json::json!({
        "header_sha256": g["source_sha256"],
        "flags": {"batch": 2048, "ctx": 4736, "extra": ["-d", "4096"], "flash_attn": true, "moe_cache_mib": null,
                  "n_cpu_moe": 0, "n_gpu_layers": 99, "threads": 24, "ubatch": 512},
        "pp512": 1000.0,
        "tg128": 50.0,
        "source": "synthetic observation"
    });
    card["observations"] = serde_json::json!([sample]);
    let path = std::env::temp_dir().join(format!("oref-test-card-{}.json", std::process::id()));
    let run = |card: &Value| {
        fs::write(&path, card.to_string()).unwrap();
        let o = oref(&[
            "recommend",
            "--model",
            "fixtures/demo/Fix-8B.gguf",
            "--card",
            path.to_str().unwrap(),
            "--format",
            "json",
        ]);
        assert!(o.status.success());
        serde_json::from_slice::<Value>(&o.stdout).unwrap()
    };
    let listing = run(&card);
    assert_eq!(
        listing["candidates"][0]["measured"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert!(
        listing["candidates"][1]["measured"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    card["card"]["vram_capacity_bytes"] = 1500000001.into();
    assert!(run(&card)["candidates"].as_array().unwrap().is_empty());
    fs::remove_file(path).unwrap();
}

#[test]
fn v2_without_cache_replay_names_the_fallback_on_cache_rows() {
    let rows_path = "fixtures/offload-rows/rows.jsonl";
    let out = oref(&["predict", "--predictor", "offload_budget@2", "--rows", rows_path, "--command", "t"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let rows: Vec<Value> = fs::read_to_string(root().join(rows_path))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let cache_ids: Vec<&str> =
        rows.iter().filter(|r| r["regime"] == "moe_cache").map(|r| r["row_id"].as_str().unwrap()).collect();
    assert_eq!(cache_ids.len(), 2);
    for line in String::from_utf8(out.stdout).unwrap().lines() {
        let p: Value = serde_json::from_str(line).unwrap();
        let fallback = p["note"].as_str().is_some_and(|n| n.starts_with("no --cache-replay line"));
        assert_eq!(fallback, cache_ids.contains(&p["row_id"].as_str().unwrap()), "{line}");
    }
}

#[test]
fn fixture_text_listing_is_labelled_synthetic_with_accuracy() {
    let out = oref(&[
        "recommend",
        "--model",
        "fixtures/demo/Fix-8B.gguf",
        "--card",
        "cards/rtx4090.json",
    ]);
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let mut lines = text.lines();
    assert!(lines.next().unwrap().starts_with("Fix-8B.gguf"));
    assert!(lines.next().unwrap().starts_with("SYNTHETIC INPUTS"));
    assert!(lines.next().unwrap().starts_with("Accuracy is not validated"));
}
