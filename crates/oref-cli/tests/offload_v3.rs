use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const ROWS: &str = "fixtures/offload-rows/rows.jsonl";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn predict(key: &str) -> String {
    let r = root();
    let o = Command::new(env!("CARGO_BIN_EXE_oref"))
        .current_dir(&r)
        .args(["predict", "--predictor", key, "--rows", ROWS, "--command", "golden"])
        .output()
        .expect("run oref");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

fn by_row(out: &str) -> BTreeMap<(String, String), Value> {
    out.lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .map(|v| ((v["row_id"].as_str().unwrap().to_string(), v["metric"].as_str().unwrap().to_string()), v["value_tok_s"].clone()))
        .collect()
}

fn regimes() -> BTreeMap<String, String> {
    std::fs::read_to_string(root().join(ROWS))
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .map(|v| (v["row_id"].as_str().unwrap().to_string(), v["regime"].as_str().unwrap().to_string()))
        .collect()
}

#[test]
fn v2_output_is_byte_identical_to_the_pre_v3_binary() {
    let golden = std::fs::read_to_string(root().join("fixtures/offload-rows/expected-predict-v2.jsonl")).unwrap();
    assert_eq!(predict("offload_budget@2"), golden);
}

#[test]
fn v3_changes_only_moe_cache_decode() {
    let reg = regimes();
    let v2 = by_row(&predict("offload_budget@2"));
    let v3 = by_row(&predict("offload_budget@3"));
    assert_eq!(v2.keys().collect::<Vec<_>>(), v3.keys().collect::<Vec<_>>());
    let mut cache_changed = 0;
    for (k, a) in &v2 {
        let b = &v3[k];
        if reg[&k.0] == "moe_cache" && k.1 == "tg128" {
            if a != b {
                cache_changed += 1;
            }
        } else {
            assert_eq!(a, b, "{k:?} changed outside moe_cache decode");
        }
    }
    assert_eq!(cache_changed, reg.values().filter(|r| *r == "moe_cache").count());
}
