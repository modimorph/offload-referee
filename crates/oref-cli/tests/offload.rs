use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn oref(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_oref")).args(args).output().expect("run oref")
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oref-offload-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).expect("tmp dir");
    d.join(name)
}

fn rows_file() -> PathBuf {
    let m: Value = serde_json::from_slice(&std::fs::read(root().join("fixtures/demo/manifest.json")).unwrap()).unwrap();
    let mut a = m["rows"][0].clone();
    a["row_id"] = "a".into();
    a["model"] = "llama-3.1-8b".into();
    a["regime"] = "dense".into();
    a["flags"]["n_gpu_layers"] = 99.into();
    a["flags"]["n_cpu_moe"] = Value::Null;
    a["flags"]["moe_cache_mib"] = Value::Null;
    a["flags"]["extra"] = serde_json::json!([]);
    a["metrics"] = serde_json::json!(["tg128", "pp512"]);
    let mut b = a.clone();
    b["row_id"] = "b".into();
    b["model"] = "no-such-model".into();
    let p = tmp("rows.jsonl");
    std::fs::write(&p, format!("{a}\n{b}\n")).unwrap();
    p
}

fn predict(params: &Path) -> Output {
    let rows = rows_file();
    let geom = root().join("data/geometry");
    oref(&[
        "predict", "--model", "offload_budget", "--rows", rows.to_str().unwrap(), "--geometry", geom.to_str().unwrap(),
        "--params", params.to_str().unwrap(), "--command", "test",
    ])
}

#[test]
fn prior_roofline_matches_hand_value_and_marks_unknown_models() {
    let o = predict(&root().join("data/offload/params-prior.json"));
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let lines: Vec<Value> = String::from_utf8(o.stdout).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 4);
    let bytes = 4_186_439_680.0 + 430_956_544.0 + 32.0 * 8.0 * 256.0 * 2.0 * 64.5;
    let tg = lines[0]["value_tok_s"].as_f64().unwrap();
    assert!((tg / (1008e9 / bytes) - 1.0).abs() < 1e-9, "{tg}");
    assert_eq!(lines[0]["predictor"]["name"], "offload_budget");
    assert_eq!(lines[0]["predictor"]["mode"], "roofline");
    assert_eq!(lines[0]["label"], "estimated");
    assert!(lines[1]["value_tok_s"].as_f64().unwrap() > 0.0);
    assert_eq!(lines[2]["label"], "unsupported");
    assert!(lines[2]["value_tok_s"].is_null());
}

#[test]
fn negative_coefficient_is_invalid_input() {
    let mut p: Value = serde_json::from_slice(&std::fs::read(root().join("data/offload/params-prior.json")).unwrap()).unwrap();
    p["decode"]["ram"] = (-1.0).into();
    let f = tmp("bad-params.json");
    std::fs::write(&f, p.to_string()).unwrap();
    let o = predict(&f);
    assert_eq!(o.status.code(), Some(4));
}

#[test]
fn llmfit_model_still_needs_its_json() {
    let o = oref(&["predict", "--rows", "x.jsonl", "--command", "c"]);
    assert_eq!(o.status.code(), Some(2));
}
