use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fx(name: &str) -> PathBuf {
    root().join("fixtures/demo").join(name)
}

fn oref(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_oref")).args(args).output().expect("run oref")
}

fn s(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oref-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).expect("tmp dir");
    d.join(name)
}

#[test]
fn settle_matches_golden_results() {
    let out = tmp("results.jsonl");
    let o = oref(&[
        "settle", "--manifest", s(&fx("manifest.json")), "--measurements", s(&fx("measurements.jsonl")),
        "--out", s(&out),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(std::fs::read_to_string(&out).unwrap(), std::fs::read_to_string(fx("expected-results.jsonl")).unwrap());
    assert!(String::from_utf8_lossy(&o.stderr).contains("20 scored, 12 unscored; 1 measurements of other freezes ignored"));
}

#[test]
fn report_json_and_md_match_golden() {
    let m = fx("manifest.json");
    let r = fx("expected-results.jsonl");
    let j = oref(&["report", "--manifest", s(&m), "--results", s(&r), "--format", "json"]);
    assert!(j.status.success());
    assert_eq!(String::from_utf8(j.stdout).unwrap(), std::fs::read_to_string(fx("expected-score.json")).unwrap());
    let md = oref(&["report", "--manifest", s(&m), "--measurements", s(&fx("measurements.jsonl"))]);
    assert!(md.status.success());
    assert_eq!(String::from_utf8(md.stdout).unwrap(), std::fs::read_to_string(fx("expected-report.md")).unwrap());
}

#[test]
fn bar_values_are_the_hand_computed_medians() {
    let j = oref(&["report", "--manifest", s(&fx("manifest.json")), "--results", s(&fx("expected-results.jsonl")), "--format", "json"]);
    let v: serde_json::Value = serde_json::from_slice(&j.stdout).unwrap();
    let checks = v["checks"].as_array().unwrap();
    assert_eq!(checks[0]["statistic_pct"], 68.75);
    assert_eq!(checks[0]["holds"], true);
    assert_eq!(checks[1]["statistic_pct"], 31.25);
    assert_eq!(checks[1]["holds"], false);
    assert!(checks[2]["holds"].is_null());
}

#[test]
fn recommend_and_freeze_match_golden() {
    let r = oref(&["recommend", "--manifest", s(&fx("manifest.json")), "--measurements", s(&fx("measurements.jsonl"))]);
    assert!(r.status.success());
    assert_eq!(String::from_utf8(r.stdout).unwrap(), std::fs::read_to_string(fx("expected-recommend.jsonl")).unwrap());
    let f = oref(&["freeze", "--manifest", s(&fx("manifest.json")), "--check"]);
    assert!(f.status.success(), "{}", String::from_utf8_lossy(&f.stderr));
    assert!(String::from_utf8_lossy(&f.stdout).contains("\"verified\":true"));
}

#[test]
fn tampered_manifest_is_an_integrity_failure() {
    let m = tmp("manifest.json");
    let text = std::fs::read_to_string(fx("manifest.json")).unwrap().replace("Fixture bar", "Fixture bar edited");
    std::fs::write(&m, text).unwrap();
    std::fs::copy(fx("manifest.json.sha256"), tmp("manifest.json.sha256")).unwrap();
    let o = oref(&["settle", "--manifest", s(&m), "--measurements", s(&fx("measurements.jsonl"))]);
    assert_eq!(o.status.code(), Some(5));
    let f = oref(&["freeze", "--manifest", s(&m), "--check"]);
    assert_eq!(f.status.code(), Some(5));
}

#[test]
fn invalid_input_exits_4_and_missing_results_dir_exits_1() {
    let bad = tmp("bad.jsonl");
    std::fs::write(&bad, "{\"schema\":\"oref.measurement/v1\"}\n").unwrap();
    let o = oref(&["settle", "--manifest", s(&fx("manifest.json")), "--measurements", s(&bad)]);
    assert_eq!(o.status.code(), Some(4));
    let m = tmp("m2.json");
    let text = std::fs::read_to_string(fx("manifest.json")).unwrap().replace("\"n_cpu_moe\": 10", "\"n_cpu_moe\": null");
    std::fs::write(&m, text).unwrap();
    let o = oref(&["freeze", "--manifest", s(&m)]);
    assert_eq!(o.status.code(), Some(4));
    assert!(String::from_utf8_lossy(&o.stderr).contains("static_offload needs flags.n_cpu_moe"));
    let q = oref(&["measure", "collect", "--manifest", s(&fx("manifest.json")), "--results-dir", "/nonexistent-oref-dir", "--out", s(&tmp("q.jsonl"))]);
    assert_eq!(q.status.code(), Some(1));
    let u = oref(&["report", "--manifest", s(&fx("manifest.json"))]);
    assert_eq!(u.status.code(), Some(2));
}

#[test]
fn predict_maps_llmfit_fits_to_rows() {
    let rows = tmp("rows.jsonl");
    let man: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fx("manifest.json")).unwrap()).unwrap();
    let lines: String = man["rows"].as_array().unwrap()[..3].iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(&rows, lines).unwrap();
    let fit = tmp("llmfit.json");
    std::fs::write(
        &fit,
        r#"{"system":{},"models":[{"name":"FixLab/Fix-8B","estimated_tps":101.5,"prefill_tps":2100.0,"estimate_confidence":"estimated","best_quant":"Q4_K_M","measured_tps":null},
        {"name":"FixMoE/FixMoE-30B-A3B","estimated_tps":55.0,"prefill_tps":null,"estimate_confidence":"measured_community","best_quant":"Q4_K_M","measured_tps":{"tps":41.0}}]}"#,
    )
    .unwrap();
    let o = oref(&["predict", "--llmfit-json", s(&fit), "--rows", s(&rows), "--version", "1.1.20", "--command", "llmfit info --json"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let preds: Vec<serde_json::Value> = String::from_utf8(o.stdout).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(preds.len(), 6);
    assert_eq!(preds[0]["value_tok_s"], 101.5);
    assert_eq!(preds[1]["value_tok_s"], 2100.0);
    assert_eq!(preds[4]["label"], "measured_community");
    assert_eq!(preds[4]["excluded_from_headline"], true);
    assert!(preds[5]["value_tok_s"].is_null());
    assert_eq!(preds[0]["raw_sha256"].as_str().unwrap().len(), 64);
}
