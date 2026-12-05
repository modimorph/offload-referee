use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn fx() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cache-demo")
}

fn oref(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_oref"))
        .args(args)
        .output()
        .expect("run oref")
}

fn fresh(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oref-cache-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("tmp dir");
    d
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            copy_dir(&p, &to.join(p.file_name().unwrap()));
        } else {
            std::fs::copy(&p, to.join(p.file_name().unwrap())).unwrap();
        }
    }
}

fn collect(jobs: &Path, out: &Path) -> Output {
    let m = fx().join("manifest.json");
    oref(&[
        "measure",
        "collect",
        "--manifest",
        m.to_str().unwrap(),
        "--results-dir",
        jobs.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ])
}

fn job_dir(jobs: &Path, row: &str) -> PathBuf {
    std::fs::read_dir(jobs)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.to_string_lossy().contains(&format!(".{row}.")))
        .unwrap()
}

fn raw(jobs: &Path, row: &str) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(job_dir(jobs, row).join("moe_cache_raw.json")).unwrap())
        .unwrap()
}

fn median3(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[1]
}

#[test]
fn cache_rows_take_their_samples_from_the_server_runs() {
    let out = fresh("ok").join("m.jsonl");
    let o = collect(&fx().join("jobs"), &out);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 12);
    for m in &lines {
        let row = m["row_id"].as_str().unwrap();
        let r = raw(&fx().join("jobs"), row);
        let sha = oref_core::canon::sha256_hex(
            &std::fs::read(job_dir(&fx().join("jobs"), row).join("moe_cache_raw.json")).unwrap(),
        );
        assert_eq!(m["raw_sha256"], sha.as_str());
        assert!(
            m["raw_path"]
                .as_str()
                .unwrap()
                .ends_with("/moe_cache_raw.json")
        );
        let deep = matches!(row, "CM-3" | "CM-6");
        if m["metric"] == "pp512" && deep {
            assert_eq!(m["flags"]["failed"], true);
            assert!(
                m["failure"]
                    .as_str()
                    .unwrap()
                    .contains("covers 8704 tokens from depth 0")
            );
            continue;
        }
        let key = if m["metric"] == "tg128" {
            "predicted_per_second"
        } else {
            "prompt_per_second"
        };
        let want = median3(
            r["runs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x["timings"][key].as_f64().unwrap())
                .collect(),
        );
        assert_eq!(
            m["value_tok_s"].as_f64().unwrap(),
            want,
            "{row} {}",
            m["metric"]
        );
        assert_eq!(m["reps"], 3);
        assert_eq!(m["flags"]["failed"], false);
    }
    let tg22 = lines
        .iter()
        .find(|m| m["row_id"] == "CM-1" && m["metric"] == "tg128")
        .unwrap();
    assert_eq!(
        tg22["value_tok_s"].as_f64().unwrap(),
        raw(&fx().join("jobs"), "CM-1")["tg_ts"]["median"]
            .as_f64()
            .unwrap()
    );
}

#[test]
fn a_server_command_that_differs_from_the_frozen_row_is_refused() {
    for (flag, val) in [
        ("-c", "2048"),
        ("--moe-cache-mib", "1"),
        ("--moe-cache-cpu-share", "0.25"),
        ("--n-cpu-moe", "3"),
    ] {
        let dir = fresh(&format!("bad{flag}"));
        copy_dir(&fx().join("jobs"), &dir.join("jobs"));
        let p = job_dir(&dir.join("jobs"), "CM-1").join("moe_cache_raw.json");
        let mut v = raw(&dir.join("jobs"), "CM-1");
        let cmd = v["server_cmd"].as_array_mut().unwrap();
        let i = cmd.iter().position(|x| x == flag).unwrap();
        cmd[i + 1] = serde_json::json!(val);
        std::fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
        let o = collect(&dir.join("jobs"), &dir.join("m.jsonl"));
        assert_eq!(
            o.status.code(),
            Some(5),
            "{flag}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        assert!(String::from_utf8_lossy(&o.stderr).contains(flag), "{flag}");
    }
}

fn mutate_cm1(name: &str, f: impl FnOnce(&mut serde_json::Value)) -> (PathBuf, Output) {
    let dir = fresh(name);
    copy_dir(&fx().join("jobs"), &dir.join("jobs"));
    let p = job_dir(&dir.join("jobs"), "CM-1").join("moe_cache_raw.json");
    let mut v = raw(&dir.join("jobs"), "CM-1");
    f(&mut v);
    std::fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
    let o = collect(&dir.join("jobs"), &dir.join("m.jsonl"));
    (dir, o)
}

#[test]
fn a_repeated_checked_flag_is_refused() {
    let (_, o) = mutate_cm1("dup", |v| {
        let cmd = v["server_cmd"].as_array_mut().unwrap();
        cmd.extend([serde_json::json!("--moe-cache-mib"), serde_json::json!("1024")]);
    });
    assert_eq!(o.status.code(), Some(5), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("--moe-cache-mib 2 times"));
}

#[test]
fn an_equal_cpu_share_in_another_spelling_is_accepted() {
    let (_, o) = mutate_cm1("share", |v| {
        let cmd = v["server_cmd"].as_array_mut().unwrap();
        let i = cmd.iter().position(|x| x == "--moe-cache-cpu-share").unwrap();
        let num: f64 = cmd[i + 1].as_str().unwrap().parse().unwrap();
        cmd[i + 1] = serde_json::json!(format!("{num:.3}"));
    });
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn a_fourth_server_run_fails_the_row_instead_of_moving_the_median() {
    let (dir, o) = mutate_cm1("runs4", |v| {
        let runs = v["runs"].as_array_mut().unwrap();
        let extra = runs[0].clone();
        runs.push(extra);
    });
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let text = std::fs::read_to_string(dir.join("m.jsonl")).unwrap();
    let cm1: Vec<serde_json::Value> =
        text.lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()).filter(|m| m["row_id"] == "CM-1").collect();
    assert_eq!(cm1.len(), 2);
    for m in cm1 {
        assert_eq!(m["flags"]["failed"], true);
        assert!(m["value_tok_s"].is_null());
        assert!(m["failure"].as_str().unwrap().contains("server run count 4"));
    }
}
