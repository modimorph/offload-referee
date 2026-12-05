use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn manifest() -> PathBuf {
    root().join("fixtures/demo/manifest.json")
}

fn queue() -> PathBuf {
    root().join("fixtures/measure-fake-queue")
}

fn oref(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_oref")).args(args).output().expect("run oref")
}

fn s(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

fn fresh(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oref-measure-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("tmp dir");
    d
}

fn lines(p: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(p).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn collect_fake() -> Vec<serde_json::Value> {
    let out = fresh("collect").join("meas.jsonl");
    let o = oref(&["measure", "collect", "--manifest", s(&manifest()), "--results-dir", s(&queue()), "--out", s(&out)]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("collected 8 measurements from 4 jobs; 1 unfinished, 0 results of other freezes ignored, 0 without freeze_id skipped"));
    lines(&out)
}

fn row<'a>(v: &'a [serde_json::Value], id: &str, metric: &str) -> &'a serde_json::Value {
    v.iter().find(|m| m["row_id"] == id && m["metric"] == metric).unwrap_or_else(|| panic!("no {id} {metric}"))
}

#[test]
fn collect_reads_engine_json_gpu_state_and_flags() {
    let v = collect_fake();
    let ok = row(&v, "fx.dense8b.q4.ctx4k", "tg128");
    assert_eq!(ok["value_tok_s"], 100.0);
    assert_eq!(ok["iqr_tok_s"], serde_json::json!([99.5, 100.5]));
    assert_eq!(ok["reps"], 3);
    assert_eq!(ok["warmup"], 1);
    assert_eq!(ok["flags"]["failed"], false);
    assert_eq!(ok["flags"]["cpu_quiet"], true);
    assert_eq!(ok["gpu"]["driver"], "617.42");
    assert_eq!(ok["gpu"]["cuda"], "13.4");
    assert_eq!(ok["gpu"]["sm_clock_mhz"], 1500);
    assert_eq!(ok["gpu"]["power_limit_w"], 450.0);
    assert_eq!(ok["gpu"]["throttle_reasons"], "none");
    assert_eq!(ok["gpu"]["after_temp_c"], 61.0);
    assert_eq!(ok["gpu"]["after_sm_clock_mhz"], 2730);
    assert_eq!(row(&v, "fx.dense8b.q4.ctx4k", "pp512")["value_tok_s"], 2100.0);
    assert_eq!(ok["raw_sha256"].as_str().unwrap().len(), 64);
    assert_ne!(ok["raw_sha256"], "0".repeat(64));

    let failed = row(&v, "fx.dense8b.q4.ctx32k", "tg128");
    assert_eq!(failed["flags"]["failed"], true);
    assert_eq!(failed["failure"], "OOM");
    assert!(failed["value_tok_s"].is_null());

    let spill = row(&v, "fx.moe30b.q4.ncmoe10.ctx4k", "tg128");
    assert_eq!(spill["flags"]["spill"], true);
    assert_eq!(spill["flags"]["contaminated"], false);
    let dirty = row(&v, "fx.moe30b.q4.ncmoe20.ctx4k", "tg128");
    assert_eq!(dirty["flags"]["contaminated"], true);
    assert_eq!(dirty["flags"]["spill"], false);
}

#[test]
fn round_trip_through_settle_and_report_gives_the_expected_reasons() {
    let dir = fresh("rt");
    let meas = dir.join("meas.jsonl");
    let o = oref(&["measure", "collect", "--manifest", s(&manifest()), "--results-dir", s(&queue()), "--out", s(&meas)]);
    assert!(o.status.success());
    let res = dir.join("results.jsonl");
    let st = oref(&["settle", "--manifest", s(&manifest()), "--measurements", s(&meas), "--out", s(&res)]);
    assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
    let r = lines(&res);
    let reason = |id: &str, metric: &str| {
        let x = r.iter().find(|x| x["row_id"] == id && x["metric"] == metric).unwrap();
        (x["status"].as_str().unwrap().to_string(), x["reason"].as_str().map(str::to_string))
    };
    assert_eq!(reason("fx.dense8b.q4.ctx32k", "tg128"), ("unscored".into(), Some("measurement failed: OOM".into())));
    assert_eq!(reason("fx.moe30b.q4.ncmoe10.ctx4k", "tg128"), ("unscored".into(), Some("spill into shared GPU memory".into())));
    assert_eq!(reason("fx.moe30b.q4.ncmoe20.ctx4k", "tg128"), ("unscored".into(), Some("contaminated".into())));
    assert_eq!(reason("fx.moe30b.q4.ncmoe30.ctx4k", "tg128"), ("unscored".into(), Some("not measured".into())));
    assert_eq!(reason("fx.dense8b.q4.ctx4k", "tg128").0, "scored");
    let rep = oref(&["report", "--manifest", s(&manifest()), "--measurements", s(&meas), "--format", "json"]);
    assert!(rep.status.success(), "{}", String::from_utf8_lossy(&rep.stderr));
}

#[test]
fn collect_ignores_other_freezes_and_rejects_a_bad_sha() {
    let dir = fresh("other");
    let src = queue().join("oref.fixture.demo.fx.dense8b.q4.ctx4k.20261205T120000Z");
    let a = dir.join("a");
    std::fs::create_dir_all(&a).unwrap();
    for f in ["engine.json", "smi-before.txt", "smi-after.txt"] {
        std::fs::copy(src.join(f), a.join(f)).unwrap();
    }
    let text = std::fs::read_to_string(src.join("result.json")).unwrap();
    std::fs::write(a.join("result.json"), text.replace("oref.fixture.demo", "oref.other")).unwrap();
    let out = dir.join("m.jsonl");
    let o = oref(&["measure", "collect", "--manifest", s(&manifest()), "--results-dir", s(&dir), "--out", s(&out)]);
    assert!(o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("0 measurements from 0 jobs; 0 unfinished, 1 results of other freezes ignored, 0 without freeze_id skipped"));
    std::fs::write(a.join("result.json"), text.replace("0fbde5b1", "00000000")).unwrap();
    let o = oref(&["measure", "collect", "--manifest", s(&manifest()), "--results-dir", s(&dir), "--out", s(&out)]);
    assert_eq!(o.status.code(), Some(5));
    std::fs::write(a.join("result.json"), text).unwrap();
    std::fs::write(a.join("engine.json"), "[]").unwrap();
    let t = std::fs::read_to_string(a.join("result.json")).unwrap();
    std::fs::write(a.join("result.json"), t.replace("\"exit_code\": 0", &format!("\"exit_code\": 0, \"engine_sha256\": \"{}\"", "1".repeat(64)))).unwrap();
    let o = oref(&["measure", "collect", "--manifest", s(&manifest()), "--results-dir", s(&dir), "--out", s(&out)]);
    assert_eq!(o.status.code(), Some(5));
}

fn job_files(dir: &Path) -> Vec<serde_json::Value> {
    let mut names: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    names.sort();
    names.iter().map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()).collect()
}

#[test]
fn plan_writes_ordered_idempotent_jobs() {
    let q = fresh("plan");
    let o = oref(&["measure", "plan", "--manifest", s(&manifest()), "--queue-dir", s(&q), "--owner", "fixture-owner"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("planned 8 jobs: 8 written, 0 skipped"));
    let jobs = job_files(&q);
    assert_eq!(jobs.len(), 8);
    let mut by_seq: Vec<&serde_json::Value> = jobs.iter().collect();
    by_seq.sort_by_key(|j| j["seq"].as_i64().unwrap());
    let order: Vec<&str> = by_seq.iter().map(|j| j["row_id"].as_str().unwrap()).collect();
    assert_eq!(order[0], "fx.dense8b.q4.ctx4k");
    assert_eq!(order[1], "fx.dense8b.q4.ctx32k");
    assert_eq!(&order[2..6], ["fx.moe30b.q4.ncmoe10.ctx4k", "fx.moe30b.q4.ncmoe20.ctx4k", "fx.moe30b.q4.ncmoe30.ctx4k", "fx.moe30b.q4.cache8g.ctx4k"]);
    let dense = by_seq[0];
    assert_eq!(dense["schema"], "oref.job/v1");
    assert_eq!(dense["owner"], "fixture-owner");
    assert_eq!(dense["freeze_sha"], "0fbde5b199bfb51b9aef231abbb4447da73dd97573edea59ff5c2775288bd967");
    assert_eq!(
        dense["argv"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect::<Vec<_>>().join(" "),
        "llama-bench -m C:\\models\\gguf\\Fix-8B-Q4_K_M.gguf -ngl 99 -fa 1 -b 2048 -ub 512 -t 16 -p 512 -n 128 -r 3 -o json"
    );
    let static_job = by_seq.iter().find(|j| j["row_id"] == "fx.moe30b.q4.ncmoe10.ctx4k").unwrap();
    assert!(static_job["argv"].as_array().unwrap().iter().any(|x| x == "-ncmoe"));
    let cache = by_seq.iter().find(|j| j["row_id"] == "fx.moe30b.q4.cache8g.ctx4k").unwrap();
    let argv: Vec<&str> = cache["argv"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
    assert!(argv[0] == "python3" && argv[1].ends_with("server_bench.py"), "{argv:?}");
    assert!(argv.contains(&"llama-server") && argv.contains(&"--"), "{argv:?}");
    assert!(argv.windows(2).any(|w| w == ["--moe-cache-mib", "8192"]), "{argv:?}");
    let again = oref(&["measure", "plan", "--manifest", s(&manifest()), "--queue-dir", s(&q), "--owner", "fixture-owner"]);
    assert!(again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("planned 8 jobs: 0 written, 8 skipped"));
    assert_eq!(job_files(&q).len(), 8);
}

#[test]
fn plan_selects_rows_and_refuses_bad_input() {
    let q = fresh("sel");
    let o = oref(&["measure", "plan", "--manifest", s(&manifest()), "--queue-dir", s(&q), "--owner", "x", "--rows", "fx.dense8b.q4.ctx32k,fx.dense8b.q4.ctx4k"]);
    assert!(o.status.success());
    assert_eq!(String::from_utf8_lossy(&o.stdout).lines().count(), 2);
    assert_eq!(job_files(&q).len(), 2);
    let unknown = oref(&["measure", "plan", "--manifest", s(&manifest()), "--queue-dir", s(&q), "--owner", "x", "--rows", "nope"]);
    assert_eq!(unknown.status.code(), Some(4));

    let dir = fresh("bad");
    let text = std::fs::read_to_string(manifest()).unwrap().replacen("C:\\\\models\\\\gguf\\\\Fix-8B-Q4_K_M.gguf", "", 1);
    let m = dir.join("manifest.json");
    std::fs::write(&m, &text).unwrap();
    std::fs::copy(root().join("fixtures/demo/manifest.json.sha256"), dir.join("manifest.json.sha256")).unwrap();
    let o = oref(&["measure", "plan", "--manifest", s(&m), "--queue-dir", s(&dir.join("q")), "--owner", "x"]);
    assert_eq!(o.status.code(), Some(4), "{}", String::from_utf8_lossy(&o.stderr));

    let m2 = dir.join("m2.json");
    std::fs::write(&m2, std::fs::read(manifest()).unwrap()).unwrap();
    let o = oref(&["measure", "plan", "--manifest", s(&m2), "--queue-dir", s(&dir.join("q2")), "--owner", "x"]);
    assert_eq!(o.status.code(), Some(4));
    assert!(String::from_utf8_lossy(&o.stderr).contains("freeze --check"));
}

#[test]
fn collect_skips_jobs_without_a_freeze_id() {
    let dir = fresh("nofreeze");
    let a = dir.join("other-job-1");
    std::fs::create_dir_all(&a).unwrap();
    std::fs::write(a.join("result.json"), r#"{"job_id":"other-job-1","row_id":null,"freeze_id":null,"freeze_sha":null,"exit_code":0}"#).unwrap();
    let out = dir.join("m.jsonl");
    let o = oref(&["measure", "collect", "--manifest", s(&manifest()), "--results-dir", s(&dir), "--out", s(&out)]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("skipped (result.json has no freeze_id, not an oref job)") && err.contains("other-job-1"), "{err}");
    assert!(err.contains("1 without freeze_id skipped"));
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "");
}

fn dense4k_src() -> PathBuf {
    queue().join("oref.fixture.demo.fx.dense8b.q4.ctx4k.20261205T120000Z")
}

fn copy_job(to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(dense4k_src()).unwrap() {
        let p = e.unwrap().path();
        std::fs::copy(&p, to.join(p.file_name().unwrap())).unwrap();
    }
}

fn edit_json(p: &Path, f: impl FnOnce(&mut serde_json::Value)) {
    let mut v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    f(&mut v);
    std::fs::write(p, serde_json::to_string(&v).unwrap()).unwrap();
}

fn sha_hex(p: &Path) -> String {
    oref_core::canon::sha256_hex(&std::fs::read(p).unwrap())
}

fn collect_dir(dir: &Path) -> (Output, PathBuf) {
    let out = dir.join("m.jsonl");
    let o = oref(&["measure", "collect", "--manifest", s(&manifest()), "--results-dir", s(&dir.join("in")), "--out", s(&out)]);
    (o, out)
}

#[test]
fn plan_refuses_two_rows_with_the_same_command() {
    let dir = fresh("samecmd");
    let text = std::fs::read_to_string(manifest()).unwrap();
    let i = text.find("\"row_id\": \"fx.dense8b.q4.ctx32k\"").unwrap();
    let j = i + text[i..].find("\"extra\": [").unwrap();
    let k = j + text[j..].find(']').unwrap();
    let dup = format!("{}\"extra\": []{}", &text[..j], &text[k + 1..]);
    let m = dir.join("manifest.json");
    std::fs::write(&m, dup).unwrap();
    assert!(oref(&["freeze", "--manifest", s(&m)]).status.success());
    let o = oref(&["measure", "plan", "--manifest", s(&m), "--queue-dir", s(&dir.join("q")), "--owner", "x"]);
    assert_eq!(o.status.code(), Some(4), "{}", String::from_utf8_lossy(&o.stderr));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("same command") && err.contains("fx.dense8b.q4.ctx4k") && err.contains("fx.dense8b.q4.ctx32k"), "{err}");
}

#[test]
fn collect_refuses_engine_json_of_another_model_build_or_layer_count() {
    for (key, val) in [("model_filename", serde_json::json!("C:\\models\\gguf\\Other-Model.gguf")), ("build_number", serde_json::json!(1)), ("n_gpu_layers", serde_json::json!(0)), ("n_depth", serde_json::json!(16384))] {
        let dir = fresh(&format!("ident-{key}"));
        let job = dir.join("in/job");
        copy_job(&job);
        edit_json(&job.join("engine.json"), |v| {
            for e in v.as_array_mut().unwrap() {
                e[key] = val.clone();
            }
        });
        let sha = sha_hex(&job.join("engine.json"));
        edit_json(&job.join("result.json"), |v| v["engine_sha256"] = serde_json::json!(sha));
        let (o, _) = collect_dir(&dir);
        assert_eq!(o.status.code(), Some(5), "{key}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(String::from_utf8_lossy(&o.stderr).contains(key), "{key}: {}", String::from_utf8_lossy(&o.stderr));
    }
}

#[test]
fn collect_fails_a_metric_with_malformed_or_missing_repetitions() {
    for (name, samples) in [("bad", serde_json::json!([2100.0, null, "N/A"])), ("short", serde_json::json!([2100.0]))] {
        let dir = fresh(&format!("reps-{name}"));
        let job = dir.join("in/job");
        copy_job(&job);
        edit_json(&job.join("engine.json"), |v| v[0]["samples_ts"] = samples.clone());
        let (o, out) = collect_dir(&dir);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let v = lines(&out);
        let pp = row(&v, "fx.dense8b.q4.ctx4k", "pp512");
        assert_eq!(pp["flags"]["failed"], true, "{name}");
        assert!(pp["value_tok_s"].is_null(), "{name}");
        assert!(pp["failure"].as_str().unwrap().contains("samples"), "{name}: {}", pp["failure"]);
        assert_eq!(row(&v, "fx.dense8b.q4.ctx4k", "tg128")["flags"]["failed"], false);
    }
}

#[test]
fn collect_fails_a_job_without_gate_or_vram_evidence() {
    for key in ["gate", "vram"] {
        let dir = fresh(&format!("noevid-{key}"));
        let job = dir.join("in/job");
        copy_job(&job);
        edit_json(&job.join("result.json"), |v| {
            v.as_object_mut().unwrap().remove(key);
        });
        let (o, out) = collect_dir(&dir);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        for m in lines(&out) {
            assert_eq!(m["flags"]["failed"], true, "{key}");
            assert!(m["failure"].as_str().unwrap().contains(key), "{key}: {}", m["failure"]);
        }
    }
}

#[test]
fn collect_treats_a_declared_but_missing_engine_json_as_unfinished() {
    let dir = fresh("partial");
    let job = dir.join("in/job");
    copy_job(&job);
    let sha = sha_hex(&job.join("engine.json"));
    edit_json(&job.join("result.json"), |v| v["engine_sha256"] = serde_json::json!(sha));
    std::fs::remove_file(job.join("engine.json")).unwrap();
    let (o, out) = collect_dir(&dir);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("collected 0 measurements from 0 jobs; 1 unfinished"), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "");
}

#[test]
fn collect_counts_identical_copies_of_one_job_once_and_refuses_diverging_copies() {
    let dir = fresh("dupjob");
    copy_job(&dir.join("in/a"));
    copy_job(&dir.join("in/b"));
    let (o, out) = collect_dir(&dir);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("collected 2 measurements from 1 jobs"), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(lines(&out).len(), 2);
    edit_json(&dir.join("in/b/engine.json"), |v| v[0]["samples_ts"] = serde_json::json!([1.0, 2.0, 3.0]));
    let (o, _) = collect_dir(&dir);
    assert_eq!(o.status.code(), Some(5), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn plan_refuses_an_empty_or_corrupt_existing_job_file() {
    let q = fresh("corruptjob");
    let path = q.join("oref.fixture.demo.fx.dense8b.q4.ctx4k.job.json");
    std::fs::write(&path, "").unwrap();
    let o = oref(&["measure", "plan", "--manifest", s(&manifest()), "--queue-dir", s(&q), "--owner", "x", "--rows", "fx.dense8b.q4.ctx4k"]);
    assert_eq!(o.status.code(), Some(4), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stderr).contains("not a valid job file"), "{}", String::from_utf8_lossy(&o.stderr));
    std::fs::remove_file(&path).unwrap();
    let o = oref(&["measure", "plan", "--manifest", s(&manifest()), "--queue-dir", s(&q), "--owner", "x", "--rows", "fx.dense8b.q4.ctx4k"]);
    assert!(o.status.success());
    let names: Vec<String> = std::fs::read_dir(&q).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
    assert_eq!(names, vec!["oref.fixture.demo.fx.dense8b.q4.ctx4k.job.json".to_string()]);
}

#[test]
fn collect_waits_for_the_output_lock() {
    let dir = fresh("lock");
    copy_job(&dir.join("in/job"));
    let out = dir.join("m.jsonl");
    let lock = std::fs::File::create(dir.join("m.jsonl.lock")).unwrap();
    lock.lock().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_oref"))
        .args(["measure", "collect", "--manifest", s(&manifest()), "--results-dir", s(&dir.join("in")), "--out", s(&out)])
        .spawn()
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(700));
    assert!(child.try_wait().unwrap().is_none(), "collect ran while another collect held the output lock");
    assert!(!out.exists());
    lock.unlock().unwrap();
    assert!(child.wait().unwrap().success());
    assert_eq!(lines(&out).len(), 2);
}

#[test]
fn collect_marks_a_cpu_contaminated_job_contaminated() {
    let dir = fresh("cpu-contaminated");
    let job = dir.join("in/job");
    copy_job(&job);
    edit_json(&job.join("result.json"), |v| v["cpu_contaminated"] = serde_json::json!(true));
    let (o, out) = collect_dir(&dir);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v = lines(&out);
    for metric in ["tg128", "pp512"] {
        assert_eq!(row(&v, "fx.dense8b.q4.ctx4k", metric)["flags"]["contaminated"], true);
    }
}
