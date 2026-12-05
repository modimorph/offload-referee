use crate::canon;
use crate::stats;
use crate::types::*;
use crate::utc;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub const CONTAMINATION_MIB: f64 = 1536.0;
pub const CONTAMINATION_UTIL: f64 = 10.0;
pub const SPILL_RISE_MIB: f64 = 64.0;
pub const BENCH_REPS: u32 = 3;
pub const CACHE_RAW_SCHEMA: &str = "oref.moe_cache_raw/v1";
pub const DEFAULT_TIMEOUT_S: u64 = 1800;
pub const DEFAULT_WRAPPER_PYTHON: &str = "python3";
pub const DEFAULT_WRAPPER: &str = "python/oref_py/server_bench.py";

#[derive(Debug)]
pub enum MeasureError {
    Io(String),
    Invalid(String),
    Integrity(String),
}

pub struct PlanOptions<'a> {
    pub owner: &'a str,
    pub rows: &'a [String],
    pub binary: Option<&'a str>,
    pub server_binary: Option<&'a str>,
    pub wrapper_python: &'a str,
    pub wrapper: &'a str,
    pub timeout_s: u64,
    pub results_root: Option<&'a str>,
    pub now_utc: &'a str,
}

pub struct PlanReport {
    pub written: Vec<String>,
    pub skipped: Vec<String>,
}

fn has(row: &Row, m: Metric) -> bool {
    row.metrics.contains(&m)
}

pub fn engine_argv(row: &Row, binary: Option<&str>) -> Vec<String> {
    let f = &row.flags;
    let mut a: Vec<String> = Vec::new();
    let mut push = |items: &[&str]| a.extend(items.iter().map(|s| s.to_string()));
    if row.regime == Regime::MoeCache {
        push(&[binary.unwrap_or("llama-server"), "-m", &row.gguf_file, "-ngl", &f.n_gpu_layers.to_string()]);
        if let Some(n) = f.n_cpu_moe {
            push(&["--n-cpu-moe", &n.to_string()]);
        }
        push(&["-c", &f.ctx.to_string()]);
        if let Some(fa) = f.flash_attn {
            push(&["-fa", if fa { "on" } else { "off" }]);
        }
        if let Some(b) = f.batch {
            push(&["-b", &b.to_string()]);
        }
        if let Some(b) = f.ubatch {
            push(&["-ub", &b.to_string()]);
        }
        if let Some(t) = f.threads {
            push(&["-t", &t.to_string()]);
        }
        if let Some(mib) = f.moe_cache_mib {
            push(&["--moe-cache-mib", &mib.to_string()]);
        }
    } else {
        push(&[binary.unwrap_or("llama-bench"), "-m", &row.gguf_file, "-ngl", &f.n_gpu_layers.to_string()]);
        if let Some(n) = f.n_cpu_moe {
            push(&["-ncmoe", &n.to_string()]);
        }
        if let Some(fa) = f.flash_attn {
            push(&["-fa", if fa { "1" } else { "0" }]);
        }
        if let Some(b) = f.batch {
            push(&["-b", &b.to_string()]);
        }
        if let Some(b) = f.ubatch {
            push(&["-ub", &b.to_string()]);
        }
        if let Some(t) = f.threads {
            push(&["-t", &t.to_string()]);
        }
        let p = if has(row, Metric::Pp512) { "512" } else { "0" };
        let n = if has(row, Metric::Tg128) { "128" } else { "0" };
        push(&["-p", p, "-n", n, "-r", &BENCH_REPS.to_string(), "-o", "json"]);
    }
    a.extend(f.extra.iter().cloned());
    a
}

fn job_argv(row: &Row, opt: &PlanOptions) -> Vec<String> {
    if row.regime != Regime::MoeCache {
        return engine_argv(row, opt.binary);
    }
    let mut a: Vec<String> = [opt.wrapper_python, opt.wrapper, "--reps", &BENCH_REPS.to_string(), "--"].iter().map(|x| x.to_string()).collect();
    a.extend(engine_argv(row, opt.server_binary));
    a
}

pub fn job_name(freeze_id: &str, row_id: &str) -> String {
    format!("{freeze_id}.{row_id}.job.json")
}

fn plan_order<'a>(rows: &'a [Row], select: &[String]) -> Result<Vec<&'a Row>, MeasureError> {
    for id in select {
        if !rows.iter().any(|r| &r.row_id == id) {
            return Err(MeasureError::Invalid(format!("--rows names {id}, which is not a frozen row")));
        }
    }
    let chosen: Vec<&Row> = rows.iter().filter(|r| select.is_empty() || select.contains(&r.row_id)).collect();
    let mut models: Vec<&str> = Vec::new();
    for r in &chosen {
        if !models.contains(&r.gguf_file.as_str()) {
            models.push(&r.gguf_file);
        }
    }
    let mut out: Vec<&Row> = Vec::new();
    for split in [Split::Calibration, Split::HeldOut] {
        for m in &models {
            out.extend(chosen.iter().filter(|r| r.split == split && r.gguf_file == *m));
        }
    }
    Ok(out)
}

fn refuse_shared_commands(rows: &[Row], opt: &PlanOptions) -> Result<(), MeasureError> {
    let mut seen: std::collections::BTreeMap<Vec<String>, &str> = std::collections::BTreeMap::new();
    for r in rows {
        if let Some(first) = seen.insert(job_argv(r, opt), &r.row_id) {
            return Err(MeasureError::Invalid(format!(
                "rows {first} and {} build the same command, so both would measure one workload; give each frozen row a distinct flag (for example -d for context depth)",
                r.row_id
            )));
        }
    }
    Ok(())
}

fn existing_job_ok(path: &Path, row_id: &str) -> Result<(), MeasureError> {
    let text = std::fs::read_to_string(path).map_err(|e| MeasureError::Io(format!("{}: {e}", path.display())))?;
    let v: Option<Value> = serde_json::from_str(&text).ok();
    let ok = v.as_ref().is_some_and(|j| j.get("schema").and_then(Value::as_str) == Some(JOB_SCHEMA) && j.get("row_id").and_then(Value::as_str) == Some(row_id));
    if ok {
        Ok(())
    } else {
        Err(MeasureError::Invalid(format!("{} exists but is not a valid job file for row {row_id}; delete it and plan again", path.display())))
    }
}

fn write_atomic(path: &Path, text: &str) -> Result<(), MeasureError> {
    let tmp = path.with_extension(format!("json.tmp-{}", std::process::id()));
    std::fs::write(&tmp, text).map_err(|e| MeasureError::Io(format!("{}: {e}", tmp.display())))?;
    std::fs::rename(&tmp, path).map_err(|e| MeasureError::Io(format!("{}: {e}", path.display())))
}

pub fn plan(m: &Manifest, freeze_sha: &str, queue_dir: &Path, opt: &PlanOptions) -> Result<PlanReport, MeasureError> {
    if opt.owner.trim().is_empty() {
        return Err(MeasureError::Invalid("--owner is empty".into()));
    }
    refuse_shared_commands(&m.rows, opt)?;
    let ordered = plan_order(&m.rows, opt.rows)?;
    if let Some(r) = ordered.iter().find(|r| r.gguf_file.trim().is_empty()) {
        return Err(MeasureError::Invalid(format!("row {} has an empty gguf_file", r.row_id)));
    }
    std::fs::create_dir_all(queue_dir).map_err(|e| MeasureError::Io(format!("{}: {e}", queue_dir.display())))?;
    let stamp = utc::compact(opt.now_utc);
    let mut report = PlanReport { written: Vec::new(), skipped: Vec::new() };
    for (seq, row) in ordered.iter().enumerate() {
        let path = queue_dir.join(job_name(&m.freeze_id, &row.row_id));
        if path.exists() {
            existing_job_ok(&path, &row.row_id)?;
            report.skipped.push(path.display().to_string());
            continue;
        }
        let job_id = format!("{}.{}.{}", m.freeze_id, row.row_id, stamp);
        let result_dir = match opt.results_root {
            Some(root) => format!("{}/{}", root.trim_end_matches(['/', '\\']), job_id),
            None => job_id.clone(),
        };
        let kind = if row.regime == Regime::MoeCache { "llama-server" } else { "llama-bench" };
        let job = json!({
            "schema": JOB_SCHEMA,
            "job_id": job_id,
            "owner": opt.owner,
            "freeze_id": m.freeze_id,
            "freeze_sha": freeze_sha,
            "row_id": row.row_id,
            "seq": seq,
            "split": row.split.as_str(),
            "engine": {"name": row.engine.name, "version": row.engine.version, "commit": row.engine.commit, "kind": kind},
            "metrics": row.metrics.iter().map(|x| x.as_str()).collect::<Vec<_>>(),
            "argv": job_argv(row, opt),
            "model_path": row.gguf_file,
            "timeout_s": opt.timeout_s,
            "result_dir": result_dir,
            "created_utc": opt.now_utc,
        });
        let text = format!("{}\n", canon::to_string(&job));
        write_atomic(&path, &text)?;
        report.written.push(path.display().to_string());
    }
    Ok(report)
}

fn num(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(Value::as_f64)
}

fn smi_section<'a>(text: &'a str, header: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut indent = None;
    for line in text.lines() {
        let lead = line.len() - line.trim_start().len();
        match indent {
            None => {
                if line.trim() == header {
                    indent = Some(lead);
                }
            }
            Some(i) => {
                if line.trim().is_empty() || lead <= i {
                    break;
                }
                out.push(line);
            }
        }
    }
    out
}

fn smi_value<'a>(lines: &[&'a str], key: &str) -> Option<&'a str> {
    lines.iter().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        (k.trim() == key).then(|| v.trim())
    })
}

fn leading_number(s: &str) -> Option<f64> {
    s.split_whitespace().next()?.parse().ok()
}

#[derive(Default, Debug, PartialEq)]
pub struct SmiFacts {
    pub driver: Option<String>,
    pub cuda: Option<String>,
    pub sm_clock_mhz: Option<i64>,
    pub mem_clock_mhz: Option<i64>,
    pub power_limit_w: Option<f64>,
    pub temp_c: Option<f64>,
    pub throttle: Option<String>,
}

pub fn parse_smi(text: &str) -> SmiFacts {
    let all: Vec<&str> = text.lines().collect();
    let first_word = |k: &str| smi_value(&all, k).and_then(|v| v.split_whitespace().next()).map(str::to_string);
    let clocks = smi_section(text, "Clocks");
    let reasons = smi_section(text, "Clocks Event Reasons");
    let temps = smi_section(text, "Temperature");
    let limit = smi_section(text, "GPU Ceiling Power Limit");
    let active: Vec<String> = reasons
        .iter()
        .filter_map(|l| {
            let (k, v) = l.split_once(':')?;
            (v.trim() == "Active" && k.trim() != "Idle").then(|| k.trim().to_string())
        })
        .collect();
    SmiFacts {
        driver: first_word("Driver Version"),
        cuda: first_word("CUDA Version"),
        sm_clock_mhz: smi_value(&clocks, "SM").and_then(leading_number).map(|x| x as i64),
        mem_clock_mhz: smi_value(&clocks, "Memory").and_then(leading_number).map(|x| x as i64),
        power_limit_w: smi_value(&limit, "Current Power Limit").and_then(leading_number),
        temp_c: smi_value(&temps, "GPU Current Temp").and_then(leading_number),
        throttle: if reasons.is_empty() { None } else if active.is_empty() { Some("none".into()) } else { Some(active.join("+")) },
    }
}

fn read_text(p: &Path) -> Option<String> {
    std::fs::read_to_string(p).ok()
}

fn bad(dir: &Path, why: impl std::fmt::Display) -> MeasureError {
    MeasureError::Invalid(format!("{}: {why}", dir.display()))
}

fn gpu_state(dir: &Path, res: &Value) -> Option<GpuState> {
    let before = parse_smi(&read_text(&dir.join("smi-before.txt"))?);
    let after = read_text(&dir.join("smi-after.txt")).map(|t| parse_smi(&t));
    let gate = res.get("gate").cloned().unwrap_or(Value::Null);
    let vram = res.get("vram").cloned().unwrap_or(Value::Null);
    Some(GpuState {
        gpu_name: res.get("gpu_name").and_then(Value::as_str).unwrap_or("NVIDIA GeForce RTX 4090").to_string(),
        driver: before.driver?,
        cuda: before.cuda?,
        sm_clock_mhz: before.sm_clock_mhz?,
        mem_clock_mhz: before.mem_clock_mhz?,
        power_limit_w: before.power_limit_w?,
        temp_c: before.temp_c?,
        throttle_reasons: before.throttle?,
        pre_gpu_util: num(&gate, "pre_gpu_util"),
        pre_mem_used_mib: num(&gate, "pre_mem_used_mib").or(num(&vram, "dedicated_before_mib")),
        shared_mem_used_mib: num(&vram, "shared_after_mib").or(num(&vram, "shared_before_mib")),
        after_temp_c: after.as_ref().and_then(|a| a.temp_c),
        after_sm_clock_mhz: after.as_ref().and_then(|a| a.sm_clock_mhz),
        after_throttle_reasons: after.and_then(|a| a.throttle),
    })
}

fn is_contaminated(res: &Value) -> bool {
    if res.get("cpu_contaminated").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    let gate = res.get("gate").cloned().unwrap_or(Value::Null);
    if let Some(b) = gate.get("contaminated").and_then(Value::as_bool) {
        return b;
    }
    num(&gate, "pre_mem_used_mib").is_some_and(|x| x > CONTAMINATION_MIB) || num(&gate, "pre_gpu_util").is_some_and(|x| x > CONTAMINATION_UTIL)
}

fn is_spill(res: &Value) -> bool {
    let vram = res.get("vram").cloned().unwrap_or(Value::Null);
    if let Some(b) = vram.get("spill").and_then(Value::as_bool) {
        return b;
    }
    match (num(&vram, "shared_before_mib"), num(&vram, "shared_after_mib")) {
        (Some(a), Some(b)) => b - a > SPILL_RISE_MIB,
        _ => false,
    }
}

fn engine_entries(engine: &Value) -> Vec<&Value> {
    match engine {
        Value::Array(a) => a.iter().collect(),
        Value::Object(_) => vec![engine],
        _ => Vec::new(),
    }
}

fn samples_for(engine: &Value, metric: Metric) -> Result<Vec<f64>, String> {
    let (np, ng) = match metric {
        Metric::Pp512 => (512, 0),
        Metric::Tg128 => (0, 128),
    };
    let e = engine_entries(engine)
        .into_iter()
        .find(|e| e.get("n_prompt").and_then(Value::as_i64) == Some(np) && e.get("n_gen").and_then(Value::as_i64) == Some(ng))
        .ok_or_else(|| format!("no engine JSON entry for {}", metric.as_str()))?;
    if let Some(why) = e.get("refused").and_then(Value::as_str) {
        return Err(why.to_string());
    }
    let raw = e.get("samples_ts").and_then(Value::as_array).ok_or_else(|| format!("{}: samples_ts missing", metric.as_str()))?;
    let s: Vec<f64> = raw.iter().filter_map(Value::as_f64).filter(|x| x.is_finite()).collect();
    if s.len() != raw.len() {
        return Err(format!("{}: malformed samples_ts ({} of {} entries are numbers)", metric.as_str(), s.len(), raw.len()));
    }
    if s.len() < BENCH_REPS as usize {
        return Err(format!("{}: incomplete samples_ts ({} of {BENCH_REPS} repetitions)", metric.as_str(), s.len()));
    }
    Ok(s)
}

fn file_name_of(p: &str) -> String {
    p.rsplit(['\\', '/']).next().unwrap_or(p).to_lowercase()
}

fn depth_of(row: &Row) -> i64 {
    let e = &row.flags.extra;
    e.iter().position(|x| x == "-d").and_then(|i| e.get(i + 1)).and_then(|d| d.parse().ok()).unwrap_or(0)
}

fn check_identity(dir: &Path, row: &Row, engine: &Value) -> Result<(), MeasureError> {
    let required = row.regime != Regime::MoeCache;
    let build = row.engine.version.trim_start_matches('b').parse::<i64>().ok();
    for e in engine_entries(engine) {
        let checks: [(&str, Option<String>, Option<String>); 4] = [
            ("model_filename", e.get("model_filename").and_then(Value::as_str).map(file_name_of), Some(file_name_of(&row.gguf_file))),
            ("build_number", e.get("build_number").and_then(Value::as_i64).map(|x| x.to_string()), build.map(|x| x.to_string())),
            ("n_gpu_layers", e.get("n_gpu_layers").and_then(Value::as_i64).map(|x| x.to_string()), Some(row.flags.n_gpu_layers.to_string())),
            ("n_depth", e.get("n_depth").and_then(Value::as_i64).map(|x| x.to_string()), Some(depth_of(row).to_string())),
        ];
        for (key, have, want) in checks {
            match (have, want) {
                (Some(h), Some(w)) if h != w => {
                    return Err(MeasureError::Integrity(format!("{}: engine.json {key} is {h}, frozen row {} expects {w}", dir.display(), row.row_id)));
                }
                (None, _) if required => {
                    return Err(MeasureError::Integrity(format!("{}: engine.json has no {key} to match frozen row {}", dir.display(), row.row_id)));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn flag_value<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter().position(|x| x == key).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn cache_raw_engine(dir: &Path, row: &Row) -> Result<Option<(Value, String)>, MeasureError> {
    let Ok(bytes) = std::fs::read(dir.join("moe_cache_raw.json")) else { return Ok(None) };
    if row.regime != Regime::MoeCache {
        return Ok(None);
    }
    let raw: Value = serde_json::from_slice(&bytes).map_err(|e| bad(dir, format!("moe_cache_raw.json: {e}")))?;
    if raw.get("schema").and_then(Value::as_str) != Some(CACHE_RAW_SCHEMA) {
        return Err(bad(dir, format!("moe_cache_raw.json is not {CACHE_RAW_SCHEMA}")));
    }
    let cmd: Vec<String> = raw.get("server_cmd").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect();
    let f = &row.flags;
    let want = [
        ("-m", Some(file_name_of(&row.gguf_file))),
        ("-ngl", Some(f.n_gpu_layers.to_string())),
        ("-c", Some(f.ctx.to_string())),
        ("--n-cpu-moe", f.n_cpu_moe.map(|x| x.to_string())),
        ("--moe-cache-mib", f.moe_cache_mib.map(|x| x.to_string())),
        ("--moe-cache-cpu-share", flag_value(&f.extra, "--moe-cache-cpu-share").map(str::to_string)),
    ];
    for (key, w) in want {
        let n = cmd.iter().filter(|x| *x == key).count();
        if n > 1 {
            return Err(MeasureError::Integrity(format!("{}: moe_cache_raw.json server_cmd gives {key} {n} times; frozen row {} expects it once", dir.display(), row.row_id)));
        }
        let have = flag_value(&cmd, key).map(|v| if key == "-m" { file_name_of(v) } else { v.to_string() });
        let same_share = key == "--moe-cache-cpu-share"
            && matches!((have.as_deref().map(str::parse::<f64>), w.as_deref().map(str::parse::<f64>)), (Some(Ok(a)), Some(Ok(b))) if a == b);
        if have != w && !same_share {
            return Err(MeasureError::Integrity(format!("{}: moe_cache_raw.json {key} is {have:?}, frozen row {} expects {w:?}", dir.display(), row.row_id)));
        }
    }
    let depth = depth_of(row);
    let prompt = raw.get("prompt_tokens").and_then(Value::as_i64).unwrap_or(-1);
    let n_gen = raw.get("n_predict").and_then(Value::as_i64).unwrap_or(-1);
    let runs: Vec<&Value> = raw.get("runs").and_then(Value::as_array).into_iter().flatten().map(|r| &r["timings"]).collect();
    if runs.iter().any(|t| t["prompt_n"].as_i64() != Some(prompt) || t["predicted_n"].as_i64() != Some(n_gen)) {
        return Err(bad(dir, "moe_cache_raw.json: a run's prompt_n or predicted_n differs from prompt_tokens or n_predict"));
    }
    let rates = |k: &str| runs.iter().map(|t| t[k].clone()).collect::<Vec<_>>();
    if runs.len() != BENCH_REPS as usize {
        let why = format!("server run count {} differs from the {BENCH_REPS} timed requests the wrapper sends", runs.len());
        return Ok(Some((json!([{"n_prompt": 512, "n_gen": 0, "refused": why}, {"n_prompt": 0, "n_gen": 128, "refused": why}]), canon::sha256_hex(&bytes))));
    }
    let pp = if depth == 0 && prompt == 512 {
        json!({"n_prompt": 512, "n_gen": 0, "samples_ts": rates("prompt_per_second")})
    } else {
        json!({"n_prompt": 512, "n_gen": 0, "refused": format!("pp512: the server prompt rate covers {prompt} tokens from depth 0, not 512 tokens at depth {depth}")})
    };
    let tg = if n_gen == 128 && prompt == depth + 512 {
        json!({"n_prompt": 0, "n_gen": 128, "samples_ts": rates("predicted_per_second")})
    } else {
        json!({"n_prompt": 0, "n_gen": 128, "refused": format!("tg128: server run has n_predict {n_gen} after {prompt} prompt tokens, expected 128 after {}", depth + 512)})
    };
    Ok(Some((json!([pp, tg]), canon::sha256_hex(&bytes))))
}

fn derive_failure(res: &Value, exit: i64, engine: &Option<Value>) -> Option<String> {
    if let Some(f) = res.get("failure").and_then(Value::as_str) {
        return Some(f.to_string());
    }
    for key in ["gate", "vram"] {
        if !res.get(key).is_some_and(Value::is_object) {
            return Some(format!("no {key} observation in result.json"));
        }
    }
    let tail = res.get("stderr_tail").and_then(Value::as_str).unwrap_or("").to_lowercase();
    if tail.contains("out of memory") || tail.contains("cudamalloc failed") {
        return Some("OOM".into());
    }
    if tail.contains("failed to load model") || tail.contains("unable to load model") {
        return Some("load error".into());
    }
    if exit != 0 {
        return Some(format!("generation error: exit {exit}"));
    }
    if engine.is_none() {
        return Some("no engine JSON".into());
    }
    None
}

pub enum JobOutcome {
    Measured(Vec<Measurement>),
    Unfinished,
    OtherFreeze,
    NoFreeze,
}

pub fn collect_job(m: &Manifest, freeze_sha: &str, dir: &Path) -> Result<JobOutcome, MeasureError> {
    let Some(res_text) = read_text(&dir.join("result.json")) else { return Ok(JobOutcome::Unfinished) };
    let res: Value = serde_json::from_str(&res_text).map_err(|e| bad(dir, format!("result.json: {e}")))?;
    let field = |k: &str| res.get(k).and_then(Value::as_str);
    let Some(freeze_id) = field("freeze_id") else { return Ok(JobOutcome::NoFreeze) };
    if freeze_id != m.freeze_id {
        return Ok(JobOutcome::OtherFreeze);
    }
    if let Some(s) = field("freeze_sha")
        && s != freeze_sha
    {
        return Err(MeasureError::Integrity(format!("{}: freeze_sha {s} differs from the manifest bytes", dir.display())));
    }
    let row_id = field("row_id").ok_or_else(|| bad(dir, "result.json has no row_id"))?;
    let row = m.rows.iter().find(|r| r.row_id == row_id).ok_or_else(|| bad(dir, format!("row {row_id} is not frozen")))?;
    let job_id = field("job_id").ok_or_else(|| bad(dir, "result.json has no job_id"))?;
    let start = field("start_utc").filter(|s| utc::parse(s).is_some()).ok_or_else(|| bad(dir, "start_utc missing or not YYYY-MM-DDTHH:MM:SSZ"))?;
    let end = field("end_utc").filter(|s| utc::parse(s).is_some()).ok_or_else(|| bad(dir, "end_utc missing or not YYYY-MM-DDTHH:MM:SSZ"))?;
    let exit = res.get("exit_code").and_then(Value::as_i64).ok_or_else(|| bad(dir, "result.json has no exit_code"))?;
    let engine_bytes = std::fs::read(dir.join("engine.json")).ok();
    if engine_bytes.is_none() && field("engine_sha256").is_some() {
        return Ok(JobOutcome::Unfinished);
    }
    let raw_sha = engine_bytes.as_ref().map(|b| canon::sha256_hex(b)).unwrap_or_else(|| "0".repeat(64));
    if let (Some(have), Some(_)) = (field("engine_sha256"), engine_bytes.as_ref())
        && have != raw_sha
    {
        return Err(MeasureError::Integrity(format!("{}: engine.json hashes to {raw_sha}, result.json says {have}", dir.display())));
    }
    let mut engine_json: Option<Value> = engine_bytes.as_ref().and_then(|b| serde_json::from_slice(b).ok());
    if let Some(e) = &engine_json {
        check_identity(dir, row, e)?;
    }
    let mut raw_sha = raw_sha;
    let mut raw_file = "engine.json";
    if let Some((v, sha)) = cache_raw_engine(dir, row)? {
        (engine_json, raw_sha, raw_file) = (Some(v), sha, "moe_cache_raw.json");
    }
    let failure = derive_failure(&res, exit, &engine_json);
    let raw_path = match (raw_file, field("raw_path")) {
        ("engine.json", Some(p)) => p.to_string(),
        _ => format!("{job_id}/{raw_file}"),
    };
    let command = field("command").map(str::to_string).unwrap_or_else(|| engine_argv(row, None).join(" "));
    let flags = MeasFlags {
        contaminated: is_contaminated(&res),
        spill: is_spill(&res),
        failed: false,
        cpu_quiet: res.get("cpu_quiet").and_then(Value::as_bool),
    };
    let gpu = gpu_state(dir, &res);
    let mut out = Vec::new();
    for metric in &row.metrics {
        let samples = match (&failure, &engine_json) {
            (Some(f), _) => Err(f.clone()),
            (None, Some(e)) => samples_for(e, *metric),
            (None, None) => Err("no engine JSON".to_string()),
        };
        let (value, iqr, reps, fail) = match &samples {
            Err(f) => (None, None, 0, Some(f.clone())),
            Ok(s) => {
                let q = |p| stats::quantile(s, p);
                (stats::median(s), q(0.25).zip(q(0.75)).map(|(a, b)| [a, b]), s.len() as u32, None)
            }
        };
        out.push(Measurement {
            schema: MEASUREMENT_SCHEMA.into(),
            row_id: row.row_id.clone(),
            metric: *metric,
            value_tok_s: value,
            samples_tok_s: if fail.is_some() { Vec::new() } else { samples.clone().unwrap_or_default() },
            iqr_tok_s: iqr,
            reps,
            warmup: 1,
            freeze_id: m.freeze_id.clone(),
            freeze_sha: freeze_sha.into(),
            job_id: job_id.into(),
            start_utc: start.into(),
            end_utc: end.into(),
            engine: row.engine.clone(),
            command: command.clone(),
            raw_path: raw_path.clone(),
            raw_sha256: raw_sha.clone(),
            gpu: gpu.clone(),
            flags: MeasFlags { failed: fail.is_some(), ..flags.clone() },
            failure: fail,
            sol_tok_s: None,
            sol_basis: None,
        });
    }
    Ok(JobOutcome::Measured(out))
}

pub struct CollectReport {
    pub lines: Vec<Measurement>,
    pub jobs: usize,
    pub unfinished: Vec<String>,
    pub other_freeze: usize,
    pub no_freeze: Vec<String>,
}

pub fn collect(m: &Manifest, freeze_sha: &str, results_dir: &Path) -> Result<CollectReport, MeasureError> {
    let rd = std::fs::read_dir(results_dir).map_err(|e| MeasureError::Io(format!("{}: {e}", results_dir.display())))?;
    let mut dirs: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    let mut rep = CollectReport { lines: Vec::new(), jobs: 0, unfinished: Vec::new(), other_freeze: 0, no_freeze: Vec::new() };
    let mut seen: std::collections::BTreeMap<String, (String, PathBuf)> = std::collections::BTreeMap::new();
    for d in dirs {
        match collect_job(m, freeze_sha, &d)? {
            JobOutcome::Measured(ms) => {
                let Some(job_id) = ms.first().map(|x| x.job_id.clone()) else { continue };
                let body = serde_json::to_string(&ms).map_err(|e| MeasureError::Invalid(format!("{}: {e}", d.display())))?;
                if let Some((prev, first)) = seen.get(&job_id) {
                    if *prev != body {
                        return Err(MeasureError::Integrity(format!("job {job_id} appears in {} and {} with different results", first.display(), d.display())));
                    }
                    continue;
                }
                seen.insert(job_id, (body, d.clone()));
                rep.jobs += 1;
                rep.lines.extend(ms);
            }
            JobOutcome::Unfinished => rep.unfinished.push(d.display().to_string()),
            JobOutcome::OtherFreeze => rep.other_freeze += 1,
            JobOutcome::NoFreeze => rep.no_freeze.push(d.display().to_string()),
        }
    }
    let order: std::collections::BTreeMap<&str, usize> = m.rows.iter().enumerate().map(|(i, r)| (r.row_id.as_str(), i)).collect();
    rep.lines.sort_by(|a, b| {
        (order[a.row_id.as_str()], &a.start_utc, &a.job_id, a.metric.as_str()).cmp(&(order[b.row_id.as_str()], &b.start_utc, &b.job_id, b.metric.as_str()))
    });
    Ok(rep)
}
