mod candidates;
mod doctor;
mod predictors;

use clap::{Parser, Subcommand, ValueEnum};
use oref_core::types::*;
use oref_core::{io, measure, offload, recommend, report, score, settle};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const EXIT_IO: u8 = 1;
const EXIT_INVALID: u8 = 4;
const EXIT_INTEGRITY: u8 = 5;

#[derive(Parser)]
#[command(name = "oref", version, about = "Referee for llama.cpp MoE expert-offload speed predictions")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum Model {
    Llmfit,
    #[value(name = "offload_budget")]
    OffloadBudget,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Md,
    Json,
}

#[derive(Subcommand)]
enum Cmd {
    #[command(about = "Check the measurement host without running a benchmark")]
    Doctor(doctor::Options),
    #[command(about = "Predict tok/s for each row with llmfit output or a registered predictor")]
    Predict {
        #[arg(long, conflicts_with_all = ["model", "llmfit_json", "version"])]
        predictor: Option<String>,
        #[arg(long, requires = "predictor")]
        cache_replay: Option<PathBuf>,
        #[arg(long, requires = "predictor")]
        card: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "llmfit")]
        model: Model,
        #[arg(long, required_unless_present_any = ["geometry", "predictor"])]
        llmfit_json: Option<PathBuf>,
        #[arg(long)]
        rows: PathBuf,
        #[arg(long, required_unless_present_any = ["geometry", "predictor"])]
        version: Option<String>,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long)]
        geometry: Option<PathBuf>,
        #[arg(long)]
        params: Option<PathBuf>,
        #[arg(long)]
        features_out: Option<PathBuf>,
        #[arg(long)]
        command: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    #[command(about = "Validate a manifest and write or check its sha256 sidecar")]
    Freeze {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        check: bool,
    },
    #[command(about = "Write benchmark job files and collect their results")]
    Measure {
        #[command(subcommand)]
        step: MeasureStep,
    },
    #[command(about = "Match measurements to frozen predictions and score each one")]
    Settle {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        measurements: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    #[command(about = "Summarise errors by group and evaluate the frozen bar")]
    Report {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long, conflicts_with = "measurements", required_unless_present = "measurements")]
        results: Option<PathBuf>,
        #[arg(long)]
        measurements: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "md")]
        format: Format,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    #[command(about = "Rank flag sets for a GGUF, or pick the fastest measured rows")]
    Recommend {
        #[arg(long, required_unless_present = "model", conflicts_with = "model")]
        manifest: Option<PathBuf>,
        #[arg(long, required_unless_present = "model", requires = "manifest")]
        measurements: Option<PathBuf>,
        #[arg(long, requires = "card")]
        model: Option<PathBuf>,
        #[arg(long, requires = "model")]
        card: Option<PathBuf>,
        #[arg(long, requires = "model")]
        predictor: Option<String>,
        #[arg(long, value_enum, requires = "model")]
        format: Option<candidates::Format>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum MeasureStep {
    #[command(about = "Write one job file per frozen row into a queue directory")]
    Plan {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        queue_dir: PathBuf,
        #[arg(long)]
        owner: String,
        #[arg(long, value_delimiter = ',')]
        rows: Vec<String>,
        #[arg(long)]
        binary: Option<String>,
        #[arg(long)]
        server_binary: Option<String>,
        #[arg(long, default_value = measure::DEFAULT_WRAPPER_PYTHON)]
        wrapper_python: String,
        #[arg(long, default_value = measure::DEFAULT_WRAPPER)]
        wrapper: String,
        #[arg(long, default_value_t = measure::DEFAULT_TIMEOUT_S)]
        timeout_s: u64,
        #[arg(long)]
        results_root: Option<String>,
    },
    #[command(about = "Read finished job result directories into measurements")]
    Collect {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        results_dir: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Debug)]
enum Fail {
    Io(String),
    Invalid(String),
    Integrity(String),
}

impl Fail {
    fn code(&self) -> u8 {
        match self {
            Fail::Io(_) => EXIT_IO,
            Fail::Invalid(_) => EXIT_INVALID,
            Fail::Integrity(_) => EXIT_INTEGRITY,
        }
    }

    fn msg(&self) -> &str {
        match self {
            Fail::Io(m) | Fail::Invalid(m) | Fail::Integrity(m) => m,
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli.cmd, predictors::REGISTRY) {
        Ok(()) => ExitCode::SUCCESS,
        Err(f) => {
            eprintln!("oref: {}", f.msg());
            ExitCode::from(f.code())
        }
    }
}

fn emit(text: &str, out: Option<&Path>) -> Result<(), Fail> {
    match out {
        Some(p) => std::fs::write(p, text).map_err(|e| Fail::Io(format!("{}: {e}", p.display()))),
        None => {
            print!("{text}");
            Ok(())
        }
    }
}

fn measure_fail(e: measure::MeasureError) -> Fail {
    match e {
        measure::MeasureError::Io(m) => Fail::Io(m),
        measure::MeasureError::Invalid(m) => Fail::Invalid(m),
        measure::MeasureError::Integrity(m) => Fail::Integrity(m),
    }
}

fn require_frozen_sidecar(path: &Path, sha: &str) -> Result<(), Fail> {
    let side = PathBuf::from(format!("{}.sha256", path.display()));
    let have = std::fs::read_to_string(&side).map_err(|_| Fail::Invalid(format!("freeze --check fails: {} is missing", side.display())))?;
    if have.split_whitespace().next() == Some(sha) {
        Ok(())
    } else {
        Err(Fail::Invalid(format!("freeze --check fails: {} does not match the manifest bytes", side.display())))
    }
}

fn manifest(p: &Path) -> Result<(Manifest, String), Fail> {
    let (m, sha) = io::read_manifest(p).map_err(Fail::Invalid)?;
    let errs = settle::validate_manifest(&m);
    if errs.is_empty() { Ok((m, sha)) } else { Err(Fail::Invalid(errs.join("; "))) }
}

fn settled(m: &Manifest, sha: &str, meas_path: &Path) -> Result<(Vec<Measurement>, settle::Settled), Fail> {
    let meas: Vec<Measurement> = io::read_jsonl(meas_path).map_err(Fail::Invalid)?;
    let s = settle::settle(m, sha, &meas).map_err(|e| match e {
        settle::SettleError::Invalid(v) => Fail::Invalid(v.join("; ")),
        settle::SettleError::Integrity(v) => Fail::Integrity(v.join("; ")),
    })?;
    Ok((meas, s))
}

fn run(cmd: Cmd, registry: &[predictors::Entry]) -> Result<(), Fail> {
    match cmd {
        Cmd::Doctor(options) => doctor::run(options),
        Cmd::Predict { predictor, cache_replay, card, model, llmfit_json, rows, version, mode, geometry, params, features_out, command, out } => {
            let text = std::fs::read_to_string(&rows).map_err(|e| Fail::Io(format!("{}: {e}", rows.display())))?;
            let rows: Vec<Row> = io::parse_jsonl(&text, &rows.display().to_string()).map_err(Fail::Invalid)?;
            if predictor.is_some() || matches!(model, Model::OffloadBudget) {
                let card = if predictor.is_some() { Some(predictors::card(card.as_deref())?) } else { None };
                let replays = match cache_replay {
                    Some(p) => io::read_jsonl::<offload::CacheReplay>(&p).map_err(Fail::Invalid)?,
                    None => Vec::new(),
                };
                let backend = predictors::Predictor::load(registry, predictor.as_deref().unwrap_or(predictors::DEFAULT), params.as_deref(), card.as_ref().map(|c| &c.card))?
                    .with_cache(replays, mode.as_deref())?;
                let gdir = geometry.as_deref().unwrap_or(Path::new("data/geometry"));
                let (preds, feats) = predict_offload(&rows, gdir, &backend, mode.as_deref(), &command)?;
                if let Some(fp) = features_out {
                    emit(&io::to_jsonl(&feats), Some(&fp))?;
                }
                return emit(&io::to_jsonl(&preds), out.as_deref());
            }
            match (llmfit_json, version) {
                (Some(lj), Some(version)) => {
                    let raw = std::fs::read(&lj).map_err(|e| Fail::Io(format!("{}: {e}", lj.display())))?;
                    let doc: Value = serde_json::from_slice(&raw).map_err(|e| Fail::Invalid(format!("llmfit json: {e}")))?;
                    let mode = mode.unwrap_or_else(|| "as_shipped".into());
                    let preds = predict(&doc, &oref_core::canon::sha256_hex(&raw), &rows, &version, &mode, &command)?;
                    emit(&io::to_jsonl(&preds), out.as_deref())
                }
                _ => Err(Fail::Invalid("predict: missing inputs for this --model".into())),
            }
        }
        Cmd::Freeze { manifest: path, check } => {
            let (m, sha) = manifest(&path)?;
            let side = PathBuf::from(format!("{}.sha256", path.display()));
            let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            let line = format!("{sha}  {name}\n");
            if check {
                let have = std::fs::read_to_string(&side).map_err(|e| Fail::Io(format!("{}: {e}", side.display())))?;
                if have.split_whitespace().next() != Some(sha.as_str()) {
                    return Err(Fail::Integrity(format!("{} says {:?}, file hashes to {sha}", side.display(), have.trim())));
                }
            } else {
                std::fs::write(&side, &line).map_err(|e| Fail::Io(format!("{}: {e}", side.display())))?;
            }
            let summary = json!({"freeze_id": m.freeze_id, "frozen_utc": m.frozen_utc, "sha256": sha,
                "rows": m.rows.len(), "predictions": m.predictions.len(), "checks": m.bar.checks.len(), "verified": check});
            emit(&format!("{}\n", oref_core::canon::to_string(&summary)), None)
        }
        Cmd::Measure { step } => match step {
            MeasureStep::Plan { manifest: path, queue_dir, owner, rows, binary, server_binary, wrapper_python, wrapper, timeout_s, results_root } => {
                let (m, sha) = manifest(&path)?;
                require_frozen_sidecar(&path, &sha)?;
                let now = oref_core::utc::now();
                let opt = measure::PlanOptions {
                    owner: &owner,
                    rows: &rows,
                    binary: binary.as_deref(),
                    server_binary: server_binary.as_deref(),
                    wrapper_python: &wrapper_python,
                    wrapper: &wrapper,
                    timeout_s,
                    results_root: results_root.as_deref(),
                    now_utc: &now,
                };
                let r = measure::plan(&m, &sha, &queue_dir, &opt).map_err(measure_fail)?;
                for w in &r.written {
                    println!("{w}");
                }
                for s in &r.skipped {
                    println!("skipped (job exists): {s}");
                }
                eprintln!("planned {} jobs: {} written, {} skipped", r.written.len() + r.skipped.len(), r.written.len(), r.skipped.len());
                Ok(())
            }
            MeasureStep::Collect { manifest: path, results_dir, out } => {
                let (m, sha) = manifest(&path)?;
                let lock_path = PathBuf::from(format!("{}.lock", out.display()));
                let lock = std::fs::File::create(&lock_path).map_err(|e| Fail::Io(format!("{}: {e}", lock_path.display())))?;
                lock.lock().map_err(|e| Fail::Io(format!("{}: {e}", lock_path.display())))?;
                let r = measure::collect(&m, &sha, &results_dir).map_err(measure_fail)?;
                for d in &r.no_freeze {
                    eprintln!("skipped (result.json has no freeze_id, not an oref job): {d}");
                }
                let tmp = PathBuf::from(format!("{}.tmp-{}", out.display(), std::process::id()));
                emit(&io::to_jsonl(&r.lines), Some(&tmp))?;
                std::fs::rename(&tmp, &out).map_err(|e| Fail::Io(format!("{}: {e}", out.display())))?;
                eprintln!(
                    "collected {} measurements from {} jobs; {} unfinished, {} results of other freezes ignored, {} without freeze_id skipped",
                    r.lines.len(),
                    r.jobs,
                    r.unfinished.len(),
                    r.other_freeze,
                    r.no_freeze.len()
                );
                Ok(())
            }
        },
        Cmd::Settle { manifest: path, measurements, out } => {
            let (m, sha) = manifest(&path)?;
            let (_, s) = settled(&m, &sha, &measurements)?;
            eprintln!(
                "settled {} predictions: {} scored, {} unscored; {} measurements of other freezes ignored",
                s.results.len(),
                s.results.iter().filter(|r| r.status == Status::Scored).count(),
                s.results.iter().filter(|r| r.status == Status::Unscored).count(),
                s.ignored_other_freeze
            );
            emit(&io::to_jsonl(&s.results), out.as_deref())
        }
        Cmd::Report { manifest: path, results, measurements, format, out } => {
            let (m, sha) = manifest(&path)?;
            let rs: Vec<SettledResult> = match (results, measurements) {
                (Some(r), _) => io::read_jsonl(&r).map_err(Fail::Invalid)?,
                (None, Some(mp)) => settled(&m, &sha, &mp)?.1.results,
                (None, None) => return Err(Fail::Invalid("give --results or --measurements".into())),
            };
            if let Some(bad) = rs.iter().find(|r| r.freeze_id != m.freeze_id) {
                return Err(Fail::Invalid(format!("result {} belongs to freeze {}", bad.row_id, bad.freeze_id)));
            }
            let s = score::score(&m.freeze_id, &m.bar, &rs);
            let text = match format {
                Format::Md => report::markdown(&s, &m.bar),
                Format::Json => {
                    let v = serde_json::to_value(&s).map_err(|e| Fail::Io(e.to_string()))?;
                    format!("{}\n", oref_core::canon::to_string(&v))
                }
            };
            emit(&text, out.as_deref())
        }
        Cmd::Recommend { manifest: path, measurements, model, card, predictor, format, out } => {
            if let Some(model) = model {
                let card = predictors::card(card.as_deref())?;
                let backend = predictors::Predictor::load(registry, predictor.as_deref().unwrap_or(predictors::DEFAULT), None, Some(&card.card))?;
                let listing = candidates::list(&model, &card, &backend)?;
                return emit(&listing.render(format.unwrap_or(candidates::Format::Text)), out.as_deref());
            }
            let path = path.ok_or_else(|| Fail::Invalid("missing manifest".into()))?;
            let measurements = measurements.ok_or_else(|| Fail::Invalid("missing measurements".into()))?;
            let (m, _) = manifest(&path)?;
            let meas: Vec<Measurement> = io::read_jsonl(&measurements).map_err(Fail::Invalid)?;
            let mine: Vec<Measurement> = meas.into_iter().filter(|x| x.freeze_id == m.freeze_id).collect();
            let recs = recommend::recommend(&m.rows, &mine);
            emit(&io::to_jsonl(&recs), out.as_deref())
        }
    }
}

fn read_json<T: serde::de::DeserializeOwned>(p: &Path) -> Result<(T, Vec<u8>), Fail> {
    let raw = std::fs::read(p).map_err(|e| Fail::Io(format!("{}: {e}", p.display())))?;
    let v = serde_json::from_slice(&raw).map_err(|e| Fail::Invalid(format!("{}: {e}", p.display())))?;
    Ok((v, raw))
}

fn read_geometries(dir: &Path) -> Result<std::collections::BTreeMap<String, offload::Geometry>, Fail> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| Fail::Io(format!("{}: {e}", dir.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    let mut gs = Vec::new();
    for p in &paths {
        gs.push(read_json::<offload::Geometry>(p)?.0);
    }
    offload::geometry_index(gs).map_err(Fail::Invalid)
}

fn predict_offload(
    rows: &[Row],
    gdir: &Path,
    backend: &predictors::Predictor,
    mode: Option<&str>,
    command: &str,
) -> Result<(Vec<Prediction>, Vec<offload::Features>), Fail> {
    let geoms = read_geometries(gdir)?;
    let predictor = PredictorId { name: backend.entry.key.split('@').next().unwrap().into(), version: backend.params.version.clone(), mode: mode.unwrap_or("roofline").into() };
    let (mut preds, mut feats) = (Vec::new(), Vec::new());
    for r in rows {
        let f = match geoms.get(&r.model) {
            Some(g) => Some(backend.evaluate(r, g)?),
            None => None,
        };
        for metric in &r.metrics {
            let value = f.as_ref().and_then(|f| match metric { Metric::Tg128 => f.tg128, Metric::Pp512 => f.pp512 });
            let label = if value.is_some() { Label::Estimated } else { Label::Unsupported };
            preds.push(Prediction {
                schema: PREDICTION_SCHEMA.into(),
                row_id: r.row_id.clone(),
                metric: *metric,
                predictor: predictor.clone(),
                value_tok_s: value,
                label,
                excluded_from_headline: false,
                command: command.into(),
                raw_sha256: Some(backend.sha.clone()),
                assumed_quant: Some(r.quant.clone()),
                note: match &f {
                    None => Some(format!("no geometry for model {}", r.model)),
                    Some(e) if backend.falls_back(e) => Some(predictors::NO_REPLAY.into()),
                    Some(_) => None,
                },
            });
        }
        feats.extend(f.map(|x| x.features));
    }
    Ok((preds, feats))
}

fn label_of(code: Option<&str>) -> Result<Label, Fail> {
    Ok(match code {
        Some("measured_local") => Label::MeasuredLocal,
        Some("measured_community") => Label::MeasuredCommunity,
        Some("calibrated") => Label::Calibrated,
        Some("estimated") => Label::Estimated,
        Some("unsupported") | None => Label::Unsupported,
        Some(other) => return Err(Fail::Invalid(format!("unknown llmfit estimate_confidence {other:?}"))),
    })
}

fn predict(doc: &Value, raw_sha: &str, rows: &[Row], version: &str, mode: &str, command: &str) -> Result<Vec<Prediction>, Fail> {
    let models = doc
        .get("models")
        .and_then(Value::as_array)
        .ok_or_else(|| Fail::Invalid("llmfit json has no models array".into()))?;
    let predictor = PredictorId { name: "llmfit".into(), version: version.into(), mode: mode.into() };
    let mut out = Vec::new();
    for r in rows {
        let fit = r
            .llmfit_name
            .as_deref()
            .and_then(|n| models.iter().find(|f| f.get("name").and_then(Value::as_str) == Some(n)));
        for metric in &r.metrics {
            let (value, label, note, quant) = match fit {
                None => (None, Label::Unsupported, Some("row not in llmfit output".to_string()), None),
                Some(f) => {
                    let key = match metric {
                        Metric::Tg128 => "estimated_tps",
                        Metric::Pp512 => "prefill_tps",
                    };
                    let v = f.get(key).and_then(Value::as_f64).filter(|v| *v > 0.0);
                    let label = label_of(f.get("estimate_confidence").and_then(Value::as_str))?;
                    let note = f.get("measured_tps").filter(|x| !x.is_null()).map(|x| format!("llmfit measured_tps={x}"));
                    let quant = f.get("best_quant").and_then(Value::as_str).map(str::to_string);
                    (v, label, note, quant)
                }
            };
            out.push(Prediction {
                schema: PREDICTION_SCHEMA.into(),
                row_id: r.row_id.clone(),
                metric: *metric,
                predictor: predictor.clone(),
                value_tok_s: value,
                label,
                excluded_from_headline: label.is_measured(),
                command: command.into(),
                raw_sha256: Some(raw_sha.into()),
                assumed_quant: quant,
                note,
            });
        }
    }
    Ok(out)
}
