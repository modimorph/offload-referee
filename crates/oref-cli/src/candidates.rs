use super::{
    Fail,
    predictors::{CardFile, Predictor},
};
use clap::ValueEnum;
use oref_core::{
    offload::{self, Geometry},
    types::*,
};
use serde::Serialize;
use std::{fmt::Write, path::Path, process::Command};

const CACHE: &str = "Cache-regime (moe_cache / --moe-cache-mib) predictions are NOT validated. The bundled predictors have no reliable cache term. Treat these rows as a rough ordering only and measure them.";
const CACHE_NO_REPLAY: &str = "Cache-regime predictions are NOT validated. This predictor's cache term needs a replayed routing trace and recommend has none, so this row uses a uniform hit-rate fallback and the CPU share has no effect.";
const MMAP: &str = "mmap off (-lm none) can speed up prompt processing when experts sit in RAM; decode is usually unchanged. Measure it on your host.";
const SYNTHETIC: &str = "SYNTHETIC INPUTS: this is the bundled fixture model, not a real GGUF. Its predicted speeds are not real and only show the output format.";
const FIXTURE_HEADER_SHA256: &str = "a5f7692fe56aef849db5a6e3b946c6e9988a719c9d12345fc25916c0ff55c237";
const ACCURACY: &str = "Accuracy is not validated for your hardware. The bundled coefficients were fitted on one RTX 4090 host. Freeze these predictions and measure them with oref measure to check them.";
const READER: &str = include_str!("../../../python/oref_py/gguf_geometry.py");

#[derive(Clone, Copy, ValueEnum)]
pub enum Format {
    Text,
    Json,
}

#[derive(Serialize)]
struct Rates {
    tg128: f64,
    pp512: f64,
}

#[derive(Serialize)]
struct Measurement {
    #[serde(flatten)]
    rates: Rates,
    source: String,
}

#[derive(Serialize)]
struct Candidate {
    rank: usize,
    regime: Regime,
    flags: Vec<String>,
    predicted: Rates,
    predicted_resident_bytes: f64,
    measured: Vec<Measurement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    evidence: Option<&'static str>,
}

#[derive(Serialize)]
pub struct Listing {
    schema: &'static str,
    model: String,
    header_sha256: String,
    predictor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    synthetic_inputs: Option<&'static str>,
    validated_accuracy: &'static str,
    cache_validation: &'static str,
    mmap_evidence: &'static str,
    candidates: Vec<Candidate>,
}

impl Listing {
    pub fn render(&self, format: Format) -> String {
        if matches!(format, Format::Json) {
            return serde_json::to_string_pretty(self).unwrap() + "\n";
        }
        let mut text = format!("{} · {} · depth 4096\n", self.model, self.predictor);
        if let Some(label) = self.synthetic_inputs {
            writeln!(text, "{label}").unwrap();
        }
        writeln!(text, "{}\n{}\n{}", self.validated_accuracy, CACHE, MMAP).unwrap();
        if self.candidates.is_empty() {
            text.push_str("No candidate fits the card's usable VRAM.\n");
        }
        for c in &self.candidates {
            writeln!(text, "{}. {}  {}  predicted tg128 {:.2}, pp512 {:.2} tok/s; predicted resident {:.0} MiB",
                c.rank, c.regime.as_str(), c.flags.join(" "), c.predicted.tg128, c.predicted.pp512, c.predicted_resident_bytes / 1048576.0).unwrap();
            for m in &c.measured {
                writeln!(
                    text,
                    "   measured tg128 {:.2}, pp512 {:.2} tok/s ({})",
                    m.rates.tg128, m.rates.pp512, m.source
                )
                .unwrap();
            }
            match c.evidence {
                Some(MMAP) => text.push_str("   measured mmap-off evidence above\n"),
                Some(validation) => writeln!(text, "   {validation}").unwrap(),
                None => {}
            }
        }
        text
    }
}

fn read_model(path: &Path) -> Result<Geometry, Fail> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| Fail::Invalid("expected a GGUF filename".into()))?;
    let python = if cfg!(windows) { "python" } else { "python3" };
    let out = Command::new(python)
        .args(["-c", READER, &format!("--model={name}"), "--out", "-", "--"])
        .arg(path)
        .output()
        .map_err(|e| Fail::Io(format!("starting {python} GGUF reader: {e}")))?;
    if !out.status.success() {
        let msg = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        return Err(if out.status.code() == Some(1) {
            Fail::Io(msg)
        } else {
            Fail::Invalid(msg)
        });
    }
    let g = serde_json::from_slice(&out.stdout).map_err(|e| Fail::Invalid(e.to_string()))?;
    offload::validate_geometry(&g).map_err(Fail::Invalid)?;
    Ok(g)
}

fn workload(g: &Geometry) -> Row {
    let mut extra = vec!["-d".into(), "4096".into()];
    if g.arch == "qwen4exp" {
        extra.extend(["-ot".into(), "per_layer_token_embd=CPU".into()]);
    }
    Row {
        schema: ROW_SCHEMA.into(),
        row_id: g.model.clone(),
        family: g.arch.clone(),
        provider: String::new(),
        model: g.model.clone(),
        hf_repo: None,
        gguf_file: g.model.clone(),
        gguf_sha256: None,
        file_bytes: 0,
        quant: String::new(),
        params_b: 0.0,
        active_params_b: None,
        is_moe: g.n_expert > 0,
        regime: Regime::Dense,
        engine: Engine {
            name: "llama.cpp".into(),
            version: "b12977".into(),
            commit: None,
        },
        flags: Flags {
            n_gpu_layers: 99.max(g.layers.len() as i64 + 1),
            n_cpu_moe: Some(0),
            moe_cache_mib: None,
            ctx: 4736,
            batch: Some(2048),
            ubatch: Some(512),
            flash_attn: Some(true),
            threads: Some(24),
            extra,
        },
        metrics: vec![Metric::Tg128, Metric::Pp512],
        split: Split::HeldOut,
        llmfit_name: None,
    }
}

fn argv(row: &Row) -> Vec<String> {
    let f = &row.flags;
    let mut args = vec![
        "-ngl".into(),
        f.n_gpu_layers.to_string(),
        "--n-cpu-moe".into(),
        f.n_cpu_moe.unwrap_or(0).to_string(),
    ];
    for (key, value) in [("-b", f.batch), ("-ub", f.ubatch), ("-t", f.threads)] {
        if let Some(v) = value {
            args.extend([key.into(), v.to_string()]);
        }
    }
    if let Some(mib) = f.moe_cache_mib {
        args.extend([
            "-fa".into(),
            "on".into(),
            "-c".into(),
            f.ctx.to_string(),
            "--moe-cache-mib".into(),
            mib.to_string(),
        ]);
        args.extend_from_slice(&f.extra[2..]);
    } else {
        args.extend(["-fa".into(), "1".into()]);
        args.extend_from_slice(&f.extra);
    }
    args
}

pub fn list(model: &Path, card: &CardFile, predictor: &Predictor) -> Result<Listing, Fail> {
    rank(&read_model(model)?, card, predictor)
}

fn rank(g: &Geometry, card: &CardFile, predictor: &Predictor) -> Result<Listing, Fail> {
    let base = workload(g);
    let digest = g
        .source_sha256
        .as_deref()
        .ok_or_else(|| Fail::Invalid("missing GGUF header digest".into()))?;
    let capacity = card.card.vram_capacity_bytes - card.card.vram_reserved_bytes;
    let mut candidates = Vec::new();
    let mut add = |row: Row, evidence| -> Result<(), Fail> {
        let e = predictor.evaluate(&row, g)?;
        let resident = e.features.breakdown.resident_bytes;
        let evidence = if predictor.falls_back(&e) { Some(CACHE_NO_REPLAY) } else { evidence };
        let (Some(tg128), Some(pp512)) = (e.tg128, e.pp512) else {
            return Ok(());
        };
        if resident <= capacity {
            let measured = card
                .observations
                .iter()
                .filter(|o| o.header_sha256 == digest && o.flags == row.flags)
                .map(|o| Measurement {
                    rates: Rates {
                        tg128: o.tg128,
                        pp512: o.pp512,
                    },
                    source: o.source.clone(),
                })
                .collect();
            candidates.push(Candidate {
                rank: 0,
                regime: row.regime,
                flags: argv(&row),
                predicted: Rates { tg128, pp512 },
                predicted_resident_bytes: resident,
                measured,
                evidence,
            });
        }
        Ok(())
    };
    let max_k = if base.is_moe {
        g.layers.len() as i64
    } else {
        0
    };
    for k in 0..=max_k {
        let mut row = base.clone();
        row.flags.n_cpu_moe = Some(k);
        if k > 0 {
            row.regime = Regime::StaticOffload;
        }
        add(row.clone(), None)?;
        row.flags.extra.extend(["-lm".into(), "none".into()]);
        add(row, Some(MMAP))?;
    }
    if base.is_moe {
        for size in [1024, 4096, 8192] {
            for share in ["0.00", "0.50"] {
                let mut row = base.clone();
                row.regime = Regime::MoeCache;
                row.flags.n_cpu_moe = Some(max_k);
                row.flags.moe_cache_mib = Some(size);
                row.flags
                    .extra
                    .extend(["--moe-cache-cpu-share".into(), share.into()]);
                add(row, Some(CACHE))?;
            }
        }
    }
    candidates.sort_by(|a, b| {
        (a.regime == Regime::MoeCache)
            .cmp(&(b.regime == Regime::MoeCache))
            .then_with(|| b.predicted.tg128.total_cmp(&a.predicted.tg128))
    });
    for (i, c) in candidates.iter_mut().enumerate() {
        c.rank = i + 1;
    }
    Ok(Listing {
        schema: "oref.candidates/v1",
        model: g.model.clone(),
        header_sha256: digest.into(),
        predictor: predictor.entry.key.into(),
        synthetic_inputs: (digest == FIXTURE_HEADER_SHA256).then_some(SYNTHETIC),
        validated_accuracy: ACCURACY,
        cache_validation: CACHE,
        mmap_evidence: MMAP,
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predictors;

    #[test]
    fn emulated_budget_reproduces_the_v1_picks() {
        let geometry: Geometry =
            serde_json::from_str(include_str!("../../../data/geometry/gpt-oss-20b.json")).unwrap();
        for (mib, k) in [(8192, "11"), (12288, "1")] {
            let mut card = predictors::card(None).unwrap();
            card.card.vram_capacity_bytes = f64::from(mib) * 1048576.0;
            let backend = Predictor::load(
                predictors::REGISTRY,
                predictors::DEFAULT,
                None,
                Some(&card.card),
            )
            .unwrap();
            let listing = rank(&geometry, &card, &backend).unwrap();
            assert!(listing.synthetic_inputs.is_none());
            assert!(listing.render(Format::Text).contains("Accuracy is not validated"));
            let top = &listing.candidates[0];
            assert!(top.flags.windows(2).any(|w| w == ["--n-cpu-moe", k]));
            assert!(top.measured.is_empty());
            let mmap = &listing.candidates[1];
            assert_eq!(mmap.evidence, Some(MMAP));
            assert_eq!(mmap.predicted.tg128, top.predicted.tg128);
            let cache = listing
                .candidates
                .iter()
                .filter(|c| c.regime == Regime::MoeCache)
                .collect::<Vec<_>>();
            assert!(cache.len() >= 2);
            assert!(cache.iter().all(|c| c.evidence == Some(CACHE)));
        }
    }

    #[test]
    fn a_replay_predictor_labels_its_uniform_cache_fallback() {
        let geometry: Geometry =
            serde_json::from_str(include_str!("../../../data/geometry/gpt-oss-20b.json")).unwrap();
        let card = predictors::card(None).unwrap();
        let backend = Predictor::load(predictors::REGISTRY, "offload_budget@2", None, Some(&card.card)).unwrap();
        let listing = rank(&geometry, &card, &backend).unwrap();
        let (cache, other): (Vec<_>, Vec<_>) = listing.candidates.iter().partition(|c| c.regime == Regime::MoeCache);
        assert!(!cache.is_empty());
        assert!(cache.iter().all(|c| c.evidence == Some(CACHE_NO_REPLAY)));
        assert!(other.iter().all(|c| c.evidence != Some(CACHE_NO_REPLAY)));
        assert_eq!(listing.cache_validation, CACHE);
    }
}
