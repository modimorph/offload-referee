use crate::stats::{ape_pct, round6, signed_err_pct};
use crate::types::*;
use crate::utc;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SettleError {
    Invalid(Vec<String>),
    Integrity(Vec<String>),
}

impl std::fmt::Display for SettleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, items) = match self {
            SettleError::Invalid(v) => ("invalid input", v),
            SettleError::Integrity(v) => ("integrity failure", v),
        };
        write!(f, "{kind}: {}", items.join("; "))
    }
}

pub fn validate_manifest(m: &Manifest) -> Vec<String> {
    let mut errs = Vec::new();
    if m.schema != MANIFEST_SCHEMA {
        errs.push(format!("manifest schema is {:?}, expected {MANIFEST_SCHEMA}", m.schema));
    }
    if m.freeze_id.trim().is_empty() {
        errs.push("manifest freeze_id is empty".into());
    }
    if utc::parse(&m.frozen_utc).is_none() {
        errs.push(format!("manifest frozen_utc {:?} is not YYYY-MM-DDTHH:MM:SS[.f]Z", m.frozen_utc));
    }
    let mut rows = BTreeMap::new();
    for r in &m.rows {
        if r.schema != ROW_SCHEMA {
            errs.push(format!("row {}: schema {:?}, expected {ROW_SCHEMA}", r.row_id, r.schema));
        }
        if r.metrics.is_empty() {
            errs.push(format!("row {}: no metrics", r.row_id));
        }
        match r.regime {
            Regime::StaticOffload if r.flags.n_cpu_moe.is_none() => {
                errs.push(format!("row {}: static_offload needs flags.n_cpu_moe", r.row_id))
            }
            Regime::MoeCache if r.flags.moe_cache_mib.is_none() => {
                errs.push(format!("row {}: moe_cache needs flags.moe_cache_mib", r.row_id))
            }
            _ => {}
        }
        if rows.insert(r.row_id.as_str(), r).is_some() {
            errs.push(format!("row {}: duplicate row_id", r.row_id));
        }
    }
    let mut seen = BTreeSet::new();
    for p in &m.predictions {
        if p.schema != PREDICTION_SCHEMA {
            errs.push(format!("prediction {}: schema {:?}, expected {PREDICTION_SCHEMA}", p.row_id, p.schema));
        }
        match rows.get(p.row_id.as_str()) {
            None => errs.push(format!("prediction for unknown row {}", p.row_id)),
            Some(r) if !r.metrics.contains(&p.metric) => errs.push(format!(
                "prediction {} {}: metric not in the row's metrics",
                p.row_id,
                p.metric.as_str()
            )),
            _ => {}
        }
        if !seen.insert((p.row_id.clone(), p.metric, p.predictor.clone())) {
            errs.push(format!(
                "prediction {} {} {}: duplicate",
                p.row_id,
                p.metric.as_str(),
                p.predictor.key()
            ));
        }
    }
    errs
}

pub struct Settled {
    pub results: Vec<SettledResult>,
    pub ignored_other_freeze: usize,
}

pub fn settle(m: &Manifest, manifest_sha: &str, meas: &[Measurement]) -> Result<Settled, SettleError> {
    let errs = validate_manifest(m);
    if !errs.is_empty() {
        return Err(SettleError::Invalid(errs));
    }
    let rows: BTreeMap<&str, &Row> = m.rows.iter().map(|r| (r.row_id.as_str(), r)).collect();
    let frozen = utc::parse(&m.frozen_utc).expect("validated");
    let mut invalid = Vec::new();
    let mut integrity = Vec::new();
    let mut ignored = 0;
    let mut by_key: BTreeMap<(String, Metric), Vec<&Measurement>> = BTreeMap::new();
    for x in meas {
        if x.freeze_id != m.freeze_id {
            ignored += 1;
            continue;
        }
        if x.schema != MEASUREMENT_SCHEMA {
            invalid.push(format!("measurement {}: schema {:?}", x.job_id, x.schema));
        }
        if x.freeze_sha != manifest_sha {
            integrity.push(format!(
                "measurement {}: freeze_sha {} differs from the manifest sha {}",
                x.job_id, x.freeze_sha, manifest_sha
            ));
        }
        if utc::parse(&x.start_utc).is_none() || utc::parse(&x.end_utc).is_none() {
            invalid.push(format!("measurement {}: start_utc or end_utc not in Z form", x.job_id));
        }
        match rows.get(x.row_id.as_str()) {
            None => invalid.push(format!("measurement {}: row {} is not in the freeze", x.job_id, x.row_id)),
            Some(r) if !r.metrics.contains(&x.metric) => invalid.push(format!(
                "measurement {}: metric {} is not frozen for row {}",
                x.job_id,
                x.metric.as_str(),
                x.row_id
            )),
            _ => {}
        }
        by_key.entry((x.row_id.clone(), x.metric)).or_default().push(x);
    }
    if !invalid.is_empty() {
        return Err(SettleError::Invalid(invalid));
    }
    if !integrity.is_empty() {
        return Err(SettleError::Integrity(integrity));
    }
    let mut results = Vec::with_capacity(m.predictions.len());
    for p in &m.predictions {
        let row = rows[p.row_id.as_str()];
        let cands = by_key.get(&(p.row_id.clone(), p.metric)).cloned().unwrap_or_default();
        let (chosen, reason) = choose(&cands, frozen);
        let measured = chosen.and_then(|c| c.value_tok_s);
        let mut reason = reason;
        if reason.is_none() {
            reason = match (p.label, p.value_tok_s) {
                (Label::Unsupported, _) => Some("no prediction: label unsupported".to_string()),
                (_, None) => Some("no prediction: value missing".to_string()),
                (_, Some(v)) if !(v.is_finite() && v > 0.0) => Some("no prediction: value not positive".to_string()),
                _ => None,
            };
        }
        let (ape, signed) = match (reason.is_none(), p.value_tok_s, measured) {
            (true, Some(pv), Some(mv)) => (ape_pct(pv, mv).map(round6), signed_err_pct(pv, mv).map(round6)),
            _ => (None, None),
        };
        results.push(SettledResult {
            schema: RESULT_SCHEMA.to_string(),
            freeze_id: m.freeze_id.clone(),
            row_id: p.row_id.clone(),
            metric: p.metric,
            regime: row.regime,
            split: row.split,
            family: row.family.clone(),
            predictor: p.predictor.clone(),
            label: p.label,
            excluded_from_headline: p.excluded_from_headline,
            predicted_tok_s: p.value_tok_s,
            measured_tok_s: measured,
            ape_pct: ape,
            signed_err_pct: signed,
            status: if reason.is_none() && ape.is_some() { Status::Scored } else { Status::Unscored },
            reason,
            job_id: chosen.map(|c| c.job_id.clone()),
        });
    }
    Ok(Settled { results, ignored_other_freeze: ignored })
}

fn choose<'a>(cands: &[&'a Measurement], frozen: (i64, u32)) -> (Option<&'a Measurement>, Option<String>) {
    if cands.is_empty() {
        return (None, Some("not measured".to_string()));
    }
    let mut sorted = cands.to_vec();
    sorted.sort_by_key(|c| utc::parse(&c.start_utc));
    if let Some(early) = sorted.iter().find(|c| utc::parse(&c.start_utc).expect("validated") < frozen) {
        return (Some(early), Some("measured before freeze".to_string()));
    }
    let ok: Vec<&&Measurement> = sorted
        .iter()
        .filter(|c| !c.flags.failed && c.value_tok_s.is_some())
        .collect();
    match ok.len() {
        0 => {
            let last = sorted.last().copied();
            let why = last
                .and_then(|c| c.failure.clone())
                .unwrap_or_else(|| "no value".to_string());
            (last, Some(format!("measurement failed: {why}")))
        }
        1 => {
            let c = *ok[0];
            let reason = if c.flags.contaminated {
                Some("contaminated".to_string())
            } else if c.flags.spill {
                Some("spill into shared GPU memory".to_string())
            } else if !c.value_tok_s.is_some_and(|v| v.is_finite() && v > 0.0) {
                Some("measured value not positive".to_string())
            } else {
                None
            };
            (Some(c), reason)
        }
        n => (Some(*ok[0]), Some(format!("duplicate measurement ({n} successful runs)"))),
    }
}
