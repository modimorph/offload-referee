use crate::stats::round6;
use crate::types::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recommendation {
    pub schema: String,
    pub model: String,
    pub quant: String,
    pub ctx: i64,
    pub metric: Metric,
    pub n_candidates: usize,
    pub best_row_id: String,
    pub regime: Regime,
    pub flags: Flags,
    pub value_tok_s: f64,
    pub runner_up_row_id: Option<String>,
    pub runner_up_tok_s: Option<f64>,
    pub margin_pct: Option<f64>,
    pub separated: Option<bool>,
}

type Candidates<'a> = Vec<(&'a Row, &'a Measurement, f64)>;

pub fn usable(m: &Measurement) -> Option<f64> {
    if m.flags.failed || m.flags.contaminated || m.flags.spill {
        return None;
    }
    m.value_tok_s.filter(|v| v.is_finite() && *v > 0.0)
}

pub fn recommend(rows: &[Row], meas: &[Measurement]) -> Vec<Recommendation> {
    let by_id: BTreeMap<&str, &Row> = rows.iter().map(|r| (r.row_id.as_str(), r)).collect();
    let mut first: BTreeMap<(&str, Metric), &Measurement> = BTreeMap::new();
    for m in meas.iter().filter(|m| usable(m).is_some()) {
        let slot = first.entry((m.row_id.as_str(), m.metric)).or_insert(m);
        if crate::utc::parse(&m.start_utc) < crate::utc::parse(&slot.start_utc) {
            *slot = m;
        }
    }
    let mut groups: BTreeMap<(String, String, i64, Metric), Candidates> = BTreeMap::new();
    for m in first.into_values() {
        let (Some(r), Some(v)) = (by_id.get(m.row_id.as_str()), usable(m)) else { continue };
        groups
            .entry((r.model.clone(), r.quant.clone(), r.flags.ctx, m.metric))
            .or_default()
            .push((r, m, v));
    }
    groups
        .into_iter()
        .map(|((model, quant, ctx, metric), mut c)| {
            c.sort_by(|a, b| b.2.partial_cmp(&a.2).expect("finite").then_with(|| a.0.row_id.cmp(&b.0.row_id)));
            let (best_row, best_m, best_v) = c[0];
            let runner = c.get(1);
            let separated = runner.and_then(|(_, rm, _)| match (best_m.iqr_tok_s, rm.iqr_tok_s) {
                (Some(b), Some(r)) => Some(b[0] > r[1]),
                _ => None,
            });
            Recommendation {
                schema: RECOMMEND_SCHEMA.to_string(),
                model,
                quant,
                ctx,
                metric,
                n_candidates: c.len(),
                best_row_id: best_row.row_id.clone(),
                regime: best_row.regime,
                flags: best_row.flags.clone(),
                value_tok_s: best_v,
                runner_up_row_id: runner.map(|r| r.0.row_id.clone()),
                runner_up_tok_s: runner.map(|r| r.2),
                margin_pct: runner.map(|r| round6((best_v - r.2) / r.2 * 100.0)),
                separated,
            }
        })
        .collect()
}
