use crate::stats::{median, quantile, round6};
use crate::types::*;
use std::collections::BTreeMap;

pub fn in_headline(r: &SettledResult) -> bool {
    !r.excluded_from_headline && !r.label.is_measured()
}

pub fn score(freeze_id: &str, bar: &Bar, results: &[SettledResult]) -> Score {
    let scored: Vec<&SettledResult> = results.iter().filter(|r| r.status == Status::Scored).collect();
    let mut reasons = BTreeMap::new();
    for r in results.iter().filter(|r| r.status == Status::Unscored) {
        let key = r.reason.clone().unwrap_or_else(|| "unscored".into());
        let key = key.split(':').next().unwrap_or("").trim().to_string();
        *reasons.entry(key).or_insert(0) += 1;
    }
    let mut buckets: BTreeMap<(String, Metric, Regime, Label, Split), Vec<&SettledResult>> = BTreeMap::new();
    for r in &scored {
        buckets
            .entry((r.predictor.key(), r.metric, r.regime, r.label, r.split))
            .or_default()
            .push(r);
    }
    let groups = buckets
        .into_iter()
        .map(|((predictor, metric, regime, label, split), rs)| {
            let ape: Vec<f64> = rs.iter().filter_map(|r| r.ape_pct).collect();
            let signed: Vec<f64> = rs.iter().filter_map(|r| r.signed_err_pct).collect();
            Group {
                predictor,
                metric,
                regime,
                label,
                split,
                n: ape.len(),
                mdape_pct: round6(median(&ape).unwrap_or(f64::NAN)),
                p90_ape_pct: round6(quantile(&ape, 0.9).unwrap_or(f64::NAN)),
                median_signed_pct: round6(median(&signed).unwrap_or(f64::NAN)),
            }
        })
        .collect();
    let checks = bar.checks.iter().map(|c| check(bar, c, &scored)).collect();
    Score {
        schema: SCORE_SCHEMA.to_string(),
        freeze_id: freeze_id.to_string(),
        n_results: results.len(),
        n_scored: scored.len(),
        n_unscored: results.len() - scored.len(),
        unscored_reasons: reasons,
        groups,
        checks,
    }
}

fn check(bar: &Bar, c: &BarCheck, scored: &[&SettledResult]) -> CheckOutcome {
    let ape: Vec<f64> = scored
        .iter()
        .filter(|r| r.predictor.mode == c.predictor_mode)
        .filter(|r| c.predictor_version.as_ref().is_none_or(|v| &r.predictor.version == v))
        .filter(|r| r.metric == c.metric && c.regimes.contains(&r.regime) && r.split == c.split)
        .filter(|r| !c.headline_only || in_headline(r))
        .filter_map(|r| r.ape_pct)
        .collect();
    let n = ape.len();
    let base = CheckOutcome {
        id: c.id.clone(),
        n,
        statistic_pct: None,
        op: c.op,
        threshold_pct: c.threshold_pct,
        holds: None,
        reason: None,
    };
    if bar.statistic != "mdape" {
        return CheckOutcome { reason: Some(format!("unknown statistic {:?}", bar.statistic)), ..base };
    }
    if n == 0 || n < c.min_n.unwrap_or(1) {
        return CheckOutcome { reason: Some(format!("n={n} below min_n={}", c.min_n.unwrap_or(1))), ..base };
    }
    let stat = round6(median(&ape).expect("non-empty"));
    CheckOutcome { statistic_pct: Some(stat), holds: Some(c.op.holds(stat, c.threshold_pct)), ..base }
}
