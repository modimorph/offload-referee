use crate::types::*;
use std::fmt::Write;

fn pct(x: Option<f64>) -> String {
    x.map_or("n/a".to_string(), |v| format!("{v:.1}%"))
}

pub fn markdown(s: &Score, bar: &Bar) -> String {
    let mut o = String::new();
    let _ = writeln!(o, "# oref report: {}", s.freeze_id);
    let _ = writeln!(o);
    let _ = writeln!(
        o,
        "Results: {} total, {} scored, {} unscored. Statistic: {}.",
        s.n_results, s.n_scored, s.n_unscored, bar.statistic
    );
    let _ = writeln!(o);
    let _ = writeln!(o, "## Bar checks (frozen before measurement)");
    let _ = writeln!(o);
    let _ = writeln!(o, "| check | n | value | rule | holds |");
    let _ = writeln!(o, "|---|---|---|---|---|");
    for c in &s.checks {
        let holds = match (c.holds, &c.reason) {
            (Some(true), _) => "YES".to_string(),
            (Some(false), _) => "no".to_string(),
            (None, Some(r)) => format!("undecided ({r})"),
            (None, None) => "undecided".to_string(),
        };
        let _ = writeln!(
            o,
            "| {} | {} | {} | {} {:.1}% | {} |",
            c.id,
            c.n,
            pct(c.statistic_pct),
            c.op.as_str(),
            c.threshold_pct,
            holds
        );
    }
    if !bar.routes.is_empty() {
        let _ = writeln!(o);
        let _ = writeln!(o, "Routes (decided by you, not by this tool):");
        for (k, v) in &bar.routes {
            let _ = writeln!(o, "- {k}: {v}");
        }
    }
    let _ = writeln!(o);
    let _ = writeln!(o, "## Error by group");
    let _ = writeln!(o);
    let _ = writeln!(o, "| predictor | metric | regime | label | split | n | MdAPE | P90 APE | median signed |");
    let _ = writeln!(o, "|---|---|---|---|---|---|---|---|---|");
    for g in &s.groups {
        let _ = writeln!(
            o,
            "| {} | {} | {} | {} | {} | {} | {:.1}% | {:.1}% | {:+.1}% |",
            g.predictor,
            g.metric.as_str(),
            g.regime.as_str(),
            g.label.as_str(),
            g.split.as_str(),
            g.n,
            g.mdape_pct,
            g.p90_ape_pct,
            g.median_signed_pct
        );
    }
    if !s.unscored_reasons.is_empty() {
        let _ = writeln!(o);
        let _ = writeln!(o, "## Unscored");
        let _ = writeln!(o);
        for (k, v) in &s.unscored_reasons {
            let _ = writeln!(o, "- {k}: {v}");
        }
    }
    o
}
