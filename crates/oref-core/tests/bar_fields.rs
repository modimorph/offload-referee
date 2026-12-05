use oref_core::types::Bar;

#[test]
fn bar_reads_row_statistic_and_spill_rule() {
    let raw = r#"{"statistic":"mdape","checks":[],"routes":{},"text":"t","row_statistic":"median of samples_ts","spill_rule":"strict"}"#;
    let bar: Bar = serde_json::from_str(raw).unwrap();
    assert_eq!(bar.row_statistic.as_deref(), Some("median of samples_ts"));
    assert_eq!(bar.spill_rule.as_deref(), Some("strict"));
    let back: Bar = serde_json::from_str(&serde_json::to_string(&bar).unwrap()).unwrap();
    assert_eq!(back, bar);
}

#[test]
fn bar_without_the_new_fields_serializes_as_before() {
    let raw = r#"{"statistic":"mdape","checks":[],"routes":{},"text":null}"#;
    let bar: Bar = serde_json::from_str(raw).unwrap();
    let out = serde_json::to_string(&bar).unwrap();
    assert!(!out.contains("row_statistic") && !out.contains("spill_rule"));
}

#[test]
fn bar_still_refuses_unknown_fields() {
    let raw = r#"{"statistic":"mdape","checks":[],"other":1}"#;
    assert!(serde_json::from_str::<Bar>(raw).is_err());
}
