pub fn quantile(values: &[f64], p: f64) -> Option<f64> {
    if values.is_empty() || !(0.0..=1.0).contains(&p) || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite values"));
    let h = (v.len() - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    Some(v[lo] + (h - lo as f64) * (v[hi] - v[lo]))
}

pub fn median(values: &[f64]) -> Option<f64> {
    quantile(values, 0.5)
}

pub fn signed_err_pct(predicted: f64, measured: f64) -> Option<f64> {
    if !(predicted.is_finite() && measured.is_finite()) || measured <= 0.0 {
        return None;
    }
    Some((predicted - measured) / measured * 100.0)
}

pub fn ape_pct(predicted: f64, measured: f64) -> Option<f64> {
    signed_err_pct(predicted, measured).map(f64::abs)
}

pub fn round6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_type7_matches_numpy_default() {
        let v = [1.0, 2.0, 3.0, 4.0, 10.0];
        assert_eq!(median(&v), Some(3.0));
        assert!((quantile(&v, 0.9).unwrap() - 7.6).abs() < 1e-12);
        assert_eq!(median(&[4.0, 1.0]), Some(2.5));
        assert_eq!(median(&[]), None);
        assert_eq!(quantile(&[1.0, f64::NAN], 0.5), None);
    }

    #[test]
    fn percentage_errors() {
        assert_eq!(ape_pct(30.0, 20.0), Some(50.0));
        assert_eq!(signed_err_pct(10.0, 20.0), Some(-50.0));
        assert_eq!(ape_pct(1.0, 0.0), None);
    }
}
