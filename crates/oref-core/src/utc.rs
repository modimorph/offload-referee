pub fn parse(s: &str) -> Option<(i64, u32)> {
    let b = s.as_bytes();
    if b.len() < 20 || *b.last()? != b'Z' {
        return None;
    }
    let num = |r: std::ops::Range<usize>| -> Option<i64> {
        let t = s.get(r)?;
        if t.bytes().all(|c| c.is_ascii_digit()) { t.parse().ok() } else { None }
    };
    if b[4] != b'-' || b[7] != b'-' || b[10] != b'T' || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let (y, mo, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let (h, mi, se) = (num(11..13)?, num(14..16)?, num(17..19)?);
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || se > 60 {
        return None;
    }
    let tail = &s[19..s.len() - 1];
    let nanos = if tail.is_empty() {
        0
    } else {
        let frac = tail.strip_prefix('.')?;
        if frac.is_empty() || frac.len() > 9 || !frac.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let padded = format!("{frac:0<9}");
        padded.parse::<u32>().ok()?
    };
    let days = days_from_civil(y, mo, d);
    Some((days * 86_400 + h * 3600 + mi * 60 + se, nanos))
}

pub fn format_secs(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

pub fn now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    format_secs(secs)
}

pub fn compact(utc: &str) -> String {
    utc.chars().filter(|c| c.is_ascii_digit() || *c == 'T' || *c == 'Z').collect()
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn parses_and_orders() {
        assert_eq!(parse("1970-01-01T00:00:00Z"), Some((0, 0)));
        assert_eq!(parse("2026-12-05T11:30:00Z"), Some((1_796_470_200, 0)));
        assert_eq!(parse("2026-12-05T11:30:00.5Z"), Some((1_796_470_200, 500_000_000)));
        assert!(parse("2026-12-05T11:30:00.25Z") < parse("2026-12-05T11:30:01Z"));
        assert_eq!(parse("2026-12-05T11:30:00+03:00"), None);
        assert_eq!(parse("2026-12-05 11:30:00Z"), None);
        assert_eq!(parse("2026-13-05T11:30:00Z"), None);
    }

    #[test]
    fn formats_round_trip() {
        assert_eq!(super::format_secs(0), "1970-01-01T00:00:00Z");
        assert_eq!(super::format_secs(1_796_470_200), "2026-12-05T11:30:00Z");
        assert_eq!(super::format_secs(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(parse(&super::now()).map(|p| p.1), Some(0));
        assert_eq!(super::compact("2026-12-05T11:30:00Z"), "20261205T113000Z");
    }
}
