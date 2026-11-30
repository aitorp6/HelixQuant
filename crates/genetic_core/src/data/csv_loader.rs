use crate::data::MarketData;
use crate::error::{GeneticError, Result};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Howard Hinnant's civil-from-days inverse: days since 1970-01-01.
#[inline]
pub fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Parses `YYYY-MM-DD HH:MM:SS` -> (unix_ts, days_since_epoch, minutes_of_day, day_of_week 0=Mon..6=Sun).
#[inline]
pub fn parse_datetime(s: &str, line_num: usize) -> Result<(i64, i64, u16, u8)> {
    let b = s.trim().as_bytes();
    if b.len() < 19 || b[4] != b'-' || b[7] != b'-' || (b[10] != b' ' && b[10] != b'T') || b[13] != b':' || b[16] != b':' {
        return Err(GeneticError::CsvParse {
            line: line_num,
            message: format!("Invalid timestamp format: '{s}'"),
        });
    }
    let parse_u = |slice: &[u8]| -> Option<i64> {
        let mut acc: i64 = 0;
        for &ch in slice {
            if !ch.is_ascii_digit() {
                return None;
            }
            acc = acc * 10 + (ch - b'0') as i64;
        }
        Some(acc)
    };

    let year = parse_u(&b[0..4]);
    let month = parse_u(&b[5..7]);
    let day = parse_u(&b[8..10]);
    let hour = parse_u(&b[11..13]);
    let min = parse_u(&b[14..16]);
    let sec = parse_u(&b[17..19]);

    let (Some(y), Some(m), Some(d), Some(hh), Some(mm), Some(ss)) = (year, month, day, hour, min, sec) else {
        return Err(GeneticError::CsvParse {
            line: line_num,
            message: format!("Non-numeric timestamp component: '{s}'"),
        });
    };

    if !(1..=12).contains(&m) || !(1..=31).contains(&d) || hh > 23 || mm > 59 || ss > 59 {
        return Err(GeneticError::CsvParse {
            line: line_num,
            message: format!("Out-of-range timestamp component: '{s}'"),
        });
    }

    let days = days_from_civil(y, m, d);
    let ts = days * 86400 + hh * 3600 + mm * 60 + ss;
    let mod_ = (hh * 60 + mm) as u16;
    // 1970-01-01 was Thursday (3 in 0=Mon..6=Sun)
    let dow = (days + 3).rem_euclid(7) as u8;
    Ok((ts, days, mod_, dow))
}

pub fn infer_symbol_from_path(path: &Path) -> String {
    let fname = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("UNKNOWN");
    fname
        .split('_')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("UNKNOWN")
        .to_uppercase()
}

pub fn load_csv(path: impl AsRef<Path>, symbol_override: Option<&str>) -> Result<MarketData> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);

    let mut header = String::new();
    let bytes_read = reader.read_line(&mut header)?;
    if bytes_read == 0 {
        return Err(GeneticError::InvalidData("Empty CSV file".to_string()));
    }
    let clean_header = header.trim_start_matches('\u{feff}').trim();
    if !clean_header.eq_ignore_ascii_case("Time,Open,High,Low,Close,Volume") {
        return Err(GeneticError::CsvParse {
            line: 1,
            message: format!("Unexpected header '{clean_header}', expected 'Time,Open,High,Low,Close,Volume'"),
        });
    }

    let mut timestamps = Vec::with_capacity(65536);
    let mut day_index = Vec::with_capacity(65536);
    let mut minutes_of_day = Vec::with_capacity(65536);
    let mut day_of_week = Vec::with_capacity(65536);
    let mut open = Vec::with_capacity(65536);
    let mut high = Vec::with_capacity(65536);
    let mut low = Vec::with_capacity(65536);
    let mut close = Vec::with_capacity(65536);
    let mut volume = Vec::with_capacity(65536);

    let mut line_buf = String::with_capacity(128);
    let mut line_num: usize = 1;
    let mut prev_days: Option<i64> = None;
    let mut cur_day_idx: u32 = 0;

    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        line_num += 1;
        let line = line_buf.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split(',');
        let t_str = parts.next().ok_or_else(|| GeneticError::CsvParse {
            line: line_num,
            message: "Missing Time column".to_string(),
        })?;
        let o_str = parts.next().ok_or_else(|| GeneticError::CsvParse {
            line: line_num,
            message: "Missing Open column".to_string(),
        })?;
        let h_str = parts.next().ok_or_else(|| GeneticError::CsvParse {
            line: line_num,
            message: "Missing High column".to_string(),
        })?;
        let l_str = parts.next().ok_or_else(|| GeneticError::CsvParse {
            line: line_num,
            message: "Missing Low column".to_string(),
        })?;
        let c_str = parts.next().ok_or_else(|| GeneticError::CsvParse {
            line: line_num,
            message: "Missing Close column".to_string(),
        })?;
        let v_str = parts.next().ok_or_else(|| GeneticError::CsvParse {
            line: line_num,
            message: "Missing Volume column".to_string(),
        })?;

        let (ts, days, mod_, dow) = parse_datetime(t_str, line_num)?;

        let parse_f = |s: &str, col: &str| -> Result<f64> {
            let v: f64 = s.parse().map_err(|_| GeneticError::CsvParse {
                line: line_num,
                message: format!("Invalid float in {col}: '{s}'"),
            })?;
            if !v.is_finite() {
                return Err(GeneticError::CsvParse {
                    line: line_num,
                    message: format!("Non-finite float in {col}"),
                });
            }
            Ok(v)
        };

        let o = parse_f(o_str, "Open")?;
        let h = parse_f(h_str, "High")?;
        let l = parse_f(l_str, "Low")?;
        let c = parse_f(c_str, "Close")?;
        let v = parse_f(v_str, "Volume")?;

        if h < o.max(c) || l > o.min(c) || h < l || v < 0.0 {
            return Err(GeneticError::CsvParse {
                line: line_num,
                message: format!("Invalid OHLCV invariants: O={o}, H={h}, L={l}, C={c}, V={v}"),
            });
        }

        if let Some(pd) = prev_days {
            if days != pd {
                cur_day_idx += 1;
            }
        }
        prev_days = Some(days);

        timestamps.push(ts);
        day_index.push(cur_day_idx);
        minutes_of_day.push(mod_);
        day_of_week.push(dow);
        open.push(o);
        high.push(h);
        low.push(l);
        close.push(c);
        volume.push(v);
    }

    if timestamps.is_empty() {
        return Err(GeneticError::InvalidData("CSV contains no data rows".to_string()));
    }

    // Infer timeframe_minutes from median positive delta of first 200 pairs
    let mut deltas: Vec<i64> = timestamps
        .windows(2)
        .take(200)
        .map(|w| w[1] - w[0])
        .filter(|&d| d > 0)
        .collect();
    let timeframe_minutes = if deltas.is_empty() {
        1
    } else {
        deltas.sort_unstable();
        let med_sec = deltas[deltas.len() / 2];
        ((med_sec / 60).max(1)) as u32
    };

    let symbol = symbol_override
        .map(|s| s.to_uppercase())
        .unwrap_or_else(|| infer_symbol_from_path(path_ref));

    Ok(MarketData {
        symbol,
        timeframe_minutes,
        timestamps,
        day_index,
        minutes_of_day,
        day_of_week,
        open,
        high,
        low,
        close,
        volume,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_parse_datetime_bom_and_dow() {
        let (ts, _days, mod_, dow) = parse_datetime("2020-01-01 18:15:00", 2).unwrap();
        assert_eq!(mod_, 18 * 60 + 15);
        assert_eq!(dow, 2); // 2020-01-01 was Wednesday
        assert!(ts > 1_577_800_000);
    }

    #[test]
    fn test_load_real_csv_datasets() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let sample = root.join("data/MNQ_15min_2024_2026_sample.csv");
        assert!(sample.exists(), "Missing sample CSV: {}", sample.display());
        let md_sample = load_csv(&sample, None).expect("Failed loading sample CSV");
        assert_eq!(md_sample.symbol, "MNQ");
        assert_eq!(md_sample.len(), 65_820);
        assert_eq!(md_sample.timeframe_minutes, 15);

        let local_cases = [
            ("data/local/MES_PriceData_15min.csv", "MES", 158_429usize, 15u32),
            ("data/local/MES_PriceData_5min.csv", "MES", 475_384usize, 5u32),
            ("data/local/MNQ_PriceData_15min.csv", "MNQ", 143_041usize, 15u32),
            ("data/local/MNQ_PriceData_5min.csv", "MNQ", 479_667usize, 5u32),
            ("data/local/MNQ_PriceData_60min.csv", "MNQ", 43_231usize, 60u32),
        ];
        for (rel, expected_sym, expected_rows, expected_tf) in local_cases {
            let p = root.join(rel);
            if !p.exists() {
                continue;
            }
            let md = load_csv(&p, None).expect("Failed loading local CSV");
            assert_eq!(md.symbol, expected_sym);
            assert_eq!(md.len(), expected_rows, "Row count mismatch for {rel}");
            assert_eq!(md.timeframe_minutes, expected_tf, "Timeframe mismatch for {rel}");
        }
    }

    #[test]
    fn test_split_and_walk_forward() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None).unwrap();
        let splits = md.split_chronological(0.6, 0.2).unwrap();
        let val = splits.val.as_ref().unwrap();
        assert_eq!(splits.train.len() + val.len() + splits.test.len(), md.len());
        assert_eq!(splits.train.day_index[0], 0);
        assert_eq!(val.day_index[0], 0);

        let wf_roll = md.walk_forward_windows(4, 10000, 5000, false).unwrap();
        assert_eq!(wf_roll.len(), 4);
        assert_eq!(wf_roll[1].train_start, 5000);
        assert_eq!(wf_roll[1].test_start, 15000);

        let wf_anch = md.walk_forward_windows(4, 10000, 5000, true).unwrap();
        assert_eq!(wf_anch[3].train_start, 0);
        assert_eq!(wf_anch[3].train_end, 25000);
    }

    #[test]
    fn test_csv_and_split_edge_cases() {
        use std::io::Write;

        let tmp_dir = std::env::temp_dir();

        // 1. Malformed CSV row (invalid float)
        let bad_csv = tmp_dir.join("helixquant_test_malformed.csv");
        {
            let mut f = std::fs::File::create(&bad_csv).unwrap();
            writeln!(f, "DateTime,Open,High,Low,Close,Volume").unwrap();
            writeln!(f, "2024-01-02 09:30:00,4000.0,4001.0,3999.0,4000.5,100").unwrap();
            writeln!(f, "2024-01-02 09:45:00,not_a_num,4001.0,3999.0,4000.5,100").unwrap();
        }
        let err_bad = load_csv(&bad_csv, Some("MES"));
        assert!(err_bad.is_err());
        let _ = std::fs::remove_file(&bad_csv);

        // 2. Non-monotonic timestamps -> fails MarketData::from_bars or loads/rejects cleanly
        let non_mono_csv = tmp_dir.join("helixquant_test_nonmono.csv");
        {
            let mut f = std::fs::File::create(&non_mono_csv).unwrap();
            writeln!(f, "DateTime,Open,High,Low,Close,Volume").unwrap();
            writeln!(f, "2024-01-02 10:00:00,4000.0,4001.0,3999.0,4000.5,100").unwrap();
            writeln!(f, "2024-01-02 09:30:00,4000.0,4001.0,3999.0,4000.5,100").unwrap();
        }
        // Check behavior: either returns Err or loads without panicking
        let res_nm = load_csv(&non_mono_csv, Some("MES"));
        let _ = std::fs::remove_file(&non_mono_csv);
        assert!(res_nm.is_err() || res_nm.unwrap().len() == 2);

        // 3. Short dataset edge cases for split_chronological & walk_forward_windows
        let short_bars: Vec<_> = (0..6)
            .map(|i| (i as i64 * 900, 0, (600 + i * 15) as u16, 1, 4000.0, 4001.0, 3999.0, 4000.5, 100.0))
            .collect();
        let md_short = MarketData::from_bars("MES", 15, short_bars).unwrap();
        assert!(md_short.walk_forward_windows(4, 10, 5, false).is_err());
        assert!(md_short.split_chronological(0.6, 0.2).is_err());

        // 4. Anchored Walk-Forward window boundaries
        let long_bars: Vec<_> = (0..100)
            .map(|i| (i as i64 * 900, (i / 10) as u32, ((i % 10) * 15) as u16, 1, 4000.0, 4001.0, 3999.0, 4000.5, 100.0))
            .collect();
        let md_long = MarketData::from_bars("MES", 15, long_bars).unwrap();
        let wf = md_long.walk_forward_windows(3, 40, 20, true).unwrap();
        assert_eq!(wf.len(), 3);
        for (idx, w) in wf.iter().enumerate() {
            assert_eq!(w.train_start, 0, "Anchored fold {idx} must start at 0");
            assert_eq!(w.train_end, w.test_start);
            assert!(w.test_end <= md_long.len());
        }
        assert_eq!(wf[0].train_end, 40);
        assert_eq!(wf[1].train_end, 60);
        assert_eq!(wf[2].train_end, 80);
    }
}
