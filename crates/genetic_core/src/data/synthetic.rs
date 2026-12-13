use crate::backtest::engine::{run_backtest, BacktestConfig};
use crate::data::MarketData;
use crate::error::{GeneticError, Result};
use crate::genome::ast::StrategyGenome;
use crate::indicators::{IndicatorCache, IndicatorRegistry};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub const KS_P: f64 = 0.95;
pub const ACF_RET: f64 = 0.80;
pub const ACF_SQ: f64 = 0.80;
pub const MAX_ATTEMPTS: usize = 500;
pub const LAGS: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SwapMode {
    /// Replace selected bars with any other bar from the dataset.
    #[default]
    Any,
    /// Replace selected bars only with bars sharing the exact same `minutes_of_day`.
    /// Works automatically for any timeframe (5m, 15m, 60m, etc.).
    SameTimeOfDay,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticConfig {
    #[serde(default = "default_keep")]
    pub keep: f64,
    #[serde(default)]
    pub swap_mode: SwapMode,
    #[serde(default)]
    pub tick_size: Option<f64>,
    #[serde(default = "default_ks_p")]
    pub ks_p: f64,
    #[serde(default = "default_acf_ret")]
    pub acf_ret_min: f64,
    #[serde(default = "default_acf_sq")]
    pub acf_sq_min: f64,
    #[serde(default = "default_max_attempts", deserialize_with = "deserialize_max_attempts")]
    pub max_attempts: usize,
    #[serde(default = "default_max_attempts")]
    pub seed_attempt_limit: usize,
}

fn default_keep() -> f64 { 0.85 }
fn default_ks_p() -> f64 { KS_P }
fn default_acf_ret() -> f64 { ACF_RET }
fn default_acf_sq() -> f64 { ACF_SQ }
fn default_max_attempts() -> usize { MAX_ATTEMPTS }

fn deserialize_max_attempts<'de, D>(deserializer: D) -> std::result::Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<usize>::deserialize(deserializer)?;
    Ok(opt.unwrap_or(0))
}

impl Default for SyntheticConfig {
    fn default() -> Self {
        Self {
            keep: default_keep(),
            swap_mode: SwapMode::Any,
            tick_size: None,
            ks_p: default_ks_p(),
            acf_ret_min: default_acf_ret(),
            acf_sq_min: default_acf_sq(),
            max_attempts: default_max_attempts(),
            seed_attempt_limit: default_max_attempts(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Mulberry32 {
    pub state: u32,
}

impl Mulberry32 {
    pub fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6D2B79F5);
        let mut t = (self.state ^ (self.state >> 15)).wrapping_mul(1 | self.state);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    }
}

pub fn log_returns(c: &[f64]) -> Vec<f64> {
    let mut r = Vec::with_capacity(c.len().saturating_sub(1));
    for i in 1..c.len() {
        let ret = if c[i - 1] > 0.0 && c[i] > 0.0 {
            (c[i] / c[i - 1]).ln()
        } else {
            0.0
        };
        r.push(ret);
    }
    r
}

pub fn acf(d: &[f64], l: usize) -> Vec<f64> {
    let n = d.len();
    let mut out = vec![0.0; l];
    if n == 0 {
        return out;
    }
    let mut m = 0.0;
    for &x in d {
        m += x;
    }
    m /= n as f64;

    let mut v = 0.0;
    for &x in d {
        v += (x - m) * (x - m);
    }
    if v == 0.0 {
        return out;
    }

    for lag in 1..=l {
        let mut c = 0.0;
        for i in lag..n {
            c += (d[i] - m) * (d[i - lag] - m);
        }
        out[lag - 1] = c / v;
    }
    out
}

pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n == 0 || b.len() != n {
        return 0.0;
    }
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    for i in 0..n {
        m1 += a[i];
        m2 += b[i];
    }
    m1 /= n as f64;
    m2 /= n as f64;

    let mut xy = 0.0;
    let mut x2 = 0.0;
    let mut y2 = 0.0;
    for i in 0..n {
        let dx = a[i] - m1;
        let dy = b[i] - m2;
        xy += dx * dy;
        x2 += dx * dx;
        y2 += dy * dy;
    }
    let d = (x2 * y2).sqrt();
    if d == 0.0 {
        0.0
    } else {
        xy / d
    }
}

pub fn ks_d_presorted(a_sorted: &[f64], s2: &[f64]) -> f64 {
    let mut b = s2.to_vec();
    b.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));

    let n1 = a_sorted.len();
    let n2 = b.len();
    if n1 == 0 || n2 == 0 {
        return 0.0;
    }
    let mut d = 0.0;
    let mut i = 0usize;
    let mut j = 0usize;

    while i < n1 && j < n2 {
        let v = a_sorted[i].min(b[j]);
        while i < n1 && a_sorted[i] <= v {
            i += 1;
        }
        while j < n2 && b[j] <= v {
            j += 1;
        }
        let diff = ((i as f64) / (n1 as f64) - (j as f64) / (n2 as f64)).abs();
        if diff > d {
            d = diff;
        }
    }

    while i < n1 {
        let diff = (((i + 1) as f64) / (n1 as f64) - 1.0).abs();
        if diff > d {
            d = diff;
        }
        i += 1;
    }

    while j < n2 {
        let diff = (1.0 - ((j + 1) as f64) / (n2 as f64)).abs();
        if diff > d {
            d = diff;
        }
        j += 1;
    }

    d
}

pub fn ks_d(s1: &[f64], s2: &[f64]) -> f64 {
    let mut a = s1.to_vec();
    a.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    ks_d_presorted(&a, s2)
}

pub fn ks_dmax(n1: usize, n2: usize, p: f64) -> f64 {
    if n1 == 0 || n2 == 0 {
        return 0.0;
    }
    let n1f = n1 as f64;
    let n2f = n2 as f64;
    let ne = (n1f * n2f) / (n1f + n2f);
    (-(p / 2.0).ln() / (2.0 * ne)).sqrt()
}

pub fn sq(a: &[f64]) -> Vec<f64> {
    a.iter().map(|&x| x * x).collect()
}

#[inline]
fn round_opt_tick(px: f64, tick_size: Option<f64>) -> f64 {
    match tick_size {
        Some(ts) if ts.is_finite() && ts > 0.0 => (px / ts).round() * ts,
        _ => px,
    }
}

#[derive(Debug, Clone)]
pub struct SynthContext {
    pub n: usize,
    pub o_r: Vec<f64>,
    pub h_r: Vec<f64>,
    pub l_r: Vec<f64>,
    pub c_r: Vec<f64>,
    pub v_r: Vec<f64>,
    pub ret_orig: Vec<f64>,
    pub ret_orig_sorted: Vec<f64>,
    pub acf_ret: Vec<f64>,
    pub acf_sq: Vec<f64>,
    pub dmax: f64,
    /// Maps `minutes_of_day` of bar `idx + 1` to all relative indices `idx` in `0..n`.
    pub mod_buckets: FxHashMap<u16, Vec<usize>>,
}

impl SynthContext {
    pub fn new(s: &MarketData) -> Self {
        let len = s.len();
        let n = len.saturating_sub(1);
        let mut o_r = Vec::with_capacity(n);
        let mut h_r = Vec::with_capacity(n);
        let mut l_r = Vec::with_capacity(n);
        let mut c_r = Vec::with_capacity(n);
        let mut v_r = Vec::with_capacity(n);
        let mut mod_buckets: FxHashMap<u16, Vec<usize>> = FxHashMap::default();

        for i in 1..len {
            let pc = s.close[i - 1];
            let denom = if pc.abs() > 1e-12 { pc } else { 1.0 };
            o_r.push((s.open[i] - pc) / denom);
            h_r.push((s.high[i] - pc) / denom);
            l_r.push((s.low[i] - pc) / denom);
            c_r.push((s.close[i] - pc) / denom);
            v_r.push(s.volume[i]);
            mod_buckets
                .entry(s.minutes_of_day[i])
                .or_default()
                .push(i - 1);
        }

        let ret_orig = log_returns(&s.close);
        let mut ret_orig_sorted = ret_orig.clone();
        ret_orig_sorted.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let acf_ret = acf(&ret_orig, LAGS);
        let acf_sq = acf(&sq(&ret_orig), LAGS);
        let dmax = ks_dmax(ret_orig.len(), ret_orig.len(), KS_P);

        Self {
            n,
            o_r,
            h_r,
            l_r,
            c_r,
            v_r,
            ret_orig,
            ret_orig_sorted,
            acf_ret,
            acf_sq,
            dmax,
            mod_buckets,
        }
    }
}

pub fn one_synthetic(
    s: &MarketData,
    ctx: &SynthContext,
    keep: f64,
    swap_mode: SwapMode,
    tick_size: Option<f64>,
    rng: &mut Mulberry32,
) -> MarketData {
    let n = ctx.n;
    if n < 2 {
        return s.clone();
    }

    let keep_clamped = keep.clamp(0.0, 1.0);
    let n_keep = ((n as f64) * keep_clamped).floor() as usize;

    let mut h_o = ctx.o_r.clone();
    let mut h_h = ctx.h_r.clone();
    let mut h_l = ctx.l_r.clone();
    let mut h_c = ctx.c_r.clone();
    let mut h_v = ctx.v_r.clone();

    let mut all: Vec<usize> = (0..n).collect();
    for i in (n_keep..n).rev() {
        let j = ((rng.next_f64() * ((i + 1) as f64)).floor() as usize).min(i);
        all.swap(i, j);
    }

    for &idx in &all[n_keep..n] {
        let replacement = match swap_mode {
            SwapMode::Any => {
                let mut r = ((rng.next_f64() * (n as f64)).floor() as usize).min(n - 1);
                while r == idx {
                    r = ((rng.next_f64() * (n as f64)).floor() as usize).min(n - 1);
                }
                Some(r)
            }
            SwapMode::SameTimeOfDay => {
                let mod_ = s.minutes_of_day[idx + 1];
                match ctx.mod_buckets.get(&mod_) {
                    Some(bucket) if bucket.len() > 1 => {
                        let b_len = bucket.len();
                        let mut pick = ((rng.next_f64() * (b_len as f64)).floor() as usize).min(b_len - 1);
                        while bucket[pick] == idx {
                            pick = ((rng.next_f64() * (b_len as f64)).floor() as usize).min(b_len - 1);
                        }
                        Some(bucket[pick])
                    }
                    // Unique time-of-day bar (e.g. holiday early close): leave unchanged
                    _ => None,
                }
            }
        };

        if let Some(r) = replacement {
            h_o[idx] = ctx.o_r[r];
            h_h[idx] = ctx.h_r[r];
            h_l[idx] = ctx.l_r[r];
            h_c[idx] = ctx.c_r[r];
            h_v[idx] = ctx.v_r[r];
        }
    }

    let len = s.len();
    let mut o = vec![0.0; len];
    let mut h = vec![0.0; len];
    let mut l = vec![0.0; len];
    let mut c = vec![0.0; len];
    let mut v = vec![0.0; len];

    o[0] = round_opt_tick(s.open[0], tick_size);
    c[0] = round_opt_tick(s.close[0], tick_size);
    h[0] = round_opt_tick(s.high[0], tick_size).max(o[0]).max(c[0]);
    l[0] = round_opt_tick(s.low[0], tick_size).min(o[0]).min(c[0]);
    v[0] = s.volume[0];
    let mut cur = c[0];

    for i in 0..n {
        let no = round_opt_tick(cur * (1.0 + h_o[i]), tick_size);
        let nc = round_opt_tick(cur * (1.0 + h_c[i]), tick_size);
        let mut nh = round_opt_tick(cur * (1.0 + h_h[i]), tick_size);
        let mut nl = round_opt_tick(cur * (1.0 + h_l[i]), tick_size);

        nh = nh.max(no).max(nc);
        nl = nl.min(no).min(nc);

        o[i + 1] = no;
        h[i + 1] = nh;
        l[i + 1] = nl;
        c[i + 1] = nc;
        v[i + 1] = h_v[i];
        cur = nc;
    }

    MarketData {
        symbol: s.symbol.clone(),
        timeframe_minutes: s.timeframe_minutes,
        timestamps: s.timestamps.clone(),
        day_index: s.day_index.clone(),
        minutes_of_day: s.minutes_of_day.clone(),
        day_of_week: s.day_of_week.clone(),
        open: o,
        high: h,
        low: l,
        close: c,
        volume: v,
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SyntheticQuality {
    pub ks_d: f64,
    pub ks_dmax: f64,
    pub acf_ret: f64,
    pub acf_ret_min: f64,
    pub acf_sq: f64,
    pub acf_sq_min: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticProgressEvent {
    pub completed: usize,
    pub total: usize,
    pub curve_index: u32,
    pub passed: bool,
    pub attempts: usize,
    pub quality: Option<SyntheticQuality>,
}

pub fn evaluate_synthetic_quality(
    y: &MarketData,
    ctx: &SynthContext,
    cfg: &SyntheticConfig,
) -> (bool, SyntheticQuality) {
    let r = log_returns(&y.close);
    let dmax = if (cfg.ks_p - KS_P).abs() < 1e-12 {
        ctx.dmax
    } else {
        ks_dmax(ctx.ret_orig_sorted.len(), r.len(), cfg.ks_p)
    };
    let ks_d = ks_d_presorted(&ctx.ret_orig_sorted, &r);
    let acf_ret = pearson(&ctx.acf_ret, &acf(&r, LAGS));
    let acf_sq = pearson(&ctx.acf_sq, &acf(&sq(&r), LAGS));
    let passed = ks_d < dmax && acf_ret > cfg.acf_ret_min && acf_sq > cfg.acf_sq_min;
    let quality = SyntheticQuality {
        ks_d,
        ks_dmax: dmax,
        acf_ret,
        acf_ret_min: cfg.acf_ret_min,
        acf_sq,
        acf_sq_min: cfg.acf_sq_min,
    };
    (passed, quality)
}

pub fn valid_synthetic(y: &MarketData, ctx: &SynthContext) -> bool {
    valid_synthetic_with_config(y, ctx, &SyntheticConfig::default())
}

pub fn valid_synthetic_with_config(
    y: &MarketData,
    ctx: &SynthContext,
    cfg: &SyntheticConfig,
) -> bool {
    evaluate_synthetic_quality(y, ctx, cfg).0
}

pub fn make_synthetic_with_limit(
    s: &MarketData,
    ctx: &SynthContext,
    cfg: &SyntheticConfig,
    seed_base: u32,
    k: u32,
    attempt_limit: usize,
) -> (Option<MarketData>, usize, Option<SyntheticQuality>) {
    let mut rng = Mulberry32::new(seed_base.wrapping_add(k));
    let mut attempts = 0usize;
    let mut last_quality = None;

    while attempts < attempt_limit {
        attempts += 1;
        let y = one_synthetic(s, ctx, cfg.keep, cfg.swap_mode, cfg.tick_size, &mut rng);
        let (passed, quality) = evaluate_synthetic_quality(&y, ctx, cfg);
        last_quality = Some(quality);
        if passed {
            return (Some(y), attempts, last_quality);
        }
    }
    (None, attempts, last_quality)
}

pub fn make_synthetic_with_quality(
    s: &MarketData,
    ctx: &SynthContext,
    cfg: &SyntheticConfig,
    seed_base: u32,
    k: u32,
) -> (Option<MarketData>, usize, Option<SyntheticQuality>) {
    let limit = if cfg.max_attempts == 0 {
        cfg.seed_attempt_limit.max(1)
    } else {
        cfg.max_attempts
    };
    make_synthetic_with_limit(s, ctx, cfg, seed_base, k, limit)
}

pub fn make_synthetic(
    s: &MarketData,
    ctx: &SynthContext,
    cfg: &SyntheticConfig,
    seed_base: u32,
    k: u32,
) -> (Option<MarketData>, usize) {
    let (synth, attempts, _) = make_synthetic_with_quality(s, ctx, cfg, seed_base, k);
    (synth, attempts)
}

pub fn make_synthetics_parallel_with_progress<F>(
    s: &MarketData,
    count: usize,
    cfg: &SyntheticConfig,
    seed_base: u32,
    on_curve: F,
) -> Vec<(u32, Option<MarketData>, usize)>
where
    F: Fn(&SyntheticProgressEvent) + Sync + Send,
{
    let ctx = SynthContext::new(s);
    let cb_lock = Mutex::new(on_curve);

    if cfg.max_attempts > 0 {
        let completed = AtomicUsize::new(0);
        return (0..count as u32)
            .into_par_iter()
            .map(|k| {
                let curve_index = k + 1;
                let (synth, attempts, quality) =
                    make_synthetic_with_limit(s, &ctx, cfg, seed_base, curve_index, cfg.max_attempts);
                let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                let evt = SyntheticProgressEvent {
                    completed: done,
                    total: count,
                    curve_index,
                    passed: synth.is_some(),
                    attempts,
                    quality,
                };
                if let Ok(cb) = cb_lock.lock() {
                    cb(&evt);
                }
                (curve_index, synth, attempts)
            })
            .collect();
    }

    // Unlimited mode (max_attempts == 0): keep switching seeds after `seed_attempt_limit`
    // attempts until `count` valid synthetic curves are collected.
    let per_seed = cfg.seed_attempt_limit.max(1);
    let passed_count = AtomicUsize::new(0);
    let mut results: Vec<(u32, Option<MarketData>, usize)> = Vec::with_capacity(count);
    let mut next_seed_idx: u32 = 1;

    while results.len() < count {
        let needed = count - results.len();
        let batch_start = next_seed_idx;
        next_seed_idx = next_seed_idx.wrapping_add(needed as u32);
        let batch: Vec<(u32, Option<MarketData>, usize)> = (0..needed as u32)
            .into_par_iter()
            .map(|offset| {
                let seed_idx = batch_start.wrapping_add(offset);
                let (synth, attempts, quality) =
                    make_synthetic_with_limit(s, &ctx, cfg, seed_base, seed_idx, per_seed);
                let done = if synth.is_some() {
                    (passed_count.fetch_add(1, Ordering::Relaxed) + 1).min(count)
                } else {
                    passed_count.load(Ordering::Relaxed).min(count)
                };
                let evt = SyntheticProgressEvent {
                    completed: done,
                    total: count,
                    curve_index: seed_idx,
                    passed: synth.is_some(),
                    attempts,
                    quality,
                };
                if let Ok(cb) = cb_lock.lock() {
                    cb(&evt);
                }
                (seed_idx, synth, attempts)
            })
            .collect();

        for item in batch {
            if item.1.is_some() {
                results.push(item);
                if results.len() == count {
                    break;
                }
            }
        }
    }
    results
}

pub fn make_synthetics_parallel(
    s: &MarketData,
    count: usize,
    cfg: &SyntheticConfig,
    seed_base: u32,
) -> Vec<(u32, Option<MarketData>, usize)> {
    make_synthetics_parallel_with_progress(s, count, cfg, seed_base, |_| {})
}

const HQSYNTH_MAGIC: &[u8; 8] = b"HQSYNTH1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticBankMeta {
    pub version: u32,
    pub symbol: String,
    pub timeframe_minutes: u32,
    pub rows: usize,
    pub count: usize,
    pub keep: f64,
    pub swap_mode: SwapMode,
    pub tick_size: Option<f64>,
    pub seed_base: u32,
    pub source_csv: String,
    pub attempts: Vec<usize>,
}

fn write_f64_slice<W: Write>(w: &mut W, data: &[f64]) -> Result<()> {
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f64_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f64>> {
    let mut buf = vec![0u8; len * 8];
    r.read_exact(&mut buf)?;
    let mut out = Vec::with_capacity(len);
    for chunk in buf.chunks_exact(8) {
        out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}

/// Save a bank of synthetic MarketData curves into a compact single `.hqsynth` binary file
/// sharing timestamps and session columns across all curves.
pub fn save_synthetic_bank<P: AsRef<Path>>(
    path: P,
    curves: &[MarketData],
    meta: &SyntheticBankMeta,
) -> Result<()> {
    if curves.is_empty() {
        return Err(GeneticError::InvalidData(
            "Cannot save empty synthetic bank".to_string(),
        ));
    }
    let rows = curves[0].len();
    for (idx, c) in curves.iter().enumerate() {
        if c.len() != rows {
            return Err(GeneticError::InvalidData(format!(
                "Synthetic curve {idx} has {} rows, expected {rows}",
                c.len()
            )));
        }
    }
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(HQSYNTH_MAGIC)?;

    let mut header = meta.clone();
    header.version = 1;
    header.rows = rows;
    header.count = curves.len();
    let header_bytes = serde_json::to_vec(&header)?;
    w.write_all(&(header_bytes.len() as u32).to_le_bytes())?;
    w.write_all(&header_bytes)?;

    // Shared time/session columns written once
    let ref_curve = &curves[0];
    for &ts in &ref_curve.timestamps {
        w.write_all(&ts.to_le_bytes())?;
    }
    for &di in &ref_curve.day_index {
        w.write_all(&di.to_le_bytes())?;
    }
    for &m in &ref_curve.minutes_of_day {
        w.write_all(&m.to_le_bytes())?;
    }
    w.write_all(&ref_curve.day_of_week)?;

    // Per-curve OHLCV arrays
    for curve in curves {
        write_f64_slice(&mut w, &curve.open)?;
        write_f64_slice(&mut w, &curve.high)?;
        write_f64_slice(&mut w, &curve.low)?;
        write_f64_slice(&mut w, &curve.close)?;
        write_f64_slice(&mut w, &curve.volume)?;
    }
    w.flush()?;
    Ok(())
}

/// Read only the metadata header of a `.hqsynth` bank without loading all OHLCV curves.
pub fn read_synthetic_bank_meta<P: AsRef<Path>>(path: P) -> Result<SyntheticBankMeta> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != HQSYNTH_MAGIC {
        return Err(GeneticError::InvalidData(
            "Invalid .hqsynth magic header".to_string(),
        ));
    }
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let header_len = u32::from_le_bytes(len_buf) as usize;
    let mut header_bytes = vec![0u8; header_len];
    r.read_exact(&mut header_bytes)?;
    let meta: SyntheticBankMeta = serde_json::from_slice(&header_bytes)?;
    Ok(meta)
}

/// Load a complete `.hqsynth` bank into memory as `Vec<MarketData>`.
pub fn load_synthetic_bank<P: AsRef<Path>>(path: P) -> Result<(SyntheticBankMeta, Vec<MarketData>)> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != HQSYNTH_MAGIC {
        return Err(GeneticError::InvalidData(
            "Invalid .hqsynth magic header".to_string(),
        ));
    }
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let header_len = u32::from_le_bytes(len_buf) as usize;
    let mut header_bytes = vec![0u8; header_len];
    r.read_exact(&mut header_bytes)?;
    let meta: SyntheticBankMeta = serde_json::from_slice(&header_bytes)?;

    let rows = meta.rows;
    let mut ts_buf = vec![0u8; rows * 8];
    r.read_exact(&mut ts_buf)?;
    let timestamps: Vec<i64> = ts_buf
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let mut di_buf = vec![0u8; rows * 4];
    r.read_exact(&mut di_buf)?;
    let day_index: Vec<u32> = di_buf
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let mut mod_buf = vec![0u8; rows * 2];
    r.read_exact(&mut mod_buf)?;
    let minutes_of_day: Vec<u16> = mod_buf
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let mut day_of_week = vec![0u8; rows];
    r.read_exact(&mut day_of_week)?;

    let mut curves = Vec::with_capacity(meta.count);
    for _ in 0..meta.count {
        let open = read_f64_vec(&mut r, rows)?;
        let high = read_f64_vec(&mut r, rows)?;
        let low = read_f64_vec(&mut r, rows)?;
        let close = read_f64_vec(&mut r, rows)?;
        let volume = read_f64_vec(&mut r, rows)?;
        curves.push(MarketData {
            symbol: meta.symbol.clone(),
            timeframe_minutes: meta.timeframe_minutes,
            timestamps: timestamps.clone(),
            day_index: day_index.clone(),
            minutes_of_day: minutes_of_day.clone(),
            day_of_week: day_of_week.clone(),
            open,
            high,
            low,
            close,
            volume,
        });
    }
    Ok((meta, curves))
}

fn format_unix_utc(ts: i64) -> String {
    let days = ts.div_euclid(86_400);
    let secs = ts.rem_euclid(86_400);
    let hour = secs / 3600;
    let minute = (secs % 3600) / 60;
    let second = secs % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02} {hour:02}:{minute:02}:{second:02}")
}

/// Export a single synthetic MarketData curve to standard HelixQuant CSV format.
pub fn export_market_data_csv<P: AsRef<Path>>(md: &MarketData, path: P) -> Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    writeln!(w, "Time,Open,High,Low,Close,Volume")?;
    for i in 0..md.len() {
        writeln!(
            w,
            "{},{},{},{},{},{}",
            format_unix_utc(md.timestamps[i]),
            md.open[i],
            md.high[i],
            md.low[i],
            md.close[i],
            md.volume[i]
        )?;
    }
    w.flush()?;
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticMetricSummary {
    pub mean: f64,
    #[serde(default)]
    pub std: f64,
    pub median: f64,
    pub p10: f64,
    pub p25: f64,
    pub p75: f64,
    pub p90: f64,
    pub min: f64,
    pub max: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticEvalResult {
    pub count: usize,
    pub profitable_pct: f64,
    pub net_profit: SyntheticMetricSummary,
    pub sharpe: SyntheticMetricSummary,
    pub profit_factor: SyntheticMetricSummary,
    pub max_drawdown_pct: SyntheticMetricSummary,
    pub calmar: SyntheticMetricSummary,
    pub total_trades: SyntheticMetricSummary,
    pub per_curve_net_profit: Vec<f64>,
    pub per_curve_sharpe: Vec<f64>,
    #[serde(default)]
    pub per_curve_profit_factor: Vec<f64>,
    #[serde(default)]
    pub per_curve_max_drawdown_pct: Vec<f64>,
    #[serde(default)]
    pub per_curve_calmar: Vec<f64>,
    #[serde(default)]
    pub per_curve_total_trades: Vec<f64>,
}

fn summarize_values(vals: &[f64]) -> SyntheticMetricSummary {
    if vals.is_empty() {
        return SyntheticMetricSummary {
            mean: 0.0,
            std: 0.0,
            median: 0.0,
            p10: 0.0,
            p25: 0.0,
            p75: 0.0,
            p90: 0.0,
            min: 0.0,
            max: 0.0,
        };
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f64| -> f64 {
        let idx = ((s.len() - 1) as f64) * p.clamp(0.0, 1.0);
        let lo = idx.floor() as usize;
        let hi = idx.ceil() as usize;
        if lo == hi {
            s[lo]
        } else {
            s[lo] * (1.0 - (idx - lo as f64)) + s[hi] * (idx - lo as f64)
        }
    };
    let n = s.len() as f64;
    let mean = s.iter().sum::<f64>() / n;
    let var = if s.len() >= 2 {
        s.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let std = var.max(0.0).sqrt();
    SyntheticMetricSummary {
        mean,
        std,
        median: pct(0.50),
        p10: pct(0.10),
        p25: pct(0.25),
        p75: pct(0.75),
        p90: pct(0.90),
        min: s[0],
        max: s[s.len() - 1],
    }
}

/// Evaluate a strategy genome in parallel across all curves in a synthetic bank
/// (optionally sliced to `[start_bar, end_bar)` for IS / Val / Test).
pub fn evaluate_genome_on_bank(
    bank: &[MarketData],
    genome: &StrategyGenome,
    bt_cfg: &BacktestConfig,
    registry: &IndicatorRegistry,
    start_bar: Option<usize>,
    end_bar: Option<usize>,
) -> Result<SyntheticEvalResult> {
    let mut fast_cfg = bt_cfg.clone();
    fast_cfg.record_trades = false;
    fast_cfg.record_equity = false;

    let metrics_res: Vec<Result<crate::backtest::metrics::BacktestMetrics>> = bank
        .par_iter()
        .map(|md| {
            let sliced = match (start_bar, end_bar) {
                (Some(s), Some(e)) => md.slice(s, e)?,
                (Some(s), None) => md.slice(s, md.len())?,
                (None, Some(e)) => md.slice(0, e)?,
                (None, None) => md.clone(),
            };
            let cache = IndicatorCache::new();
            let res = run_backtest(&sliced, &cache, registry, genome, &fast_cfg)?;
            Ok(res.metrics)
        })
        .collect();

    let mut net_profits = Vec::with_capacity(bank.len());
    let mut sharpes = Vec::with_capacity(bank.len());
    let mut pfs = Vec::with_capacity(bank.len());
    let mut dds = Vec::with_capacity(bank.len());
    let mut calmars = Vec::with_capacity(bank.len());
    let mut trades = Vec::with_capacity(bank.len());

    for item in metrics_res {
        let m = item?;
        net_profits.push(m.net_profit);
        sharpes.push(m.sharpe);
        pfs.push(m.profit_factor);
        dds.push(m.max_drawdown_pct);
        calmars.push(m.calmar);
        trades.push(m.total_trades as f64);
    }

    let count = net_profits.len();
    let prof = net_profits.iter().filter(|&&v| v > 0.0).count();
    let profitable_pct = if count > 0 {
        (prof as f64 / count as f64) * 100.0
    } else {
        0.0
    };

    Ok(SyntheticEvalResult {
        count,
        profitable_pct,
        net_profit: summarize_values(&net_profits),
        sharpe: summarize_values(&sharpes),
        profit_factor: summarize_values(&pfs),
        max_drawdown_pct: summarize_values(&dds),
        calmar: summarize_values(&calmars),
        total_trades: summarize_values(&trades),
        per_curve_net_profit: net_profits,
        per_curve_sharpe: sharpes,
        per_curve_profit_factor: pfs,
        per_curve_max_drawdown_pct: dds,
        per_curve_calmar: calmars,
        per_curve_total_trades: trades,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticCurveCompare {
    pub curve_index: usize,
    pub attempts: usize,
    pub ks_d: f64,
    pub acf_max_diff: f64,
    pub acf_sq_max_diff: f64,
    pub close_start: f64,
    pub close_end: f64,
    pub volume_mean: f64,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
    pub zoom_close: Vec<f64>,
    pub zoom_volume: Vec<f64>,
    pub acf: Vec<f64>,
    pub acf_sq: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticBankCompare {
    pub meta: SyntheticBankMeta,
    pub downsample_step: usize,
    pub timestamps: Vec<i64>,
    pub zoom_timestamps: Vec<i64>,
    pub real_close_start: f64,
    pub real_close_end: f64,
    pub real_volume_mean: f64,
    pub real_close: Vec<f64>,
    pub real_volume: Vec<f64>,
    pub real_zoom_close: Vec<f64>,
    pub real_zoom_volume: Vec<f64>,
    pub real_acf: Vec<f64>,
    pub real_acf_sq: Vec<f64>,
    pub curves: Vec<SyntheticCurveCompare>,
}

fn downsample_slice<T: Copy>(src: &[T], step: usize) -> Vec<T> {
    let s = step.max(1);
    src.iter().step_by(s).copied().collect()
}

/// Extract selected synthetic curves (`1-based` indices) from a `.hqsynth` bank alongside the
/// original dataset and exact KS / ACF / ACF² diagnostics.
pub fn compare_synthetic_bank<P: AsRef<Path>>(
    bank_path: P,
    real_data: &MarketData,
    curve_indices: &[usize],
    max_overview_points: usize,
    zoom_bars: usize,
) -> Result<SyntheticBankCompare> {
    let file = File::open(bank_path)?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != HQSYNTH_MAGIC {
        return Err(GeneticError::InvalidData(
            "Invalid .hqsynth magic header".to_string(),
        ));
    }
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let header_len = u32::from_le_bytes(len_buf) as usize;
    let mut header_bytes = vec![0u8; header_len];
    r.read_exact(&mut header_bytes)?;
    let meta: SyntheticBankMeta = serde_json::from_slice(&header_bytes)?;

    let rows = meta.rows;
    if real_data.len() != rows {
        return Err(GeneticError::InvalidData(format!(
            "Row count mismatch: CSV has {} rows, .hqsynth bank has {}",
            real_data.len(),
            rows
        )));
    }

    let mut ts_buf = vec![0u8; rows * 8];
    r.read_exact(&mut ts_buf)?;
    let timestamps_full: Vec<i64> = ts_buf
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // Skip day_index (u32), minutes_of_day (u16), day_of_week (u8)
    r.seek(SeekFrom::Current((rows * (4 + 2 + 1)) as i64))?;

    let mut requested: Vec<usize> = curve_indices
        .iter()
        .copied()
        .filter(|&idx| idx >= 1 && idx <= meta.count)
        .collect();
    if requested.is_empty() {
        requested = (1..=meta.count.min(3)).collect();
    }
    requested.sort_unstable();
    requested.dedup();

    let step = (rows / max_overview_points.max(200)).max(1);
    let z_bars = zoom_bars.min(rows);
    let z_start = rows - z_bars;

    let real_ret = log_returns(&real_data.close);
    let real_ret_sq: Vec<f64> = real_ret.iter().map(|v| v * v).collect();
    let mut real_ret_sorted = real_ret.clone();
    real_ret_sorted.sort_by(|a, b| a.total_cmp(b));
    let real_acf = acf(&real_ret, LAGS);
    let real_acf_sq = acf(&real_ret_sq, LAGS);

    let mut curves_out = Vec::with_capacity(requested.len());
    let mut req_pos = 0usize;
    for k in 1..=meta.count {
        if req_pos < requested.len() && requested[req_pos] == k {
            // Skip open, high, low
            r.seek(SeekFrom::Current((rows * 3 * 8) as i64))?;
            let syn_close = read_f64_vec(&mut r, rows)?;
            let syn_vol = read_f64_vec(&mut r, rows)?;

            let syn_ret = log_returns(&syn_close);
            let syn_ret_sq: Vec<f64> = syn_ret.iter().map(|v| v * v).collect();
            let ks_d = ks_d_presorted(&real_ret_sorted, &syn_ret);
            let syn_acf = acf(&syn_ret, LAGS);
            let syn_acf_sq = acf(&syn_ret_sq, LAGS);
            let acf_max_diff = real_acf
                .iter()
                .zip(syn_acf.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let acf_sq_max_diff = real_acf_sq
                .iter()
                .zip(syn_acf_sq.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);

            curves_out.push(SyntheticCurveCompare {
                curve_index: k,
                attempts: meta.attempts.get(k - 1).copied().unwrap_or(1),
                ks_d,
                acf_max_diff,
                acf_sq_max_diff,
                close_start: syn_close.first().copied().unwrap_or(0.0),
                close_end: syn_close.last().copied().unwrap_or(0.0),
                volume_mean: syn_vol.iter().sum::<f64>() / (rows.max(1) as f64),
                close: downsample_slice(&syn_close, step),
                volume: downsample_slice(&syn_vol, step),
                zoom_close: syn_close[z_start..].to_vec(),
                zoom_volume: syn_vol[z_start..].to_vec(),
                acf: syn_acf,
                acf_sq: syn_acf_sq,
            });
            req_pos += 1;
            if req_pos >= requested.len() {
                break;
            }
        } else {
            r.seek(SeekFrom::Current((rows * 5 * 8) as i64))?;
        }
    }

    Ok(SyntheticBankCompare {
        meta,
        downsample_step: step,
        timestamps: downsample_slice(&timestamps_full, step),
        zoom_timestamps: timestamps_full[z_start..].to_vec(),
        real_close_start: real_data.close.first().copied().unwrap_or(0.0),
        real_close_end: real_data.close.last().copied().unwrap_or(0.0),
        real_volume_mean: real_data.volume.iter().sum::<f64>() / (rows.max(1) as f64),
        real_close: downsample_slice(&real_data.close, step),
        real_volume: downsample_slice(&real_data.volume, step),
        real_zoom_close: real_data.close[z_start..].to_vec(),
        real_zoom_volume: real_data.volume[z_start..].to_vec(),
        real_acf,
        real_acf_sq,
        curves: curves_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::csv_loader::load_csv;
    use std::path::PathBuf;

    fn sample_mnq_slice(len: usize) -> MarketData {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, len)
            .unwrap()
    }

    #[test]
    fn test_mulberry32_determinism() {
        let mut r1 = Mulberry32::new(42);
        let mut r2 = Mulberry32::new(42);
        let v1 = r1.next_f64();
        let v2 = r1.next_f64();
        assert!(v1 >= 0.0 && v1 < 1.0);
        assert!(v2 >= 0.0 && v2 < 1.0);
        assert_ne!(v1, v2);
        assert_eq!(v1, r2.next_f64());
        assert_eq!(v2, r2.next_f64());

        // Exact two-sample KS distance with heavy ties (e.g. 0.0 returns on 0.25-tick futures) must be 0.0
        let tied = vec![0.0, 0.0, 0.0, 0.0, 0.001, -0.001, 0.0];
        assert_eq!(ks_d(&tied, &tied), 0.0);
    }

    #[test]
    fn test_synthetic_any_mode_with_tick_rounding_and_volume_swap() {
        let md = sample_mnq_slice(2000);
        let ctx = SynthContext::new(&md);
        let cfg = SyntheticConfig {
            keep: 0.85,
            swap_mode: SwapMode::Any,
            tick_size: Some(0.25),
            ..Default::default()
        };

        let (synth_opt, attempts) = make_synthetic(&md, &ctx, &cfg, 42, 1);
        assert!(synth_opt.is_some(), "Expected valid synthetic within {} attempts", cfg.max_attempts);
        assert!(attempts <= cfg.max_attempts);

        let synth = synth_opt.unwrap();
        assert_eq!(synth.len(), md.len());
        assert_eq!(synth.timestamps, md.timestamps);
        assert_eq!(synth.minutes_of_day, md.minutes_of_day);

        let mut vol_changed = 0usize;
        for i in 0..synth.len() {
            // Exact 0.25 tick rounding and OHLC invariants
            for px in [synth.open[i], synth.high[i], synth.low[i], synth.close[i]] {
                let rem = (px / 0.25 - (px / 0.25).round()).abs();
                assert!(rem < 1e-9, "Price {px} at bar {i} not aligned to 0.25 tick");
            }
            assert!(synth.high[i] >= synth.open[i] && synth.high[i] >= synth.close[i]);
            assert!(synth.low[i] <= synth.open[i] && synth.low[i] <= synth.close[i]);
            if (synth.volume[i] - md.volume[i]).abs() > 1e-9 {
                vol_changed += 1;
            }
        }
        assert!(vol_changed > 0, "Expected volume to be swapped along with OHLC");
    }

    #[test]
    fn test_synthetic_same_time_of_day_mode_preserves_time_buckets() {
        // Build a synthetic dataset where each `minutes_of_day` has a unique volume signature
        // (volume = minutes_of_day as f64 + day as f64 * 0.01) so we can prove swapped bars
        // ONLY come from the exact same `minutes_of_day`!
        let mut bars = Vec::new();
        let slots: [u16; 4] = [570, 585, 600, 615]; // 09:30, 09:45, 10:00, 10:15
        let mut price: f64 = 18_000.0;
        let mut idx = 0usize;
        for day in 0..30u32 {
            for &mod_ in &slots {
                let delta = if (idx % 3) == 0 { 4.0 } else { -2.0 };
                let o = price;
                let c = price + delta;
                let h = o.max(c) + 2.0;
                let l = o.min(c) - 2.0;
                let vol = (mod_ as f64) * 100.0 + (day as f64);
                bars.push((idx as i64 * 900, day, mod_, (day % 5) as u8, o, h, l, c, vol));
                price = c;
                idx += 1;
            }
        }
        // Add one unique holiday bar at mod=720 (only occurs once) -> must stay untouched
        bars.push((idx as i64 * 900, 30, 720, 1, price, price + 1.0, price - 1.0, price + 0.5, 72_000.0));

        let md = MarketData::from_bars("MNQ", 15, bars).unwrap();
        let ctx = SynthContext::new(&md);
        let mut rng = Mulberry32::new(123);
        let synth = one_synthetic(&md, &ctx, 0.50, SwapMode::SameTimeOfDay, Some(0.25), &mut rng);

        let mut swapped_count = 0usize;
        for i in 1..synth.len() {
            let expected_bucket_prefix = (md.minutes_of_day[i] as f64) * 100.0;
            let got_prefix = (synth.volume[i] / 100.0).floor() * 100.0;
            assert!(
                (got_prefix - expected_bucket_prefix).abs() < 1e-9,
                "Bar {i} (mod={}) received bar from wrong time bucket (vol={})",
                md.minutes_of_day[i],
                synth.volume[i]
            );
            if (synth.volume[i] - md.volume[i]).abs() > 1e-9 {
                swapped_count += 1;
            }
        }
        assert!(swapped_count > 10, "Expected multiple same-time-of-day swaps");
        // Unique holiday bar (last bar) must remain unchanged
        assert_eq!(synth.volume[synth.len() - 1], 72_000.0);

        // Also test SameTimeOfDay statistical validation on real MNQ 15m data
        let mnq = sample_mnq_slice(2000);
        let mnq_ctx = SynthContext::new(&mnq);
        let cfg = SyntheticConfig {
            keep: 0.85,
            swap_mode: SwapMode::SameTimeOfDay,
            tick_size: Some(0.25),
            ..Default::default()
        };
        let (s_opt, attempts) = make_synthetic(&mnq, &mnq_ctx, &cfg, 77, 1);
        assert!(s_opt.is_some(), "Expected valid SameTimeOfDay synthetic on MNQ");
        assert!(attempts <= cfg.max_attempts);
    }

    #[test]
    fn test_make_synthetics_parallel_deterministic() {
        let md = sample_mnq_slice(1500);
        let cfg = SyntheticConfig {
            keep: 0.85,
            swap_mode: SwapMode::SameTimeOfDay,
            tick_size: Some(0.25),
            ..Default::default()
        };
        let r1 = make_synthetics_parallel(&md, 3, &cfg, 99);
        let r2 = make_synthetics_parallel(&md, 3, &cfg, 99);
        assert_eq!(r1.len(), 3);
        for (a, b) in r1.iter().zip(r2.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.2, b.2);
            let sa = a.1.as_ref().expect("Synthetic generated");
            let sb = b.1.as_ref().expect("Synthetic generated");
            assert_eq!(sa.close, sb.close);
            assert_eq!(sa.volume, sb.volume);
        }
    }

    #[test]
    fn test_hqsynth_save_load_export_csv_and_evaluate() {
        use crate::config::InstrumentSpec;
        use crate::genome::ast::{
            BoolExpr, CmpOp, Operand, RiskParams, SeriesRef, SessionFilter, StopSpec,
            TradeDirection, CURRENT_SCHEMA_VERSION,
        };

        let md = sample_mnq_slice(1200);
        let cfg = SyntheticConfig {
            keep: 0.85,
            swap_mode: SwapMode::SameTimeOfDay,
            tick_size: Some(0.25),
            ..Default::default()
        };
        let raw = make_synthetics_parallel(&md, 3, &cfg, 7);
        let curves: Vec<MarketData> = raw.iter().filter_map(|(_, c, _)| c.clone()).collect();
        assert_eq!(curves.len(), 3);

        let meta = SyntheticBankMeta {
            version: 1,
            symbol: md.symbol.clone(),
            timeframe_minutes: md.timeframe_minutes,
            rows: md.len(),
            count: curves.len(),
            keep: cfg.keep,
            swap_mode: cfg.swap_mode,
            tick_size: cfg.tick_size,
            seed_base: 7,
            source_csv: "data/MNQ_15min_2024_2026_sample.csv".to_string(),
            attempts: raw.iter().map(|(_, _, a)| *a).collect(),
        };

        let tmp = std::env::temp_dir();
        let bank_path = tmp.join("helixquant_test_bank.hqsynth");
        save_synthetic_bank(&bank_path, &curves, &meta).unwrap();

        let meta_only = read_synthetic_bank_meta(&bank_path).unwrap();
        assert_eq!(meta_only.count, 3);
        assert_eq!(meta_only.rows, 1200);
        assert_eq!(meta_only.swap_mode, SwapMode::SameTimeOfDay);

        let (loaded_meta, loaded_curves) = load_synthetic_bank(&bank_path).unwrap();
        assert_eq!(loaded_meta.count, 3);
        assert_eq!(loaded_curves.len(), 3);
        assert_eq!(loaded_curves[0].close, curves[0].close);
        assert_eq!(loaded_curves[1].volume, curves[1].volume);
        assert_eq!(loaded_curves[2].timestamps, curves[2].timestamps);

        // CSV export roundtrip
        let csv_out = tmp.join("helixquant_test_synth_001.csv");
        export_market_data_csv(&loaded_curves[0], &csv_out).unwrap();
        let reloaded_csv = load_csv(&csv_out, Some("MNQ")).unwrap();
        assert_eq!(reloaded_csv.len(), 1200);
        assert!((reloaded_csv.close[10] - loaded_curves[0].close[10]).abs() < 1e-9);

        // Parallel strategy evaluation on bank slice
        let genome = StrategyGenome {
            schema_version: CURRENT_SCHEMA_VERSION.to_string(),
            direction: TradeDirection::LongOnly,
            entry_long: Some(BoolExpr::Cmp {
                left: SeriesRef { indicator: "Close".into(), params: vec![], shift: 0 },
                op: CmpOp::Gt,
                right: Operand::Series(SeriesRef { indicator: "Open".into(), params: vec![], shift: 0 }),
            }),
            entry_short: None,
            exit_long: None,
            exit_short: None,
            risk: RiskParams {
                stop_loss: StopSpec::Ticks(20),
                take_profit: StopSpec::Ticks(40),
                ..Default::default()
            },
            session: SessionFilter::default(),
        };
        let bt_cfg = BacktestConfig {
            instrument: InstrumentSpec::mnq(),
            warmup_bars: 20,
            ..Default::default()
        };
        let reg = IndicatorRegistry::with_builtins();
        let eval = evaluate_genome_on_bank(&loaded_curves, &genome, &bt_cfg, &reg, Some(0), Some(800)).unwrap();
        assert_eq!(eval.count, 3);
        assert_eq!(eval.per_curve_net_profit.len(), 3);
        assert!(eval.sharpe.mean.is_finite());

        let cmp = compare_synthetic_bank(&bank_path, &md, &[1, 3], 200, 50).unwrap();
        assert_eq!(cmp.curves.len(), 2);
        assert_eq!(cmp.curves[0].curve_index, 1);
        assert_eq!(cmp.curves[1].curve_index, 3);
        assert!(cmp.curves[0].ks_d <= 0.10);
        assert_eq!(cmp.curves[0].zoom_volume.len(), 50);

        let _ = std::fs::remove_file(&bank_path);
        let _ = std::fs::remove_file(&csv_out);
    }

    #[test]
    fn test_make_synthetics_parallel_with_progress_emits_quality() {
        let md = sample_mnq_slice(1500);
        let cfg = SyntheticConfig {
            keep: 0.85,
            swap_mode: SwapMode::SameTimeOfDay,
            tick_size: Some(0.25),
            ..Default::default()
        };
        let events = std::sync::Mutex::new(Vec::new());
        let raw = make_synthetics_parallel_with_progress(&md, 3, &cfg, 11, |evt| {
            events.lock().unwrap().push(evt.clone());
        });
        assert_eq!(raw.len(), 3);
        let evts = events.into_inner().unwrap();
        assert_eq!(evts.len(), 3);
        for evt in &evts {
            assert_eq!(evt.total, 3);
            assert!(evt.completed >= 1 && evt.completed <= 3);
            assert!(evt.passed);
            let q = evt.quality.expect("expected quality metrics");
            assert!(q.ks_d < q.ks_dmax);
            assert!(q.acf_ret > q.acf_ret_min);
            assert!(q.acf_sq > q.acf_sq_min);
        }
    }

    #[test]
    fn test_unlimited_max_attempts_switches_seeds_until_count_reached() {
        let md = sample_mnq_slice(1500);
        let cfg = SyntheticConfig {
            keep: 0.85,
            swap_mode: SwapMode::SameTimeOfDay,
            tick_size: Some(0.25),
            max_attempts: 0,
            seed_attempt_limit: 1,
            ..Default::default()
        };
        let events = std::sync::Mutex::new(Vec::new());
        let raw = make_synthetics_parallel_with_progress(&md, 4, &cfg, 100, |evt| {
            events.lock().unwrap().push(evt.clone());
        });
        assert_eq!(raw.len(), 4);
        assert!(raw.iter().all(|(_, opt, _)| opt.is_some()));
        let evts = events.into_inner().unwrap();
        assert_eq!(evts.iter().filter(|e| e.passed).count(), 4);
    }
}
