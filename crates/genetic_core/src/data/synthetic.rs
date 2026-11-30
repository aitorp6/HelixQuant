use crate::data::MarketData;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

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
    #[serde(default = "default_max_attempts")]
    pub max_attempts: usize,
}

fn default_keep() -> f64 { 0.85 }
fn default_ks_p() -> f64 { KS_P }
fn default_acf_ret() -> f64 { ACF_RET }
fn default_acf_sq() -> f64 { ACF_SQ }
fn default_max_attempts() -> usize { MAX_ATTEMPTS }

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
        let f1 = ((i + 1) as f64) / (n1 as f64);
        let f2 = ((j + 1) as f64) / (n2 as f64);
        if a_sorted[i] <= b[j] {
            let diff = (f1 - (j as f64) / (n2 as f64)).abs();
            if diff > d {
                d = diff;
            }
            i += 1;
        } else {
            let diff = ((i as f64) / (n1 as f64) - f2).abs();
            if diff > d {
                d = diff;
            }
            j += 1;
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

pub fn valid_synthetic(y: &MarketData, ctx: &SynthContext) -> bool {
    valid_synthetic_with_config(y, ctx, &SyntheticConfig::default())
}

pub fn valid_synthetic_with_config(
    y: &MarketData,
    ctx: &SynthContext,
    cfg: &SyntheticConfig,
) -> bool {
    let r = log_returns(&y.close);
    let dmax = if (cfg.ks_p - KS_P).abs() < 1e-12 {
        ctx.dmax
    } else {
        ks_dmax(ctx.ret_orig_sorted.len(), r.len(), cfg.ks_p)
    };
    if ks_d_presorted(&ctx.ret_orig_sorted, &r) >= dmax {
        return false;
    }
    if pearson(&ctx.acf_ret, &acf(&r, LAGS)) <= cfg.acf_ret_min {
        return false;
    }
    if pearson(&ctx.acf_sq, &acf(&sq(&r), LAGS)) <= cfg.acf_sq_min {
        return false;
    }
    true
}

pub fn make_synthetic(
    s: &MarketData,
    ctx: &SynthContext,
    cfg: &SyntheticConfig,
    seed_base: u32,
    k: u32,
) -> (Option<MarketData>, usize) {
    let mut rng = Mulberry32::new(seed_base.wrapping_add(k));
    let mut attempts = 0usize;

    while attempts < cfg.max_attempts {
        attempts += 1;
        let y = one_synthetic(s, ctx, cfg.keep, cfg.swap_mode, cfg.tick_size, &mut rng);
        if valid_synthetic_with_config(&y, ctx, cfg) {
            return (Some(y), attempts);
        }
    }
    (None, attempts)
}

pub fn make_synthetics_parallel(
    s: &MarketData,
    count: usize,
    cfg: &SyntheticConfig,
    seed_base: u32,
) -> Vec<(u32, Option<MarketData>, usize)> {
    let ctx = SynthContext::new(s);
    (0..count as u32)
        .into_par_iter()
        .map(|k| {
            let (synth, attempts) = make_synthetic(s, &ctx, cfg, seed_base, k + 1);
            (k + 1, synth, attempts)
        })
        .collect()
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
}
