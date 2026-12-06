use crate::data::MarketData;
use crate::indicators::{IndicatorMetadata, IndicatorPlugin, IndicatorRegistry, ParamSpec, SeriesDomain};

pub fn register_all(registry: &mut IndicatorRegistry) {
    registry.register(Box::new(OpenInd));
    registry.register(Box::new(HighInd));
    registry.register(Box::new(LowInd));
    registry.register(Box::new(CloseInd));
    registry.register(Box::new(VolumeInd));
    registry.register(Box::new(BarRangeInd));

    registry.register(Box::new(SmaInd));
    registry.register(Box::new(EmaInd));
    registry.register(Box::new(WmaInd));

    registry.register(Box::new(RsiInd));
    registry.register(Box::new(AtrInd));
    registry.register(Box::new(AtrSmaInd));
    registry.register(Box::new(AdxInd));

    registry.register(Box::new(BbUpperInd));
    registry.register(Box::new(BbMidInd));
    registry.register(Box::new(BbLowerInd));
    registry.register(Box::new(BbWidthInd));

    registry.register(Box::new(KeltnerUpperInd));
    registry.register(Box::new(KeltnerLowerInd));
    registry.register(Box::new(DonchianHighInd));
    registry.register(Box::new(DonchianLowInd));

    registry.register(Box::new(MacdLineInd));
    registry.register(Box::new(MacdSignalInd));
    registry.register(Box::new(MacdHistInd));

    registry.register(Box::new(StochKInd));
    registry.register(Box::new(StochDInd));
    registry.register(Box::new(RocInd));
    registry.register(Box::new(CciInd));

    registry.register(Box::new(VwapInd));
    registry.register(Box::new(PrevSessionHighInd));
    registry.register(Box::new(PrevSessionLowInd));
    registry.register(Box::new(VolumeSmaInd));

    registry.register(Box::new(ZScoreCloseInd));
    registry.register(Box::new(PpoInd));
    registry.register(Box::new(AtrPctInd));
    registry.register(Box::new(DiPlusInd));
    registry.register(Box::new(DiMinusInd));
    registry.register(Box::new(MfiInd));
    registry.register(Box::new(SupertrendInd));
    registry.register(Box::new(RelativeVolumeInd));
    registry.register(Box::new(HighestPrevInd));
    registry.register(Box::new(LowestPrevInd));

    // Additional technical indicators
    registry.register(Box::new(HmaInd));
    registry.register(Box::new(KamaInd));
    registry.register(Box::new(ParabolicSarInd));
    registry.register(Box::new(VwapUpperInd));
    registry.register(Box::new(VwapLowerInd));
    registry.register(Box::new(WilliamsRInd));
    registry.register(Box::new(ChaikinVolInd));
    registry.register(Box::new(SqueezeMomentumInd));
    registry.register(Box::new(IchimokuTenkanInd));
    registry.register(Box::new(IchimokuKijunInd));

    // Candlestick pattern primitives (SeriesDomain::Pattern, 1.0 or 0.0)
    registry.register(Box::new(BullishEngulfingInd));
    registry.register(Box::new(BearishEngulfingInd));
    registry.register(Box::new(HammerInd));
    registry.register(Box::new(ShootingStarInd));
    registry.register(Box::new(DojiInd));
    registry.register(Box::new(InsideBarInd));
    registry.register(Box::new(OutsideBarInd));
    registry.register(Box::new(BullishThreeBarReversalInd));
    registry.register(Box::new(BearishThreeBarReversalInd));
    registry.register(Box::new(SessionGapUpInd));
    registry.register(Box::new(SessionGapDownInd));
}

// --- Math helpers shared across indicators ---

pub fn compute_sma(src: &[f64], period: usize) -> Vec<f64> {
    let n = src.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 || n < period {
        return out;
    }
    let mut sum = 0.0;
    let mut nan_count = 0usize;
    for i in 0..period {
        if src[i].is_nan() {
            nan_count += 1;
        } else {
            sum += src[i];
        }
    }
    if nan_count == 0 {
        out[period - 1] = sum / period as f64;
    }
    for i in period..n {
        let old = src[i - period];
        let cur = src[i];
        if old.is_nan() {
            nan_count -= 1;
        } else {
            sum -= old;
        }
        if cur.is_nan() {
            nan_count += 1;
        } else {
            sum += cur;
        }
        if nan_count == 0 {
            out[i] = sum / period as f64;
        }
    }
    out
}

pub fn compute_ema(src: &[f64], period: usize) -> Vec<f64> {
    let n = src.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 {
        return out;
    }
    // Find first index where `period` consecutive non-NaN values end
    let mut first_valid = None;
    let mut run = 0usize;
    for (i, &v) in src.iter().enumerate() {
        if v.is_nan() {
            run = 0;
        } else {
            run += 1;
            if run == period {
                first_valid = Some(i);
                break;
            }
        }
    }
    let Some(start_idx) = first_valid else {
        return out;
    };
    let seed: f64 = src[start_idx + 1 - period..=start_idx].iter().sum::<f64>() / period as f64;
    out[start_idx] = seed;
    let alpha = 2.0 / (period as f64 + 1.0);
    let mut prev = seed;
    for i in (start_idx + 1)..n {
        if src[i].is_nan() {
            out[i] = f64::NAN;
        } else {
            prev = src[i] * alpha + prev * (1.0 - alpha);
            out[i] = prev;
        }
    }
    out
}

pub fn compute_wma(src: &[f64], period: usize) -> Vec<f64> {
    let n = src.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 || n < period {
        return out;
    }
    let denom = (period * (period + 1) / 2) as f64;
    for i in (period - 1)..n {
        let mut num = 0.0;
        let mut valid = true;
        for j in 0..period {
            let v = src[i + 1 - period + j];
            if v.is_nan() {
                valid = false;
                break;
            }
            num += v * (j + 1) as f64;
        }
        if valid {
            out[i] = num / denom;
        }
    }
    out
}

pub fn compute_rsi(close: &[f64], period: usize) -> Vec<f64> {
    let n = close.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 || n <= period {
        return out;
    }
    let p = period as f64;
    let mut sum_gain = 0.0;
    let mut sum_loss = 0.0;
    for i in 1..=period {
        let d = close[i] - close[i - 1];
        if d > 0.0 {
            sum_gain += d;
        } else {
            sum_loss -= d;
        }
    }
    let mut avg_gain = sum_gain / p;
    let mut avg_loss = sum_loss / p;
    out[period] = if avg_loss == 0.0 {
        if avg_gain == 0.0 { 50.0 } else { 100.0 }
    } else {
        100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    };
    for i in (period + 1)..n {
        let d = close[i] - close[i - 1];
        let g = if d > 0.0 { d } else { 0.0 };
        let l = if d < 0.0 { -d } else { 0.0 };
        avg_gain = (avg_gain * (p - 1.0) + g) / p;
        avg_loss = (avg_loss * (p - 1.0) + l) / p;
        out[i] = if avg_loss == 0.0 {
            if avg_gain == 0.0 { 50.0 } else { 100.0 }
        } else {
            100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
        };
    }
    out
}

pub fn compute_atr(data: &MarketData, period: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 || n < period {
        return out;
    }
    let mut tr = Vec::with_capacity(n);
    tr.push(data.high[0] - data.low[0]);
    for i in 1..n {
        let hl = data.high[i] - data.low[i];
        let hc = (data.high[i] - data.close[i - 1]).abs();
        let lc = (data.low[i] - data.close[i - 1]).abs();
        tr.push(hl.max(hc).max(lc));
    }
    let p = period as f64;
    let mut atr = tr[0..period].iter().sum::<f64>() / p;
    out[period - 1] = atr;
    for i in period..n {
        atr = (atr * (p - 1.0) + tr[i]) / p;
        out[i] = atr;
    }
    out
}

pub fn compute_adx(data: &MarketData, period: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 || n < 2 * period {
        return out;
    }
    let p = period as f64;
    let mut tr_s = 0.0;
    let mut dm_plus_s = 0.0;
    let mut dm_minus_s = 0.0;
    let mut dx_series = vec![f64::NAN; n];

    for i in 1..n {
        let hl = data.high[i] - data.low[i];
        let hc = (data.high[i] - data.close[i - 1]).abs();
        let lc = (data.low[i] - data.close[i - 1]).abs();
        let tr = hl.max(hc).max(lc);

        let up = data.high[i] - data.high[i - 1];
        let dn = data.low[i - 1] - data.low[i];
        let dm_p = if up > dn && up > 0.0 { up } else { 0.0 };
        let dm_m = if dn > up && dn > 0.0 { dn } else { 0.0 };

        if i <= period {
            tr_s += tr;
            dm_plus_s += dm_p;
            dm_minus_s += dm_m;
            if i == period && tr_s > 0.0 {
                let di_p = 100.0 * dm_plus_s / tr_s;
                let di_m = 100.0 * dm_minus_s / tr_s;
                let sum_di = di_p + di_m;
                dx_series[i] = if sum_di > 0.0 { 100.0 * (di_p - di_m).abs() / sum_di } else { 0.0 };
            } else if i == period {
                dx_series[i] = 0.0;
            }
        } else {
            tr_s = tr_s - (tr_s / p) + tr;
            dm_plus_s = dm_plus_s - (dm_plus_s / p) + dm_p;
            dm_minus_s = dm_minus_s - (dm_minus_s / p) + dm_m;
            if tr_s > 0.0 {
                let di_p = 100.0 * dm_plus_s / tr_s;
                let di_m = 100.0 * dm_minus_s / tr_s;
                let sum_di = di_p + di_m;
                dx_series[i] = if sum_di > 0.0 { 100.0 * (di_p - di_m).abs() / sum_di } else { 0.0 };
            } else {
                dx_series[i] = 0.0;
            }
        }
    }

    let first_adx = 2 * period - 1;
    let seed: f64 = dx_series[period..=first_adx].iter().sum::<f64>() / p;
    let mut adx = seed;
    out[first_adx] = adx;
    for i in (first_adx + 1)..n {
        adx = (adx * (p - 1.0) + dx_series[i]) / p;
        out[i] = adx;
    }
    out
}

fn compute_bb(close: &[f64], period: usize, mult: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = close.len();
    let mut upper = vec![f64::NAN; n];
    let mut mid = vec![f64::NAN; n];
    let mut lower = vec![f64::NAN; n];
    if period == 0 || n < period {
        return (upper, mid, lower);
    }
    let p = period as f64;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for i in 0..period {
        sum += close[i];
        sum_sq += close[i] * close[i];
    }
    for i in (period - 1)..n {
        if i >= period {
            let old = close[i - period];
            let cur = close[i];
            sum += cur - old;
            sum_sq += cur * cur - old * old;
        }
        let m = sum / p;
        let var = ((sum_sq / p) - m * m).max(0.0);
        let sd = var.sqrt();
        mid[i] = m;
        upper[i] = m + mult * sd;
        lower[i] = m - mult * sd;
    }
    (upper, mid, lower)
}

fn compute_macd(close: &[f64], fast: usize, slow: usize, signal_p: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = close.len();
    let ema_f = compute_ema(close, fast);
    let ema_s = compute_ema(close, slow);
    let mut line = vec![f64::NAN; n];
    for i in 0..n {
        if !ema_f[i].is_nan() && !ema_s[i].is_nan() {
            line[i] = ema_f[i] - ema_s[i];
        }
    }
    let sig = compute_ema(&line, signal_p);
    let mut hist = vec![f64::NAN; n];
    for i in 0..n {
        if !line[i].is_nan() && !sig[i].is_nan() {
            hist[i] = line[i] - sig[i];
        }
    }
    (line, sig, hist)
}

fn compute_stoch(data: &MarketData, k_period: usize, d_period: usize) -> (Vec<f64>, Vec<f64>) {
    let n = data.len();
    let mut k = vec![f64::NAN; n];
    if k_period == 0 || n < k_period {
        return (k.clone(), k);
    }
    for i in (k_period - 1)..n {
        let mut hh = f64::NEG_INFINITY;
        let mut ll = f64::INFINITY;
        for j in (i + 1 - k_period)..=i {
            if data.high[j] > hh { hh = data.high[j]; }
            if data.low[j] < ll { ll = data.low[j]; }
        }
        let rng = hh - ll;
        k[i] = if rng > 0.0 { 100.0 * (data.close[i] - ll) / rng } else { 50.0 };
    }
    let d = compute_sma(&k, d_period);
    (k, d)
}

// --- Plugin Implementations ---

macro_rules! simple_price_ind {
    ($struct_name:ident, $ind_name:expr, $domain:expr, $field:ident) => {
        pub struct $struct_name;
        impl IndicatorPlugin for $struct_name {
            fn metadata(&self) -> IndicatorMetadata {
                IndicatorMetadata {
                    name: $ind_name.to_string(),
                    domain: $domain,
                    param_names: vec![],
                    default_param_sets: vec![vec![]],
                    min_warmup_hint: 1,
                    param_specs: vec![],
                }
            }
            fn compute(&self, data: &MarketData, _params: &[f64]) -> Vec<f64> {
                data.$field.clone()
            }
        }
    };
}

simple_price_ind!(OpenInd, "Open", SeriesDomain::Price, open);
simple_price_ind!(HighInd, "High", SeriesDomain::Price, high);
simple_price_ind!(LowInd, "Low", SeriesDomain::Price, low);
simple_price_ind!(CloseInd, "Close", SeriesDomain::Price, close);
simple_price_ind!(VolumeInd, "Volume", SeriesDomain::Volume, volume);

pub struct BarRangeInd;
impl IndicatorPlugin for BarRangeInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "BarRange".to_string(),
            domain: SeriesDomain::Volatility,
            param_names: vec![],
            default_param_sets: vec![vec![]],
            min_warmup_hint: 1,
            param_specs: vec![],
        }
    }
    fn compute(&self, data: &MarketData, _params: &[f64]) -> Vec<f64> {
        (0..data.len()).map(|i| data.high[i] - data.low[i]).collect()
    }
}

fn period_spec(min: f64, max: f64) -> ParamSpec {
    ParamSpec {
        name: "period".to_string(),
        min,
        max,
        is_int: true,
    }
}

pub struct SmaInd;
impl IndicatorPlugin for SmaInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "SMA".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string()],
            default_param_sets: vec![vec![10.0], vec![20.0], vec![50.0], vec![100.0], vec![200.0]],
            min_warmup_hint: 200,
            param_specs: vec![period_spec(2.0, 300.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_sma(&data.close, params[0].round() as usize)
    }
}

pub struct EmaInd;
impl IndicatorPlugin for EmaInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "EMA".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string()],
            default_param_sets: vec![vec![9.0], vec![12.0], vec![21.0], vec![50.0], vec![200.0]],
            min_warmup_hint: 200,
            param_specs: vec![period_spec(2.0, 300.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_ema(&data.close, params[0].round() as usize)
    }
}

pub struct WmaInd;
impl IndicatorPlugin for WmaInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "WMA".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string()],
            default_param_sets: vec![vec![10.0], vec![20.0], vec![50.0]],
            min_warmup_hint: 50,
            param_specs: vec![period_spec(2.0, 200.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_wma(&data.close, params[0].round() as usize)
    }
}

pub struct RsiInd;
impl IndicatorPlugin for RsiInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "RSI".to_string(),
            domain: SeriesDomain::Oscillator100,
            param_names: vec!["period".to_string()],
            default_param_sets: vec![vec![7.0], vec![14.0], vec![21.0]],
            min_warmup_hint: 42,
            param_specs: vec![period_spec(2.0, 50.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_rsi(&data.close, params[0].round() as usize)
    }
}

pub struct AtrInd;
impl IndicatorPlugin for AtrInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "ATR".to_string(),
            domain: SeriesDomain::Volatility,
            param_names: vec!["period".to_string()],
            default_param_sets: vec![vec![7.0], vec![14.0], vec![21.0]],
            min_warmup_hint: 42,
            param_specs: vec![period_spec(2.0, 100.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_atr(data, params[0].round() as usize)
    }
}

pub struct AtrSmaInd;
impl IndicatorPlugin for AtrSmaInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "ATRSMA".to_string(),
            domain: SeriesDomain::Volatility,
            param_names: vec!["atr_period".to_string(), "sma_period".to_string()],
            default_param_sets: vec![vec![14.0, 20.0], vec![14.0, 50.0]],
            min_warmup_hint: 70,
            param_specs: vec![
                ParamSpec { name: "atr_period".to_string(), min: 2.0, max: 50.0, is_int: true },
                ParamSpec { name: "sma_period".to_string(), min: 5.0, max: 200.0, is_int: true },
            ],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let atr = compute_atr(data, params[0].round() as usize);
        compute_sma(&atr, params[1].round() as usize)
    }
}

pub struct AdxInd;
impl IndicatorPlugin for AdxInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "ADX".to_string(),
            domain: SeriesDomain::Oscillator100,
            param_names: vec!["period".to_string()],
            default_param_sets: vec![vec![14.0], vec![20.0]],
            min_warmup_hint: 45,
            param_specs: vec![period_spec(5.0, 50.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_adx(data, params[0].round() as usize)
    }
}

fn bb_specs() -> Vec<ParamSpec> {
    vec![
        period_spec(5.0, 100.0),
        ParamSpec { name: "mult".to_string(), min: 1.0, max: 3.5, is_int: false },
    ]
}

pub struct BbUpperInd;
impl IndicatorPlugin for BbUpperInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "BBUpper".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string(), "mult".to_string()],
            default_param_sets: vec![vec![20.0, 2.0], vec![20.0, 2.5]],
            min_warmup_hint: 50,
            param_specs: bb_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_bb(&data.close, params[0].round() as usize, params[1]).0
    }
}

pub struct BbMidInd;
impl IndicatorPlugin for BbMidInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "BBMid".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string(), "mult".to_string()],
            default_param_sets: vec![vec![20.0, 2.0]],
            min_warmup_hint: 50,
            param_specs: bb_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_bb(&data.close, params[0].round() as usize, params[1]).1
    }
}

pub struct BbLowerInd;
impl IndicatorPlugin for BbLowerInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "BBLower".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string(), "mult".to_string()],
            default_param_sets: vec![vec![20.0, 2.0], vec![20.0, 2.5]],
            min_warmup_hint: 50,
            param_specs: bb_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_bb(&data.close, params[0].round() as usize, params[1]).2
    }
}

pub struct BbWidthInd;
impl IndicatorPlugin for BbWidthInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "BBWidth".to_string(),
            domain: SeriesDomain::Volatility,
            param_names: vec!["period".to_string(), "mult".to_string()],
            default_param_sets: vec![vec![20.0, 2.0]],
            min_warmup_hint: 50,
            param_specs: bb_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let (u, m, l) = compute_bb(&data.close, params[0].round() as usize, params[1]);
        (0..data.len())
            .map(|i| {
                if u[i].is_nan() || m[i].is_nan() || l[i].is_nan() || m[i].abs() < 1e-12 {
                    f64::NAN
                } else {
                    (u[i] - l[i]) / m[i]
                }
            })
            .collect()
    }
}

pub struct KeltnerUpperInd;
impl IndicatorPlugin for KeltnerUpperInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "KeltnerUpper".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string(), "mult".to_string()],
            default_param_sets: vec![vec![20.0, 1.5], vec![20.0, 2.0]],
            min_warmup_hint: 50,
            param_specs: bb_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let mult = params[1];
        let ema = compute_ema(&data.close, p);
        let atr = compute_atr(data, p);
        (0..data.len()).map(|i| ema[i] + mult * atr[i]).collect()
    }
}

pub struct KeltnerLowerInd;
impl IndicatorPlugin for KeltnerLowerInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "KeltnerLower".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string(), "mult".to_string()],
            default_param_sets: vec![vec![20.0, 1.5], vec![20.0, 2.0]],
            min_warmup_hint: 50,
            param_specs: bb_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let mult = params[1];
        let ema = compute_ema(&data.close, p);
        let atr = compute_atr(data, p);
        (0..data.len()).map(|i| ema[i] - mult * atr[i]).collect()
    }
}

pub struct DonchianHighInd;
impl IndicatorPlugin for DonchianHighInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "DonchianHigh".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string()],
            default_param_sets: vec![vec![10.0], vec![20.0], vec![50.0]],
            min_warmup_hint: 50,
            param_specs: vec![period_spec(2.0, 200.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || n < p { return out; }
        for i in (p - 1)..n {
            let mut hh = f64::NEG_INFINITY;
            for j in (i + 1 - p)..=i {
                if data.high[j] > hh { hh = data.high[j]; }
            }
            out[i] = hh;
        }
        out
    }
}

pub struct DonchianLowInd;
impl IndicatorPlugin for DonchianLowInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "DonchianLow".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".to_string()],
            default_param_sets: vec![vec![10.0], vec![20.0], vec![50.0]],
            min_warmup_hint: 50,
            param_specs: vec![period_spec(2.0, 200.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || n < p { return out; }
        for i in (p - 1)..n {
            let mut ll = f64::INFINITY;
            for j in (i + 1 - p)..=i {
                if data.low[j] < ll { ll = data.low[j]; }
            }
            out[i] = ll;
        }
        out
    }
}

fn macd_specs() -> Vec<ParamSpec> {
    vec![
        ParamSpec { name: "fast".to_string(), min: 4.0, max: 30.0, is_int: true },
        ParamSpec { name: "slow".to_string(), min: 15.0, max: 60.0, is_int: true },
        ParamSpec { name: "signal".to_string(), min: 3.0, max: 20.0, is_int: true },
    ]
}

pub struct MacdLineInd;
impl IndicatorPlugin for MacdLineInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "MACDLine".to_string(),
            domain: SeriesDomain::OscillatorCentered,
            param_names: vec!["fast".into(), "slow".into(), "signal".into()],
            default_param_sets: vec![vec![12.0, 26.0, 9.0]],
            min_warmup_hint: 60,
            param_specs: macd_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_macd(&data.close, params[0].round() as usize, params[1].round() as usize, params[2].round() as usize).0
    }
}

pub struct MacdSignalInd;
impl IndicatorPlugin for MacdSignalInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "MACDSignal".to_string(),
            domain: SeriesDomain::OscillatorCentered,
            param_names: vec!["fast".into(), "slow".into(), "signal".into()],
            default_param_sets: vec![vec![12.0, 26.0, 9.0]],
            min_warmup_hint: 60,
            param_specs: macd_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_macd(&data.close, params[0].round() as usize, params[1].round() as usize, params[2].round() as usize).1
    }
}

pub struct MacdHistInd;
impl IndicatorPlugin for MacdHistInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "MACDHist".to_string(),
            domain: SeriesDomain::OscillatorCentered,
            param_names: vec!["fast".into(), "slow".into(), "signal".into()],
            default_param_sets: vec![vec![12.0, 26.0, 9.0]],
            min_warmup_hint: 60,
            param_specs: macd_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_macd(&data.close, params[0].round() as usize, params[1].round() as usize, params[2].round() as usize).2
    }
}

fn stoch_specs() -> Vec<ParamSpec> {
    vec![
        ParamSpec { name: "k_period".to_string(), min: 5.0, max: 30.0, is_int: true },
        ParamSpec { name: "d_period".to_string(), min: 2.0, max: 10.0, is_int: true },
    ]
}

pub struct StochKInd;
impl IndicatorPlugin for StochKInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "StochK".to_string(),
            domain: SeriesDomain::Oscillator100,
            param_names: vec!["k_period".into(), "d_period".into()],
            default_param_sets: vec![vec![14.0, 3.0]],
            min_warmup_hint: 30,
            param_specs: stoch_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_stoch(data, params[0].round() as usize, params[1].round() as usize).0
    }
}

pub struct StochDInd;
impl IndicatorPlugin for StochDInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "StochD".to_string(),
            domain: SeriesDomain::Oscillator100,
            param_names: vec!["k_period".into(), "d_period".into()],
            default_param_sets: vec![vec![14.0, 3.0]],
            min_warmup_hint: 30,
            param_specs: stoch_specs(),
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_stoch(data, params[0].round() as usize, params[1].round() as usize).1
    }
}

pub struct RocInd;
impl IndicatorPlugin for RocInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "ROC".to_string(),
            domain: SeriesDomain::OscillatorCentered,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![10.0], vec![20.0]],
            min_warmup_hint: 25,
            param_specs: vec![period_spec(2.0, 100.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || n <= p { return out; }
        for i in p..n {
            let prev = data.close[i - p];
            if prev.abs() > 1e-12 {
                out[i] = 100.0 * (data.close[i] - prev) / prev;
            }
        }
        out
    }
}

pub struct CciInd;
impl IndicatorPlugin for CciInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "CCI".to_string(),
            domain: SeriesDomain::OscillatorCentered,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![14.0], vec![20.0]],
            min_warmup_hint: 30,
            param_specs: vec![period_spec(5.0, 60.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || n < p { return out; }
        let tp: Vec<f64> = (0..n)
            .map(|i| (data.high[i] + data.low[i] + data.close[i]) / 3.0)
            .collect();
        let sma = compute_sma(&tp, p);
        for i in (p - 1)..n {
            let m = sma[i];
            let mut dev = 0.0;
            for j in (i + 1 - p)..=i {
                dev += (tp[j] - m).abs();
            }
            dev /= p as f64;
            out[i] = if dev > 1e-12 {
                (tp[i] - m) / (0.015 * dev)
            } else {
                0.0
            };
        }
        out
    }
}

pub struct VwapInd;
impl IndicatorPlugin for VwapInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "VWAP".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec![],
            default_param_sets: vec![vec![]],
            min_warmup_hint: 1,
            param_specs: vec![],
        }
    }
    fn compute(&self, data: &MarketData, _params: &[f64]) -> Vec<f64> {
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        let mut cum_pv = 0.0;
        let mut cum_vol = 0.0;
        let mut prev_day = u32::MAX;
        for i in 0..n {
            if data.day_index[i] != prev_day {
                cum_pv = 0.0;
                cum_vol = 0.0;
                prev_day = data.day_index[i];
            }
            let tp = (data.high[i] + data.low[i] + data.close[i]) / 3.0;
            let v = data.volume[i];
            cum_pv += tp * v;
            cum_vol += v;
            out[i] = if cum_vol > 0.0 { cum_pv / cum_vol } else { tp };
        }
        out
    }
}

pub struct PrevSessionHighInd;
impl IndicatorPlugin for PrevSessionHighInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "PrevSessionHigh".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec![],
            default_param_sets: vec![vec![]],
            min_warmup_hint: 30,
            param_specs: vec![],
        }
    }
    fn compute(&self, data: &MarketData, _params: &[f64]) -> Vec<f64> {
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if n == 0 { return out; }
        let mut prev_day = data.day_index[0];
        let mut cur_hi = data.high[0];
        let mut prev_hi = f64::NAN;
        for i in 0..n {
            if data.day_index[i] != prev_day {
                prev_hi = cur_hi;
                cur_hi = data.high[i];
                prev_day = data.day_index[i];
            } else if data.high[i] > cur_hi {
                cur_hi = data.high[i];
            }
            out[i] = prev_hi;
        }
        out
    }
}

pub struct PrevSessionLowInd;
impl IndicatorPlugin for PrevSessionLowInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "PrevSessionLow".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec![],
            default_param_sets: vec![vec![]],
            min_warmup_hint: 30,
            param_specs: vec![],
        }
    }
    fn compute(&self, data: &MarketData, _params: &[f64]) -> Vec<f64> {
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if n == 0 { return out; }
        let mut prev_day = data.day_index[0];
        let mut cur_lo = data.low[0];
        let mut prev_lo = f64::NAN;
        for i in 0..n {
            if data.day_index[i] != prev_day {
                prev_lo = cur_lo;
                cur_lo = data.low[i];
                prev_day = data.day_index[i];
            } else if data.low[i] < cur_lo {
                cur_lo = data.low[i];
            }
            out[i] = prev_lo;
        }
        out
    }
}

pub struct VolumeSmaInd;
impl IndicatorPlugin for VolumeSmaInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "VolumeSMA".to_string(),
            domain: SeriesDomain::Volume,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![10.0], vec![20.0], vec![50.0]],
            min_warmup_hint: 50,
            param_specs: vec![period_spec(2.0, 200.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_sma(&data.volume, params[0].round() as usize)
    }
}

fn compute_di(data: &MarketData, period: usize) -> (Vec<f64>, Vec<f64>) {
    let n = data.len();
    let mut di_plus = vec![f64::NAN; n];
    let mut di_minus = vec![f64::NAN; n];
    if period == 0 || n <= period {
        return (di_plus, di_minus);
    }
    let p = period as f64;
    let mut tr_s = 0.0;
    let mut dm_plus_s = 0.0;
    let mut dm_minus_s = 0.0;
    for i in 1..n {
        let hl = data.high[i] - data.low[i];
        let hc = (data.high[i] - data.close[i - 1]).abs();
        let lc = (data.low[i] - data.close[i - 1]).abs();
        let tr = hl.max(hc).max(lc);
        let up = data.high[i] - data.high[i - 1];
        let dn = data.low[i - 1] - data.low[i];
        let dm_p = if up > dn && up > 0.0 { up } else { 0.0 };
        let dm_m = if dn > up && dn > 0.0 { dn } else { 0.0 };
        if i <= period {
            tr_s += tr;
            dm_plus_s += dm_p;
            dm_minus_s += dm_m;
            if i == period {
                if tr_s > 0.0 {
                    di_plus[i] = 100.0 * dm_plus_s / tr_s;
                    di_minus[i] = 100.0 * dm_minus_s / tr_s;
                } else {
                    di_plus[i] = 0.0;
                    di_minus[i] = 0.0;
                }
            }
        } else {
            tr_s = tr_s - (tr_s / p) + tr;
            dm_plus_s = dm_plus_s - (dm_plus_s / p) + dm_p;
            dm_minus_s = dm_minus_s - (dm_minus_s / p) + dm_m;
            if tr_s > 0.0 {
                di_plus[i] = 100.0 * dm_plus_s / tr_s;
                di_minus[i] = 100.0 * dm_minus_s / tr_s;
            } else {
                di_plus[i] = 0.0;
                di_minus[i] = 0.0;
            }
        }
    }
    (di_plus, di_minus)
}

pub struct ZScoreCloseInd;
impl IndicatorPlugin for ZScoreCloseInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "ZScoreClose".to_string(),
            domain: SeriesDomain::OscillatorCentered,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![20.0], vec![50.0]],
            min_warmup_hint: 50,
            param_specs: vec![period_spec(5.0, 200.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || n < p { return out; }
        let pf = p as f64;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for i in 0..p {
            sum += data.close[i];
            sum_sq += data.close[i] * data.close[i];
        }
        for i in (p - 1)..n {
            if i >= p {
                let old = data.close[i - p];
                let cur = data.close[i];
                sum += cur - old;
                sum_sq += cur * cur - old * old;
            }
            let m = sum / pf;
            let sd = ((sum_sq / pf) - m * m).max(0.0).sqrt();
            out[i] = if sd > 1e-12 { (data.close[i] - m) / sd } else { 0.0 };
        }
        out
    }
}

pub struct PpoInd;
impl IndicatorPlugin for PpoInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "PPO".to_string(),
            domain: SeriesDomain::OscillatorCentered,
            param_names: vec!["fast".into(), "slow".into()],
            default_param_sets: vec![vec![12.0, 26.0]],
            min_warmup_hint: 60,
            param_specs: vec![
                ParamSpec { name: "fast".to_string(), min: 4.0, max: 30.0, is_int: true },
                ParamSpec { name: "slow".to_string(), min: 15.0, max: 60.0, is_int: true },
            ],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let ef = compute_ema(&data.close, params[0].round() as usize);
        let es = compute_ema(&data.close, params[1].round() as usize);
        (0..data.len())
            .map(|i| {
                if !ef[i].is_nan() && !es[i].is_nan() && es[i].abs() > 1e-12 {
                    100.0 * (ef[i] - es[i]) / es[i]
                } else {
                    f64::NAN
                }
            })
            .collect()
    }
}

pub struct AtrPctInd;
impl IndicatorPlugin for AtrPctInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "ATRPct".to_string(),
            domain: SeriesDomain::Volatility,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![14.0], vec![21.0]],
            min_warmup_hint: 42,
            param_specs: vec![period_spec(2.0, 100.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let atr = compute_atr(data, params[0].round() as usize);
        (0..data.len())
            .map(|i| {
                if !atr[i].is_nan() && data.close[i].abs() > 1e-12 {
                    100.0 * atr[i] / data.close[i]
                } else {
                    f64::NAN
                }
            })
            .collect()
    }
}

pub struct DiPlusInd;
impl IndicatorPlugin for DiPlusInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "DIPlus".to_string(),
            domain: SeriesDomain::Oscillator100,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![14.0], vec![20.0]],
            min_warmup_hint: 45,
            param_specs: vec![period_spec(5.0, 50.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_di(data, params[0].round() as usize).0
    }
}

pub struct DiMinusInd;
impl IndicatorPlugin for DiMinusInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "DIMinus".to_string(),
            domain: SeriesDomain::Oscillator100,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![14.0], vec![20.0]],
            min_warmup_hint: 45,
            param_specs: vec![period_spec(5.0, 50.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_di(data, params[0].round() as usize).1
    }
}

pub struct MfiInd;
impl IndicatorPlugin for MfiInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "MFI".to_string(),
            domain: SeriesDomain::Oscillator100,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![14.0], vec![21.0]],
            min_warmup_hint: 42,
            param_specs: vec![period_spec(2.0, 50.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || n <= p { return out; }
        let tp: Vec<f64> = (0..n).map(|i| (data.high[i] + data.low[i] + data.close[i]) / 3.0).collect();
        let raw_mf: Vec<f64> = (0..n).map(|i| tp[i] * data.volume[i]).collect();
        for i in p..n {
            let mut pos = 0.0;
            let mut neg = 0.0;
            for j in (i + 1 - p)..=i {
                if tp[j] > tp[j - 1] {
                    pos += raw_mf[j];
                } else if tp[j] < tp[j - 1] {
                    neg += raw_mf[j];
                }
            }
            out[i] = if neg == 0.0 {
                if pos == 0.0 { 50.0 } else { 100.0 }
            } else {
                100.0 - 100.0 / (1.0 + pos / neg)
            };
        }
        out
    }
}

pub struct SupertrendInd;
impl IndicatorPlugin for SupertrendInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "Supertrend".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".into(), "mult".into()],
            default_param_sets: vec![vec![10.0, 3.0], vec![14.0, 2.0]],
            min_warmup_hint: 50,
            param_specs: vec![
                period_spec(5.0, 50.0),
                ParamSpec { name: "mult".to_string(), min: 1.0, max: 5.0, is_int: false },
            ],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let mult = params[1];
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || n < p { return out; }
        let atr = compute_atr(data, p);
        let mut prev_upper = f64::NAN;
        let mut prev_lower = f64::NAN;
        let mut dir: i32 = 1;
        for i in (p - 1)..n {
            if atr[i].is_nan() { continue; }
            let hl2 = 0.5 * (data.high[i] + data.low[i]);
            let bu = hl2 + mult * atr[i];
            let bl = hl2 - mult * atr[i];
            if prev_upper.is_nan() {
                prev_upper = bu;
                prev_lower = bl;
                dir = if data.close[i] >= hl2 { 1 } else { -1 };
            } else {
                let fu = if bu < prev_upper || data.close[i - 1] > prev_upper { bu } else { prev_upper };
                let fl = if bl > prev_lower || data.close[i - 1] < prev_lower { bl } else { prev_lower };
                dir = if dir == 1 && data.close[i] < fl {
                    -1
                } else if dir == -1 && data.close[i] > fu {
                    1
                } else {
                    dir
                };
                prev_upper = fu;
                prev_lower = fl;
            }
            out[i] = if dir == 1 { prev_lower } else { prev_upper };
        }
        out
    }
}

pub struct RelativeVolumeInd;
impl IndicatorPlugin for RelativeVolumeInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "RelativeVolume".to_string(),
            domain: SeriesDomain::Volume,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![20.0], vec![50.0]],
            min_warmup_hint: 50,
            param_specs: vec![period_spec(5.0, 100.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let vsma = compute_sma(&data.volume, params[0].round() as usize);
        (0..data.len())
            .map(|i| {
                if !vsma[i].is_nan() && vsma[i] > 1e-12 {
                    data.volume[i] / vsma[i]
                } else {
                    f64::NAN
                }
            })
            .collect()
    }
}

pub struct HighestPrevInd;
impl IndicatorPlugin for HighestPrevInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "HighestPrev".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![10.0], vec![20.0], vec![50.0]],
            min_warmup_hint: 50,
            param_specs: vec![period_spec(2.0, 200.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || n <= p { return out; }
        for i in p..n {
            let mut hh = f64::NEG_INFINITY;
            for j in (i - p)..i {
                if data.high[j] > hh { hh = data.high[j]; }
            }
            out[i] = hh;
        }
        out
    }
}

pub struct LowestPrevInd;
impl IndicatorPlugin for LowestPrevInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "LowestPrev".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![10.0], vec![20.0], vec![50.0]],
            min_warmup_hint: 50,
            param_specs: vec![period_spec(2.0, 200.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = params[0].round() as usize;
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if p == 0 || n <= p { return out; }
        for i in p..n {
            let mut ll = f64::INFINITY;
            for j in (i - p)..i {
                if data.low[j] < ll { ll = data.low[j]; }
            }
            out[i] = ll;
        }
        out
    }
}

// --- Additional Technical Indicators (Batch 2) ---

pub struct HmaInd;
impl IndicatorPlugin for HmaInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "HMA".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![9.0], vec![20.0], vec![50.0]],
            min_warmup_hint: 60,
            param_specs: vec![period_spec(4.0, 200.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = (params[0].round() as usize).max(2);
        let half = (p / 2).max(1);
        let sqrt_p = ((p as f64).sqrt().floor() as usize).max(1);
        let wma_half = compute_wma(&data.close, half);
        let wma_full = compute_wma(&data.close, p);
        let diff: Vec<f64> = wma_half
            .iter()
            .zip(wma_full.iter())
            .map(|(&h, &f)| if h.is_nan() || f.is_nan() { f64::NAN } else { 2.0 * h - f })
            .collect();
        compute_wma(&diff, sqrt_p)
    }
}

pub struct KamaInd;
impl IndicatorPlugin for KamaInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "KAMA".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![10.0], vec![20.0]],
            min_warmup_hint: 40,
            param_specs: vec![period_spec(2.0, 100.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = (params[0].round() as usize).max(1);
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if n <= p {
            return out;
        }
        let fast_sc = 2.0 / 3.0;
        let slow_sc = 2.0 / 31.0;
        let mut prev = data.close[p - 1];
        out[p - 1] = prev;
        for i in p..n {
            let change = (data.close[i] - data.close[i - p]).abs();
            let mut vol = 0.0;
            for j in (i + 1 - p)..=i {
                vol += (data.close[j] - data.close[j - 1]).abs();
            }
            let er = if vol > 1e-12 { change / vol } else { 0.0 };
            let sc = (er * (fast_sc - slow_sc) + slow_sc).powi(2);
            prev = prev + sc * (data.close[i] - prev);
            out[i] = prev;
        }
        out
    }
}

pub struct ParabolicSarInd;
impl IndicatorPlugin for ParabolicSarInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "ParabolicSAR".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["step".into(), "max_af".into()],
            default_param_sets: vec![vec![0.02, 0.20]],
            min_warmup_hint: 10,
            param_specs: vec![
                ParamSpec { name: "step".into(), min: 0.01, max: 0.05, is_int: false },
                ParamSpec { name: "max_af".into(), min: 0.10, max: 0.40, is_int: false },
            ],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let step = params[0].max(0.005);
        let max_af = params[1].max(step);
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if n < 2 {
            return out;
        }
        let mut is_long = data.close[1] >= data.close[0];
        let mut sar = if is_long { data.low[0] } else { data.high[0] };
        let mut ep = if is_long { data.high[1] } else { data.low[1] };
        let mut af = step;
        out[1] = sar;
        for i in 2..n {
            let prev_sar = sar;
            sar = prev_sar + af * (ep - prev_sar);
            if is_long {
                sar = sar.min(data.low[i - 1]).min(data.low[i - 2]);
                if data.low[i] < sar {
                    is_long = false;
                    sar = ep;
                    ep = data.low[i];
                    af = step;
                } else if data.high[i] > ep {
                    ep = data.high[i];
                    af = (af + step).min(max_af);
                }
            } else {
                sar = sar.max(data.high[i - 1]).max(data.high[i - 2]);
                if data.high[i] > sar {
                    is_long = true;
                    sar = ep;
                    ep = data.high[i];
                    af = step;
                } else if data.low[i] < ep {
                    ep = data.low[i];
                    af = (af + step).min(max_af);
                }
            }
            out[i] = sar;
        }
        out
    }
}

fn compute_vwap_band(data: &MarketData, mult: f64, upper: bool) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    let mut cum_pv = 0.0;
    let mut cum_pv2 = 0.0;
    let mut cum_v = 0.0;
    let mut prev_day = u32::MAX;
    for i in 0..n {
        if data.day_index[i] != prev_day {
            cum_pv = 0.0;
            cum_pv2 = 0.0;
            cum_v = 0.0;
            prev_day = data.day_index[i];
        }
        let tp = (data.high[i] + data.low[i] + data.close[i]) / 3.0;
        let v = data.volume[i].max(0.0);
        cum_pv += tp * v;
        cum_pv2 += tp * tp * v;
        cum_v += v;
        if cum_v > 0.0 {
            let vwap = cum_pv / cum_v;
            let var = (cum_pv2 / cum_v - vwap * vwap).max(0.0);
            let sd = var.sqrt();
            out[i] = if upper { vwap + mult * sd } else { vwap - mult * sd };
        } else {
            out[i] = tp;
        }
    }
    out
}

pub struct VwapUpperInd;
impl IndicatorPlugin for VwapUpperInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "VWAPUpper".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["mult".into()],
            default_param_sets: vec![vec![1.0], vec![2.0]],
            min_warmup_hint: 1,
            param_specs: vec![ParamSpec { name: "mult".into(), min: 0.5, max: 3.5, is_int: false }],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_vwap_band(data, params[0], true)
    }
}

pub struct VwapLowerInd;
impl IndicatorPlugin for VwapLowerInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "VWAPLower".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["mult".into()],
            default_param_sets: vec![vec![1.0], vec![2.0]],
            min_warmup_hint: 1,
            param_specs: vec![ParamSpec { name: "mult".into(), min: 0.5, max: 3.5, is_int: false }],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_vwap_band(data, params[0], false)
    }
}

pub struct WilliamsRInd;
impl IndicatorPlugin for WilliamsRInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "WilliamsR".to_string(),
            domain: SeriesDomain::OscillatorCentered,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![14.0], vec![21.0]],
            min_warmup_hint: 30,
            param_specs: vec![period_spec(5.0, 50.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = (params[0].round() as usize).max(1);
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        if n < p {
            return out;
        }
        for i in (p - 1)..n {
            let mut hh = f64::NEG_INFINITY;
            let mut ll = f64::INFINITY;
            for j in (i + 1 - p)..=i {
                if data.high[j] > hh { hh = data.high[j]; }
                if data.low[j] < ll { ll = data.low[j]; }
            }
            let span = hh - ll;
            out[i] = if span > 1e-12 {
                -100.0 * (hh - data.close[i]) / span
            } else {
                -50.0
            };
        }
        out
    }
}

pub struct ChaikinVolInd;
impl IndicatorPlugin for ChaikinVolInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "ChaikinVolatility".to_string(),
            domain: SeriesDomain::OscillatorCentered,
            param_names: vec!["ema_period".into(), "roc_period".into()],
            default_param_sets: vec![vec![10.0, 10.0]],
            min_warmup_hint: 30,
            param_specs: vec![period_spec(5.0, 30.0), period_spec(5.0, 30.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let ep = (params[0].round() as usize).max(1);
        let rp = (params[1].round() as usize).max(1);
        let n = data.len();
        let hl: Vec<f64> = (0..n).map(|i| data.high[i] - data.low[i]).collect();
        let ema = compute_ema(&hl, ep);
        let mut out = vec![f64::NAN; n];
        for i in rp..n {
            if !ema[i].is_nan() && !ema[i - rp].is_nan() && ema[i - rp].abs() > 1e-12 {
                out[i] = 100.0 * (ema[i] - ema[i - rp]) / ema[i - rp];
            }
        }
        out
    }
}

pub struct SqueezeMomentumInd;
impl IndicatorPlugin for SqueezeMomentumInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "SqueezeMomentum".to_string(),
            domain: SeriesDomain::OscillatorCentered,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![20.0]],
            min_warmup_hint: 45,
            param_specs: vec![period_spec(10.0, 50.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        let p = (params[0].round() as usize).max(2);
        let n = data.len();
        let sma = compute_sma(&data.close, p);
        let mut delta = vec![f64::NAN; n];
        for i in (p - 1)..n {
            if sma[i].is_nan() { continue; }
            let mut hh = f64::NEG_INFINITY;
            let mut ll = f64::INFINITY;
            for j in (i + 1 - p)..=i {
                if data.high[j] > hh { hh = data.high[j]; }
                if data.low[j] < ll { ll = data.low[j]; }
            }
            let mid = 0.5 * (0.5 * (hh + ll) + sma[i]);
            delta[i] = data.close[i] - mid;
        }
        let mut out = vec![f64::NAN; n];
        let pf = p as f64;
        let sum_x = pf * (pf - 1.0) * 0.5;
        let sum_x2 = pf * (pf - 1.0) * (2.0 * pf - 1.0) / 6.0;
        let denom = pf * sum_x2 - sum_x * sum_x;
        if denom.abs() < 1e-12 {
            return out;
        }
        for i in (p - 1)..n {
            let mut sum_y = 0.0;
            let mut sum_xy = 0.0;
            let mut valid = true;
            for k in 0..p {
                let y = delta[i + 1 - p + k];
                if y.is_nan() {
                    valid = false;
                    break;
                }
                sum_y += y;
                sum_xy += (k as f64) * y;
            }
            if valid {
                let slope = (pf * sum_xy - sum_x * sum_y) / denom;
                let intercept = (sum_y - slope * sum_x) / pf;
                out[i] = intercept + slope * (pf - 1.0);
            }
        }
        out
    }
}

fn compute_midpoint(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    let n = high.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 || n < period {
        return out;
    }
    for i in (period - 1)..n {
        let mut hh = f64::NEG_INFINITY;
        let mut ll = f64::INFINITY;
        for j in (i + 1 - period)..=i {
            if high[j] > hh { hh = high[j]; }
            if low[j] < ll { ll = low[j]; }
        }
        out[i] = 0.5 * (hh + ll);
    }
    out
}

pub struct IchimokuTenkanInd;
impl IndicatorPlugin for IchimokuTenkanInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "IchimokuTenkan".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![9.0]],
            min_warmup_hint: 20,
            param_specs: vec![period_spec(5.0, 30.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_midpoint(&data.high, &data.low, (params[0].round() as usize).max(1))
    }
}

pub struct IchimokuKijunInd;
impl IndicatorPlugin for IchimokuKijunInd {
    fn metadata(&self) -> IndicatorMetadata {
        IndicatorMetadata {
            name: "IchimokuKijun".to_string(),
            domain: SeriesDomain::Price,
            param_names: vec!["period".into()],
            default_param_sets: vec![vec![26.0]],
            min_warmup_hint: 50,
            param_specs: vec![period_spec(15.0, 80.0)],
        }
    }
    fn compute(&self, data: &MarketData, params: &[f64]) -> Vec<f64> {
        compute_midpoint(&data.high, &data.low, (params[0].round() as usize).max(1))
    }
}

// --- Candlestick Pattern Primitives (SeriesDomain::Pattern, 1.0 or 0.0) ---

macro_rules! simple_pattern_ind {
    ($struct_name:ident, $name:literal, $warmup:expr, $compute_fn:expr) => {
        pub struct $struct_name;
        impl IndicatorPlugin for $struct_name {
            fn metadata(&self) -> IndicatorMetadata {
                IndicatorMetadata {
                    name: $name.to_string(),
                    domain: SeriesDomain::Pattern,
                    param_names: vec![],
                    default_param_sets: vec![],
                    min_warmup_hint: $warmup,
                    param_specs: vec![],
                }
            }
            fn compute(&self, data: &MarketData, _params: &[f64]) -> Vec<f64> {
                let n = data.len();
                let mut out = vec![0.0; n];
                let f: fn(&MarketData, usize) -> bool = $compute_fn;
                for i in 0..n {
                    if f(data, i) {
                        out[i] = 1.0;
                    }
                }
                out
            }
        }
    };
}

simple_pattern_ind!(BullishEngulfingInd, "BullishEngulfing", 2, |d, i| {
    if i < 1 { return false; }
    let prev_bear = d.close[i - 1] < d.open[i - 1];
    let cur_bull = d.close[i] > d.open[i];
    prev_bear
        && cur_bull
        && d.open[i] <= d.close[i - 1]
        && d.close[i] >= d.open[i - 1]
        && (d.close[i] - d.open[i]) > (d.open[i - 1] - d.close[i - 1])
});

simple_pattern_ind!(BearishEngulfingInd, "BearishEngulfing", 2, |d, i| {
    if i < 1 { return false; }
    let prev_bull = d.close[i - 1] > d.open[i - 1];
    let cur_bear = d.close[i] < d.open[i];
    prev_bull
        && cur_bear
        && d.open[i] >= d.close[i - 1]
        && d.close[i] <= d.open[i - 1]
        && (d.open[i] - d.close[i]) > (d.close[i - 1] - d.open[i - 1])
});

simple_pattern_ind!(HammerInd, "Hammer", 1, |d, i| {
    let range = d.high[i] - d.low[i];
    if range <= 1e-12 { return false; }
    let body_hi = d.open[i].max(d.close[i]);
    let body_lo = d.open[i].min(d.close[i]);
    let body = body_hi - body_lo;
    let lower_wick = body_lo - d.low[i];
    let upper_wick = d.high[i] - body_hi;
    lower_wick >= 2.0 * body.max(range * 0.05)
        && upper_wick <= 0.15 * range
        && (body_hi - d.low[i]) >= 0.65 * range
});

simple_pattern_ind!(ShootingStarInd, "ShootingStar", 1, |d, i| {
    let range = d.high[i] - d.low[i];
    if range <= 1e-12 { return false; }
    let body_hi = d.open[i].max(d.close[i]);
    let body_lo = d.open[i].min(d.close[i]);
    let body = body_hi - body_lo;
    let lower_wick = body_lo - d.low[i];
    let upper_wick = d.high[i] - body_hi;
    upper_wick >= 2.0 * body.max(range * 0.05)
        && lower_wick <= 0.15 * range
        && (d.high[i] - body_lo) >= 0.65 * range
});

simple_pattern_ind!(DojiInd, "Doji", 1, |d, i| {
    let range = d.high[i] - d.low[i];
    range > 1e-12 && (d.close[i] - d.open[i]).abs() <= 0.10 * range
});

simple_pattern_ind!(InsideBarInd, "InsideBar", 2, |d, i| {
    i >= 1 && d.high[i] <= d.high[i - 1] && d.low[i] >= d.low[i - 1]
});

simple_pattern_ind!(OutsideBarInd, "OutsideBar", 2, |d, i| {
    i >= 1 && d.high[i] > d.high[i - 1] && d.low[i] < d.low[i - 1]
});

simple_pattern_ind!(BullishThreeBarReversalInd, "BullishThreeBarReversal", 3, |d, i| {
    i >= 2
        && d.low[i - 1] < d.low[i - 2]
        && d.low[i - 1] < d.low[i]
        && d.close[i] > d.high[i - 1]
});

simple_pattern_ind!(BearishThreeBarReversalInd, "BearishThreeBarReversal", 3, |d, i| {
    i >= 2
        && d.high[i - 1] > d.high[i - 2]
        && d.high[i - 1] > d.high[i]
        && d.close[i] < d.low[i - 1]
});

simple_pattern_ind!(SessionGapUpInd, "SessionGapUp", 2, |d, i| {
    i >= 1 && d.day_index[i] != d.day_index[i - 1] && d.open[i] > d.close[i - 1]
});

simple_pattern_ind!(SessionGapDownInd, "SessionGapDown", 2, |d, i| {
    i >= 1 && d.day_index[i] != d.day_index[i - 1] && d.open[i] < d.close[i - 1]
});

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_data() -> MarketData {
        let closes = [
            44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08,
            45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64,
        ];
        let bars = closes
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let di = (i / 10) as u32;
                (i as i64 * 3600, di, (i * 60) as u16, 1, c - 0.1, c + 0.5, c - 0.5, c, 100.0 + i as f64 * 10.0)
            })
            .collect();
        MarketData::from_bars("TEST", 60, bars).unwrap()
    }

    #[test]
    fn test_sma_ema_wma() {
        let md = sample_data();
        let sma = compute_sma(&md.close, 5);
        assert!(sma[3].is_nan());
        let expected_sma4 = (44.34 + 44.09 + 44.15 + 43.61 + 44.33) / 5.0;
        assert!((sma[4] - expected_sma4).abs() < 1e-9);

        let ema = compute_ema(&md.close, 5);
        assert!(ema[3].is_nan());
        assert!((ema[4] - expected_sma4).abs() < 1e-9);
        let alpha = 2.0 / 6.0;
        let expected_ema5 = 44.83 * alpha + expected_sma4 * (1.0 - alpha);
        assert!((ema[5] - expected_ema5).abs() < 1e-9);

        let wma = compute_wma(&md.close, 3);
        assert!(wma[1].is_nan());
        let expected_wma2 = (44.34 * 1.0 + 44.09 * 2.0 + 44.15 * 3.0) / 6.0;
        assert!((wma[2] - expected_wma2).abs() < 1e-9);
    }

    #[test]
    fn test_rsi_wilder_reference() {
        let md = sample_data();
        let rsi = compute_rsi(&md.close, 14);
        assert!(rsi[13].is_nan());
        // Wilder textbook sequence: RSI(14) at index 14 ~ 70.464
        assert!((rsi[14] - 70.4641).abs() < 0.05, "got {}", rsi[14]);
        assert!(rsi[19] > 40.0 && rsi[19] < 80.0);
    }

    #[test]
    fn test_atr_bb_macd_adx_vwap_prev_session() {
        let md = sample_data();
        let atr = compute_atr(&md, 5);
        assert!(atr[3].is_nan());
        assert!(atr[4].is_finite() && atr[4] > 0.0);

        let (bbu, bbm, bbl) = compute_bb(&md.close, 5, 2.0);
        assert!(bbu[4] > bbm[4] && bbm[4] > bbl[4]);

        let (ml, ms, mh) = compute_macd(&md.close, 3, 6, 3);
        assert!((mh[19] - (ml[19] - ms[19])).abs() < 1e-9);

        let adx = compute_adx(&md, 5);
        assert!(adx[8].is_nan());
        assert!(adx[9].is_finite() && adx[9] >= 0.0 && adx[9] <= 100.0);

        let reg = IndicatorRegistry::with_builtins();
        let vwap = reg.get("VWAP").unwrap().compute(&md, &[]);
        assert!(vwap.iter().all(|v| v.is_finite()));

        let psh = reg.get("PrevSessionHigh").unwrap().compute(&md, &[]);
        assert!(psh[9].is_nan());
        assert!(psh[10].is_finite());
    }

    #[test]
    fn test_remaining_indicators_reference() {
        let md = sample_data();
        let reg = IndicatorRegistry::with_builtins();

        // BarRange = High - Low
        let br = reg.get("BarRange").unwrap().compute(&md, &[]);
        for i in 0..md.len() {
            assert!((br[i] - (md.high[i] - md.low[i])).abs() < 1e-12);
        }

        // VolumeSMA(3)
        let vsma = reg.get("VolumeSMA").unwrap().compute(&md, &[3.0]);
        assert!(vsma[1].is_nan());
        assert!((vsma[2] - (100.0 + 110.0 + 120.0) / 3.0).abs() < 1e-9);

        // ATRSMA(3, 3)
        let atr3 = reg.get("ATR").unwrap().compute(&md, &[3.0]);
        let atrsma = reg.get("ATRSMA").unwrap().compute(&md, &[3.0, 3.0]);
        assert!(atrsma[3].is_nan());
        let expected_atrsma4 = (atr3[2] + atr3[3] + atr3[4]) / 3.0;
        assert!((atrsma[4] - expected_atrsma4).abs() < 1e-9);

        // DonchianHigh(4) & DonchianLow(4)
        let dh = reg.get("DonchianHigh").unwrap().compute(&md, &[4.0]);
        let dl = reg.get("DonchianLow").unwrap().compute(&md, &[4.0]);
        assert!(dh[2].is_nan() && dl[2].is_nan());
        let exp_dh3 = md.high[0..4].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp_dl3 = md.low[0..4].iter().copied().fold(f64::INFINITY, f64::min);
        assert!((dh[3] - exp_dh3).abs() < 1e-12);
        assert!((dl[3] - exp_dl3).abs() < 1e-12);

        // KeltnerUpper(5, 2.0) & KeltnerLower(5, 2.0) = EMA(5) +/- 2.0 * ATR(5)
        let ema5 = reg.get("EMA").unwrap().compute(&md, &[5.0]);
        let atr5 = reg.get("ATR").unwrap().compute(&md, &[5.0]);
        let ku = reg.get("KeltnerUpper").unwrap().compute(&md, &[5.0, 2.0]);
        let kl = reg.get("KeltnerLower").unwrap().compute(&md, &[5.0, 2.0]);
        assert!((ku[4] - (ema5[4] + 2.0 * atr5[4])).abs() < 1e-9);
        assert!((kl[4] - (ema5[4] - 2.0 * atr5[4])).abs() < 1e-9);

        // BBWidth(5, 2.0) = (BBU - BBL) / BBM
        let (bbu, bbm, bbl) = compute_bb(&md.close, 5, 2.0);
        let bbw = reg.get("BBWidth").unwrap().compute(&md, &[5.0, 2.0]);
        assert!((bbw[4] - (bbu[4] - bbl[4]) / bbm[4]).abs() < 1e-9);

        // StochK(5, 3) & StochD(5, 3)
        let sk = reg.get("StochK").unwrap().compute(&md, &[5.0, 3.0]);
        let sd = reg.get("StochD").unwrap().compute(&md, &[5.0, 3.0]);
        assert!(sk[3].is_nan());
        assert!(sk[4] >= 0.0 && sk[4] <= 100.0);
        assert!(sd[6].is_finite());
        assert!((sd[6] - (sk[4] + sk[5] + sk[6]) / 3.0).abs() < 1e-9);

        // ROC(3)
        let roc = reg.get("ROC").unwrap().compute(&md, &[3.0]);
        assert!(roc[2].is_nan());
        let exp_roc3 = ((md.close[3] - md.close[0]) / md.close[0]) * 100.0;
        assert!((roc[3] - exp_roc3).abs() < 1e-9);

        // CCI(5)
        let cci = reg.get("CCI").unwrap().compute(&md, &[5.0]);
        assert!(cci[3].is_nan());
        assert!(cci[4].is_finite());

        // ZScoreClose(5)
        let zs = reg.get("ZScoreClose").unwrap().compute(&md, &[5.0]);
        assert!(zs[3].is_nan());
        assert!(zs[4].is_finite());

        // PPO(3, 6)
        let ppo = reg.get("PPO").unwrap().compute(&md, &[3.0, 6.0]);
        assert!(ppo[4].is_nan());
        assert!(ppo[5].is_finite());

        // ATRPct(5)
        let atrp = reg.get("ATRPct").unwrap().compute(&md, &[5.0]);
        assert!(atrp[3].is_nan());
        assert!((atrp[4] - 100.0 * atr5[4] / md.close[4]).abs() < 1e-9);

        // DIPlus(5) & DIMinus(5)
        let dip = reg.get("DIPlus").unwrap().compute(&md, &[5.0]);
        let dim = reg.get("DIMinus").unwrap().compute(&md, &[5.0]);
        assert!(dip[4].is_nan() && dim[4].is_nan());
        assert!(dip[5].is_finite() && dim[5].is_finite());

        // MFI(5)
        let mfi = reg.get("MFI").unwrap().compute(&md, &[5.0]);
        assert!(mfi[4].is_nan());
        assert!(mfi[5] >= 0.0 && mfi[5] <= 100.0);

        // Supertrend(5, 2.0)
        let st = reg.get("Supertrend").unwrap().compute(&md, &[5.0, 2.0]);
        assert!(st[3].is_nan());
        assert!(st[4].is_finite());

        // RelativeVolume(3)
        let rvol = reg.get("RelativeVolume").unwrap().compute(&md, &[3.0]);
        assert!(rvol[1].is_nan());
        assert!((rvol[2] - md.volume[2] / vsma[2]).abs() < 1e-9);

        // HighestPrev(4) & LowestPrev(4) strictly exclude bar i
        let hp = reg.get("HighestPrev").unwrap().compute(&md, &[4.0]);
        let lp = reg.get("LowestPrev").unwrap().compute(&md, &[4.0]);
        assert!(hp[3].is_nan() && lp[3].is_nan());
        assert!((hp[4] - exp_dh3).abs() < 1e-12);
        assert!((lp[4] - exp_dl3).abs() < 1e-12);

        // HMA(9), KAMA(5), ParabolicSAR(0.02, 0.20), VWAPUpper/Lower(1.0),
        // WilliamsR(5), ChaikinVolatility(3, 3), SqueezeMomentum(5), IchimokuTenkan/Kijun(5, 10)
        let hma = reg.get("HMA").unwrap().compute(&md, &[9.0]);
        assert!(hma[19].is_finite());

        let kama = reg.get("KAMA").unwrap().compute(&md, &[5.0]);
        assert!(kama[3].is_nan() && kama[4].is_finite() && kama[19].is_finite());

        let psar = reg.get("ParabolicSAR").unwrap().compute(&md, &[0.02, 0.20]);
        assert!(psar[0].is_nan() && psar[1].is_finite() && psar[19].is_finite());

        let vwap = reg.get("VWAP").unwrap().compute(&md, &[]);
        let vwap_u = reg.get("VWAPUpper").unwrap().compute(&md, &[1.5]);
        let vwap_l = reg.get("VWAPLower").unwrap().compute(&md, &[1.5]);
        assert!(vwap_u[10] >= vwap[10] && vwap_l[10] <= vwap[10]);

        let wr = reg.get("WilliamsR").unwrap().compute(&md, &[5.0]);
        assert!(wr[3].is_nan() && wr[4] >= -100.0 && wr[4] <= 0.0);

        let cv = reg.get("ChaikinVolatility").unwrap().compute(&md, &[3.0, 3.0]);
        assert!(cv[5].is_finite());

        let sqz = reg.get("SqueezeMomentum").unwrap().compute(&md, &[5.0]);
        assert!(sqz[8].is_finite());

        let tenkan = reg.get("IchimokuTenkan").unwrap().compute(&md, &[5.0]);
        let kijun = reg.get("IchimokuKijun").unwrap().compute(&md, &[10.0]);
        assert!((tenkan[4] - 0.5 * (md.high[0..5].iter().copied().fold(f64::NEG_INFINITY, f64::max)
            + md.low[0..5].iter().copied().fold(f64::INFINITY, f64::min))).abs() < 1e-12);
        assert!(kijun[9].is_finite());
    }

    #[test]
    fn test_candlestick_patterns_reference() {
        // Craft explicit bars (day_index, open, high, low, close)
        let raw_bars = [
            // 0: bearish bar
            (0u32, 102.0, 103.0, 99.0, 100.0),
            // 1: BullishEngulfing (open=99.5 <= 100, close=103 >= 102)
            (0u32, 99.5, 103.5, 99.0, 103.0),
            // 2: BearishEngulfing (open=103.5 >= 103, close=99 <= 99.5)
            (0u32, 103.5, 104.0, 98.5, 99.0),
            // 3: Hammer (range=10, low=90, body=[98, 99], high=100 -> lower_wick=8 >= 2*1, upper_wick=1 <= 1.5)
            (0u32, 98.0, 100.0, 90.0, 99.0),
            // 4: ShootingStar (range=10, low=90, body=[91, 92], high=100 -> upper_wick=8 >= 2*1, lower_wick=1 <= 1.5)
            (0u32, 91.0, 100.0, 90.0, 92.0),
            // 5: Doji (open=95.0, close=95.2, high=100, low=90 -> body=0.2 <= 1.0)
            (0u32, 95.0, 100.0, 90.0, 95.2),
            // 6: InsideBar (high=99 <= 100, low=91 >= 90)
            (0u32, 94.0, 99.0, 91.0, 96.0),
            // 7: OutsideBar (high=102 > 99, low=88 < 91) + new day SessionGapDown (open=92 < 96)
            (1u32, 92.0, 102.0, 88.0, 90.0),
            // 8: lower low for BullishThreeBarReversal (low=85 < 88)
            (1u32, 89.0, 91.0, 85.0, 87.0),
            // 9: closes above bar 8's high (91) with low 86 > 85 -> BullishThreeBarReversal
            (1u32, 87.0, 93.0, 86.0, 92.5),
            // 10: new day SessionGapUp (open=95 > 92.5), high=98 > 93
            (2u32, 95.0, 98.0, 94.0, 96.0),
            // 11: BearishThreeBarReversal (bar 10 high=98 > 93 and > 96, close=93 < bar 10 low=94)
            (2u32, 95.5, 96.0, 92.0, 93.0),
        ];
        let bars = raw_bars
            .iter()
            .enumerate()
            .map(|(i, &(di, o, h, l, c))| (i as i64 * 900, di, (i * 15) as u16, 1, o, h, l, c, 100.0))
            .collect();
        let md = MarketData::from_bars("TEST", 15, bars).unwrap();
        let reg = IndicatorRegistry::with_builtins();

        assert_eq!(reg.get("BullishEngulfing").unwrap().compute(&md, &[])[1], 1.0);
        assert_eq!(reg.get("BearishEngulfing").unwrap().compute(&md, &[])[2], 1.0);
        assert_eq!(reg.get("Hammer").unwrap().compute(&md, &[])[3], 1.0);
        assert_eq!(reg.get("ShootingStar").unwrap().compute(&md, &[])[4], 1.0);
        assert_eq!(reg.get("Doji").unwrap().compute(&md, &[])[5], 1.0);
        assert_eq!(reg.get("InsideBar").unwrap().compute(&md, &[])[6], 1.0);
        assert_eq!(reg.get("OutsideBar").unwrap().compute(&md, &[])[7], 1.0);
        assert_eq!(reg.get("SessionGapDown").unwrap().compute(&md, &[])[7], 1.0);
        assert_eq!(reg.get("BullishThreeBarReversal").unwrap().compute(&md, &[])[9], 1.0);
        assert_eq!(reg.get("SessionGapUp").unwrap().compute(&md, &[])[10], 1.0);
        assert_eq!(reg.get("BearishThreeBarReversal").unwrap().compute(&md, &[])[11], 1.0);
    }

    #[test]
    fn test_all_32_indicators_no_lookahead() {
        let md_base = sample_data();
        let mut bars_mut = Vec::new();
        for i in 0..md_base.len() {
            let (o, h, l, c, v) = if i < 15 {
                (md_base.open[i], md_base.high[i], md_base.low[i], md_base.close[i], md_base.volume[i])
            } else {
                // Drastically mutate future bars >= 15
                (999.0, 1050.0, 950.0, 1025.0, 99_999.0)
            };
            bars_mut.push((
                md_base.timestamps[i],
                md_base.day_index[i],
                md_base.minutes_of_day[i],
                md_base.day_of_week[i],
                o,
                h,
                l,
                c,
                v,
            ));
        }
        let md_future_mut = MarketData::from_bars("TEST", 60, bars_mut).unwrap();

        let reg = IndicatorRegistry::with_builtins();
        let metas = reg.list_metadata();
        assert_eq!(metas.len(), 63);

        for meta in &metas {
            let params: Vec<f64> = meta
                .param_specs
                .iter()
                .map(|sp| if sp.is_int { sp.min.min(5.0) } else { sp.min })
                .collect();
            let ind = reg.get(&meta.name).unwrap();
            let s1 = ind.compute(&md_base, &params);
            let s2 = ind.compute(&md_future_mut, &params);
            assert_eq!(s1.len(), md_base.len());
            for i in 0..15 {
                if s1[i].is_nan() {
                    assert!(s2[i].is_nan(), "{} diverged at bar {i} (NaN vs {})", meta.name, s2[i]);
                } else {
                    assert!(
                        (s1[i] - s2[i]).abs() < 1e-12,
                        "Lookahead detected in {} at bar {i}: {} vs {}",
                        meta.name,
                        s1[i],
                        s2[i]
                    );
                }
            }
        }
    }
}
