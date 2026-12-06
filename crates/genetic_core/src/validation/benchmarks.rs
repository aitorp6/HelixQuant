use crate::backtest::engine::{run_backtest, run_backtest_with_signals, BacktestConfig};
use crate::backtest::metrics::{
    compute_metrics, compute_metrics_with_timestamps, BacktestMetrics, EquityPoint,
    TradeStatsAccum,
};
use crate::data::MarketData;
use crate::error::Result;
use crate::genome::ast::StrategyGenome;
use crate::genome::bitset::BitSeries;
use crate::genome::eval::eval_bool_expr;
use crate::indicators::{IndicatorCache, IndicatorRegistry};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkConfig {
    #[serde(default = "default_random_sims")]
    pub random_entry_simulations: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_evals")]
    pub total_evaluations: usize,
    #[serde(default = "default_true")]
    pub include_buy_and_hold: bool,
    #[serde(default = "default_true")]
    pub include_random_entry: bool,
    #[serde(default = "default_true")]
    pub include_dsr: bool,
}

fn default_random_sims() -> usize { 200 }
fn default_seed() -> u64 { 42 }
fn default_evals() -> usize { 1 }
fn default_true() -> bool { true }

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            random_entry_simulations: 200,
            seed: 42,
            total_evaluations: 1,
            include_buy_and_hold: true,
            include_random_entry: true,
            include_dsr: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuyAndHoldResult {
    pub metrics: BacktestMetrics,
    pub equity_curve: Vec<EquityPoint>,
    pub return_pct: f64,
    pub strategy_exposure_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DsrResult {
    pub total_evaluations: usize,
    pub trading_days: usize,
    pub daily_sharpe: f64,
    pub annualized_sharpe: f64,
    pub skewness: f64,
    pub kurtosis: f64,
    pub sr_zero_threshold_daily: f64,
    pub sr_zero_threshold_annualized: f64,
    pub psr_pct: f64,
    pub psr_vs_bh_pct: Option<f64>,
    pub dsr_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomMetricSummary {
    pub mean: f64,
    pub std: f64,
    pub p5: f64,
    pub p25: f64,
    pub p50: f64,
    pub p75: f64,
    pub p95: f64,
    pub real: f64,
    pub percentile: f64,
    pub p_value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomEntryResult {
    pub simulations: usize,
    pub target_long_trades: usize,
    pub target_short_trades: usize,
    pub sharpe: RandomMetricSummary,
    pub net_profit: RandomMetricSummary,
    pub profit_factor: RandomMetricSummary,
    pub per_sim_sharpe: Vec<f64>,
    pub per_sim_net_profit: Vec<f64>,
    pub per_sim_profit_factor: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub buy_and_hold: Option<BuyAndHoldResult>,
    pub dsr: Option<DsrResult>,
    pub random_entry: Option<RandomEntryResult>,
}

/// Standard normal CDF Phi(x) via Abramowitz & Stegun 7.1.26 (max error ~1.5e-7).
fn norm_cdf(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_positive() { 1.0 } else { 0.0 };
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-z * z).exp();
    0.5 * (1.0 + sign * y)
}

/// Inverse standard normal CDF (Acklam's rational approximation).
fn norm_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

pub fn compute_buy_and_hold(
    data: &MarketData,
    config: &BacktestConfig,
    strategy_exposure_pct: f64,
) -> BuyAndHoldResult {
    let n = data.len();
    let total_days = data.day_index.last().map(|&d| d as usize + 1).unwrap_or(0);
    let mut daily_equities = vec![config.initial_capital; total_days];
    let mut daily_timestamps = vec![0i64; total_days];
    let mut accum = TradeStatsAccum::new();
    let mut equity_curve = Vec::with_capacity(total_days);

    if n < 3 || total_days == 0 {
        return BuyAndHoldResult {
            metrics: compute_metrics(config.initial_capital, &accum, &daily_equities),
            equity_curve,
            return_pct: 0.0,
            strategy_exposure_pct,
        };
    }

    let entry_bar = config.warmup_bars.min(n - 2);
    let slip = (config.instrument.slippage_ticks as f64) * config.instrument.tick_size;
    let mult = config.instrument.point_value * (config.contracts as f64);
    let comm = 2.0 * config.instrument.commission_per_side * (config.contracts as f64);
    let entry_px = config.instrument.round_to_tick(data.open[entry_bar] + slip);
    let exit_px = config.instrument.round_to_tick(data.close[n - 1] - slip);
    let net_pnl = (exit_px - entry_px) * mult - comm;
    accum.push(
        crate::backtest::metrics::TradeSide::Long,
        net_pnl,
        (n - 1).saturating_sub(entry_bar).max(1),
    );
    accum.gross_profit = net_pnl.max(0.0);
    accum.gross_loss = (-net_pnl).max(0.0);
    if net_pnl > 0.0 {
        accum.winning_trades = 1;
        accum.long_wins = 1;
    } else if net_pnl < 0.0 {
        accum.losing_trades = 1;
    }

    for i in 0..n {
        let is_day_end = i + 1 == n || data.day_index[i + 1] != data.day_index[i];
        if is_day_end {
            let eq = if i < entry_bar {
                config.initial_capital
            } else if i + 1 == n {
                config.initial_capital + net_pnl
            } else {
                config.initial_capital + (data.close[i] - entry_px) * mult
            };
            let d_idx = data.day_index[i] as usize;
            if d_idx < daily_equities.len() {
                daily_equities[d_idx] = eq;
                daily_timestamps[d_idx] = data.timestamps[i];
            }
            equity_curve.push(EquityPoint {
                bar_idx: i,
                timestamp: data.timestamps[i],
                day_index: data.day_index[i],
                equity: eq,
            });
        }
    }

    let metrics = compute_metrics_with_timestamps(
        config.initial_capital,
        &accum,
        &daily_equities,
        &daily_timestamps,
    );
    let return_pct = if config.initial_capital > 0.0 {
        (metrics.net_profit / config.initial_capital) * 100.0
    } else {
        0.0
    };
    BuyAndHoldResult {
        metrics,
        equity_curve,
        return_pct,
        strategy_exposure_pct,
    }
}

pub fn compute_psr_dsr(
    equity_curve: &[EquityPoint],
    initial_capital: f64,
    total_evaluations: usize,
    bh_daily_sharpe: Option<f64>,
) -> DsrResult {
    let n_trials = total_evaluations.max(1);
    let mut rets = Vec::with_capacity(equity_curve.len());
    let mut prev = initial_capital;
    for pt in equity_curve {
        let r = if prev.abs() > 1e-9 {
            (pt.equity - prev) / prev
        } else {
            0.0
        };
        rets.push(r);
        prev = pt.equity;
    }

    let t = rets.len();
    if t < 3 {
        return DsrResult {
            total_evaluations: n_trials,
            trading_days: t,
            daily_sharpe: 0.0,
            annualized_sharpe: 0.0,
            skewness: 0.0,
            kurtosis: 3.0,
            sr_zero_threshold_daily: 0.0,
            sr_zero_threshold_annualized: 0.0,
            psr_pct: 50.0,
            psr_vs_bh_pct: bh_daily_sharpe.map(|_| 50.0),
            dsr_pct: 50.0,
        };
    }

    let tf = t as f64;
    let mean_r = rets.iter().sum::<f64>() / tf;
    let var_r = rets.iter().map(|r| (r - mean_r).powi(2)).sum::<f64>() / (tf - 1.0);
    let std_r = var_r.sqrt();
    if std_r < 1e-12 {
        return DsrResult {
            total_evaluations: n_trials,
            trading_days: t,
            daily_sharpe: 0.0,
            annualized_sharpe: 0.0,
            skewness: 0.0,
            kurtosis: 3.0,
            sr_zero_threshold_daily: 0.0,
            sr_zero_threshold_annualized: 0.0,
            psr_pct: 50.0,
            psr_vs_bh_pct: bh_daily_sharpe.map(|_| 50.0),
            dsr_pct: 50.0,
        };
    }

    let sr_daily = mean_r / std_r;
    let sr_ann = sr_daily * 252.0_f64.sqrt();
    let std_pop = (rets.iter().map(|r| (r - mean_r).powi(2)).sum::<f64>() / tf).sqrt().max(1e-12);
    let skew = rets.iter().map(|r| ((r - mean_r) / std_pop).powi(3)).sum::<f64>() / tf;
    let kurt = rets.iter().map(|r| ((r - mean_r) / std_pop).powi(4)).sum::<f64>() / tf;

    let denom_sq = (1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * sr_daily * sr_daily).max(1e-9);
    let sr_std = (denom_sq / (tf - 1.0)).sqrt();

    let psr_pct = norm_cdf(sr_daily / sr_std) * 100.0;
    let psr_vs_bh_pct = bh_daily_sharpe.map(|bh_sr| norm_cdf((sr_daily - bh_sr) / sr_std) * 100.0);

    let sr0_daily = if n_trials <= 1 {
        0.0
    } else {
        let euler = 0.5772156649015329;
        let nf = n_trials as f64;
        let z1 = norm_ppf(1.0 - 1.0 / nf);
        let z2 = norm_ppf(1.0 - 1.0 / (nf * std::f64::consts::E));
        let trial_std = 1.0 / (tf - 1.0).sqrt();
        trial_std * ((1.0 - euler) * z1 + euler * z2)
    };
    let dsr_pct = norm_cdf((sr_daily - sr0_daily) / sr_std) * 100.0;

    DsrResult {
        total_evaluations: n_trials,
        trading_days: t,
        daily_sharpe: sr_daily,
        annualized_sharpe: sr_ann,
        skewness: skew,
        kurtosis: kurt,
        sr_zero_threshold_daily: sr0_daily,
        sr_zero_threshold_annualized: sr0_daily * 252.0_f64.sqrt(),
        psr_pct,
        psr_vs_bh_pct,
        dsr_pct,
    }
}

fn summarize_random_metric(vals: &[f64], real: f64) -> RandomMetricSummary {
    if vals.is_empty() {
        return RandomMetricSummary {
            mean: 0.0,
            std: 0.0,
            p5: 0.0,
            p25: 0.0,
            p50: 0.0,
            p75: 0.0,
            p95: 0.0,
            real,
            percentile: 50.0,
            p_value: 0.5,
        };
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len() as f64;
    let mean = sorted.iter().sum::<f64>() / n;
    let var = sorted.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    let pct_idx = |p: f64| -> f64 {
        let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    let beaten = sorted.iter().filter(|&&v| real > v).count() as f64;
    let percentile = (beaten / n) * 100.0;
    let p_value = 1.0 - (beaten / n);
    RandomMetricSummary {
        mean,
        std,
        p5: pct_idx(0.05),
        p25: pct_idx(0.25),
        p50: pct_idx(0.50),
        p75: pct_idx(0.75),
        p95: pct_idx(0.95),
        real,
        percentile,
        p_value,
    }
}

pub fn run_random_entry_benchmark(
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
    genome: &StrategyGenome,
    config: &BacktestConfig,
    strat_metrics: &BacktestMetrics,
    simulations: usize,
    seed: u64,
) -> Result<RandomEntryResult> {
    let n = data.len();
    let target_long = strat_metrics.long_trades;
    let target_short = strat_metrics.short_trades;
    let sims = simulations.max(1);

    // Precompute valid signal bars respecting warmup and session rules
    let valid_bars: Vec<usize> = (config.warmup_bars..n.saturating_sub(1))
        .filter(|&i| {
            let next_eod = genome
                .session
                .eod_flat_min
                .map_or(false, |eod| data.minutes_of_day[i + 1] >= eod);
            !next_eod && genome.session.allows_entry(data.minutes_of_day[i], data.day_of_week[i])
        })
        .collect();

    let exit_long_bits = genome
        .exit_long
        .as_ref()
        .map(|e| eval_bool_expr(e, data, cache, registry))
        .transpose()?;
    let exit_short_bits = genome
        .exit_short
        .as_ref()
        .map(|e| eval_bool_expr(e, data, cache, registry))
        .transpose()?;

    let mut fast_bt = config.clone();
    fast_bt.record_trades = false;
    fast_bt.record_equity = false;

    let total_req = target_long + target_short;
    let sim_results: Vec<(f64, f64, f64)> = (0..sims)
        .into_par_iter()
        .map(|s_idx| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(s_idx as u64 + 1));
            let mut l_bits = if target_long > 0 { Some(BitSeries::zeros(n)) } else { None };
            let mut s_bits = if target_short > 0 { Some(BitSeries::zeros(n)) } else { None };

            if !valid_bars.is_empty() && total_req > 0 {
                let mut pool = valid_bars.clone();
                let take = total_req.min(pool.len());
                let (chosen, _) = pool.partial_shuffle(&mut rng, take);
                let l_count = target_long.min(take);
                if let Some(ref mut lb) = l_bits {
                    for &bar_idx in &chosen[..l_count] {
                        lb.set(bar_idx);
                    }
                }
                if let Some(ref mut sb) = s_bits {
                    for &bar_idx in &chosen[l_count..] {
                        sb.set(bar_idx);
                    }
                }
            }

            let res = run_backtest_with_signals(
                data,
                cache,
                registry,
                genome,
                &fast_bt,
                l_bits,
                s_bits,
                exit_long_bits.clone(),
                exit_short_bits.clone(),
            );
            match res {
                Ok(r) => (r.metrics.sharpe, r.metrics.net_profit, r.metrics.profit_factor),
                Err(_) => (0.0, 0.0, 0.0),
            }
        })
        .collect();

    let per_sim_sharpe: Vec<f64> = sim_results.iter().map(|x| x.0).collect();
    let per_sim_net_profit: Vec<f64> = sim_results.iter().map(|x| x.1).collect();
    let per_sim_profit_factor: Vec<f64> = sim_results.iter().map(|x| x.2).collect();

    Ok(RandomEntryResult {
        simulations: sims,
        target_long_trades: target_long,
        target_short_trades: target_short,
        sharpe: summarize_random_metric(&per_sim_sharpe, strat_metrics.sharpe),
        net_profit: summarize_random_metric(&per_sim_net_profit, strat_metrics.net_profit),
        profit_factor: summarize_random_metric(&per_sim_profit_factor, strat_metrics.profit_factor),
        per_sim_sharpe,
        per_sim_net_profit,
        per_sim_profit_factor,
    })
}

pub fn run_benchmarks(
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
    genome: &StrategyGenome,
    config: &BacktestConfig,
    bench_cfg: &BenchmarkConfig,
) -> Result<BenchmarkReport> {
    let mut eq_bt = config.clone();
    eq_bt.record_trades = true;
    eq_bt.record_equity = true;
    let strat_res = run_backtest(data, cache, registry, genome, &eq_bt)?;

    let total_bars = data.len().saturating_sub(config.warmup_bars).max(1) as f64;
    let bars_in_market: usize = strat_res.trades.iter().map(|t| t.bars_held).sum();
    let exposure_pct = ((bars_in_market as f64) / total_bars * 100.0).min(100.0);

    let buy_and_hold = if bench_cfg.include_buy_and_hold {
        Some(compute_buy_and_hold(data, config, exposure_pct))
    } else {
        None
    };

    let bh_daily_sr = buy_and_hold
        .as_ref()
        .map(|bh| bh.metrics.sharpe / 252.0_f64.sqrt());

    let dsr = if bench_cfg.include_dsr {
        Some(compute_psr_dsr(
            &strat_res.equity_curve,
            config.initial_capital,
            bench_cfg.total_evaluations,
            bh_daily_sr,
        ))
    } else {
        None
    };

    let random_entry = if bench_cfg.include_random_entry {
        Some(run_random_entry_benchmark(
            data,
            cache,
            registry,
            genome,
            config,
            &strat_res.metrics,
            bench_cfg.random_entry_simulations,
            bench_cfg.seed,
        )?)
    } else {
        None
    };

    Ok(BenchmarkReport {
        buy_and_hold,
        dsr,
        random_entry,
    })
}
