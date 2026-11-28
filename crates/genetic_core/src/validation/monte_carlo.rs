use crate::backtest::metrics::TradeRecord;
use crate::config::InstrumentSpec;
use rand::seq::SliceRandom;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonteCarloConfig {
    #[serde(default = "default_sims")]
    pub simulations: usize,
    #[serde(default = "default_true")]
    pub with_replacement: bool,
    #[serde(default)]
    pub extra_slippage_ticks_max: u32,
    #[serde(default)]
    pub trade_skip_prob: f64,
    #[serde(default = "default_ruin_dd")]
    pub ruin_dd_pct: f64,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_sims() -> usize { 1000 }
fn default_true() -> bool { true }
fn default_ruin_dd() -> f64 { 30.0 }
fn default_seed() -> u64 { 42 }

impl Default for MonteCarloConfig {
    fn default() -> Self {
        Self {
            simulations: 1000,
            with_replacement: true,
            extra_slippage_ticks_max: 0,
            trade_skip_prob: 0.0,
            ruin_dd_pct: 30.0,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonteCarloResult {
    pub simulations: usize,
    pub n_trades: usize,
    pub percentile_steps: Vec<usize>,
    pub p5_curve: Vec<f64>,
    pub p25_curve: Vec<f64>,
    pub p50_curve: Vec<f64>,
    pub p75_curve: Vec<f64>,
    pub p95_curve: Vec<f64>,
    pub final_equity_p5: f64,
    pub final_equity_p50: f64,
    pub final_equity_p95: f64,
    pub max_dd_pct_p50: f64,
    pub max_dd_pct_p95: f64,
    pub max_dd_pct_p99: f64,
    pub prob_positive: f64,
    pub prob_ruin: f64,
    pub final_equities: Vec<f64>,
    pub max_dd_pcts: Vec<f64>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub fn run_monte_carlo(
    trades: &[TradeRecord],
    initial_capital: f64,
    instrument: &InstrumentSpec,
    config: &MonteCarloConfig,
) -> MonteCarloResult {
    let n = trades.len();
    let sims = config.simulations.max(1);
    if n == 0 {
        return MonteCarloResult {
            simulations: sims,
            n_trades: 0,
            percentile_steps: vec![0],
            p5_curve: vec![initial_capital],
            p25_curve: vec![initial_capital],
            p50_curve: vec![initial_capital],
            p75_curve: vec![initial_capital],
            p95_curve: vec![initial_capital],
            final_equity_p5: initial_capital,
            final_equity_p50: initial_capital,
            final_equity_p95: initial_capital,
            max_dd_pct_p50: 0.0,
            max_dd_pct_p95: 0.0,
            max_dd_pct_p99: 0.0,
            prob_positive: 0.0,
            prob_ruin: 0.0,
            final_equities: vec![initial_capital; sims],
            max_dd_pcts: vec![0.0; sims],
        };
    }

    // Sample up to 150 checkpoints along the trade trajectory for percentile fan chart
    let max_pts = 150usize;
    let mut steps: Vec<usize> = if n <= max_pts {
        (0..=n).collect()
    } else {
        let mut s: Vec<usize> = (0..max_pts)
            .map(|k| (k * n) / (max_pts - 1))
            .collect();
        s.dedup();
        if *s.last().unwrap() != n {
            s.push(n);
        }
        s
    };
    if steps[0] != 0 {
        steps.insert(0, 0);
    }

    let pnls: Vec<f64> = trades.iter().map(|t| t.net_pnl).collect();
    let contracts_list: Vec<u32> = trades.iter().map(|t| t.contracts).collect();
    let tick_val = instrument.tick_value();

    let sim_outputs: Vec<(f64, f64, Vec<f64>)> = (0..sims)
        .into_par_iter()
        .map(|sim_idx| {
            let mut rng = ChaCha8Rng::seed_from_u64(
                config.seed.wrapping_add((sim_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );

            let order: Vec<usize> = if config.with_replacement {
                (0..n).map(|_| rng.gen_range(0..n)).collect()
            } else {
                let mut idx: Vec<usize> = (0..n).collect();
                idx.shuffle(&mut rng);
                idx
            };

            let mut eq = initial_capital;
            let mut peak = initial_capital;
            let mut max_dd_pct = 0.0f64;
            let mut curve = Vec::with_capacity(steps.len());
            let mut next_step_pos = 0usize;
            if steps[0] == 0 {
                curve.push(eq);
                next_step_pos = 1;
            }

            for (step_idx, &trade_idx) in order.iter().enumerate() {
                let skip = config.trade_skip_prob > 0.0 && rng.gen_bool(config.trade_skip_prob.clamp(0.0, 0.99));
                if !skip {
                    let extra_ticks = if config.extra_slippage_ticks_max > 0 {
                        rng.gen_range(0..=config.extra_slippage_ticks_max) as f64
                    } else {
                        0.0
                    };
                    let extra_cost = extra_ticks * tick_val * (contracts_list[trade_idx] as f64);
                    eq += pnls[trade_idx] - extra_cost;
                    if eq > peak {
                        peak = eq;
                    }
                    let dd_pct = if peak > 1e-12 {
                        ((peak - eq).max(0.0) / peak) * 100.0
                    } else {
                        0.0
                    };
                    if dd_pct > max_dd_pct {
                        max_dd_pct = dd_pct;
                    }
                }
                let t_num = step_idx + 1;
                while next_step_pos < steps.len() && steps[next_step_pos] == t_num {
                    curve.push(eq);
                    next_step_pos += 1;
                }
            }
            while curve.len() < steps.len() {
                curve.push(eq);
            }
            (eq, max_dd_pct, curve)
        })
        .collect();

    let mut final_equities = Vec::with_capacity(sims);
    let mut max_dd_pcts = Vec::with_capacity(sims);
    let mut pos_count = 0usize;
    let mut ruin_count = 0usize;

    for (fe, dd, _) in &sim_outputs {
        final_equities.push(*fe);
        max_dd_pcts.push(*dd);
        if *fe > initial_capital {
            pos_count += 1;
        }
        if *dd >= config.ruin_dd_pct {
            ruin_count += 1;
        }
    }

    let mut sorted_eq = final_equities.clone();
    sorted_eq.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let mut sorted_dd = max_dd_pcts.clone();
    sorted_dd.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));

    let k = steps.len();
    let mut p5_curve = Vec::with_capacity(k);
    let mut p25_curve = Vec::with_capacity(k);
    let mut p50_curve = Vec::with_capacity(k);
    let mut p75_curve = Vec::with_capacity(k);
    let mut p95_curve = Vec::with_capacity(k);

    let mut col = Vec::with_capacity(sims);
    for col_idx in 0..k {
        col.clear();
        for (_, _, c) in &sim_outputs {
            col.push(c[col_idx]);
        }
        col.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        p5_curve.push(percentile(&col, 0.05));
        p25_curve.push(percentile(&col, 0.25));
        p50_curve.push(percentile(&col, 0.50));
        p75_curve.push(percentile(&col, 0.75));
        p95_curve.push(percentile(&col, 0.95));
    }

    MonteCarloResult {
        simulations: sims,
        n_trades: n,
        percentile_steps: steps,
        p5_curve,
        p25_curve,
        p50_curve,
        p75_curve,
        p95_curve,
        final_equity_p5: percentile(&sorted_eq, 0.05),
        final_equity_p50: percentile(&sorted_eq, 0.50),
        final_equity_p95: percentile(&sorted_eq, 0.95),
        max_dd_pct_p50: percentile(&sorted_dd, 0.50),
        max_dd_pct_p95: percentile(&sorted_dd, 0.95),
        max_dd_pct_p99: percentile(&sorted_dd, 0.99),
        prob_positive: pos_count as f64 / sims as f64,
        prob_ruin: ruin_count as f64 / sims as f64,
        final_equities,
        max_dd_pcts,
    }
}
