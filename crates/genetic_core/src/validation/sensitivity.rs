use crate::backtest::engine::{run_backtest, BacktestConfig};
use crate::data::MarketData;
use crate::error::Result;
use crate::genome::ast::{BoolExpr, Operand, SeriesRef, StopSpec, StrategyGenome};
use crate::genome::mirror::sync_symmetric_genome;
use crate::indicators::{IndicatorCache, IndicatorRegistry};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensitivityConfig {
    #[serde(default = "default_perts")]
    pub perturbation_pcts: Vec<f64>,
}

fn default_perts() -> Vec<f64> {
    vec![-0.2, -0.1, 0.1, 0.2]
}

impl Default for SensitivityConfig {
    fn default() -> Self {
        Self {
            perturbation_pcts: default_perts(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensitivityPoint {
    pub label: String,
    pub perturbation_pct: f64,
    pub net_profit: f64,
    pub sharpe: f64,
    pub profit_factor: f64,
    pub max_drawdown_pct: f64,
    #[serde(default)]
    pub calmar: f64,
    pub total_trades: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensitivityReport {
    pub base_net_profit: f64,
    pub base_sharpe: f64,
    #[serde(default)]
    pub base_profit_factor: f64,
    #[serde(default)]
    pub base_max_drawdown_pct: f64,
    #[serde(default)]
    pub base_calmar: f64,
    #[serde(default)]
    pub base_total_trades: usize,
    pub points: Vec<SensitivityPoint>,
    pub profitable_ratio: f64,
    pub sharpe_stability: f64,
}

fn perturb_series(s: &SeriesRef, pct: f64, registry: &IndicatorRegistry) -> SeriesRef {
    let mut out = s.clone();
    if let Some(plugin) = registry.get(&s.indicator) {
        let meta = plugin.metadata();
        for (i, val) in out.params.iter_mut().enumerate() {
            if let Some(spec) = meta.param_specs.get(i) {
                let mut nv = *val * (1.0 + pct);
                if spec.is_int {
                    nv = nv.round();
                } else {
                    nv = (nv * 10.0).round() / 10.0;
                }
                *val = nv.clamp(spec.min, spec.max);
            }
        }
        if out.indicator.starts_with("MACD") && out.params.len() >= 2 && out.params[0] >= out.params[1] {
            out.params[0] = (out.params[1] - 2.0).max(2.0);
        }
    }
    out
}

fn perturb_expr(expr: &BoolExpr, pct: f64, registry: &IndicatorRegistry) -> BoolExpr {
    match expr {
        BoolExpr::And(a, b) => BoolExpr::And(
            Box::new(perturb_expr(a, pct, registry)),
            Box::new(perturb_expr(b, pct, registry)),
        ),
        BoolExpr::Or(a, b) => BoolExpr::Or(
            Box::new(perturb_expr(a, pct, registry)),
            Box::new(perturb_expr(b, pct, registry)),
        ),
        BoolExpr::Not(a) => BoolExpr::Not(Box::new(perturb_expr(a, pct, registry))),
        BoolExpr::Cmp { left, op, right } => BoolExpr::Cmp {
            left: perturb_series(left, pct, registry),
            op: *op,
            right: match right {
                Operand::Series(rs) => Operand::Series(perturb_series(rs, pct, registry)),
                Operand::Const(c) => Operand::Const(*c),
            },
        },
        BoolExpr::Cross { left, dir, right } => BoolExpr::Cross {
            left: perturb_series(left, pct, registry),
            dir: *dir,
            right: match right {
                Operand::Series(rs) => Operand::Series(perturb_series(rs, pct, registry)),
                Operand::Const(c) => Operand::Const(*c),
            },
        },
        BoolExpr::Rising { series, bars } => BoolExpr::Rising {
            series: perturb_series(series, pct, registry),
            bars: *bars,
        },
        BoolExpr::Falling { series, bars } => BoolExpr::Falling {
            series: perturb_series(series, pct, registry),
            bars: *bars,
        },
    }
}

fn perturb_stop(spec: &StopSpec, pct: f64) -> StopSpec {
    match spec {
        StopSpec::None => StopSpec::None,
        StopSpec::Ticks(t) => StopSpec::Ticks(((*t as f64) * (1.0 + pct)).round().max(2.0) as u32),
        StopSpec::AtrMultiple { period, mult } => StopSpec::AtrMultiple {
            period: *period,
            mult: ((*mult * (1.0 + pct)) * 10.0).round().max(5.0) / 10.0,
        },
        StopSpec::RrMultiple(r) => StopSpec::RrMultiple(((*r * (1.0 + pct)) * 10.0).round().max(5.0) / 10.0),
    }
}

pub fn run_sensitivity(
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
    genome: &StrategyGenome,
    backtest_cfg: &BacktestConfig,
    sens_cfg: &SensitivityConfig,
) -> Result<SensitivityReport> {
    let mut fast_bt = backtest_cfg.clone();
    fast_bt.record_trades = false;
    fast_bt.record_equity = false;

    let base_res = run_backtest(data, cache, registry, genome, &fast_bt)?;
    let mut points = Vec::new();

    for &pct in &sens_cfg.perturbation_pcts {
        // 1. Perturb indicator parameters
        let mut g_ind = genome.clone();
        g_ind.entry_long = g_ind.entry_long.as_ref().map(|e| perturb_expr(e, pct, registry));
        g_ind.entry_short = g_ind.entry_short.as_ref().map(|e| perturb_expr(e, pct, registry));
        g_ind.exit_long = g_ind.exit_long.as_ref().map(|e| perturb_expr(e, pct, registry));
        g_ind.exit_short = g_ind.exit_short.as_ref().map(|e| perturb_expr(e, pct, registry));
        sync_symmetric_genome(&mut g_ind, registry);
        let r_ind = run_backtest(data, cache, registry, &g_ind, &fast_bt)?;
        points.push(SensitivityPoint {
            label: format!("Indicators {:+.0}%", pct * 100.0),
            perturbation_pct: pct,
            net_profit: r_ind.metrics.net_profit,
            sharpe: r_ind.metrics.sharpe,
            profit_factor: r_ind.metrics.profit_factor,
            max_drawdown_pct: r_ind.metrics.max_drawdown_pct,
            calmar: r_ind.metrics.calmar,
            total_trades: r_ind.metrics.total_trades,
        });

        // 2. Perturb SL/TP
        let mut g_risk = genome.clone();
        g_risk.risk.stop_loss = perturb_stop(&g_risk.risk.stop_loss, pct);
        g_risk.risk.take_profit = perturb_stop(&g_risk.risk.take_profit, pct);
        let r_risk = run_backtest(data, cache, registry, &g_risk, &fast_bt)?;
        points.push(SensitivityPoint {
            label: format!("Risk SL/TP {:+.0}%", pct * 100.0),
            perturbation_pct: pct,
            net_profit: r_risk.metrics.net_profit,
            sharpe: r_risk.metrics.sharpe,
            profit_factor: r_risk.metrics.profit_factor,
            max_drawdown_pct: r_risk.metrics.max_drawdown_pct,
            calmar: r_risk.metrics.calmar,
            total_trades: r_risk.metrics.total_trades,
        });
    }

    let profitable = points.iter().filter(|p| p.net_profit > 0.0).count();
    let profitable_ratio = if points.is_empty() {
        0.0
    } else {
        profitable as f64 / points.len() as f64
    };
    let sharpe_stability = if points.is_empty() || base_res.metrics.sharpe.abs() < 1e-6 {
        0.0
    } else {
        let avg_s = points.iter().map(|p| p.sharpe).sum::<f64>() / points.len() as f64;
        (avg_s / base_res.metrics.sharpe).clamp(0.0, 2.0)
    };

    Ok(SensitivityReport {
        base_net_profit: base_res.metrics.net_profit,
        base_sharpe: base_res.metrics.sharpe,
        base_profit_factor: base_res.metrics.profit_factor,
        base_max_drawdown_pct: base_res.metrics.max_drawdown_pct,
        base_calmar: base_res.metrics.calmar,
        base_total_trades: base_res.metrics.total_trades,
        points,
        profitable_ratio,
        sharpe_stability,
    })
}
