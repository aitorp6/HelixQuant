use crate::backtest::metrics::BacktestMetrics;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricName {
    Sharpe,
    Sortino,
    Calmar,
    ProfitFactor,
    Sqn,
    NetProfit,
    EquityR2,
    MaxDrawdownPct,
    MaxDrawdownUsd,
    WinRate,
    Expectancy,
    NodeCount,
    TradeCount,
    UlcerIndex,
    MartinRatio,
    LakeRatio,
    RecoveryFactor,
    KRatio,
    OmegaRatio,
    TailRatio,
    MaxDdDurationDays,
    MonthlyWinRate,
    DirectionalBalance,
    PayoffRatio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptDirection {
    Maximize,
    Minimize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EvolutionMode {
    #[default]
    Scalar,
    Nsga2,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalarWeight {
    pub metric: MetricName,
    pub weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NsgaObjective {
    pub metric: MetricName,
    pub direction: OptDirection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitnessConfig {
    #[serde(default)]
    pub mode: EvolutionMode,
    #[serde(default = "default_scalar_weights")]
    pub scalar_weights: Vec<ScalarWeight>,
    #[serde(default = "default_nsga2_objectives")]
    pub nsga2_objectives: Vec<NsgaObjective>,
    #[serde(default = "default_min_trades")]
    pub min_trades: usize,
    #[serde(default = "default_max_dd_pct")]
    pub max_drawdown_pct_limit: f64,
    #[serde(default = "default_parsimony")]
    pub parsimony_coeff: f64,
    #[serde(default)]
    pub min_profit_factor: Option<f64>,
    #[serde(default)]
    pub min_equity_r2: Option<f64>,
    #[serde(default)]
    pub min_k_ratio: Option<f64>,
    #[serde(default)]
    pub max_dd_duration_days: Option<u32>,
    #[serde(default)]
    pub max_ulcer_index: Option<f64>,
    #[serde(default)]
    pub max_lake_ratio: Option<f64>,
    #[serde(default)]
    pub min_sqn: Option<f64>,
    #[serde(default)]
    pub min_directional_balance: Option<f64>,
    #[serde(default)]
    pub max_outlier_dependency_pct: Option<f64>,
    #[serde(default)]
    pub min_trades_per_year: Option<f64>,
    #[serde(default)]
    pub max_trades_per_year: Option<f64>,
}

fn default_min_trades() -> usize { 20 }
fn default_max_dd_pct() -> f64 { 35.0 }
fn default_parsimony() -> f64 { 0.005 }

fn default_scalar_weights() -> Vec<ScalarWeight> {
    vec![
        ScalarWeight { metric: MetricName::Sharpe, weight: 0.40 },
        ScalarWeight { metric: MetricName::Calmar, weight: 0.30 },
        ScalarWeight { metric: MetricName::ProfitFactor, weight: 0.20 },
        ScalarWeight { metric: MetricName::EquityR2, weight: 0.10 },
    ]
}

fn default_nsga2_objectives() -> Vec<NsgaObjective> {
    vec![
        NsgaObjective { metric: MetricName::Calmar, direction: OptDirection::Maximize },
        NsgaObjective { metric: MetricName::MaxDrawdownPct, direction: OptDirection::Minimize },
        NsgaObjective { metric: MetricName::NodeCount, direction: OptDirection::Minimize },
    ]
}

impl Default for FitnessConfig {
    fn default() -> Self {
        Self {
            mode: EvolutionMode::Scalar,
            scalar_weights: default_scalar_weights(),
            nsga2_objectives: default_nsga2_objectives(),
            min_trades: default_min_trades(),
            max_drawdown_pct_limit: default_max_dd_pct(),
            parsimony_coeff: default_parsimony(),
            min_profit_factor: None,
            min_equity_r2: None,
            min_k_ratio: None,
            max_dd_duration_days: None,
            max_ulcer_index: None,
            max_lake_ratio: None,
            min_sqn: None,
            min_directional_balance: None,
            max_outlier_dependency_pct: None,
            min_trades_per_year: None,
            max_trades_per_year: None,
        }
    }
}

pub fn extract_metric(metrics: &BacktestMetrics, node_count: usize, name: MetricName) -> f64 {
    match name {
        MetricName::Sharpe => metrics.sharpe.clamp(-5.0, 10.0),
        MetricName::Sortino => metrics.sortino.clamp(-5.0, 12.0),
        MetricName::Calmar => metrics.calmar.clamp(-5.0, 10.0),
        MetricName::ProfitFactor => metrics.profit_factor.clamp(0.0, 5.0),
        MetricName::Sqn => metrics.sqn.clamp(-5.0, 10.0),
        MetricName::NetProfit => metrics.net_profit,
        MetricName::EquityR2 => metrics.equity_r2,
        MetricName::MaxDrawdownPct => metrics.max_drawdown_pct,
        MetricName::MaxDrawdownUsd => metrics.max_drawdown_usd,
        MetricName::WinRate => metrics.win_rate,
        MetricName::Expectancy => metrics.expectancy,
        MetricName::NodeCount => node_count as f64,
        MetricName::TradeCount => metrics.total_trades as f64,
        MetricName::UlcerIndex => metrics.ulcer_index,
        MetricName::MartinRatio => metrics.martin_ratio.clamp(-5.0, 10.0),
        MetricName::LakeRatio => metrics.lake_ratio,
        MetricName::RecoveryFactor => metrics.recovery_factor.clamp(-5.0, 10.0),
        MetricName::KRatio => metrics.k_ratio.clamp(-5.0, 10.0),
        MetricName::OmegaRatio => metrics.omega_ratio.clamp(0.0, 10.0),
        MetricName::TailRatio => metrics.tail_ratio.clamp(0.0, 10.0),
        MetricName::MaxDdDurationDays => metrics.max_dd_duration_days as f64,
        MetricName::MonthlyWinRate => metrics.monthly_win_rate,
        MetricName::DirectionalBalance => metrics.directional_balance,
        MetricName::PayoffRatio => metrics.payoff_ratio.clamp(0.0, 10.0),
    }
}

fn extra_filter_violation(metrics: &BacktestMetrics, cfg: &FitnessConfig) -> f64 {
    let mut viol = 0.0;
    if let Some(min_pf) = cfg.min_profit_factor {
        if metrics.profit_factor < min_pf {
            viol += min_pf - metrics.profit_factor;
        }
    }
    if let Some(min_r2) = cfg.min_equity_r2 {
        if metrics.equity_r2 < min_r2 {
            viol += (min_r2 - metrics.equity_r2) * 5.0;
        }
    }
    if let Some(min_k) = cfg.min_k_ratio {
        if metrics.k_ratio < min_k {
            viol += min_k - metrics.k_ratio;
        }
    }
    if let Some(max_days) = cfg.max_dd_duration_days {
        if metrics.max_dd_duration_days > max_days {
            viol += ((metrics.max_dd_duration_days - max_days) as f64) / 30.0;
        }
    }
    if let Some(max_ulcer) = cfg.max_ulcer_index {
        if metrics.ulcer_index > max_ulcer {
            viol += metrics.ulcer_index - max_ulcer;
        }
    }
    if let Some(max_lake) = cfg.max_lake_ratio {
        if metrics.lake_ratio > max_lake {
            viol += (metrics.lake_ratio - max_lake) * 5.0;
        }
    }
    if let Some(min_sqn) = cfg.min_sqn {
        if metrics.sqn < min_sqn {
            viol += min_sqn - metrics.sqn;
        }
    }
    if let Some(min_db) = cfg.min_directional_balance {
        if metrics.directional_balance < min_db {
            viol += (min_db - metrics.directional_balance) * 5.0;
        }
    }
    if let Some(max_out) = cfg.max_outlier_dependency_pct {
        if metrics.outlier_dependency_pct > max_out {
            viol += (metrics.outlier_dependency_pct - max_out) / 10.0;
        }
    }
    if let Some(min_tpy) = cfg.min_trades_per_year {
        if metrics.trades_per_year < min_tpy {
            viol += (min_tpy - metrics.trades_per_year) / 10.0;
        }
    }
    if let Some(max_tpy) = cfg.max_trades_per_year {
        if metrics.trades_per_year > max_tpy {
            viol += (metrics.trades_per_year - max_tpy) / 10.0;
        }
    }
    viol
}

pub fn score_scalar(metrics: &BacktestMetrics, node_count: usize, cfg: &FitnessConfig) -> f64 {
    if metrics.total_trades < cfg.min_trades {
        let ratio = metrics.total_trades as f64 / (cfg.min_trades.max(1) as f64);
        return -1000.0 + ratio * 500.0;
    }
    if metrics.max_drawdown_pct > cfg.max_drawdown_pct_limit {
        return -500.0 - (metrics.max_drawdown_pct - cfg.max_drawdown_pct_limit) * 10.0;
    }
    let extra_viol = extra_filter_violation(metrics, cfg);
    if extra_viol > 0.0 {
        return -250.0 - extra_viol * 100.0;
    }
    let mut sum = 0.0;
    for sw in &cfg.scalar_weights {
        let val = extract_metric(metrics, node_count, sw.metric);
        sum += sw.weight * val;
    }
    sum - cfg.parsimony_coeff * (node_count as f64)
}

pub fn objective_vector(
    metrics: &BacktestMetrics,
    node_count: usize,
    cfg: &FitnessConfig,
) -> Vec<f64> {
    let extra_viol = extra_filter_violation(metrics, cfg);
    let infeasible = metrics.total_trades < cfg.min_trades
        || metrics.max_drawdown_pct > cfg.max_drawdown_pct_limit
        || extra_viol > 0.0;
    if infeasible {
        let penalty = 1e6
            + (cfg.min_trades.saturating_sub(metrics.total_trades) as f64) * 100.0
            + (metrics.max_drawdown_pct - cfg.max_drawdown_pct_limit).max(0.0) * 100.0
            + extra_viol * 100.0;
        return vec![penalty; cfg.nsga2_objectives.len().max(1)];
    }
    cfg.nsga2_objectives
        .iter()
        .map(|obj| {
            let v = extract_metric(metrics, node_count, obj.metric);
            match obj.direction {
                OptDirection::Maximize => -v,
                OptDirection::Minimize => v,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_passing_metrics() -> BacktestMetrics {
        BacktestMetrics {
            net_profit: 5000.0,
            gross_profit: 9000.0,
            gross_loss: 4000.0,
            profit_factor: 2.25,
            total_trades: 50,
            winning_trades: 30,
            losing_trades: 20,
            win_rate: 0.60,
            avg_win: 300.0,
            avg_loss: 200.0,
            expectancy: 100.0,
            max_drawdown_usd: 800.0,
            max_drawdown_pct: 8.0,
            sharpe: 1.8,
            sortino: 2.5,
            calmar: 3.0,
            sqn: 2.4,
            equity_r2: 0.92,
            ulcer_index: 2.1,
            martin_ratio: 4.0,
            lake_ratio: 0.05,
            recovery_factor: 6.25,
            k_ratio: 2.5,
            omega_ratio: 2.1,
            tail_ratio: 1.5,
            max_dd_duration_days: 25,
            monthly_win_rate: 0.75,
            directional_balance: 0.65,
            payoff_ratio: 1.5,
            net_profit_ex_top3: 3200.0,
            outlier_dependency_pct: 36.0,
            trades_per_year: 120.0,
            avg_bars_in_trade: 8.0,
            long_trades: 25,
            long_net_profit: 2600.0,
            long_win_rate: 0.60,
            short_trades: 25,
            short_net_profit: 2400.0,
            short_win_rate: 0.60,
            trading_days: 252,
        }
    }

    #[test]
    fn test_extra_curve_and_consistency_filters_scalar_and_nsga2() {
        let base_m = sample_passing_metrics();
        let cfg = FitnessConfig {
            min_trades: 20,
            max_drawdown_pct_limit: 20.0,
            min_profit_factor: Some(1.2),
            min_equity_r2: Some(0.85),
            min_k_ratio: Some(1.5),
            max_dd_duration_days: Some(40),
            max_ulcer_index: Some(4.0),
            max_lake_ratio: Some(0.10),
            min_sqn: Some(1.8),
            min_directional_balance: Some(0.40),
            max_outlier_dependency_pct: Some(50.0),
            min_trades_per_year: Some(60.0),
            max_trades_per_year: Some(300.0),
            ..Default::default()
        };

        // Baseline passes both scalar (> 0) and NSGA-II (not penalized to >= 1e6)
        assert!(score_scalar(&base_m, 4, &cfg) > 0.0);
        assert!(objective_vector(&base_m, 4, &cfg)[0] < 1e5);

        let violations: Vec<BacktestMetrics> = vec![
            BacktestMetrics { profit_factor: 1.0, ..base_m.clone() },
            BacktestMetrics { equity_r2: 0.60, ..base_m.clone() },
            BacktestMetrics { k_ratio: 0.80, ..base_m.clone() },
            BacktestMetrics { max_dd_duration_days: 90, ..base_m.clone() },
            BacktestMetrics { ulcer_index: 6.5, ..base_m.clone() },
            BacktestMetrics { lake_ratio: 0.25, ..base_m.clone() },
            BacktestMetrics { sqn: 1.1, ..base_m.clone() },
            BacktestMetrics { directional_balance: 0.15, ..base_m.clone() },
            BacktestMetrics { outlier_dependency_pct: 65.0, ..base_m.clone() },
            BacktestMetrics { trades_per_year: 20.0, ..base_m.clone() },
            BacktestMetrics { trades_per_year: 400.0, ..base_m.clone() },
        ];

        for bad in violations {
            assert!(
                score_scalar(&bad, 4, &cfg) <= -250.0,
                "expected scalar penalty for {:?}",
                bad
            );
            assert!(
                objective_vector(&bad, 4, &cfg)[0] >= 1e6,
                "expected NSGA-II infeasibility penalty for {:?}",
                bad
            );
        }
    }
}
