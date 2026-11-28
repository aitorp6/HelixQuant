use crate::backtest::engine::run_backtest;
use crate::backtest::metrics::{
    compute_metrics, BacktestMetrics, EquityPoint, TradeRecord, TradeStatsAccum,
};
use crate::data::{MarketData, WfWindow};
use crate::error::{GeneticError, Result};
use crate::evolution::engine::{EvolutionConfig, EvolutionEngine};
use crate::genome::ast::StrategyGenome;
use crate::indicators::{IndicatorCache, IndicatorRegistry};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkForwardConfig {
    #[serde(default = "default_n_splits")]
    pub n_splits: usize,
    #[serde(default = "default_train_ratio")]
    pub train_ratio: f64,
    #[serde(default)]
    pub in_sample_bars: Option<usize>,
    #[serde(default)]
    pub out_of_sample_bars: Option<usize>,
    #[serde(default)]
    pub anchored: bool,
    #[serde(default)]
    pub evolution: EvolutionConfig,
}

fn default_n_splits() -> usize { 5 }
fn default_train_ratio() -> f64 { 0.7 }

impl Default for WalkForwardConfig {
    fn default() -> Self {
        Self {
            n_splits: 5,
            train_ratio: 0.7,
            in_sample_bars: None,
            out_of_sample_bars: None,
            anchored: false,
            evolution: EvolutionConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkForwardFold {
    pub fold: usize,
    pub train_start: usize,
    pub train_end: usize,
    pub test_start: usize,
    pub test_end: usize,
    pub is_metrics: BacktestMetrics,
    pub oos_metrics: BacktestMetrics,
    pub best_genome: StrategyGenome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkForwardResult {
    pub folds: Vec<WalkForwardFold>,
    pub combined_oos_metrics: BacktestMetrics,
    pub combined_oos_trades: Vec<TradeRecord>,
    pub combined_oos_equity: Vec<EquityPoint>,
    pub wfe: f64,
}

pub fn compute_windows(data: &MarketData, cfg: &WalkForwardConfig) -> Result<Vec<WfWindow>> {
    let n = data.len();
    let k = cfg.n_splits.max(1);
    if let (Some(is_b), Some(oos_b)) = (cfg.in_sample_bars, cfg.out_of_sample_bars) {
        return data.walk_forward_windows(k, is_b, oos_b, cfg.anchored);
    }
    if cfg.train_ratio <= 0.1 || cfg.train_ratio >= 0.95 {
        return Err(GeneticError::InvalidConfig(format!(
            "Invalid walk-forward train_ratio: {}",
            cfg.train_ratio
        )));
    }
    // Total n = initial_train + k * test_bars, where initial_train / (initial_train + test_bars) ~= train_ratio
    // Let test_bars = floor(n * (1 - train_ratio) / k) or derived cleanly so train_bars >= test_bars:
    let denom = cfg.train_ratio / (1.0 - cfg.train_ratio) + (k as f64);
    let test_bars = ((n as f64) / denom).floor() as usize;
    let test_bars = test_bars.max(100);
    let train_bars = n.saturating_sub(k * test_bars);
    if train_bars < 200 {
        return Err(GeneticError::InvalidData(format!(
            "Dataset ({n} bars) too small for {k} walk-forward splits"
        )));
    }
    data.walk_forward_windows(k, train_bars, test_bars, cfg.anchored)
}

pub fn run_walk_forward<F>(
    data: &MarketData,
    registry: &IndicatorRegistry,
    config: &WalkForwardConfig,
    mut on_fold: F,
) -> Result<WalkForwardResult>
where
    F: FnMut(&WalkForwardFold),
{
    let windows = compute_windows(data, config)?;
    let initial_cap = config.evolution.backtest.initial_capital;
    let mut current_cap = initial_cap;

    let mut folds = Vec::with_capacity(windows.len());
    let mut combined_trades = Vec::new();
    let mut combined_equity = Vec::new();
    let mut daily_equities = Vec::new();
    let mut accum = TradeStatsAccum::new();
    let mut sum_is_ann_ret = 0.0;
    let mut sum_oos_ann_ret = 0.0;

    for w in windows {
        let train_data = data.slice(w.train_start, w.train_end)?;
        let test_data = data.slice(w.test_start, w.test_end)?;

        let mut fold_evo_cfg = config.evolution.clone();
        fold_evo_cfg.seed = config.evolution.seed.wrapping_add((w.fold as u64) * 101);
        let evo_res = EvolutionEngine::run(&train_data, registry, &fold_evo_cfg, |_| {})?;
        let best = evo_res
            .hall_of_fame
            .into_iter()
            .next()
            .ok_or_else(|| GeneticError::InvalidData("Empty Hall of Fame in fold".into()))?;

        let oos_cache = IndicatorCache::new();
        let mut oos_bt_cfg = config.evolution.backtest.clone();
        oos_bt_cfg.initial_capital = current_cap;
        oos_bt_cfg.record_trades = true;
        oos_bt_cfg.record_equity = true;

        let oos_res = run_backtest(&test_data, &oos_cache, registry, &best.genome, &oos_bt_cfg)?;

        let is_days = best.metrics.trading_days.max(1) as f64;
        let oos_days = oos_res.metrics.trading_days.max(1) as f64;
        sum_is_ann_ret += (best.metrics.net_profit / initial_cap) * (252.0 / is_days);
        sum_oos_ann_ret += (oos_res.metrics.net_profit / current_cap.max(1.0)) * (252.0 / oos_days);

        for mut t in oos_res.trades {
            t.entry_bar += w.test_start;
            t.exit_bar += w.test_start;
            accum.push(t.side, t.net_pnl, t.bars_held);
            combined_trades.push(t);
        }
        for mut ep in oos_res.equity_curve {
            ep.bar_idx += w.test_start;
            daily_equities.push(ep.equity);
            combined_equity.push(ep);
        }
        if let Some(last) = daily_equities.last().copied() {
            current_cap = last;
        }

        let fold = WalkForwardFold {
            fold: w.fold,
            train_start: w.train_start,
            train_end: w.train_end,
            test_start: w.test_start,
            test_end: w.test_end,
            is_metrics: best.metrics,
            oos_metrics: oos_res.metrics,
            best_genome: best.genome,
        };
        on_fold(&fold);
        folds.push(fold);
    }

    let combined_oos_metrics = compute_metrics(initial_cap, &accum, &daily_equities);
    let wfe = if sum_is_ann_ret > 1e-9 {
        sum_oos_ann_ret / sum_is_ann_ret
    } else {
        0.0
    };

    Ok(WalkForwardResult {
        folds,
        combined_oos_metrics,
        combined_oos_trades: combined_trades,
        combined_oos_equity: combined_equity,
        wfe,
    })
}
