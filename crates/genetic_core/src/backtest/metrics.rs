use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TradeSide {
    Long,
    Short,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExitReason {
    StopLoss,
    TakeProfit,
    TrailingStop,
    BreakevenStop,
    SignalExit,
    MaxBars,
    EodFlat,
    EndOfData,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeRecord {
    pub side: TradeSide,
    pub entry_bar: usize,
    pub exit_bar: usize,
    pub entry_time: i64,
    pub exit_time: i64,
    pub entry_price: f64,
    pub exit_price: f64,
    pub contracts: u32,
    pub gross_pnl: f64,
    pub commission: f64,
    pub net_pnl: f64,
    pub bars_held: usize,
    pub exit_reason: ExitReason,
    pub mae_usd: f64,
    pub mfe_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EquityPoint {
    pub bar_idx: usize,
    pub timestamp: i64,
    pub day_index: u32,
    pub equity: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BacktestMetrics {
    pub net_profit: f64,
    pub gross_profit: f64,
    pub gross_loss: f64,
    pub profit_factor: f64,
    pub total_trades: usize,
    pub winning_trades: usize,
    pub losing_trades: usize,
    pub win_rate: f64,
    pub avg_win: f64,
    pub avg_loss: f64,
    pub expectancy: f64,
    pub max_drawdown_usd: f64,
    pub max_drawdown_pct: f64,
    pub sharpe: f64,
    pub sortino: f64,
    pub calmar: f64,
    pub sqn: f64,
    pub equity_r2: f64,
    pub ulcer_index: f64,
    pub avg_bars_in_trade: f64,
    pub long_trades: usize,
    pub long_net_profit: f64,
    pub long_win_rate: f64,
    pub short_trades: usize,
    pub short_net_profit: f64,
    pub short_win_rate: f64,
    pub trading_days: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestResult {
    pub metrics: BacktestMetrics,
    pub trades: Vec<TradeRecord>,
    pub equity_curve: Vec<EquityPoint>,
}

pub struct TradeStatsAccum {
    pub net_profit: f64,
    pub gross_profit: f64,
    pub gross_loss: f64,
    pub total_trades: usize,
    pub winning_trades: usize,
    pub losing_trades: usize,
    pub sum_bars: usize,
    pub long_trades: usize,
    pub long_wins: usize,
    pub long_net_profit: f64,
    pub short_trades: usize,
    pub short_wins: usize,
    pub short_net_profit: f64,
    pub sum_pnl: f64,
    pub sum_pnl_sq: f64,
}

impl TradeStatsAccum {
    pub fn new() -> Self {
        Self {
            net_profit: 0.0,
            gross_profit: 0.0,
            gross_loss: 0.0,
            total_trades: 0,
            winning_trades: 0,
            losing_trades: 0,
            sum_bars: 0,
            long_trades: 0,
            long_wins: 0,
            long_net_profit: 0.0,
            short_trades: 0,
            short_wins: 0,
            short_net_profit: 0.0,
            sum_pnl: 0.0,
            sum_pnl_sq: 0.0,
        }
    }

    #[inline]
    pub fn push(&mut self, side: TradeSide, net_pnl: f64, bars_held: usize) {
        self.total_trades += 1;
        self.net_profit += net_pnl;
        self.sum_bars += bars_held;
        self.sum_pnl += net_pnl;
        self.sum_pnl_sq += net_pnl * net_pnl;

        if net_pnl > 0.0 {
            self.winning_trades += 1;
            self.gross_profit += net_pnl;
        } else {
            self.losing_trades += 1;
            self.gross_loss += net_pnl.abs();
        }

        match side {
            TradeSide::Long => {
                self.long_trades += 1;
                self.long_net_profit += net_pnl;
                if net_pnl > 0.0 {
                    self.long_wins += 1;
                }
            }
            TradeSide::Short => {
                self.short_trades += 1;
                self.short_net_profit += net_pnl;
                if net_pnl > 0.0 {
                    self.short_wins += 1;
                }
            }
        }
    }
}

impl Default for TradeStatsAccum {
    fn default() -> Self {
        Self::new()
    }
}

pub fn compute_metrics(
    initial_capital: f64,
    accum: &TradeStatsAccum,
    daily_equities: &[f64],
) -> BacktestMetrics {
    let n = accum.total_trades;
    let profit_factor = if accum.gross_loss > 1e-12 {
        (accum.gross_profit / accum.gross_loss).min(99.0)
    } else if accum.gross_profit > 0.0 {
        99.0
    } else {
        0.0
    };

    let win_rate = if n > 0 { accum.winning_trades as f64 / n as f64 } else { 0.0 };
    let avg_win = if accum.winning_trades > 0 {
        accum.gross_profit / accum.winning_trades as f64
    } else {
        0.0
    };
    let avg_loss = if accum.losing_trades > 0 {
        accum.gross_loss / accum.losing_trades as f64
    } else {
        0.0
    };
    let expectancy = if n > 0 { accum.net_profit / n as f64 } else { 0.0 };
    let avg_bars_in_trade = if n > 0 { accum.sum_bars as f64 / n as f64 } else { 0.0 };

    let sqn = if n >= 2 {
        let mean = accum.sum_pnl / n as f64;
        let var = ((accum.sum_pnl_sq / n as f64) - mean * mean).max(0.0);
        let std = var.sqrt();
        if std > 1e-12 {
            ((n as f64).min(100.0).sqrt()) * mean / std
        } else {
            0.0
        }
    } else {
        0.0
    };

    // Drawdown, Ulcer index, R^2 and daily return metrics
    let mut peak = initial_capital;
    let mut max_dd_usd = 0.0f64;
    let mut max_dd_pct = 0.0f64;
    let mut sum_dd_pct_sq = 0.0f64;
    let d_len = daily_equities.len();

    let mut daily_rets = Vec::with_capacity(d_len);
    let mut prev_eq = initial_capital;

    for &eq in daily_equities {
        if eq > peak {
            peak = eq;
        }
        let dd_usd = (peak - eq).max(0.0);
        let dd_pct = if peak > 1e-12 { (dd_usd / peak) * 100.0 } else { 0.0 };
        if dd_usd > max_dd_usd {
            max_dd_usd = dd_usd;
        }
        if dd_pct > max_dd_pct {
            max_dd_pct = dd_pct;
        }
        sum_dd_pct_sq += dd_pct * dd_pct;

        let ret = if prev_eq > 1e-12 { (eq - prev_eq) / prev_eq } else { 0.0 };
        daily_rets.push(ret);
        prev_eq = eq;
    }

    let ulcer_index = if d_len > 0 {
        (sum_dd_pct_sq / d_len as f64).sqrt()
    } else {
        0.0
    };

    let (sharpe, sortino) = if daily_rets.len() >= 2 {
        let m = daily_rets.len() as f64;
        let mean = daily_rets.iter().sum::<f64>() / m;
        let var = daily_rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (m - 1.0);
        let std = var.sqrt();
        let down_var = daily_rets
            .iter()
            .map(|&r| if r < 0.0 { r * r } else { 0.0 })
            .sum::<f64>()
            / m;
        let down_std = down_var.sqrt();
        let sh = if std > 1e-12 { (mean / std) * 252.0f64.sqrt() } else { 0.0 };
        let so = if down_std > 1e-12 {
            (mean / down_std) * 252.0f64.sqrt()
        } else if mean > 0.0 {
            10.0
        } else {
            0.0
        };
        (sh, so)
    } else {
        (0.0, 0.0)
    };

    let final_eq = daily_equities.last().copied().unwrap_or(initial_capital);
    let total_ret_pct = if initial_capital > 1e-12 {
        ((final_eq - initial_capital) / initial_capital) * 100.0
    } else {
        0.0
    };
    let years = (d_len as f64 / 252.0).max(1.0 / 252.0);
    let cagr_pct = if final_eq > 0.0 && initial_capital > 0.0 {
        ((final_eq / initial_capital).powf(1.0 / years) - 1.0) * 100.0
    } else {
        total_ret_pct / years
    };
    let calmar = if max_dd_pct > 1e-6 {
        cagr_pct / max_dd_pct
    } else if cagr_pct > 0.0 {
        10.0
    } else {
        0.0
    };

    // R^2 of daily equity curve against linear trend
    let equity_r2 = if d_len >= 3 {
        let m = d_len as f64;
        let mean_x = (m - 1.0) / 2.0;
        let mean_y = daily_equities.iter().sum::<f64>() / m;
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        for (idx, &y) in daily_equities.iter().enumerate() {
            let dx = idx as f64 - mean_x;
            let dy = y - mean_y;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        if sxx > 1e-12 && syy > 1e-12 {
            let r = sxy / (sxx * syy).sqrt();
            let r2 = (r * r).clamp(0.0, 1.0);
            if sxy >= 0.0 { r2 } else { 0.0 }
        } else {
            0.0
        }
    } else {
        0.0
    };

    let long_win_rate = if accum.long_trades > 0 {
        accum.long_wins as f64 / accum.long_trades as f64
    } else {
        0.0
    };
    let short_win_rate = if accum.short_trades > 0 {
        accum.short_wins as f64 / accum.short_trades as f64
    } else {
        0.0
    };

    BacktestMetrics {
        net_profit: accum.net_profit,
        gross_profit: accum.gross_profit,
        gross_loss: accum.gross_loss,
        profit_factor,
        total_trades: n,
        winning_trades: accum.winning_trades,
        losing_trades: accum.losing_trades,
        win_rate,
        avg_win,
        avg_loss,
        expectancy,
        max_drawdown_usd: max_dd_usd,
        max_drawdown_pct: max_dd_pct,
        sharpe,
        sortino,
        calmar,
        sqn,
        equity_r2,
        ulcer_index,
        avg_bars_in_trade,
        long_trades: accum.long_trades,
        long_net_profit: accum.long_net_profit,
        long_win_rate,
        short_trades: accum.short_trades,
        short_net_profit: accum.short_net_profit,
        short_win_rate,
        trading_days: d_len as u32,
    }
}
