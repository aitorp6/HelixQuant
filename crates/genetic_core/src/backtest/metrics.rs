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
    #[serde(default)]
    pub martin_ratio: f64,
    #[serde(default)]
    pub lake_ratio: f64,
    #[serde(default)]
    pub recovery_factor: f64,
    #[serde(default)]
    pub k_ratio: f64,
    #[serde(default)]
    pub omega_ratio: f64,
    #[serde(default)]
    pub tail_ratio: f64,
    #[serde(default)]
    pub max_dd_duration_days: u32,
    #[serde(default)]
    pub monthly_win_rate: f64,
    #[serde(default)]
    pub directional_balance: f64,
    #[serde(default)]
    pub payoff_ratio: f64,
    #[serde(default)]
    pub net_profit_ex_top3: f64,
    #[serde(default)]
    pub outlier_dependency_pct: f64,
    #[serde(default)]
    pub trades_per_year: f64,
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
    pub top3_wins: [f64; 3],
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
            top3_wins: [0.0; 3],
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
            if net_pnl > self.top3_wins[0] {
                self.top3_wins[2] = self.top3_wins[1];
                self.top3_wins[1] = self.top3_wins[0];
                self.top3_wins[0] = net_pnl;
            } else if net_pnl > self.top3_wins[1] {
                self.top3_wins[2] = self.top3_wins[1];
                self.top3_wins[1] = net_pnl;
            } else if net_pnl > self.top3_wins[2] {
                self.top3_wins[2] = net_pnl;
            }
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

fn year_month_from_unix(ts: i64) -> (i32, u32) {
    // Howard Hinnant's civil-from-days algorithm (UTC)
    let z = ts.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
    (year, m as u32)
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64) * p.clamp(0.0, 1.0);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] * (1.0 - (idx - lo as f64)) + sorted[hi] * (idx - lo as f64)
    }
}

pub fn compute_metrics(
    initial_capital: f64,
    accum: &TradeStatsAccum,
    daily_equities: &[f64],
) -> BacktestMetrics {
    compute_metrics_with_timestamps(initial_capital, accum, daily_equities, &[])
}

pub fn compute_metrics_with_timestamps(
    initial_capital: f64,
    accum: &TradeStatsAccum,
    daily_equities: &[f64],
    daily_timestamps: &[i64],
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

    // Drawdown, Ulcer index, Lake ratio, DD duration, R^2, K-Ratio and daily return metrics
    let mut peak = initial_capital;
    let mut max_dd_usd = 0.0f64;
    let mut max_dd_pct = 0.0f64;
    let mut sum_dd_pct_sq = 0.0f64;
    let mut sum_dd_usd = 0.0f64;
    let mut sum_eq = 0.0f64;
    let mut cur_dd_days = 0u32;
    let mut max_dd_duration_days = 0u32;
    let d_len = daily_equities.len();

    let mut daily_rets = Vec::with_capacity(d_len);
    let mut prev_eq = initial_capital;

    for &eq in daily_equities {
        if eq >= peak {
            peak = eq;
            cur_dd_days = 0;
        } else {
            cur_dd_days += 1;
            if cur_dd_days > max_dd_duration_days {
                max_dd_duration_days = cur_dd_days;
            }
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
        sum_dd_usd += dd_usd;
        sum_eq += eq.max(0.0);

        let ret = if prev_eq > 1e-12 { (eq - prev_eq) / prev_eq } else { 0.0 };
        daily_rets.push(ret);
        prev_eq = eq;
    }

    let ulcer_index = if d_len > 0 {
        (sum_dd_pct_sq / d_len as f64).sqrt()
    } else {
        0.0
    };
    let lake_ratio = if sum_eq > 1e-12 {
        (sum_dd_usd / sum_eq).clamp(0.0, 1.0)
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
    let martin_ratio = if ulcer_index > 1e-6 {
        cagr_pct / ulcer_index
    } else if cagr_pct > 0.0 {
        10.0
    } else {
        0.0
    };
    let recovery_factor = if max_dd_usd > 1e-6 {
        accum.net_profit / max_dd_usd
    } else if accum.net_profit > 0.0 {
        10.0
    } else {
        0.0
    };
    let payoff_ratio = if avg_loss > 1e-12 {
        avg_win / avg_loss
    } else if avg_win > 0.0 {
        10.0
    } else {
        0.0
    };
    let directional_balance = if accum.long_trades > 0
        && accum.short_trades > 0
        && accum.long_net_profit > 0.0
        && accum.short_net_profit > 0.0
    {
        let total_abs = accum.long_net_profit.abs() + accum.short_net_profit.abs();
        if total_abs > 1e-12 {
            (1.0 - (accum.long_net_profit - accum.short_net_profit).abs() / total_abs)
                .clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let (omega_ratio, tail_ratio) = if !daily_rets.is_empty() {
        let gains: f64 = daily_rets.iter().map(|&r| r.max(0.0)).sum();
        let losses: f64 = daily_rets.iter().map(|&r| (-r).max(0.0)).sum();
        let omega = if losses > 1e-12 {
            (gains / losses).min(10.0)
        } else if gains > 0.0 {
            10.0
        } else {
            0.0
        };
        let mut sorted_rets = daily_rets.clone();
        sorted_rets.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p95 = percentile_sorted(&sorted_rets, 0.95);
        let p5 = percentile_sorted(&sorted_rets, 0.05);
        let tail = if p5.abs() > 1e-12 {
            (p95.max(0.0) / p5.abs()).min(10.0)
        } else if p95 > 0.0 {
            10.0
        } else {
            0.0
        };
        (omega, tail)
    } else {
        (0.0, 0.0)
    };

    let monthly_win_rate = if daily_timestamps.len() == d_len && d_len > 0 {
        let mut months: Vec<((i32, u32), f64)> = Vec::new();
        let mut prev_month_end_eq = initial_capital;
        let mut cur_ym: Option<(i32, u32)> = None;
        let mut last_eq = initial_capital;
        for idx in 0..d_len {
            let ts = daily_timestamps[idx];
            if ts <= 0 {
                continue;
            }
            let ym = year_month_from_unix(ts);
            let eq = daily_equities[idx];
            match cur_ym {
                None => {
                    cur_ym = Some(ym);
                    last_eq = eq;
                }
                Some(prev_ym) if prev_ym != ym => {
                    months.push((prev_ym, last_eq - prev_month_end_eq));
                    prev_month_end_eq = last_eq;
                    cur_ym = Some(ym);
                    last_eq = eq;
                }
                Some(_) => {
                    last_eq = eq;
                }
            }
        }
        if let Some(ym) = cur_ym {
            months.push((ym, last_eq - prev_month_end_eq));
        }
        if months.is_empty() {
            0.0
        } else {
            let wins = months.iter().filter(|(_, pnl)| *pnl > 0.0).count();
            wins as f64 / months.len() as f64
        }
    } else {
        0.0
    };

    // R^2 and K-Ratio of daily equity curve against linear trend
    let (equity_r2, k_ratio) = if d_len >= 3 {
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
        let r2 = if sxx > 1e-12 && syy > 1e-12 {
            let r = sxy / (sxx * syy).sqrt();
            let v = (r * r).clamp(0.0, 1.0);
            if sxy >= 0.0 { v } else { 0.0 }
        } else {
            0.0
        };
        let k = if sxx > 1e-12 {
            let slope = sxy / sxx;
            let intercept = mean_y - slope * mean_x;
            let rss: f64 = daily_equities
                .iter()
                .enumerate()
                .map(|(idx, &y)| {
                    let resid = y - (intercept + slope * (idx as f64));
                    resid * resid
                })
                .sum();
            let se_slope = ((rss / (m - 2.0)).max(0.0) / sxx).sqrt();
            if se_slope > 1e-12 {
                (slope / (se_slope * m.sqrt())).clamp(-10.0, 10.0)
            } else if slope > 0.0 {
                10.0
            } else {
                0.0
            }
        } else {
            0.0
        };
        (r2, k)
    } else {
        (0.0, 0.0)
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

    let top3_sum: f64 = accum.top3_wins.iter().sum();
    let net_profit_ex_top3 = accum.net_profit - top3_sum;
    let outlier_dependency_pct = if accum.net_profit > 1e-9 {
        (top3_sum / accum.net_profit * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let trades_per_year = if d_len > 0 {
        (n as f64) / ((d_len as f64) / 252.0).max(1.0 / 252.0)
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
        martin_ratio,
        lake_ratio,
        recovery_factor,
        k_ratio,
        omega_ratio,
        tail_ratio,
        max_dd_duration_days,
        monthly_win_rate,
        directional_balance,
        payoff_ratio,
        net_profit_ex_top3,
        outlier_dependency_pct,
        trades_per_year,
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
