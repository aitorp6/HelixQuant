use crate::backtest::metrics::{
    compute_metrics, compute_metrics_with_timestamps, BacktestResult, EquityPoint, ExitReason,
    TradeRecord, TradeSide, TradeStatsAccum,
};
use crate::config::InstrumentSpec;
use crate::data::MarketData;
use crate::error::Result;
use crate::genome::ast::{StopSpec, StrategyGenome, TradeDirection};
use crate::genome::bitset::BitSeries;
use crate::genome::eval::eval_bool_expr;
use crate::indicators::{IndicatorCache, IndicatorRegistry};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestConfig {
    pub instrument: InstrumentSpec,
    #[serde(default = "default_capital")]
    pub initial_capital: f64,
    #[serde(default = "default_contracts")]
    pub contracts: u32,
    #[serde(default = "default_warmup")]
    pub warmup_bars: usize,
    #[serde(default)]
    pub record_trades: bool,
    #[serde(default)]
    pub record_equity: bool,
}

fn default_capital() -> f64 { 25_000.0 }
fn default_contracts() -> u32 { 1 }
fn default_warmup() -> usize { 60 }

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            instrument: InstrumentSpec::mes(),
            initial_capital: 25_000.0,
            contracts: 1,
            warmup_bars: 60,
            record_trades: false,
            record_equity: false,
        }
    }
}

#[derive(Debug, Clone)]
struct OpenPos {
    side: TradeSide,
    entry_bar: usize,
    entry_time: i64,
    entry_price: f64,
    sl_price: Option<f64>,
    tp_price: Option<f64>,
    trail_dist: Option<f64>,
    be_trigger_dist: Option<f64>,
    be_armed: bool,
    trail_moved: bool,
    best_favorable: f64,
    worst_adverse: f64,
}

fn resolve_atr_series(
    spec: &StopSpec,
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
) -> Result<Option<Arc<Vec<f64>>>> {
    match spec {
        StopSpec::AtrMultiple { period, .. } => {
            let s = cache.get_or_compute(data, registry, "ATR", &[*period as f64])?;
            Ok(Some(s))
        }
        _ => Ok(None),
    }
}

fn spec_distance(
    spec: &StopSpec,
    bar_idx: usize,
    atr_series: Option<&[f64]>,
    tick_size: f64,
    sl_dist_for_rr: Option<f64>,
) -> Option<f64> {
    match spec {
        StopSpec::None => None,
        StopSpec::Ticks(t) => Some((*t as f64) * tick_size),
        StopSpec::AtrMultiple { mult, .. } => {
            let atr = atr_series.and_then(|s| s.get(bar_idx).copied())?;
            if atr.is_finite() && atr > 0.0 {
                Some((atr * mult / tick_size).round().max(1.0) * tick_size)
            } else {
                None
            }
        }
        StopSpec::RrMultiple(r) => sl_dist_for_rr.map(|sl| (sl * r / tick_size).round().max(1.0) * tick_size),
    }
}

pub fn run_backtest(
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
    genome: &StrategyGenome,
    config: &BacktestConfig,
) -> Result<BacktestResult> {
    let allow_long = matches!(
        genome.direction,
        TradeDirection::LongOnly | TradeDirection::LongShort | TradeDirection::LongShortSymmetric
    );
    let allow_short = matches!(
        genome.direction,
        TradeDirection::ShortOnly | TradeDirection::LongShort | TradeDirection::LongShortSymmetric
    );

    let entry_long_bits: Option<BitSeries> = if allow_long {
        match &genome.entry_long {
            Some(e) => Some(eval_bool_expr(e, data, cache, registry)?),
            None => None,
        }
    } else {
        None
    };

    let entry_short_bits: Option<BitSeries> = if allow_short {
        match &genome.entry_short {
            Some(e) => Some(eval_bool_expr(e, data, cache, registry)?),
            None => None,
        }
    } else {
        None
    };

    let exit_long_bits: Option<BitSeries> = match &genome.exit_long {
        Some(e) => Some(eval_bool_expr(e, data, cache, registry)?),
        None => None,
    };
    let exit_short_bits: Option<BitSeries> = match &genome.exit_short {
        Some(e) => Some(eval_bool_expr(e, data, cache, registry)?),
        None => None,
    };

    run_backtest_with_signals(
        data,
        cache,
        registry,
        genome,
        config,
        entry_long_bits,
        entry_short_bits,
        exit_long_bits,
        exit_short_bits,
    )
}

pub fn run_backtest_with_signals(
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
    genome: &StrategyGenome,
    config: &BacktestConfig,
    entry_long_bits: Option<BitSeries>,
    entry_short_bits: Option<BitSeries>,
    exit_long_bits: Option<BitSeries>,
    exit_short_bits: Option<BitSeries>,
) -> Result<BacktestResult> {
    let n = data.len();
    let total_days = data.day_index.last().map(|&d| d as usize + 1).unwrap_or(0);
    let mut daily_equities = vec![config.initial_capital; total_days];
    let mut daily_timestamps = vec![0i64; total_days];
    let mut accum = TradeStatsAccum::new();
    let mut trades = if config.record_trades { Vec::with_capacity(256) } else { Vec::new() };
    let mut equity_curve = if config.record_equity { Vec::with_capacity(total_days) } else { Vec::new() };

    if n < 3 {
        return Ok(BacktestResult {
            metrics: compute_metrics(config.initial_capital, &accum, &daily_equities),
            trades,
            equity_curve,
        });
    }

    let sl_atr = resolve_atr_series(&genome.risk.stop_loss, data, cache, registry)?;
    let tp_atr = resolve_atr_series(&genome.risk.take_profit, data, cache, registry)?;
    let tr_atr = resolve_atr_series(&genome.risk.trailing_stop, data, cache, registry)?;
    let be_atr = resolve_atr_series(&genome.risk.breakeven_trigger, data, cache, registry)?;

    let tick = config.instrument.tick_size;
    let slip = (config.instrument.slippage_ticks as f64) * tick;
    let mult = config.instrument.point_value * (config.contracts as f64);
    let round_trip_comm = 2.0 * config.instrument.commission_per_side * (config.contracts as f64);

    let mut realized_equity = config.initial_capital;
    let mut pos: Option<OpenPos> = None;
    let mut pending_entry: Option<(TradeSide, usize)> = None;
    let mut pending_exit = false;

    let close_trade = |p: &OpenPos,
                       exit_bar: usize,
                       exit_price: f64,
                       reason: ExitReason,
                       realized_eq: &mut f64,
                       accum: &mut TradeStatsAccum,
                       trades: &mut Vec<TradeRecord>| {
        let diff = match p.side {
            TradeSide::Long => exit_price - p.entry_price,
            TradeSide::Short => p.entry_price - exit_price,
        };
        let gross_pnl = diff * mult;
        let net_pnl = gross_pnl - round_trip_comm;
        *realized_eq += net_pnl;
        let bars_held = exit_bar.saturating_sub(p.entry_bar).max(1);
        accum.push(p.side, net_pnl, bars_held);

        if config.record_trades {
            let (mae_pts, mfe_pts) = match p.side {
                TradeSide::Long => (
                    (p.entry_price - p.worst_adverse).max(0.0),
                    (p.best_favorable - p.entry_price).max(0.0),
                ),
                TradeSide::Short => (
                    (p.worst_adverse - p.entry_price).max(0.0),
                    (p.entry_price - p.best_favorable).max(0.0),
                ),
            };
            trades.push(TradeRecord {
                side: p.side,
                entry_bar: p.entry_bar,
                exit_bar,
                entry_time: p.entry_time,
                exit_time: data.timestamps[exit_bar],
                entry_price: p.entry_price,
                exit_price,
                contracts: config.contracts,
                gross_pnl,
                commission: round_trip_comm,
                net_pnl,
                bars_held,
                exit_reason: reason,
                mae_usd: mae_pts * mult,
                mfe_usd: mfe_pts * mult,
            });
        }
    };

    for i in 0..n {
        let is_eod_bar = genome
            .session
            .eod_flat_min
            .map_or(false, |eod| data.minutes_of_day[i] >= eod);

        // 1. Execute pending exit at Open[i]
        if pending_exit {
            pending_exit = false;
            if let Some(p) = pos.take() {
                let exit_px = match p.side {
                    TradeSide::Long => config.instrument.round_to_tick(data.open[i] - slip),
                    TradeSide::Short => config.instrument.round_to_tick(data.open[i] + slip),
                };
                close_trade(
                    &p,
                    i,
                    exit_px,
                    ExitReason::SignalExit,
                    &mut realized_equity,
                    &mut accum,
                    &mut trades,
                );
            }
        }

        // 2. Execute pending entry at Open[i] (if flat and not on EOD flat bar)
        let mut entered_this_bar = false;
        if let Some((side, signal_bar)) = pending_entry.take() {
            if pos.is_none() && !is_eod_bar {
                let entry_px = match side {
                    TradeSide::Long => config.instrument.round_to_tick(data.open[i] + slip),
                    TradeSide::Short => config.instrument.round_to_tick(data.open[i] - slip),
                };
                let sl_dist = spec_distance(
                    &genome.risk.stop_loss,
                    signal_bar,
                    sl_atr.as_deref().map(|v| v.as_slice()),
                    tick,
                    None,
                );
                let tp_dist = spec_distance(
                    &genome.risk.take_profit,
                    signal_bar,
                    tp_atr.as_deref().map(|v| v.as_slice()),
                    tick,
                    sl_dist,
                );
                let trail_dist = spec_distance(
                    &genome.risk.trailing_stop,
                    signal_bar,
                    tr_atr.as_deref().map(|v| v.as_slice()),
                    tick,
                    sl_dist,
                );
                let be_dist = spec_distance(
                    &genome.risk.breakeven_trigger,
                    signal_bar,
                    be_atr.as_deref().map(|v| v.as_slice()),
                    tick,
                    sl_dist,
                );

                let (sl_price, tp_price) = match side {
                    TradeSide::Long => (
                        sl_dist.map(|d| config.instrument.round_to_tick(entry_px - d)),
                        tp_dist.map(|d| config.instrument.round_to_tick(entry_px + d)),
                    ),
                    TradeSide::Short => (
                        sl_dist.map(|d| config.instrument.round_to_tick(entry_px + d)),
                        tp_dist.map(|d| config.instrument.round_to_tick(entry_px - d)),
                    ),
                };

                pos = Some(OpenPos {
                    side,
                    entry_bar: i,
                    entry_time: data.timestamps[i],
                    entry_price: entry_px,
                    sl_price,
                    tp_price,
                    trail_dist,
                    be_trigger_dist: be_dist,
                    be_armed: false,
                    trail_moved: false,
                    best_favorable: entry_px,
                    worst_adverse: entry_px,
                });
                entered_this_bar = true;
            }
        }

        // 3. Manage open position during bar i
        if let Some(mut p) = pos.take() {
            let mut closed = false;

            // Gap check at Open[i] if position came from earlier bar
            if !entered_this_bar {
                if let Some(sl) = p.sl_price {
                    let gapped_sl = match p.side {
                        TradeSide::Long => data.open[i] <= sl,
                        TradeSide::Short => data.open[i] >= sl,
                    };
                    if gapped_sl {
                        let exit_px = match p.side {
                            TradeSide::Long => config.instrument.round_to_tick(data.open[i] - slip),
                            TradeSide::Short => config.instrument.round_to_tick(data.open[i] + slip),
                        };
                        let reason = if p.trail_moved {
                            ExitReason::TrailingStop
                        } else if p.be_armed {
                            ExitReason::BreakevenStop
                        } else {
                            ExitReason::StopLoss
                        };
                        close_trade(
                            &p,
                            i,
                            exit_px,
                            reason,
                            &mut realized_equity,
                            &mut accum,
                            &mut trades,
                        );
                        closed = true;
                    }
                }
            }

            // Intrabar SL before TP (conservative)
            if !closed {
                let hit_sl = p.sl_price.map_or(false, |sl| match p.side {
                    TradeSide::Long => data.low[i] <= sl,
                    TradeSide::Short => data.high[i] >= sl,
                });
                let hit_tp = p.tp_price.map_or(false, |tp| match p.side {
                    TradeSide::Long => data.high[i] >= tp,
                    TradeSide::Short => data.low[i] <= tp,
                });

                if hit_sl {
                    let sl = p.sl_price.unwrap();
                    let exit_px = match p.side {
                        TradeSide::Long => config.instrument.round_to_tick(sl - slip),
                        TradeSide::Short => config.instrument.round_to_tick(sl + slip),
                    };
                    let reason = if p.trail_moved {
                        ExitReason::TrailingStop
                    } else if p.be_armed {
                        ExitReason::BreakevenStop
                    } else {
                        ExitReason::StopLoss
                    };
                    close_trade(
                        &p,
                        i,
                        exit_px,
                        reason,
                        &mut realized_equity,
                        &mut accum,
                        &mut trades,
                    );
                    closed = true;
                } else if hit_tp {
                    let tp = p.tp_price.unwrap();
                    close_trade(
                        &p,
                        i,
                        config.instrument.round_to_tick(tp),
                        ExitReason::TakeProfit,
                        &mut realized_equity,
                        &mut accum,
                        &mut trades,
                    );
                    closed = true;
                }
            }

            // Still open at Close[i] -> update MAE/MFE, BE/Trail, check EOD / max_bars / signal exit / end of data
            if !closed {
                match p.side {
                    TradeSide::Long => {
                        if data.high[i] > p.best_favorable { p.best_favorable = data.high[i]; }
                        if data.low[i] < p.worst_adverse { p.worst_adverse = data.low[i]; }
                    }
                    TradeSide::Short => {
                        if data.low[i] < p.best_favorable { p.best_favorable = data.low[i]; }
                        if data.high[i] > p.worst_adverse { p.worst_adverse = data.high[i]; }
                    }
                }

                // Breakeven update (takes effect bar i+1)
                if !p.be_armed {
                    if let Some(be_d) = p.be_trigger_dist {
                        let fav = match p.side {
                            TradeSide::Long => p.best_favorable - p.entry_price,
                            TradeSide::Short => p.entry_price - p.best_favorable,
                        };
                        if fav >= be_d {
                            let be_px = p.entry_price;
                            let improved = match (p.side, p.sl_price) {
                                (TradeSide::Long, Some(cur)) => be_px > cur,
                                (TradeSide::Short, Some(cur)) => be_px < cur,
                                (_, None) => true,
                            };
                            if improved {
                                p.sl_price = Some(be_px);
                                p.be_armed = true;
                            }
                        }
                    }
                }

                // Trailing stop update (takes effect bar i+1)
                if let Some(tr_d) = p.trail_dist {
                    let cand = match p.side {
                        TradeSide::Long => config.instrument.round_to_tick(p.best_favorable - tr_d),
                        TradeSide::Short => config.instrument.round_to_tick(p.best_favorable + tr_d),
                    };
                    let improved = match (p.side, p.sl_price) {
                        (TradeSide::Long, Some(cur)) => cand > cur,
                        (TradeSide::Short, Some(cur)) => cand < cur,
                        (_, None) => true,
                    };
                    if improved {
                        p.sl_price = Some(cand);
                        p.trail_moved = true;
                    }
                }

                if is_eod_bar {
                    let exit_px = match p.side {
                        TradeSide::Long => config.instrument.round_to_tick(data.close[i] - slip),
                        TradeSide::Short => config.instrument.round_to_tick(data.close[i] + slip),
                    };
                    close_trade(
                        &p,
                        i,
                        exit_px,
                        ExitReason::EodFlat,
                        &mut realized_equity,
                        &mut accum,
                        &mut trades,
                    );
                } else if genome
                    .risk
                    .max_bars_in_trade
                    .map_or(false, |mb| (i - p.entry_bar + 1) >= mb as usize)
                {
                    let exit_px = match p.side {
                        TradeSide::Long => config.instrument.round_to_tick(data.close[i] - slip),
                        TradeSide::Short => config.instrument.round_to_tick(data.close[i] + slip),
                    };
                    close_trade(
                        &p,
                        i,
                        exit_px,
                        ExitReason::MaxBars,
                        &mut realized_equity,
                        &mut accum,
                        &mut trades,
                    );
                } else if i + 1 == n {
                    let exit_px = match p.side {
                        TradeSide::Long => config.instrument.round_to_tick(data.close[i] - slip),
                        TradeSide::Short => config.instrument.round_to_tick(data.close[i] + slip),
                    };
                    close_trade(
                        &p,
                        i,
                        exit_px,
                        ExitReason::EndOfData,
                        &mut realized_equity,
                        &mut accum,
                        &mut trades,
                    );
                } else {
                    let sig_exit = match p.side {
                        TradeSide::Long => exit_long_bits.as_ref().map_or(false, |b| b.get(i)),
                        TradeSide::Short => exit_short_bits.as_ref().map_or(false, |b| b.get(i)),
                    };
                    if sig_exit {
                        pending_exit = true;
                    }
                    pos = Some(p);
                }
            }
        }

        // 4. Generate entry signal at Close[i] for Open[i+1]
        if pos.is_none()
            && !pending_exit
            && i >= config.warmup_bars
            && i + 1 < n
            && genome.session.allows_entry(data.minutes_of_day[i], data.day_of_week[i])
        {
            let long_sig = entry_long_bits.as_ref().map_or(false, |b| b.get(i));
            let short_sig = entry_short_bits.as_ref().map_or(false, |b| b.get(i));
            if long_sig && !short_sig {
                pending_entry = Some((TradeSide::Long, i));
            } else if short_sig && !long_sig {
                pending_entry = Some((TradeSide::Short, i));
            }
        }

        // 5. Mark-to-market daily equity on last bar of each day
        let is_day_end = i + 1 == n || data.day_index[i + 1] != data.day_index[i];
        if is_day_end {
            let unrealized = pos.as_ref().map_or(0.0, |p| {
                let diff = match p.side {
                    TradeSide::Long => data.close[i] - p.entry_price,
                    TradeSide::Short => p.entry_price - data.close[i],
                };
                diff * mult
            });
            let eq = realized_equity + unrealized;
            let d_idx = data.day_index[i] as usize;
            if d_idx < daily_equities.len() {
                daily_equities[d_idx] = eq;
                daily_timestamps[d_idx] = data.timestamps[i];
            }
            if config.record_equity {
                equity_curve.push(EquityPoint {
                    bar_idx: i,
                    timestamp: data.timestamps[i],
                    day_index: data.day_index[i],
                    equity: eq,
                });
            }
        }
    }

    let metrics = compute_metrics_with_timestamps(
        config.initial_capital,
        &accum,
        &daily_equities,
        &daily_timestamps,
    );
    Ok(BacktestResult {
        metrics,
        trades,
        equity_curve,
    })
}
