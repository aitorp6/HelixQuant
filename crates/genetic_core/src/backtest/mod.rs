pub mod engine;
pub mod metrics;

#[cfg(test)]
mod tests {
    use super::engine::{run_backtest, BacktestConfig};
    use super::metrics::{ExitReason, TradeSide};
    use crate::config::InstrumentSpec;
    use crate::data::MarketData;
    use crate::genome::ast::{
        BoolExpr, CmpOp, Operand, RiskParams, SeriesRef, SessionFilter, StopSpec, StrategyGenome,
        TradeDirection, CURRENT_SCHEMA_VERSION,
    };
    use crate::indicators::{IndicatorCache, IndicatorRegistry};

    fn make_bar(i: usize, o: f64, h: f64, l: f64, c: f64, mod_: u16) -> (i64, u32, u16, u8, f64, f64, f64, f64, f64) {
        (i as i64 * 900, (i / 10) as u32, mod_, 1, o, h, l, c, 100.0)
    }

    fn always_long_genome(risk: RiskParams, session: SessionFilter) -> StrategyGenome {
        // High >= Low is always true -> Close > Low - impossible mismatch; use Close > SMA? Wait: Open <= High is always true, or BarRange > ...
        // Use Close > Open? On bar 0 we make Close > Open!
        StrategyGenome {
            schema_version: CURRENT_SCHEMA_VERSION.to_string(),
            direction: TradeDirection::LongOnly,
            entry_long: Some(BoolExpr::Cmp {
                left: SeriesRef { indicator: "Close".into(), params: vec![], shift: 0 },
                op: CmpOp::Gt,
                right: Operand::Series(SeriesRef { indicator: "Open".into(), params: vec![], shift: 0 }),
            }),
            entry_short: None,
            exit_long: None,
            exit_short: None,
            risk,
            session,
        }
    }

    #[test]
    fn test_exact_mes_accounting_and_sl_tp() {
        // Bar 0: signal (Close > Open). Enter at Bar 1 Open = 4000.0 + 1 tick slip (0.25) = 4000.25
        // SL = 8 ticks (2.0 pts) -> 3998.25; TP = 16 ticks (4.0 pts) -> 4004.25
        // Bar 2: hits TP at 4005.0 -> exits at 4004.25 -> +4.0 pts * $5 = $20.00 - $1.24 comm = $18.76
        let bars = vec![
            make_bar(0, 3998.0, 4000.0, 3997.0, 3999.0, 600),
            make_bar(1, 4000.0, 4001.0, 3999.0, 4000.5, 615),
            make_bar(2, 4000.5, 4005.0, 4000.0, 4000.25, 630),
            make_bar(3, 4004.0, 4004.0, 4004.0, 4004.0, 645),
        ];
        let md = MarketData::from_bars("MES", 15, bars).unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();
        let g = always_long_genome(
            RiskParams {
                stop_loss: StopSpec::Ticks(8),
                take_profit: StopSpec::Ticks(16),
                ..Default::default()
            },
            SessionFilter::default(),
        );
        let cfg = BacktestConfig {
            instrument: InstrumentSpec::mes(),
            initial_capital: 10_000.0,
            contracts: 1,
            warmup_bars: 0,
            record_trades: true,
            record_equity: true,
        };
        let res = run_backtest(&md, &cache, &reg, &g, &cfg).unwrap();
        assert_eq!(res.trades.len(), 1);
        let t = &res.trades[0];
        assert_eq!(t.side, TradeSide::Long);
        assert_eq!(t.entry_bar, 1);
        assert_eq!(t.exit_bar, 2);
        assert_eq!(t.exit_reason, ExitReason::TakeProfit);
        assert!((t.entry_price - 4000.25).abs() < 1e-9);
        assert!((t.exit_price - 4004.25).abs() < 1e-9);
        assert!((t.gross_pnl - 20.0).abs() < 1e-9);
        assert!((t.net_pnl - 18.76).abs() < 1e-9);
    }

    #[test]
    fn test_intrabar_sl_beats_tp_and_gap_sl() {
        // Both SL and TP touched in bar 1 -> SL wins conservatively
        let bars = vec![
            make_bar(0, 3998.0, 4000.0, 3997.0, 3999.0, 600),
            make_bar(1, 4000.0, 4010.0, 3990.0, 4005.0, 615),
            make_bar(2, 4005.0, 4005.0, 4005.0, 4005.0, 630),
        ];
        let md = MarketData::from_bars("MES", 15, bars).unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();
        let g = always_long_genome(
            RiskParams {
                stop_loss: StopSpec::Ticks(8),
                take_profit: StopSpec::Ticks(8),
                ..Default::default()
            },
            SessionFilter::default(),
        );
        let cfg = BacktestConfig {
            instrument: InstrumentSpec::mes(),
            warmup_bars: 0,
            record_trades: true,
            ..Default::default()
        };
        let res = run_backtest(&md, &cache, &reg, &g, &cfg).unwrap();
        assert_eq!(res.trades[0].exit_reason, ExitReason::StopLoss);

        // Gap below SL on bar 2
        let bars_gap = vec![
            make_bar(0, 3998.0, 4000.0, 3997.0, 3999.0, 600),
            make_bar(1, 4000.0, 4001.0, 3999.5, 4000.0, 615),
            make_bar(2, 3990.0, 3992.0, 3989.0, 3991.0, 630),
        ];
        let md_gap = MarketData::from_bars("MES", 15, bars_gap).unwrap();
        let res_gap = run_backtest(&md_gap, &cache, &reg, &g, &cfg).unwrap();
        assert_eq!(res_gap.trades[0].exit_bar, 2);
        // Gap Open 3990.0 - 0.25 slip = 3989.75
        assert!((res_gap.trades[0].exit_price - 3989.75).abs() < 1e-9);
    }

    #[test]
    fn test_eod_flat_and_no_lookahead() {
        let bars = vec![
            make_bar(0, 3998.0, 4000.0, 3997.0, 3999.0, 930),
            make_bar(1, 4000.0, 4001.0, 3999.5, 4000.5, 945),
            make_bar(2, 4000.5, 4002.0, 4000.0, 4001.0, 960), // EOD = 960
            make_bar(3, 4001.0, 4002.0, 4000.5, 4001.0, 975),
        ];
        let md = MarketData::from_bars("MNQ", 15, bars).unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();
        let g = always_long_genome(
            RiskParams {
                stop_loss: StopSpec::Ticks(100),
                take_profit: StopSpec::Ticks(200),
                ..Default::default()
            },
            SessionFilter {
                entry_start_min: 500,
                entry_end_min: 950,
                eod_flat_min: Some(960),
                allowed_days_mask: 0b0111_1111,
                ..Default::default()
            },
        );
        let cfg = BacktestConfig {
            instrument: InstrumentSpec::mnq(),
            warmup_bars: 0,
            record_trades: true,
            ..Default::default()
        };
        let res = run_backtest(&md, &cache, &reg, &g, &cfg).unwrap();
        assert_eq!(res.trades.len(), 1);
        assert_eq!(res.trades[0].exit_reason, ExitReason::EodFlat);
        assert_eq!(res.trades[0].exit_bar, 2);
    }

    fn make_bar_full(
        i: usize,
        day: u32,
        mod_: u16,
        dow: u8,
        o: f64,
        h: f64,
        l: f64,
        c: f64,
    ) -> (i64, u32, u16, u8, f64, f64, f64, f64, f64) {
        (i as i64 * 900, day, mod_, dow, o, h, l, c, 100.0)
    }

    fn always_short_genome(risk: RiskParams, session: SessionFilter) -> StrategyGenome {
        StrategyGenome {
            schema_version: CURRENT_SCHEMA_VERSION.to_string(),
            direction: TradeDirection::ShortOnly,
            entry_long: None,
            entry_short: Some(BoolExpr::Cmp {
                left: SeriesRef { indicator: "Close".into(), params: vec![], shift: 0 },
                op: CmpOp::Gt,
                right: Operand::Series(SeriesRef { indicator: "Open".into(), params: vec![], shift: 0 }),
            }),
            exit_long: None,
            exit_short: None,
            risk,
            session,
        }
    }

    #[test]
    fn test_breakeven_long_and_short_next_bar_activation() {
        // MES: tick = 0.25, slip = 1 tick (0.25), point_value = 5.0
        // Bar 0: signal (Close > Open).
        // Bar 1: Long entry at Open 4000.0 + 0.25 = 4000.25. SL = 8 ticks (2.0 pts) -> 3998.25.
        //        BE trigger = 4 ticks (1.0 pt -> 4001.25). Bar 1 High = 4001.50 >= 4001.25, Low = 3999.0.
        //        BE arms at close of Bar 1 (does NOT trigger on Bar 1), SL becomes 4000.25 for Bar 2+.
        // Bar 2: Open = 4000.50, Low = 4000.25 -> hits BE stop -> exits at 4000.25 - 0.25 = 4000.00.
        let bars = vec![
            make_bar_full(0, 0, 600, 1, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(1, 0, 615, 1, 4000.0, 4001.5, 3999.0, 4001.0),
            make_bar_full(2, 0, 630, 1, 4000.5, 4001.0, 4000.25, 4000.5),
            make_bar_full(3, 0, 645, 1, 4000.5, 4000.5, 4000.5, 4000.5),
        ];
        let md = MarketData::from_bars("MES", 15, bars).unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();
        let risk = RiskParams {
            stop_loss: StopSpec::Ticks(8),
            take_profit: StopSpec::Ticks(40),
            breakeven_trigger: StopSpec::Ticks(4),
            ..Default::default()
        };
        let cfg = BacktestConfig {
            instrument: InstrumentSpec::mes(),
            warmup_bars: 0,
            record_trades: true,
            ..Default::default()
        };

        let g_long = always_long_genome(risk.clone(), SessionFilter::default());
        let res_long = run_backtest(&md, &cache, &reg, &g_long, &cfg).unwrap();
        assert_eq!(res_long.trades.len(), 1);
        let tl = &res_long.trades[0];
        assert_eq!(tl.exit_reason, ExitReason::BreakevenStop);
        assert_eq!(tl.exit_bar, 2);
        assert!((tl.entry_price - 4000.25).abs() < 1e-9);
        assert!((tl.exit_price - 4000.0).abs() < 1e-9);

        // Short side:
        // Bar 0: signal (Close > Open).
        // Bar 1: Short entry at Open 4000.0 - 0.25 = 3999.75. SL = 8 ticks -> 4001.75.
        //        BE trigger = 4 ticks (1.0 pt -> 3998.75). Bar 1 Low = 3998.50 <= 3998.75.
        //        BE arms at close of Bar 1, SL becomes 3999.75 for Bar 2+.
        // Bar 2: Open = 3999.50, High = 3999.75 -> hits BE stop -> exits at 3999.75 + 0.25 = 4000.00.
        let bars_short = vec![
            make_bar_full(0, 0, 600, 1, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(1, 0, 615, 1, 4000.0, 4001.0, 3998.5, 3999.0),
            make_bar_full(2, 0, 630, 1, 3999.5, 3999.75, 3999.0, 3999.5),
            make_bar_full(3, 0, 645, 1, 3999.5, 3999.5, 3999.5, 3999.5),
        ];
        let md_short = MarketData::from_bars("MES", 15, bars_short).unwrap();
        let g_short = always_short_genome(risk, SessionFilter::default());
        let res_short = run_backtest(&md_short, &cache, &reg, &g_short, &cfg).unwrap();
        assert_eq!(res_short.trades.len(), 1);
        let ts = &res_short.trades[0];
        assert_eq!(ts.exit_reason, ExitReason::BreakevenStop);
        assert_eq!(ts.exit_bar, 2);
        assert!((ts.entry_price - 3999.75).abs() < 1e-9);
        assert!((ts.exit_price - 4000.0).abs() < 1e-9);
    }

    #[test]
    fn test_trailing_stop_monotonic_ratchet_long_and_short() {
        // Long:
        // Bar 1: entry at 4000.25, SL=2.0 (3998.25), Trail=4 ticks (1.0 pt).
        //        Bar 1 High = 4002.0 -> trail candidate = 4001.0 (> 3998.25), SL -> 4001.0 for Bar 2.
        // Bar 2: High = 4001.5 (lower than 4002.0, best_favorable stays 4002.0, trail never moves backward!), Low = 4001.25 (above 4001.0).
        // Bar 3: High = 4003.0 -> trail candidate = 4002.0, SL -> 4002.0 for Bar 4.
        // Bar 4: Low = 4001.75 <= 4002.0 -> exits TrailingStop at 4002.0 - 0.25 = 4001.75.
        let bars_long = vec![
            make_bar_full(0, 0, 600, 1, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(1, 0, 615, 1, 4000.0, 4002.0, 3999.5, 4001.5),
            make_bar_full(2, 0, 630, 1, 4001.5, 4001.5, 4001.25, 4001.5),
            make_bar_full(3, 0, 645, 1, 4001.5, 4003.0, 4001.25, 4002.5),
            make_bar_full(4, 0, 660, 1, 4002.5, 4002.5, 4001.75, 4002.0),
        ];
        let md_long = MarketData::from_bars("MES", 15, bars_long).unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();
        let risk = RiskParams {
            stop_loss: StopSpec::Ticks(8),
            take_profit: StopSpec::Ticks(40),
            trailing_stop: StopSpec::Ticks(4),
            ..Default::default()
        };
        let cfg = BacktestConfig {
            instrument: InstrumentSpec::mes(),
            warmup_bars: 0,
            record_trades: true,
            ..Default::default()
        };
        let res_l = run_backtest(&md_long, &cache, &reg, &always_long_genome(risk.clone(), SessionFilter::default()), &cfg).unwrap();
        assert_eq!(res_l.trades.len(), 1);
        assert_eq!(res_l.trades[0].exit_reason, ExitReason::TrailingStop);
        assert_eq!(res_l.trades[0].exit_bar, 4);
        assert!((res_l.trades[0].exit_price - 4001.75).abs() < 1e-9);

        // Short:
        // Bar 1: entry at 3999.75, SL=2.0 (4001.75), Trail=1.0 pt.
        //        Bar 1 Low = 3998.0 -> trail = 3999.0 (< 4001.75), SL -> 3999.0 for Bar 2.
        // Bar 2: Low = 3998.5, High = 3998.75 (< 3999.0) -> SL stays 3999.0.
        // Bar 3: Low = 3997.0 -> trail = 3998.0, SL -> 3998.0 for Bar 4.
        // Bar 4: High = 3998.25 >= 3998.0 -> exits TrailingStop at 3998.0 + 0.25 = 3998.25.
        let bars_short = vec![
            make_bar_full(0, 0, 600, 1, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(1, 0, 615, 1, 4000.0, 4000.5, 3998.0, 3998.5),
            make_bar_full(2, 0, 630, 1, 3998.5, 3998.75, 3998.5, 3998.5),
            make_bar_full(3, 0, 645, 1, 3998.5, 3998.75, 3997.0, 3997.5),
            make_bar_full(4, 0, 660, 1, 3997.5, 3998.25, 3997.5, 3998.0),
        ];
        let md_short = MarketData::from_bars("MES", 15, bars_short).unwrap();
        let res_s = run_backtest(&md_short, &cache, &reg, &always_short_genome(risk, SessionFilter::default()), &cfg).unwrap();
        assert_eq!(res_s.trades.len(), 1);
        assert_eq!(res_s.trades[0].exit_reason, ExitReason::TrailingStop);
        assert_eq!(res_s.trades[0].exit_bar, 4);
        assert!((res_s.trades[0].exit_price - 3998.25).abs() < 1e-9);
    }

    #[test]
    fn test_atr_stops_max_bars_and_signal_exit() {
        // 1. ATR stop & RR multiple TP + tick rounding:
        // Build 10 bars with steady range 2.0 (H - L = 2.0) so ATR(3) = 2.0 at bar 5.
        // SL = AtrMultiple(period=3, mult=1.2) -> 2.0 * 1.2 = 2.4 -> rounds to 2.50 (10 ticks on MES).
        // TP = RrMultiple(2.0) -> 2.50 * 2.0 = 5.00 (20 ticks).
        let mut bars = Vec::new();
        for i in 0..8 {
            bars.push(make_bar_full(i, 0, 600 + i as u16 * 15, 1, 4000.0, 4001.0, 3999.0, 4000.5));
        }
        // Bar 6 enters at Open=4000.0 + 0.25 = 4000.25 (signal at bar 5).
        // SL = 4000.25 - 2.50 = 3997.75; TP = 4000.25 + 5.00 = 4005.25.
        // Make Bar 7 hit TP at 4005.50.
        bars[7] = make_bar_full(7, 0, 705, 1, 4001.0, 4005.5, 4000.5, 4005.0);
        let md_atr = MarketData::from_bars("MES", 15, bars).unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();
        let g_atr = always_long_genome(
            RiskParams {
                stop_loss: StopSpec::AtrMultiple { period: 3, mult: 1.2 },
                take_profit: StopSpec::RrMultiple(2.0),
                ..Default::default()
            },
            SessionFilter::default(),
        );
        let cfg = BacktestConfig {
            instrument: InstrumentSpec::mes(),
            warmup_bars: 5,
            record_trades: true,
            ..Default::default()
        };
        let res_atr = run_backtest(&md_atr, &cache, &reg, &g_atr, &cfg).unwrap();
        assert_eq!(res_atr.trades.len(), 1);
        assert_eq!(res_atr.trades[0].exit_reason, ExitReason::TakeProfit);
        assert!((res_atr.trades[0].exit_price - 4005.25).abs() < 1e-9);

        // 2. MaxBars forced exit:
        // Entry on bar 1 (Open), max_bars_in_trade = 2 -> exits at Close of bar 2 (i - entry_bar + 1 == 2).
        // Make bar 2 Close == Open so no second entry is queued.
        let bars_mb = vec![
            make_bar_full(0, 0, 600, 1, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(1, 0, 615, 1, 4000.0, 4001.0, 3999.5, 4000.5),
            make_bar_full(2, 0, 630, 1, 4001.0, 4001.5, 4000.0, 4001.0),
            make_bar_full(3, 0, 645, 1, 4001.0, 4001.0, 4001.0, 4001.0),
        ];
        let md_mb = MarketData::from_bars("MES", 15, bars_mb).unwrap();
        let g_mb = always_long_genome(
            RiskParams {
                stop_loss: StopSpec::Ticks(40),
                take_profit: StopSpec::Ticks(40),
                max_bars_in_trade: Some(2),
                ..Default::default()
            },
            SessionFilter::default(),
        );
        let cfg0 = BacktestConfig { warmup_bars: 0, record_trades: true, ..cfg.clone() };
        let res_mb = run_backtest(&md_mb, &IndicatorCache::new(), &reg, &g_mb, &cfg0).unwrap();
        assert_eq!(res_mb.trades.len(), 1);
        assert_eq!(res_mb.trades[0].exit_reason, ExitReason::MaxBars);
        assert_eq!(res_mb.trades[0].exit_bar, 2);
        // Close[2] = 4001.0 - 0.25 slip = 4000.75
        assert!((res_mb.trades[0].exit_price - 4000.75).abs() < 1e-9);

        // 3. SignalExit queuing on bar i close -> Open[i + 1] fill - slippage:
        // exit_long: Close < Open. Bar 0: C>O (entry bar 1), Bar 1: C<O (queues exit), Bar 2: exits at Open[2] - slip.
        let bars_sig = vec![
            make_bar_full(0, 0, 600, 1, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(1, 0, 615, 1, 4000.0, 4001.0, 3999.0, 3999.5),
            make_bar_full(2, 0, 630, 1, 4002.0, 4002.5, 4001.5, 4001.5),
            make_bar_full(3, 0, 645, 1, 4001.5, 4001.5, 4001.5, 4001.5),
        ];
        let md_sig = MarketData::from_bars("MES", 15, bars_sig).unwrap();
        let mut g_sig = always_long_genome(
            RiskParams {
                stop_loss: StopSpec::Ticks(40),
                take_profit: StopSpec::Ticks(40),
                ..Default::default()
            },
            SessionFilter::default(),
        );
        g_sig.exit_long = Some(BoolExpr::Cmp {
            left: SeriesRef { indicator: "Close".into(), params: vec![], shift: 0 },
            op: CmpOp::Lt,
            right: Operand::Series(SeriesRef { indicator: "Open".into(), params: vec![], shift: 0 }),
        });
        let res_sig = run_backtest(&md_sig, &IndicatorCache::new(), &reg, &g_sig, &cfg0).unwrap();
        assert_eq!(res_sig.trades.len(), 1);
        assert_eq!(res_sig.trades[0].exit_reason, ExitReason::SignalExit);
        assert_eq!(res_sig.trades[0].exit_bar, 2);
        assert!((res_sig.trades[0].exit_price - 4001.75).abs() < 1e-9);
    }

    #[test]
    fn test_short_gap_tiebreak_contracts_overnight_days_and_end_of_data() {
        let reg = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();

        // 1. Short conservative tie-break (SL before TP) and Short gap-stop (Open >= SL)
        let bars_tie = vec![
            make_bar_full(0, 0, 600, 1, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(1, 0, 615, 1, 4000.0, 4005.0, 3990.0, 3995.0),
            make_bar_full(2, 0, 630, 1, 3995.0, 3995.0, 3995.0, 3995.0),
        ];
        let md_tie = MarketData::from_bars("MES", 15, bars_tie).unwrap();
        let g_short = always_short_genome(
            RiskParams {
                stop_loss: StopSpec::Ticks(8),
                take_profit: StopSpec::Ticks(8),
                ..Default::default()
            },
            SessionFilter::default(),
        );
        let cfg = BacktestConfig {
            instrument: InstrumentSpec::mes(),
            contracts: 2,
            warmup_bars: 0,
            record_trades: true,
            record_equity: true,
            ..Default::default()
        };
        let res_tie = run_backtest(&md_tie, &cache, &reg, &g_short, &cfg).unwrap();
        assert_eq!(res_tie.trades[0].exit_reason, ExitReason::StopLoss);
        assert_eq!(res_tie.trades[0].contracts, 2);
        // Entry = 3999.75, SL = 4001.75, exit = 4001.75 + 0.25 = 4002.00
        // Diff = -2.25 pts * ($5 * 2) = -$22.50 - ($1.24 * 2) = -$24.98
        assert!((res_tie.trades[0].net_pnl - (-24.98)).abs() < 1e-9);

        // Short gap-stop: bar 1 enters at 3999.75 (SL=4001.75), bar 2 opens at 4005.0 >= SL
        let bars_gap = vec![
            make_bar_full(0, 0, 600, 1, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(1, 0, 615, 1, 4000.0, 4000.5, 3999.0, 3999.5),
            make_bar_full(2, 0, 630, 1, 4005.0, 4006.0, 4004.0, 4005.0),
        ];
        let md_gap = MarketData::from_bars("MES", 15, bars_gap).unwrap();
        let res_gap = run_backtest(&md_gap, &IndicatorCache::new(), &reg, &g_short, &cfg).unwrap();
        assert_eq!(res_gap.trades[0].exit_reason, ExitReason::StopLoss);
        assert_eq!(res_gap.trades[0].exit_bar, 2);
        assert!((res_gap.trades[0].exit_price - 4005.25).abs() < 1e-9);

        // 2. Overnight session (18:00=1080 .. 08:00=480) + allowed_days_mask (only Tuesday bit 1 = 0b0000_0010) + EndOfData + MTM
        // Bar 0: day 0, 12:00 (720) -> outside overnight window, no entry
        // Bar 1: day 0, 20:00 (1200), dow=0 (Mon) -> blocked by allowed_days_mask
        // Bar 2: day 0, 21:00 (1260), dow=1 (Tue) -> allowed! Signal triggers entry on Bar 3
        // Bar 3: day 1, 02:00 (120), dow=1 -> enters at 4000.25, stays open at end of day 1 (Close=4002.0 -> MTM +$17.50)
        // Bar 4: day 2, 03:00 (180), dow=2 -> EndOfData at Close=4003.0 - 0.25 = 4002.75
        let bars_ov = vec![
            make_bar_full(0, 0, 720, 1, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(1, 0, 1200, 0, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(2, 0, 1260, 1, 3998.0, 4000.0, 3997.0, 3999.0),
            make_bar_full(3, 1, 120, 1, 4000.0, 4002.5, 3999.5, 4002.0),
            make_bar_full(4, 2, 180, 2, 4002.0, 4003.5, 4001.5, 4003.0),
        ];
        let md_ov = MarketData::from_bars("MES", 15, bars_ov).unwrap();
        let g_ov = always_long_genome(
            RiskParams {
                stop_loss: StopSpec::Ticks(40),
                take_profit: StopSpec::Ticks(40),
                ..Default::default()
            },
            SessionFilter {
                entry_start_min: 1080,
                entry_end_min: 480,
                eod_flat_min: None,
                allowed_days_mask: 0b0000_0010,
                ..Default::default()
            },
        );
        let res_ov = run_backtest(&md_ov, &IndicatorCache::new(), &reg, &g_ov, &cfg).unwrap();
        assert_eq!(res_ov.trades.len(), 1);
        assert_eq!(res_ov.trades[0].entry_bar, 3);
        assert_eq!(res_ov.trades[0].exit_bar, 4);
        assert_eq!(res_ov.trades[0].exit_reason, ExitReason::EndOfData);
        // Day 0 MTM = 25000.0, Day 1 MTM = 25000.0 + (4002.0 - 4000.25) * 10.0 = 25017.50
        assert_eq!(res_ov.equity_curve.len(), 3);
        assert!((res_ov.equity_curve[0].equity - 25_000.0).abs() < 1e-9);
        assert!((res_ov.equity_curve[1].equity - 25_017.5).abs() < 1e-9);
    }

    #[test]
    fn test_metrics_edge_cases_no_nan_or_inf() {
        use super::metrics::{compute_metrics, TradeStatsAccum};

        let assert_all_finite = |m: &super::metrics::BacktestMetrics| {
            assert!(m.profit_factor.is_finite());
            assert!(m.win_rate.is_finite());
            assert!(m.avg_win.is_finite());
            assert!(m.avg_loss.is_finite());
            assert!(m.expectancy.is_finite());
            assert!(m.max_drawdown_usd.is_finite());
            assert!(m.max_drawdown_pct.is_finite());
            assert!(m.sharpe.is_finite());
            assert!(m.sortino.is_finite());
            assert!(m.calmar.is_finite());
            assert!(m.sqn.is_finite());
            assert!(m.equity_r2.is_finite());
            assert!(m.ulcer_index.is_finite());
            assert!(m.martin_ratio.is_finite());
            assert!(m.lake_ratio.is_finite());
            assert!(m.recovery_factor.is_finite());
            assert!(m.k_ratio.is_finite());
            assert!(m.omega_ratio.is_finite());
            assert!(m.tail_ratio.is_finite());
            assert!(m.monthly_win_rate.is_finite());
            assert!(m.directional_balance.is_finite());
            assert!(m.payoff_ratio.is_finite());
        };

        // 0 trades, zero-variance daily equity
        let accum0 = TradeStatsAccum::new();
        let m0 = compute_metrics(10_000.0, &accum0, &[10_000.0, 10_000.0, 10_000.0]);
        assert_all_finite(&m0);
        assert_eq!(m0.total_trades, 0);
        assert_eq!(m0.sharpe, 0.0);
        assert_eq!(m0.sortino, 0.0);
        assert_eq!(m0.profit_factor, 0.0);
        assert_eq!(m0.equity_r2, 0.0);

        // 1 winning trade
        let mut accum1 = TradeStatsAccum::new();
        accum1.push(TradeSide::Long, 150.0, 3);
        let m1 = compute_metrics(10_000.0, &accum1, &[10_000.0, 10_150.0]);
        assert_all_finite(&m1);
        assert_eq!(m1.total_trades, 1);
        assert_eq!(m1.profit_factor, 99.0);
        assert_eq!(m1.sqn, 0.0); // requires >= 2 trades
        assert_eq!(m1.win_rate, 1.0);

        // All-win run (no losses -> PF capped at 99, Sortino capped at 10)
        let mut accum_win = TradeStatsAccum::new();
        accum_win.push(TradeSide::Long, 100.0, 2);
        accum_win.push(TradeSide::Short, 200.0, 4);
        let m_win = compute_metrics(10_000.0, &accum_win, &[10_000.0, 10_100.0, 10_300.0]);
        assert_all_finite(&m_win);
        assert_eq!(m_win.profit_factor, 99.0);
        assert_eq!(m_win.sortino, 10.0);
        assert_eq!(m_win.calmar, 10.0);

        // All-loss run (no wins -> PF=0, negative equity_r2 clamped to 0)
        let mut accum_loss = TradeStatsAccum::new();
        accum_loss.push(TradeSide::Long, -100.0, 2);
        accum_loss.push(TradeSide::Long, -150.0, 3);
        let m_loss = compute_metrics(10_000.0, &accum_loss, &[10_000.0, 9_900.0, 9_750.0]);
        assert_all_finite(&m_loss);
        assert_eq!(m_loss.profit_factor, 0.0);
        assert_eq!(m_loss.win_rate, 0.0);
        assert_eq!(m_loss.equity_r2, 0.0);
        assert!(m_loss.max_drawdown_usd >= 250.0 - 1e-9);
    }

    #[test]
    fn test_extended_risk_and_consistency_metrics() {
        use super::metrics::{compute_metrics_with_timestamps, TradeStatsAccum};

        let mut accum = TradeStatsAccum::new();
        accum.push(TradeSide::Long, 300.0, 2);
        accum.push(TradeSide::Short, 300.0, 2);
        accum.push(TradeSide::Long, -150.0, 2);
        // Net = 450, Long net = 150, Short net = 300
        // avg_win = 300, avg_loss = 150 -> payoff_ratio = 2.0
        // directional_balance = 1 - |150 - 300| / 450 = 1 - 150/450 = 2/3

        // 4 days spanning 2 months: Jan 2024 (1704153600, 1704240000) -> +200
        // Feb 2024 (1706832000, 1706918400) -> dip then recover (+250)
        // Daily equities: 10200, 10200 (Jan +200), 9900 (underwater day 1, dd=300), 10450 (Feb +250)
        let eqs = [10_200.0, 10_200.0, 9_900.0, 10_450.0];
        let ts = [1_704_153_600, 1_704_240_000, 1_706_832_000, 1_706_918_400];
        let m = compute_metrics_with_timestamps(10_000.0, &accum, &eqs, &ts);

        assert!((m.payoff_ratio - 2.0).abs() < 1e-9);
        assert!((m.recovery_factor - (450.0 / 300.0)).abs() < 1e-9);
        assert!((m.directional_balance - (2.0 / 3.0)).abs() < 1e-9);
        assert_eq!(m.max_dd_duration_days, 1);
        assert!((m.monthly_win_rate - 1.0).abs() < 1e-9);
        assert!(m.lake_ratio > 0.0 && m.lake_ratio < 0.05);
        assert!(m.omega_ratio > 1.0);
        assert!(m.tail_ratio > 0.0);
        assert!(m.martin_ratio > 0.0);
        assert!(m.k_ratio.is_finite());

        // Single-sided strategy has directional_balance == 0.0
        let mut accum_long = TradeStatsAccum::new();
        accum_long.push(TradeSide::Long, 200.0, 2);
        let m_long = compute_metrics_with_timestamps(10_000.0, &accum_long, &[10_200.0], &[1_704_153_600]);
        assert_eq!(m_long.directional_balance, 0.0);
    }

    #[test]
    fn test_outlier_dependency_frequency_entry_windows_and_pure_time_exit() {
        use super::metrics::{compute_metrics_with_timestamps, TradeStatsAccum};
        use crate::evolution::operators::mutate_genome;
        use crate::genome::generator::{random_genome, GrammarConfig};
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let mut accum = TradeStatsAccum::new();
        for pnl in [500.0, 200.0, 150.0, 100.0, 50.0] {
            accum.push(TradeSide::Long, pnl, 3);
        }
        // net = 1000, top3 = 500 + 200 + 150 = 850 -> ex_top3 = 150, outlier_dep = 85%
        let eqs = vec![10_000.0; 252];
        let ts = vec![1_704_153_600; 252];
        let m = compute_metrics_with_timestamps(10_000.0, &accum, &eqs, &ts);
        assert!((m.net_profit_ex_top3 - 150.0).abs() < 1e-9);
        assert!((m.outlier_dependency_pct - 85.0).abs() < 1e-9);
        assert!((m.trades_per_year - 5.0).abs() < 1e-9);

        let sf = SessionFilter {
            entry_start_min: 0,
            entry_end_min: 1439,
            eod_flat_min: None,
            allowed_days_mask: 31,
            entry_windows: vec![(570, 690), (840, 930)],
        };
        assert!(sf.allows_entry(600, 0));
        assert!(!sf.allows_entry(750, 0));
        assert!(sf.allows_entry(870, 4));
        assert!(!sf.allows_entry(600, 5));

        let reg = IndicatorRegistry::with_builtins();
        let grammar = GrammarConfig {
            max_bars_range: Some((4, 24)),
            allow_pure_time_exit: true,
            entry_windows: vec![(570, 690), (840, 930)],
            ..Default::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let g = random_genome(&mut rng, &reg, &grammar);
        assert_eq!(g.session.entry_windows, vec![(570, 690), (840, 930)]);
        assert!(g.risk.max_bars_in_trade.is_some());
        let mut seen_mutated_bars = false;
        let mut cur = g.clone();
        for _ in 0..40 {
            cur = mutate_genome(&cur, &mut rng, &reg, &grammar);
            if cur.risk.max_bars_in_trade != g.risk.max_bars_in_trade {
                seen_mutated_bars = true;
            }
        }
        assert!(seen_mutated_bars);
    }
}
