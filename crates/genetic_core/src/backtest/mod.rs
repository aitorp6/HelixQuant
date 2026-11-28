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
}
