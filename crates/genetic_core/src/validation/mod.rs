pub mod benchmarks;
pub mod monte_carlo;
pub mod sensitivity;
pub mod walk_forward;

#[cfg(test)]
mod tests {
    use super::monte_carlo::{run_monte_carlo, MonteCarloConfig};
    use super::sensitivity::{run_sensitivity, SensitivityConfig};
    use super::walk_forward::{run_walk_forward, WalkForwardConfig};
    use crate::backtest::metrics::{ExitReason, TradeRecord, TradeSide};
    use crate::config::InstrumentSpec;
    use crate::data::csv_loader::load_csv;
    use crate::evolution::engine::EvolutionConfig;
    use crate::genome::generator::{random_genome, GrammarConfig};
    use crate::indicators::{IndicatorCache, IndicatorRegistry};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::path::PathBuf;

    #[test]
    fn test_monte_carlo_invariance_and_stress() {
        let trades: Vec<TradeRecord> = (0..50)
            .map(|i| TradeRecord {
                side: TradeSide::Long,
                entry_bar: i * 10,
                exit_bar: i * 10 + 3,
                entry_time: i as i64,
                exit_time: (i + 1) as i64,
                entry_price: 4000.0,
                exit_price: 4002.0,
                contracts: 1,
                gross_pnl: if i % 3 == 0 { -50.0 } else { 80.0 },
                commission: 1.24,
                net_pnl: if i % 3 == 0 { -51.24 } else { 78.76 },
                bars_held: 3,
                exit_reason: ExitReason::TakeProfit,
                mae_usd: 25.0,
                mfe_usd: 90.0,
            })
            .collect();

        let expected_sum: f64 = trades.iter().map(|t| t.net_pnl).sum();
        let inst = InstrumentSpec::mes();

        let no_rep = run_monte_carlo(
            &trades,
            25_000.0,
            &inst,
            &MonteCarloConfig {
                simulations: 200,
                with_replacement: false,
                extra_slippage_ticks_max: 0,
                trade_skip_prob: 0.0,
                ruin_dd_pct: 30.0,
                seed: 42,
            },
        );
        assert!((no_rep.final_equity_p5 - (25_000.0 + expected_sum)).abs() < 1e-6);
        assert!((no_rep.final_equity_p95 - (25_000.0 + expected_sum)).abs() < 1e-6);

        let stressed = run_monte_carlo(
            &trades,
            25_000.0,
            &inst,
            &MonteCarloConfig {
                simulations: 200,
                with_replacement: true,
                extra_slippage_ticks_max: 4,
                trade_skip_prob: 0.0,
                ruin_dd_pct: 30.0,
                seed: 42,
            },
        );
        assert!(stressed.final_equity_p50 < no_rep.final_equity_p50);
    }

    #[test]
    fn test_walk_forward_and_sensitivity_real_csv() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 6000)
            .unwrap();
        let reg = IndicatorRegistry::with_builtins();

        let mut evo_cfg = EvolutionConfig::default();
        evo_cfg.population_size = 12;
        evo_cfg.generations = 2;
        evo_cfg.backtest.instrument = InstrumentSpec::mnq();
        evo_cfg.fitness.min_trades = 5;

        let wf_cfg = WalkForwardConfig {
            n_splits: 3,
            train_ratio: 0.7,
            in_sample_bars: Some(2500),
            out_of_sample_bars: Some(1000),
            anchored: false,
            evolution: evo_cfg.clone(),
        };
        let wf_res = run_walk_forward(&md, &reg, &wf_cfg, |_| {}).unwrap();
        assert_eq!(wf_res.folds.len(), 3);

        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let g = random_genome(&mut rng, &reg, &GrammarConfig::default());
        let cache = IndicatorCache::new();
        let sens = run_sensitivity(
            &md,
            &cache,
            &reg,
            &g,
            &evo_cfg.backtest,
            &SensitivityConfig::default(),
        )
        .unwrap();
        assert_eq!(sens.points.len(), 8);

        let bench_cfg = super::benchmarks::BenchmarkConfig {
            random_entry_simulations: 20,
            seed: 42,
            total_evaluations: 500,
            include_buy_and_hold: true,
            include_random_entry: true,
            include_dsr: true,
        };
        let b1 = super::benchmarks::run_benchmarks(&md, &cache, &reg, &g, &evo_cfg.backtest, &bench_cfg).unwrap();
        let b2 = super::benchmarks::run_benchmarks(&md, &cache, &reg, &g, &evo_cfg.backtest, &bench_cfg).unwrap();
        let bh = b1.buy_and_hold.as_ref().unwrap();
        assert!(!bh.equity_curve.is_empty());
        assert_eq!(bh.metrics.total_trades, 1);
        let dsr = b1.dsr.as_ref().unwrap();
        assert!(dsr.psr_pct >= 0.0 && dsr.psr_pct <= 100.0);
        assert!(dsr.dsr_pct >= 0.0 && dsr.dsr_pct <= 100.0);
        assert!(dsr.dsr_pct <= dsr.psr_pct + 1e-9);
        let re1 = b1.random_entry.as_ref().unwrap();
        let re2 = b2.random_entry.as_ref().unwrap();
        assert_eq!(re1.simulations, 20);
        assert_eq!(re1.per_sim_sharpe, re2.per_sim_sharpe);
    }

    #[test]
    fn test_benchmarks_psr_dsr_math_and_short_only_random_entry() {
        use super::benchmarks::{
            compute_buy_and_hold, compute_psr_dsr, run_random_entry_benchmark,
        };
        use crate::backtest::engine::run_backtest;
        use crate::backtest::metrics::EquityPoint;
        use crate::genome::ast::{
            BoolExpr, CmpOp, Operand, RiskParams, SeriesRef, SessionFilter, StopSpec,
            StrategyGenome, TradeDirection,
        };

        // 1. PSR/DSR edge cases & math checks
        let tiny_eq = vec![EquityPoint { bar_idx: 0, timestamp: 1, day_index: 0, equity: 25_000.0 }];
        let d_tiny = compute_psr_dsr(&tiny_eq, 25_000.0, 100, None);
        assert!((d_tiny.psr_pct - 50.0).abs() < 1e-9);
        assert!((d_tiny.dsr_pct - 50.0).abs() < 1e-9);

        let flat_eq: Vec<EquityPoint> = (0..10)
            .map(|i| EquityPoint { bar_idx: i, timestamp: i as i64, day_index: i as u32, equity: 25_000.0 })
            .collect();
        let d_flat = compute_psr_dsr(&flat_eq, 25_000.0, 100, None);
        assert!((d_flat.psr_pct - 50.0).abs() < 1e-9);

        // Positive noisy upward equity curve: N=1 => DSR == PSR; N=5000 => DSR < PSR
        let mut eq_val = 25_000.0;
        let up_eq: Vec<EquityPoint> = (0..60)
            .map(|i| {
                eq_val += if i % 3 == 0 { -10.0 } else { 45.0 };
                EquityPoint { bar_idx: i, timestamp: i as i64, day_index: i as u32, equity: eq_val }
            })
            .collect();
        let d_n1 = compute_psr_dsr(&up_eq, 25_000.0, 1, None);
        let d_n5k = compute_psr_dsr(&up_eq, 25_000.0, 5000, None);
        assert!((d_n1.dsr_pct - d_n1.psr_pct).abs() < 1e-9);
        assert!(d_n1.psr_pct > 95.0);
        assert!(d_n5k.dsr_pct < d_n1.dsr_pct);

        // 2. ShortOnly Random Entry + tiny Buy & Hold slice
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 4000)
            .unwrap();
        let md_tiny = md.slice(0, 2).unwrap();
        let mut bt_cfg = crate::backtest::engine::BacktestConfig::default();
        bt_cfg.instrument = InstrumentSpec::mnq();
        let bh_tiny = compute_buy_and_hold(&md_tiny, &bt_cfg, 0.0);
        assert!((bh_tiny.metrics.net_profit - 0.0).abs() < 1e-9);

        let reg = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();
        let g_short = StrategyGenome {
            schema_version: "1.0".to_string(),
            direction: TradeDirection::ShortOnly,
            entry_long: None,
            entry_short: Some(BoolExpr::Cmp {
                left: SeriesRef { indicator: "Close".into(), params: vec![], shift: 0 },
                op: CmpOp::Lt,
                right: Operand::Series(SeriesRef { indicator: "SMA".into(), params: vec![20.0], shift: 0 }),
            }),
            exit_long: None,
            exit_short: None,
            risk: RiskParams {
                stop_loss: StopSpec::Ticks(40),
                take_profit: StopSpec::Ticks(80),
                trailing_stop: StopSpec::None,
                breakeven_trigger: StopSpec::None,
                max_bars_in_trade: None,
            },
            session: SessionFilter::default(),
        };
        let bt_short = run_backtest(&md, &cache, &reg, &g_short, &bt_cfg).unwrap();
        assert_eq!(bt_short.metrics.long_trades, 0);
        assert!(bt_short.metrics.short_trades > 0);

        let re_short = run_random_entry_benchmark(
            &md,
            &cache,
            &reg,
            &g_short,
            &bt_cfg,
            &bt_short.metrics,
            15,
            123,
        )
        .unwrap();
        assert_eq!(re_short.target_long_trades, 0);
        assert_eq!(re_short.target_short_trades, bt_short.metrics.short_trades);
        assert!(re_short.sharpe.percentile >= 0.0 && re_short.sharpe.percentile <= 100.0);
        assert!(re_short.sharpe.p_value >= 0.0 && re_short.sharpe.p_value <= 1.0);
    }
}
