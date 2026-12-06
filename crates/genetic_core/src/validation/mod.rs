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
}
