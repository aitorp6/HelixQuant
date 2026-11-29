pub mod engine;
pub mod fitness;
pub mod islands;
pub mod nsga2;
pub mod operators;

#[cfg(test)]
mod tests {
    use super::engine::{EvolutionConfig, EvolutionEngine};
    use super::fitness::{EvolutionMode, FitnessConfig};
    use crate::backtest::engine::BacktestConfig;
    use crate::config::InstrumentSpec;
    use crate::data::csv_loader::load_csv;
    use crate::data::MarketData;
    use crate::indicators::IndicatorRegistry;
    use std::path::PathBuf;

    #[test]
    fn test_deterministic_parallel_evolution() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 4000)
            .unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let mut cfg = EvolutionConfig::default();
        cfg.population_size = 24;
        cfg.generations = 4;
        cfg.seed = 777;
        cfg.backtest = BacktestConfig {
            instrument: InstrumentSpec::mnq(),
            warmup_bars: 60,
            ..Default::default()
        };
        cfg.fitness.min_trades = 5;

        let res1 = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
        let res2 = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();

        assert!((res1.hall_of_fame[0].fitness - res2.hall_of_fame[0].fitness).abs() < 1e-12);
        assert_eq!(
            res1.hall_of_fame[0].structural_hash,
            res2.hall_of_fame[0].structural_hash
        );
    }

    #[test]
    fn test_nsga2_and_synthetic_convergence() {
        // Synthetic trending series with periodic pullbacks
        let bars: Vec<_> = (0..1500)
            .map(|i| {
                let trend = 4000.0 + (i as f64) * 0.4 + ((i as f64) * 0.25).sin() * 4.0;
                (
                    i as i64 * 900,
                    (i / 20) as u32,
                    ((i % 20) * 30) as u16,
                    1,
                    trend - 0.5,
                    trend + 1.5,
                    trend - 1.5,
                    trend + 0.5,
                    200.0,
                )
            })
            .collect();
        let md = MarketData::from_bars("MES", 15, bars).unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let mut cfg = EvolutionConfig::default();
        cfg.population_size = 24;
        cfg.generations = 6;
        cfg.fitness = FitnessConfig {
            mode: EvolutionMode::Nsga2,
            min_trades: 5,
            ..Default::default()
        };
        let res = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
        assert!(!res.pareto_front.is_empty());
        assert!(res.history.last().unwrap().best_fitness >= res.history[0].best_fitness);
    }

    #[test]
    fn test_symmetric_evolution_maintains_mirror() {
        use crate::genome::ast::TradeDirection;
        use crate::genome::mirror::mirror_expr;

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 3000)
            .unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let mut cfg = EvolutionConfig::default();
        cfg.population_size = 20;
        cfg.generations = 4;
        cfg.grammar.direction = TradeDirection::LongShortSymmetric;
        cfg.grammar.allow_exit_rules = true;
        cfg.backtest.instrument = InstrumentSpec::mnq();
        cfg.fitness.min_trades = 5;

        let res = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
        assert!(!res.hall_of_fame.is_empty());
        for ev in &res.hall_of_fame {
            assert_eq!(ev.genome.direction, TradeDirection::LongShortSymmetric);
            let el = ev.genome.entry_long.as_ref().unwrap();
            let es = ev.genome.entry_short.as_ref().unwrap();
            assert!(es.canonical_eq(&mirror_expr(el, &reg)));
            ev.genome.validate_types(&reg).unwrap();
        }
    }

    #[test]
    fn test_fresh_blood_periodic_and_determinism() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 2500)
            .unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let mut cfg = EvolutionConfig::default();
        cfg.population_size = 20;
        cfg.generations = 5;
        cfg.elite_count = 2;
        cfg.fresh_blood_interval = 2;
        cfg.fresh_blood_ratio = 0.25; // 25% of 20 = 5 injected at gen 2 and gen 4
        cfg.seed = 909;
        cfg.backtest.instrument = InstrumentSpec::mnq();
        cfg.fitness.min_trades = 5;

        let r1 = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
        let r2 = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();

        assert_eq!(r1.history[0].fresh_blood_injected, 0);
        assert_eq!(r1.history[1].fresh_blood_injected, 0);
        assert_eq!(r1.history[2].fresh_blood_injected, 5);
        assert_eq!(r1.history[3].fresh_blood_injected, 0);
        assert_eq!(r1.history[4].fresh_blood_injected, 5);
        assert!((r1.hall_of_fame[0].fitness - r2.hall_of_fame[0].fitness).abs() < 1e-12);
        assert_eq!(r1.hall_of_fame[0].structural_hash, r2.hall_of_fame[0].structural_hash);
    }

    #[test]
    fn test_stagnation_trigger_injects_fresh_blood() {
        // Flat synthetic prices -> 0 trades -> fitness stuck at -1000.0 -> stagnation triggers
        let bars: Vec<_> = (0..300)
            .map(|i| (i as i64 * 3600, (i / 10) as u32, ((i % 10) * 60) as u16, 1, 4000.0, 4000.0, 4000.0, 4000.0, 100.0))
            .collect();
        let md = MarketData::from_bars("MES", 60, bars).unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let mut cfg = EvolutionConfig::default();
        cfg.population_size = 12;
        cfg.generations = 6;
        cfg.elite_count = 2;
        cfg.stagnation_generations = 2;
        cfg.stagnation_replace_ratio = 0.50; // 50% of 12 = 6 injected after 2 stagnant gens
        cfg.backtest.warmup_bars = 10;
        cfg.fitness.min_trades = 5;

        let res = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
        // Gen 0 sets best_seen (stagnant=0), Gen 1 stagnant=1, Gen 2 stagnant=2 -> injects into Gen 3
        assert_eq!(res.history[2].fresh_blood_injected, 0);
        assert_eq!(res.history[3].fresh_blood_injected, 6);
    }
}
