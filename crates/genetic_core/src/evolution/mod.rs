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

    fn collect_expr_indicators_and_shifts(expr: &crate::genome::ast::BoolExpr, inds: &mut Vec<String>, shifts: &mut Vec<u8>) {
        use crate::genome::ast::{BoolExpr, Operand};
        match expr {
            BoolExpr::And(a, b) | BoolExpr::Or(a, b) => {
                collect_expr_indicators_and_shifts(a, inds, shifts);
                collect_expr_indicators_and_shifts(b, inds, shifts);
            }
            BoolExpr::Not(a) => collect_expr_indicators_and_shifts(a, inds, shifts),
            BoolExpr::Cmp { left, right, .. } => {
                inds.push(left.indicator.clone());
                shifts.push(left.shift);
                if let Operand::Series(r) = right {
                    inds.push(r.indicator.clone());
                    shifts.push(r.shift);
                }
            }
            BoolExpr::Cross { left, right, .. } => {
                inds.push(left.indicator.clone());
                shifts.push(left.shift);
                if let Operand::Series(r) = right {
                    inds.push(r.indicator.clone());
                    shifts.push(r.shift);
                }
            }
            BoolExpr::Rising { series, .. } | BoolExpr::Falling { series, .. } => {
                inds.push(series.indicator.clone());
                shifts.push(series.shift);
            }
        }
    }

    #[test]
    fn test_operator_invariants_1000_cycles() {
        use super::operators::{crossover_genome, mutate_genome};
        use crate::genome::ast::{StopSpec, TradeDirection};
        use crate::genome::generator::{random_genome, GrammarConfig};
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;

        let reg = IndicatorRegistry::with_builtins();
        let mut rng = ChaCha8Rng::seed_from_u64(424242);

        let configs = vec![
            GrammarConfig {
                max_depth: 3,
                max_nodes: 10,
                max_shift: 2,
                allow_exit_rules: true,
                direction: TradeDirection::LongShort,
                sl_ticks_range: (10, 24),
                tp_ticks_range: (20, 48),
                allow_atr_stops: false,
                allow_trailing: false,
                allow_breakeven: false,
                enabled_indicators: vec!["Close".into(), "EMA".into(), "RSI".into(), "ADX".into()],
                ..Default::default()
            },
            GrammarConfig {
                max_depth: 4,
                max_nodes: 12,
                max_shift: 1,
                allow_exit_rules: true,
                direction: TradeDirection::LongShortSymmetric,
                sl_ticks_range: (8, 32),
                tp_ticks_range: (16, 64),
                allow_atr_stops: true,
                allow_trailing: true,
                allow_breakeven: true,
                enabled_indicators: vec!["Close".into(), "SMA".into(), "ATR".into(), "StochK".into()],
                ..Default::default()
            },
        ];

        for grammar in &configs {
            let mut pop: Vec<_> = (0..16)
                .map(|_| random_genome(&mut rng, &reg, grammar))
                .collect();

            for cycle in 0..650 {
                let p1 = &pop[cycle % pop.len()];
                let p2 = &pop[(cycle * 7 + 3) % pop.len()];
                let child = crossover_genome(p1, p2, &mut rng, &reg, grammar);
                let mutant = mutate_genome(&child, &mut rng, &reg, grammar);

                for (tag, g) in [("crossover", &child), ("mutate", &mutant)] {
                    g.validate_types(&reg)
                        .unwrap_or_else(|e| panic!("{tag} cycle {cycle} failed type validation: {e}"));

                    for expr in [&g.entry_long, &g.entry_short, &g.exit_long, &g.exit_short]
                        .into_iter()
                        .flatten()
                    {
                        assert!(
                            expr.depth() <= grammar.max_depth,
                            "{tag} depth {} > {}",
                            expr.depth(),
                            grammar.max_depth
                        );
                        assert!(
                            expr.node_count() <= grammar.max_nodes,
                            "{tag} nodes {} > {}",
                            expr.node_count(),
                            grammar.max_nodes
                        );
                        let mut inds = Vec::new();
                        let mut shifts = Vec::new();
                        collect_expr_indicators_and_shifts(expr, &mut inds, &mut shifts);
                        for ind in inds {
                            assert!(
                                grammar.enabled_indicators.contains(&ind),
                                "{tag} used non-whitelisted indicator {ind}"
                            );
                        }
                        for sh in shifts {
                            assert!(
                                sh <= grammar.max_shift,
                                "{tag} shift {sh} > {}",
                                grammar.max_shift
                            );
                        }
                    }

                    if let StopSpec::Ticks(t) = g.risk.stop_loss {
                        assert!(
                            t >= grammar.sl_ticks_range.0 && t <= grammar.sl_ticks_range.1,
                            "{tag} SL ticks {t} out of range"
                        );
                    }
                    if let StopSpec::Ticks(t) = g.risk.take_profit {
                        assert!(
                            t >= grammar.tp_ticks_range.0 && t <= grammar.tp_ticks_range.1,
                            "{tag} TP ticks {t} out of range"
                        );
                    }
                    if !grammar.allow_atr_stops {
                        assert!(!matches!(g.risk.stop_loss, StopSpec::AtrMultiple { .. }));
                        assert!(!matches!(g.risk.take_profit, StopSpec::AtrMultiple { .. }));
                    }
                    if !grammar.allow_trailing {
                        assert_eq!(g.risk.trailing_stop, StopSpec::None);
                    }
                    if !grammar.allow_breakeven {
                        assert_eq!(g.risk.breakeven_trigger, StopSpec::None);
                    }
                }
                let idx = cycle % pop.len();
                pop[idx] = mutant;
            }
        }
    }

    #[test]
    fn test_elitism_hof_uniqueness_and_penalties() {
        use super::fitness::{score_scalar, FitnessConfig, MetricName, ScalarWeight};
        use crate::backtest::metrics::BacktestMetrics;
        use std::collections::HashSet;

        // 1. Elitism & HoF uniqueness under aggressive Fresh Blood + Stagnation
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 2500)
            .unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let mut cfg = EvolutionConfig::default();
        cfg.population_size = 20;
        cfg.generations = 6;
        cfg.elite_count = 3;
        cfg.hall_of_fame_size = 10;
        cfg.fresh_blood_interval = 1;
        cfg.fresh_blood_ratio = 0.30;
        cfg.stagnation_generations = 1;
        cfg.stagnation_replace_ratio = 0.40;
        cfg.seed = 555;
        cfg.backtest.instrument = InstrumentSpec::mnq();
        cfg.fitness.min_trades = 5;

        let res = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
        for w in res.history.windows(2) {
            assert!(
                w[1].best_fitness >= w[0].best_fitness - 1e-12,
                "Scalar elite regressed from {} to {}",
                w[0].best_fitness,
                w[1].best_fitness
            );
        }

        let mut seen_hashes = HashSet::new();
        let mut seen_rule_hashes = HashSet::new();
        for ev in &res.hall_of_fame {
            assert!(
                seen_hashes.insert(ev.structural_hash),
                "Duplicate structural_hash in Hall of Fame: {}",
                ev.structural_hash
            );
            assert!(
                seen_rule_hashes.insert(ev.genome.rule_hash()),
                "Duplicate rule_hash in Hall of Fame: {}",
                ev.genome.rule_hash()
            );
        }
        for w in res.hall_of_fame.windows(2) {
            assert!(w[0].fitness >= w[1].fitness - 1e-12);
        }
        assert!(
            (res.hall_of_fame[0].fitness - res.history.last().unwrap().best_fitness).abs() < 1e-12
        );

        // 2. Deterministic penalties: min_trades, max_drawdown_pct_limit, parsimony_coeff
        let fcfg = FitnessConfig {
            scalar_weights: vec![ScalarWeight { metric: MetricName::Sharpe, weight: 1.0 }],
            min_trades: 20,
            max_drawdown_pct_limit: 25.0,
            parsimony_coeff: 0.05,
            ..Default::default()
        };

        let mut m = BacktestMetrics::default();
        m.total_trades = 10;
        m.sharpe = 2.0;
        m.max_drawdown_pct = 5.0;
        // 10 / 20 = 0.5 -> -1000 + 0.5 * 500 = -750.0
        assert!((score_scalar(&m, 5, &fcfg) - (-750.0)).abs() < 1e-12);

        m.total_trades = 25;
        m.max_drawdown_pct = 30.0; // exceeds 25.0 by 5.0 -> -500 - 5*10 = -550.0
        assert!((score_scalar(&m, 5, &fcfg) - (-550.0)).abs() < 1e-12);

        m.max_drawdown_pct = 10.0;
        let s_small = score_scalar(&m, 4, &fcfg);
        let s_large = score_scalar(&m, 14, &fcfg);
        // 2.0 - 0.05*4 = 1.80 vs 2.0 - 0.05*14 = 1.30
        assert!((s_small - 1.80).abs() < 1e-12);
        assert!((s_large - 1.30).abs() < 1e-12);
        assert!((s_small - s_large - 0.50).abs() < 1e-12);
    }

    #[test]
    fn test_oversampled_gen0_filtering_scalar_nsga2_and_islands() {
        use super::islands::{IslandSpec, IslandsConfig, MigrationMode, MigrationTopology};

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 2000)
            .unwrap();
        let reg = IndicatorRegistry::with_builtins();

        // 1. Scalar mode: pop_size=12, multiplier=3.0 -> Gen 0 evaluates 36, Gen 1..3 evaluate 12 - elites each
        let mut cfg = EvolutionConfig::default();
        cfg.population_size = 12;
        cfg.generations = 3;
        cfg.elite_count = 2;
        cfg.initial_population_multiplier = 3.0;
        cfg.seed = 314;
        cfg.backtest.instrument = InstrumentSpec::mnq();
        cfg.fitness.min_trades = 5;

        let res1 = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
        let res2 = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
        assert!((res1.hall_of_fame[0].fitness - res2.hall_of_fame[0].fitness).abs() < 1e-12);
        assert_eq!(res1.hall_of_fame[0].structural_hash, res2.hall_of_fame[0].structural_hash);

        // Gen 0 evaluated 36; Gen 1 & Gen 2 evaluated <= 12 each -> total_evaluations in [36 + 2*(12-2), 36 + 2*12]
        assert!(res1.total_evaluations >= 56 && res1.total_evaluations <= 60);

        // Compare against multiplier=1.0: Gen 0 oversampling must yield >= Gen-0 best fitness
        let mut cfg_base = cfg.clone();
        cfg_base.initial_population_multiplier = 1.0;
        let res_base = EvolutionEngine::run(&md, &reg, &cfg_base, |_| {}).unwrap();
        assert_eq!(res_base.total_evaluations <= 36, true);
        assert!(res1.history[0].best_fitness >= res_base.history[0].best_fitness - 1e-12);

        // 2. NSGA-II mode with oversampled Gen 0
        let mut cfg_nsga = cfg.clone();
        cfg_nsga.fitness.mode = EvolutionMode::Nsga2;
        let res_nsga = EvolutionEngine::run(&md, &reg, &cfg_nsga, |_| {}).unwrap();
        assert!(!res_nsga.pareto_front.is_empty());
        assert!(res_nsga.total_evaluations >= 56);

        // 3. Islands mode with per-island multiplier override
        let mut cfg_isl = cfg.clone();
        cfg_isl.islands = Some(IslandsConfig {
            enabled: true,
            migration_interval: 2,
            migration_count: 1,
            topology: MigrationTopology::Ring,
            migration_mode: MigrationMode::Clone,
            islands: vec![
                IslandSpec {
                    name: "a".into(),
                    population_size: Some(8),
                    initial_population_multiplier: Some(3.0), // 24 in Gen 0
                    ..Default::default()
                },
                IslandSpec {
                    name: "b".into(),
                    population_size: Some(8),
                    initial_population_multiplier: Some(2.0), // 16 in Gen 0
                    ..Default::default()
                },
            ],
        });
        let res_isl = EvolutionEngine::run(&md, &reg, &cfg_isl, |_| {}).unwrap();
        assert_eq!(res_isl.history.len(), 3);
        // Gen 0 = 24 + 16 = 40; Gen 1 & 2 = 2 * (8 - 2) * 2 = 24..32 -> total >= 64
        assert!(res_isl.total_evaluations >= 64);
    }

    #[test]
    fn test_hof_phenotypic_dedup_rejects_identical_metrics_clones() {
        use super::engine::{merge_into_hof, EvaluatedGenome};
        use crate::backtest::metrics::BacktestMetrics;
        use crate::genome::ast::{
            BoolExpr, CmpOp, Operand, RiskParams, SeriesRef, SessionFilter, StrategyGenome,
            TradeDirection, CURRENT_SCHEMA_VERSION,
        };

        let make_cand = |period: f64, fit: f64| {
            let g = StrategyGenome {
                schema_version: CURRENT_SCHEMA_VERSION.to_string(),
                direction: TradeDirection::LongOnly,
                entry_long: Some(BoolExpr::Cmp {
                    left: SeriesRef { indicator: "RSI".into(), params: vec![period], shift: 0 },
                    op: CmpOp::Lt,
                    right: Operand::Const(30.0),
                }),
                entry_short: None,
                exit_long: None,
                exit_short: None,
                risk: RiskParams::default(),
                session: SessionFilter::default(),
            };
            let sh = g.structural_hash();
            let mut m = BacktestMetrics::default();
            m.total_trades = 82;
            m.net_profit = 1234.56;
            m.gross_profit = 2500.00;
            m.max_drawdown_usd = 450.25;
            EvaluatedGenome {
                genome: g,
                fitness: fit,
                objectives: vec![fit],
                rank: 0,
                crowding_distance: 0.0,
                metrics: m,
                structural_hash: sh,
                island_name: None,
            }
        };

        let c1 = make_cand(14.0, 1.28);
        let c2 = make_cand(20.0, 1.35); // different rule_hash, identical behavior, higher fitness
        let mut hof = Vec::new();
        merge_into_hof(&mut hof, &[c1, c2], 10, None);
        assert_eq!(hof.len(), 1);
        assert!((hof[0].fitness - 1.35).abs() < 1e-12);
    }
}
