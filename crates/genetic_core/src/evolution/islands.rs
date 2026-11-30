use crate::data::MarketData;
use crate::error::Result;
use crate::evolution::engine::{
    evaluate_population, individual_seed, inject_fresh_blood, step_generation, tournament_select,
    EvaluatedGenome, EvolutionConfig, EvolutionResult, GenerationStats,
};
use crate::evolution::fitness::{objective_vector, score_scalar, EvolutionMode, FitnessConfig};
use crate::evolution::nsga2::assign_ranks_and_crowding;
use crate::evolution::operators::crossover_genome;
use crate::genome::ast::{StrategyGenome, TradeDirection};
use crate::genome::generator::{random_expr, random_genome, GrammarConfig};
use crate::genome::mirror::sync_symmetric_genome;
use crate::genome::simplify::simplify_genome;
use crate::indicators::{IndicatorCache, IndicatorRegistry};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MigrationTopology {
    #[default]
    Ring,
    AllToAll,
    Star,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MigrationMode {
    #[default]
    Crossover,
    Clone,
    Hybrid,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IslandSpec {
    pub name: String,
    #[serde(default)]
    pub population_size: Option<usize>,
    #[serde(default)]
    pub crossover_prob: Option<f64>,
    #[serde(default)]
    pub mutation_prob: Option<f64>,
    #[serde(default)]
    pub grammar: Option<GrammarConfig>,
    #[serde(default)]
    pub fitness: Option<FitnessConfig>,
    #[serde(default)]
    pub fresh_blood_interval: Option<usize>,
    #[serde(default)]
    pub fresh_blood_ratio: Option<f64>,
    #[serde(default)]
    pub stagnation_generations: Option<usize>,
    #[serde(default)]
    pub stagnation_replace_ratio: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IslandsConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_migration_interval")]
    pub migration_interval: usize,
    #[serde(default = "default_migration_count")]
    pub migration_count: usize,
    #[serde(default)]
    pub topology: MigrationTopology,
    #[serde(default)]
    pub migration_mode: MigrationMode,
    #[serde(default)]
    pub islands: Vec<IslandSpec>,
}

fn default_migration_interval() -> usize {
    5
}

fn default_migration_count() -> usize {
    2
}

impl Default for IslandsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            migration_interval: default_migration_interval(),
            migration_count: default_migration_count(),
            topology: MigrationTopology::Ring,
            migration_mode: MigrationMode::Crossover,
            islands: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IslandGenStats {
    pub name: String,
    pub best_fitness: f64,
    pub best_sharpe: f64,
    pub best_net_profit: f64,
    pub avg_nodes: f64,
}

fn island_seed(base_seed: u64, island_idx: usize) -> u64 {
    base_seed.wrapping_add((island_idx as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95))
}

fn build_island_config(
    base: &EvolutionConfig,
    spec: &IslandSpec,
    island_idx: usize,
    num_islands: usize,
) -> EvolutionConfig {
    let default_pop = (base.population_size / num_islands.max(1)).max(8);
    EvolutionConfig {
        population_size: spec.population_size.unwrap_or(default_pop).max(4),
        generations: base.generations,
        crossover_prob: spec.crossover_prob.unwrap_or(base.crossover_prob),
        mutation_prob: spec.mutation_prob.unwrap_or(base.mutation_prob),
        tournament_size: base.tournament_size,
        elite_count: base.elite_count,
        hall_of_fame_size: base.hall_of_fame_size,
        seed: island_seed(base.seed, island_idx),
        grammar: spec.grammar.clone().unwrap_or_else(|| base.grammar.clone()),
        fitness: spec.fitness.clone().unwrap_or_else(|| base.fitness.clone()),
        backtest: base.backtest.clone(),
        islands: None,
        fresh_blood_interval: spec.fresh_blood_interval.unwrap_or(base.fresh_blood_interval),
        fresh_blood_ratio: spec.fresh_blood_ratio.unwrap_or(base.fresh_blood_ratio),
        stagnation_generations: spec.stagnation_generations.unwrap_or(base.stagnation_generations),
        stagnation_replace_ratio: spec
            .stagnation_replace_ratio
            .unwrap_or(base.stagnation_replace_ratio),
    }
}

fn top_dedup_migrants(
    pop: &[EvaluatedGenome],
    mode: EvolutionMode,
    count: usize,
) -> Vec<EvaluatedGenome> {
    let mut indices: Vec<usize> = (0..pop.len()).collect();
    indices.sort_by(|&a, &b| match mode {
        EvolutionMode::Nsga2 => pop[a].rank.cmp(&pop[b].rank).then_with(|| {
            pop[b]
                .crowding_distance
                .partial_cmp(&pop[a].crowding_distance)
                .unwrap_or(Ordering::Equal)
        }),
        EvolutionMode::Scalar => pop[b]
            .fitness
            .partial_cmp(&pop[a].fitness)
            .unwrap_or(Ordering::Equal),
    });

    let mut out = Vec::with_capacity(count);
    let mut seen = FxHashSet::default();
    for idx in indices {
        if seen.insert(pop[idx].structural_hash) {
            out.push(pop[idx].clone());
            if out.len() >= count {
                break;
            }
        }
    }
    out
}

fn adapt_clone_for_island<R: rand::Rng + ?Sized>(
    mut g: StrategyGenome,
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> StrategyGenome {
    g.direction = grammar.direction;
    match grammar.direction {
        TradeDirection::LongOnly => {
            g.entry_short = None;
            g.exit_short = None;
            if g.entry_long.is_none() {
                g.entry_long = Some(random_expr(rng, registry, grammar, 2, true));
            }
        }
        TradeDirection::ShortOnly => {
            g.entry_long = None;
            g.exit_long = None;
            if g.entry_short.is_none() {
                g.entry_short = Some(random_expr(rng, registry, grammar, 2, true));
            }
        }
        TradeDirection::LongShort => {
            if g.entry_long.is_none() {
                g.entry_long = Some(random_expr(rng, registry, grammar, 2, true));
            }
            if g.entry_short.is_none() {
                g.entry_short = Some(random_expr(rng, registry, grammar, 2, true));
            }
        }
        TradeDirection::LongShortSymmetric => {
            if g.entry_long.is_none() {
                g.entry_long = Some(random_expr(rng, registry, grammar, 2, true));
            }
            sync_symmetric_genome(&mut g, registry);
        }
    }
    simplify_genome(&mut g);
    g
}

pub fn run_islands<F>(
    data: &MarketData,
    registry: &IndicatorRegistry,
    base_config: &EvolutionConfig,
    mut on_generation: F,
) -> Result<EvolutionResult>
where
    F: FnMut(&GenerationStats),
{
    let islands_cfg = base_config
        .islands
        .as_ref()
        .expect("run_islands called without islands config");
    let num_islands = islands_cfg.islands.len();
    let gens = base_config.generations.max(1);

    let cache = IndicatorCache::new();
    let _ = cache.prewarm_defaults(data, registry);

    let island_configs: Vec<EvolutionConfig> = islands_cfg
        .islands
        .iter()
        .enumerate()
        .map(|(i, spec)| build_island_config(base_config, spec, i, num_islands))
        .collect();

    let mut total_evals = 0usize;
    let mut pops: Vec<Vec<EvaluatedGenome>> = Vec::with_capacity(num_islands);

    for (i, cfg) in island_configs.iter().enumerate() {
        let init_genomes: Vec<StrategyGenome> = (0..cfg.population_size)
            .into_par_iter()
            .map(|idx| {
                let mut rng = ChaCha8Rng::seed_from_u64(individual_seed(cfg.seed, 0, idx));
                let mut g = random_genome(&mut rng, registry, &cfg.grammar);
                simplify_genome(&mut g);
                g
            })
            .collect();
        let mut pop = evaluate_population(init_genomes, data, &cache, registry, cfg)?;
        let name = islands_cfg.islands[i].name.clone();
        for ev in &mut pop {
            ev.island_name = Some(name.clone());
        }
        total_evals += pop.len();
        pops.push(pop);
    }

    let mut hof: Vec<EvaluatedGenome> = Vec::new();
    let mut history = Vec::with_capacity(gens);
    let mut best_seen_per_island = vec![f64::NEG_INFINITY; num_islands];
    let mut stagnant_per_island = vec![0usize; num_islands];
    let mut pending_fb = 0usize;

    let update_global_hof = |hof: &mut Vec<EvaluatedGenome>, pops: &[Vec<EvaluatedGenome>]| {
        let mut seen: FxHashSet<u64> = hof.iter().map(|e| e.structural_hash).collect();
        for pop in pops {
            for ev in pop {
                if seen.insert(ev.structural_hash) {
                    let mut normalized = ev.clone();
                    let nodes = normalized.genome.total_nodes();
                    normalized.fitness =
                        score_scalar(&normalized.metrics, nodes, &base_config.fitness);
                    normalized.objectives =
                        objective_vector(&normalized.metrics, nodes, &base_config.fitness);
                    hof.push(normalized);
                }
            }
        }
        hof.sort_by(|a, b| b.fitness.partial_cmp(&a.fitness).unwrap_or(Ordering::Equal));
        hof.truncate(base_config.hall_of_fame_size.max(1));
    };

    for gen_idx in 0..gens {
        update_global_hof(&mut hof, &pops);

        // Compute per-island and global generation stats
        let mut island_stats = Vec::with_capacity(num_islands);
        let mut all_global_fits = Vec::new();
        let mut all_nodes = 0usize;
        let mut all_count = 0usize;
        let mut global_best: Option<(f64, &EvaluatedGenome)> = None;

        for (i, pop) in pops.iter().enumerate() {
            let best_local = pop
                .iter()
                .max_by(|a, b| a.fitness.partial_cmp(&b.fitness).unwrap_or(Ordering::Equal))
                .unwrap();
            if best_local.fitness > best_seen_per_island[i] + 1e-9 {
                best_seen_per_island[i] = best_local.fitness;
                stagnant_per_island[i] = 0;
            } else {
                stagnant_per_island[i] += 1;
            }
            let avg_n =
                pop.iter().map(|e| e.genome.total_nodes() as f64).sum::<f64>() / pop.len() as f64;
            island_stats.push(IslandGenStats {
                name: islands_cfg.islands[i].name.clone(),
                best_fitness: best_local.fitness,
                best_sharpe: best_local.metrics.sharpe,
                best_net_profit: best_local.metrics.net_profit,
                avg_nodes: avg_n,
            });

            for ev in pop {
                let nodes = ev.genome.total_nodes();
                let gf = score_scalar(&ev.metrics, nodes, &base_config.fitness);
                all_global_fits.push(gf);
                all_nodes += nodes;
                all_count += 1;
                if global_best.map_or(true, |(bf, _)| gf > bf) {
                    global_best = Some((gf, ev));
                }
            }
        }

        all_global_fits.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let avg_fit = all_global_fits.iter().sum::<f64>() / all_global_fits.len() as f64;
        let med_fit = all_global_fits[all_global_fits.len() / 2];
        let (best_gf, best_ev) = global_best.unwrap();

        let stats = GenerationStats {
            generation: gen_idx,
            best_fitness: best_gf,
            avg_fitness: avg_fit,
            median_fitness: med_fit,
            best_net_profit: best_ev.metrics.net_profit,
            best_sharpe: best_ev.metrics.sharpe,
            best_max_dd_pct: best_ev.metrics.max_drawdown_pct,
            best_trades: best_ev.metrics.total_trades,
            avg_nodes: all_nodes as f64 / all_count.max(1) as f64,
            pareto_front_size: hof.len(),
            fresh_blood_injected: pending_fb,
            island_stats,
        };
        pending_fb = 0;
        on_generation(&stats);
        history.push(stats);

        if gen_idx + 1 == gens {
            break;
        }

        // Local evolution step + fresh blood / stagnation restart on each island
        let next_gen = gen_idx + 1;
        for (i, cfg) in island_configs.iter().enumerate() {
            let cur_pop = std::mem::take(&mut pops[i]);
            let (mut next_pop, evals) =
                step_generation(cur_pop, data, &cache, registry, cfg, next_gen)?;
            let name = islands_cfg.islands[i].name.clone();
            for ev in &mut next_pop {
                if ev.island_name.is_none() {
                    ev.island_name = Some(name.clone());
                }
            }
            total_evals += evals;

            if cfg.stagnation_generations > 0 && stagnant_per_island[i] >= cfg.stagnation_generations {
                let (inj, fb_evals) = inject_fresh_blood(
                    &mut next_pop,
                    data,
                    &cache,
                    registry,
                    cfg,
                    next_gen,
                    cfg.stagnation_replace_ratio,
                    Some(&name),
                )?;
                stagnant_per_island[i] = 0;
                pending_fb += inj;
                total_evals += fb_evals;
            } else if cfg.fresh_blood_interval > 0 && next_gen % cfg.fresh_blood_interval == 0 {
                let (inj, fb_evals) = inject_fresh_blood(
                    &mut next_pop,
                    data,
                    &cache,
                    registry,
                    cfg,
                    next_gen,
                    cfg.fresh_blood_ratio,
                    Some(&name),
                )?;
                pending_fb += inj;
                total_evals += fb_evals;
            }

            pops[i] = next_pop;
        }

        // Periodic cross-island migration / hybridization
        if num_islands > 1
            && islands_cfg.migration_interval > 0
            && islands_cfg.migration_count > 0
            && (gen_idx + 1) % islands_cfg.migration_interval == 0
        {
            let elites_per_island: Vec<Vec<EvaluatedGenome>> = pops
                .iter()
                .enumerate()
                .map(|(i, pop)| {
                    top_dedup_migrants(
                        pop,
                        island_configs[i].fitness.mode,
                        islands_cfg.migration_count,
                    )
                })
                .collect();

            for dst in 0..num_islands {
                let dst_cfg = &island_configs[dst];
                let mut incoming_raw: Vec<&EvaluatedGenome> = Vec::new();
                match islands_cfg.topology {
                    MigrationTopology::Ring => {
                        let src = (dst + num_islands - 1) % num_islands;
                        incoming_raw.extend(elites_per_island[src].iter());
                    }
                    MigrationTopology::AllToAll => {
                        for src in 0..num_islands {
                            if src != dst {
                                if let Some(top) = elites_per_island[src].first() {
                                    incoming_raw.push(top);
                                }
                            }
                        }
                        // If fewer than migration_count, fill from rotated sources
                        let mut k = 1usize;
                        while incoming_raw.len() < islands_cfg.migration_count {
                            let mut added = false;
                            for src in 0..num_islands {
                                if src != dst {
                                    if let Some(m) = elites_per_island[src].get(k) {
                                        incoming_raw.push(m);
                                        added = true;
                                        if incoming_raw.len() >= islands_cfg.migration_count {
                                            break;
                                        }
                                    }
                                }
                            }
                            if !added {
                                break;
                            }
                            k += 1;
                        }
                    }
                    MigrationTopology::Star => {
                        if dst == 0 {
                            for src in 1..num_islands {
                                if let Some(top) = elites_per_island[src].first() {
                                    incoming_raw.push(top);
                                }
                            }
                        } else {
                            incoming_raw.extend(elites_per_island[0].iter());
                        }
                    }
                }

                if incoming_raw.is_empty() {
                    continue;
                }

                let mut rng = ChaCha8Rng::seed_from_u64(individual_seed(
                    base_config.seed ^ 0xA5A5_5A5A_1234_5678,
                    gen_idx + 1,
                    dst,
                ));
                let mut migrant_genomes = Vec::with_capacity(incoming_raw.len());
                for (m_idx, migrant) in incoming_raw.into_iter().enumerate() {
                    let g = match islands_cfg.migration_mode {
                        MigrationMode::Clone => {
                            adapt_clone_for_island(migrant.genome.clone(), &mut rng, registry, &dst_cfg.grammar)
                        }
                        MigrationMode::Crossover => {
                            let local_parent = tournament_select(
                                &pops[dst],
                                dst_cfg.tournament_size,
                                dst_cfg.fitness.mode,
                                &mut rng,
                            );
                            crossover_genome(
                                &migrant.genome,
                                &local_parent.genome,
                                &mut rng,
                                registry,
                                &dst_cfg.grammar,
                            )
                        }
                        MigrationMode::Hybrid => {
                            if m_idx % 2 == 0 {
                                adapt_clone_for_island(
                                    migrant.genome.clone(),
                                    &mut rng,
                                    registry,
                                    &dst_cfg.grammar,
                                )
                            } else {
                                let local_parent = tournament_select(
                                    &pops[dst],
                                    dst_cfg.tournament_size,
                                    dst_cfg.fitness.mode,
                                    &mut rng,
                                );
                                crossover_genome(
                                    &migrant.genome,
                                    &local_parent.genome,
                                    &mut rng,
                                    registry,
                                    &dst_cfg.grammar,
                                )
                            }
                        }
                    };
                    migrant_genomes.push(g);
                }

                let mut evaluated_migrants =
                    evaluate_population(migrant_genomes, data, &cache, registry, dst_cfg)?;
                total_evals += evaluated_migrants.len();
                let dst_name = islands_cfg.islands[dst].name.clone();
                for ev in &mut evaluated_migrants {
                    ev.island_name = Some(dst_name.clone());
                }

                // Replace worst individuals in dst avoiding duplicate hashes
                let existing_hashes: FxHashSet<u64> =
                    pops[dst].iter().map(|e| e.structural_hash).collect();
                let mut worst_order: Vec<usize> = (0..pops[dst].len()).collect();
                worst_order.sort_by(|&a, &b| {
                    pops[dst][a]
                        .fitness
                        .partial_cmp(&pops[dst][b].fitness)
                        .unwrap_or(Ordering::Equal)
                });

                let mut replace_cursor = 0usize;
                let mut inserted_hashes = existing_hashes;
                for m in evaluated_migrants {
                    if replace_cursor >= worst_order.len() {
                        break;
                    }
                    if inserted_hashes.insert(m.structural_hash) {
                        let slot = worst_order[replace_cursor];
                        pops[dst][slot] = m;
                        replace_cursor += 1;
                    }
                }
            }
        }
    }

    update_global_hof(&mut hof, &pops);

    let pareto_front: Vec<EvaluatedGenome> = if base_config.fitness.mode == EvolutionMode::Nsga2 {
        let mut pool: Vec<EvaluatedGenome> = pops
            .into_iter()
            .flatten()
            .map(|mut ev| {
                let nodes = ev.genome.total_nodes();
                ev.fitness = score_scalar(&ev.metrics, nodes, &base_config.fitness);
                ev.objectives = objective_vector(&ev.metrics, nodes, &base_config.fitness);
                ev
            })
            .collect();
        let objs: Vec<Vec<f64>> = pool.iter().map(|e| e.objectives.clone()).collect();
        let (fronts, ranks, crowding) = assign_ranks_and_crowding(&objs);
        for (idx, ev) in pool.iter_mut().enumerate() {
            ev.rank = ranks[idx];
            ev.crowding_distance = crowding[idx];
        }
        let mut front = Vec::new();
        let mut seen = FxHashSet::default();
        if let Some(f0) = fronts.first() {
            for &idx in f0 {
                if seen.insert(pool[idx].structural_hash) {
                    front.push(pool[idx].clone());
                }
            }
        }
        front.sort_by(|a, b| b.fitness.partial_cmp(&a.fitness).unwrap_or(Ordering::Equal));
        front
    } else {
        hof.clone()
    };

    Ok(EvolutionResult {
        history,
        hall_of_fame: hof,
        pareto_front,
        total_evaluations: total_evals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::InstrumentSpec;
    use crate::data::csv_loader::load_csv;
    use crate::evolution::engine::EvolutionEngine;
    use std::path::PathBuf;

    fn sample_islands_cfg(
        topology: MigrationTopology,
        migration_mode: MigrationMode,
    ) -> EvolutionConfig {
        let mut base = EvolutionConfig::default();
        base.population_size = 30;
        base.generations = 5;
        base.seed = 123;
        base.backtest.instrument = InstrumentSpec::mnq();
        base.fitness.min_trades = 5;

        let mut g1 = GrammarConfig::default();
        g1.enabled_indicators = vec!["Close".into(), "EMA".into(), "SMA".into()];

        let mut g2 = GrammarConfig::default();
        g2.enabled_indicators = vec!["RSI".into(), "ADX".into()];

        let mut f2 = FitnessConfig::default();
        f2.min_trades = 5;
        f2.parsimony_coeff = 0.02;

        base.islands = Some(IslandsConfig {
            enabled: true,
            migration_interval: 2,
            migration_count: 2,
            topology,
            migration_mode,
            islands: vec![
                IslandSpec {
                    name: "trend".into(),
                    population_size: Some(12),
                    crossover_prob: Some(0.8),
                    mutation_prob: Some(0.25),
                    grammar: Some(g1),
                    fitness: None,
                    ..Default::default()
                },
                IslandSpec {
                    name: "oscillator".into(),
                    population_size: Some(12),
                    crossover_prob: Some(0.7),
                    mutation_prob: Some(0.40),
                    grammar: Some(g2),
                    fitness: Some(f2),
                    ..Default::default()
                },
                IslandSpec {
                    name: "explorer".into(),
                    population_size: Some(10),
                    crossover_prob: None,
                    mutation_prob: Some(0.50),
                    grammar: None,
                    fitness: None,
                    ..Default::default()
                },
            ],
        });
        base
    }

    #[test]
    fn test_islands_deterministic_reproducibility() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 3500)
            .unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let cfg = sample_islands_cfg(MigrationTopology::Ring, MigrationMode::Crossover);

        let r1 = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
        let r2 = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();

        assert_eq!(r1.history.len(), 5);
        assert_eq!(r1.history[0].island_stats.len(), 3);
        assert!((r1.hall_of_fame[0].fitness - r2.hall_of_fame[0].fitness).abs() < 1e-12);
        assert_eq!(
            r1.hall_of_fame[0].structural_hash,
            r2.hall_of_fame[0].structural_hash
        );
        assert!(r1.hall_of_fame[0].island_name.is_some());
    }

    #[test]
    fn test_islands_cross_island_hybridization_and_topologies() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 2500)
            .unwrap();
        let reg = IndicatorRegistry::with_builtins();

        for (topo, mode) in [
            (MigrationTopology::Ring, MigrationMode::Crossover),
            (MigrationTopology::AllToAll, MigrationMode::Hybrid),
            (MigrationTopology::Star, MigrationMode::Clone),
        ] {
            let mut cfg = sample_islands_cfg(topo, mode);
            cfg.generations = 4;
            let res = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
            assert!(!res.hall_of_fame.is_empty());
            for ev in &res.hall_of_fame {
                ev.genome.validate_types(&reg).unwrap();
            }
        }
    }

    #[test]
    fn test_islands_with_fresh_blood() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 2000)
            .unwrap();
        let reg = IndicatorRegistry::with_builtins();
        let mut cfg = sample_islands_cfg(MigrationTopology::Ring, MigrationMode::Crossover);
        cfg.generations = 4;
        cfg.fresh_blood_interval = 2;
        cfg.fresh_blood_ratio = 0.25;
        let res = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
        assert_eq!(res.history[0].fresh_blood_injected, 0);
        assert!(res.history[2].fresh_blood_injected > 0);
    }

    #[test]
    fn test_islands_clone_star_all_to_all_and_stagnation() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None)
            .unwrap()
            .slice(0, 2000)
            .unwrap();
        let reg = IndicatorRegistry::with_builtins();

        // 1. Star & AllToAll topologies with Clone migration mode
        for topo in [MigrationTopology::Star, MigrationTopology::AllToAll] {
            let mut cfg = sample_islands_cfg(topo, MigrationMode::Clone);
            cfg.generations = 4;
            let res = EvolutionEngine::run(&md, &reg, &cfg, |_| {}).unwrap();
            assert_eq!(res.history.len(), 4);
            assert_eq!(res.history[0].island_stats.len(), 3);
            assert!(!res.hall_of_fame.is_empty());
            for ev in &res.hall_of_fame {
                ev.genome.validate_types(&reg).unwrap();
            }
        }

        // 2. Per-island stagnation_generations override on flat data + grammar override isolation
        let flat_bars: Vec<_> = (0..300)
            .map(|i| (i as i64 * 3600, (i / 10) as u32, ((i % 10) * 60) as u16, 1, 4000.0, 4000.0, 4000.0, 4000.0, 100.0))
            .collect();
        let md_flat = MarketData::from_bars("MES", 60, flat_bars).unwrap();
        let mut cfg_stag = sample_islands_cfg(MigrationTopology::Ring, MigrationMode::Clone);
        cfg_stag.generations = 5;
        cfg_stag.backtest.warmup_bars = 10;
        if let Some(isl) = cfg_stag.islands.as_mut() {
            isl.migration_interval = 10; // disable migration so island grammar stays isolated
            isl.islands[0].stagnation_generations = Some(1);
            isl.islands[0].stagnation_replace_ratio = Some(0.5); // 50% of 12 = 6
            isl.islands[1].stagnation_generations = Some(0); // disabled on island 1
        }
        let res_stag = EvolutionEngine::run(&md_flat, &reg, &cfg_stag, |_| {}).unwrap();
        assert_eq!(res_stag.history[0].fresh_blood_injected, 0);
        // Gen 0 sets best (stag=0), Gen 1 stag=1 -> injects 6 on island 0 in Gen 2
        assert_eq!(res_stag.history[2].fresh_blood_injected, 6);
    }
}
