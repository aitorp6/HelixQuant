use crate::backtest::engine::{run_backtest, BacktestConfig};
use crate::backtest::metrics::BacktestMetrics;
use crate::data::MarketData;
use crate::error::Result;
use crate::evolution::fitness::{objective_vector, score_scalar, EvolutionMode, FitnessConfig};
use crate::evolution::nsga2::assign_ranks_and_crowding;
use crate::evolution::operators::{crossover_genome, mutate_genome};
use crate::genome::ast::StrategyGenome;
use crate::genome::generator::{random_genome, GrammarConfig};
use crate::genome::simplify::simplify_genome;
use crate::indicators::{IndicatorCache, IndicatorRegistry};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolutionConfig {
    #[serde(default = "default_pop")]
    pub population_size: usize,
    #[serde(default = "default_gens")]
    pub generations: usize,
    #[serde(default = "default_cx")]
    pub crossover_prob: f64,
    #[serde(default = "default_mut")]
    pub mutation_prob: f64,
    #[serde(default = "default_tourn")]
    pub tournament_size: usize,
    #[serde(default = "default_elite")]
    pub elite_count: usize,
    #[serde(default = "default_hof")]
    pub hall_of_fame_size: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub grammar: GrammarConfig,
    #[serde(default)]
    pub fitness: FitnessConfig,
    #[serde(default)]
    pub backtest: BacktestConfig,
    #[serde(default)]
    pub islands: Option<crate::evolution::islands::IslandsConfig>,
    #[serde(default)]
    pub fresh_blood_interval: usize,
    #[serde(default = "default_fb_ratio")]
    pub fresh_blood_ratio: f64,
    #[serde(default)]
    pub stagnation_generations: usize,
    #[serde(default = "default_stag_ratio")]
    pub stagnation_replace_ratio: f64,
    #[serde(default = "default_init_pop_mult")]
    pub initial_population_multiplier: f64,
}

fn default_pop() -> usize { 80 }
fn default_gens() -> usize { 20 }
fn default_cx() -> f64 { 0.75 }
fn default_mut() -> f64 { 0.30 }
fn default_tourn() -> usize { 3 }
fn default_elite() -> usize { 4 }
fn default_hof() -> usize { 10 }
fn default_seed() -> u64 { 42 }
fn default_fb_ratio() -> f64 { 0.15 }
fn default_stag_ratio() -> f64 { 0.50 }
fn default_init_pop_mult() -> f64 { 1.0 }

impl Default for EvolutionConfig {
    fn default() -> Self {
        Self {
            population_size: default_pop(),
            generations: default_gens(),
            crossover_prob: default_cx(),
            mutation_prob: default_mut(),
            tournament_size: default_tourn(),
            elite_count: default_elite(),
            hall_of_fame_size: default_hof(),
            seed: default_seed(),
            grammar: GrammarConfig::default(),
            fitness: FitnessConfig::default(),
            backtest: BacktestConfig::default(),
            islands: None,
            fresh_blood_interval: 0,
            fresh_blood_ratio: default_fb_ratio(),
            stagnation_generations: 0,
            stagnation_replace_ratio: default_stag_ratio(),
            initial_population_multiplier: default_init_pop_mult(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationStats {
    pub generation: usize,
    pub best_fitness: f64,
    pub avg_fitness: f64,
    pub median_fitness: f64,
    pub best_net_profit: f64,
    pub best_sharpe: f64,
    pub best_max_dd_pct: f64,
    pub best_trades: usize,
    pub avg_nodes: f64,
    pub pareto_front_size: usize,
    #[serde(default)]
    pub fresh_blood_injected: usize,
    #[serde(default)]
    pub island_stats: Vec<crate::evolution::islands::IslandGenStats>,
    #[serde(default)]
    pub best_metrics: BacktestMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluatedGenome {
    pub genome: StrategyGenome,
    pub fitness: f64,
    pub objectives: Vec<f64>,
    pub rank: usize,
    pub crowding_distance: f64,
    pub metrics: BacktestMetrics,
    pub structural_hash: u64,
    #[serde(default)]
    pub island_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolutionResult {
    pub history: Vec<GenerationStats>,
    pub hall_of_fame: Vec<EvaluatedGenome>,
    pub pareto_front: Vec<EvaluatedGenome>,
    pub total_evaluations: usize,
}

#[inline]
pub(crate) fn individual_seed(global_seed: u64, generation: usize, idx: usize) -> u64 {
    let x = global_seed
        .wrapping_add((generation as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add((idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x ^ (x >> 30)
}

pub(crate) fn evaluate_population(
    genomes: Vec<StrategyGenome>,
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
    config: &EvolutionConfig,
) -> Result<Vec<EvaluatedGenome>> {
    let mut fast_bt = config.backtest.clone();
    fast_bt.record_trades = false;
    fast_bt.record_equity = false;

    let results: Vec<Result<EvaluatedGenome>> = genomes
        .into_par_iter()
        .map(|mut g| {
            simplify_genome(&mut g);
            let res = run_backtest(data, cache, registry, &g, &fast_bt)?;
            let nodes = g.total_nodes();
            let fitness = score_scalar(&res.metrics, nodes, &config.fitness);
            let objectives = objective_vector(&res.metrics, nodes, &config.fitness);
            let structural_hash = g.structural_hash();
            Ok(EvaluatedGenome {
                genome: g,
                fitness,
                objectives,
                rank: 0,
                crowding_distance: 0.0,
                metrics: res.metrics,
                structural_hash,
                island_name: None,
            })
        })
        .collect();

    let mut evaluated = Vec::with_capacity(results.len());
    for item in results {
        evaluated.push(item?);
    }

    if config.fitness.mode == EvolutionMode::Nsga2 && !evaluated.is_empty() {
        let objs: Vec<Vec<f64>> = evaluated.iter().map(|e| e.objectives.clone()).collect();
        let (_fronts, ranks, crowding) = assign_ranks_and_crowding(&objs);
        for (idx, ev) in evaluated.iter_mut().enumerate() {
            ev.rank = ranks[idx];
            ev.crowding_distance = crowding[idx];
        }
    }

    Ok(evaluated)
}

pub(crate) fn tournament_select<'a, R: Rng + ?Sized>(
    pop: &'a [EvaluatedGenome],
    k: usize,
    mode: EvolutionMode,
    rng: &mut R,
) -> &'a EvaluatedGenome {
    let mut best_idx = rng.gen_range(0..pop.len());
    for _ in 1..k.max(1) {
        let cand_idx = rng.gen_range(0..pop.len());
        let better = match mode {
            EvolutionMode::Scalar => pop[cand_idx].fitness > pop[best_idx].fitness,
            EvolutionMode::Nsga2 => {
                let c = &pop[cand_idx];
                let b = &pop[best_idx];
                c.rank < b.rank || (c.rank == b.rank && c.crowding_distance > b.crowding_distance)
            }
        };
        if better {
            best_idx = cand_idx;
        }
    }
    &pop[best_idx]
}

pub(crate) fn step_generation(
    pop: Vec<EvaluatedGenome>,
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
    config: &EvolutionConfig,
    next_gen_idx: usize,
) -> Result<(Vec<EvaluatedGenome>, usize)> {
    let pop_size = config.population_size.max(4);
    if config.fitness.mode == EvolutionMode::Nsga2 {
        let offspring_genomes: Vec<StrategyGenome> = (0..pop_size)
            .into_par_iter()
            .map(|idx| {
                let mut rng =
                    ChaCha8Rng::seed_from_u64(individual_seed(config.seed, next_gen_idx, idx));
                let p1 = tournament_select(&pop, config.tournament_size, EvolutionMode::Nsga2, &mut rng);
                let mut child = if rng.gen_bool(config.crossover_prob) {
                    let p2 = tournament_select(&pop, config.tournament_size, EvolutionMode::Nsga2, &mut rng);
                    crossover_genome(&p1.genome, &p2.genome, &mut rng, registry, &config.grammar)
                } else {
                    p1.genome.clone()
                };
                if rng.gen_bool(config.mutation_prob) {
                    child = mutate_genome(&child, &mut rng, registry, &config.grammar);
                }
                child
            })
            .collect();

        let offspring = evaluate_population(offspring_genomes, data, cache, registry, config)?;
        let evals = offspring.len();

        let mut combined = pop;
        combined.extend(offspring);
        let objs: Vec<Vec<f64>> = combined.iter().map(|e| e.objectives.clone()).collect();
        let (_fronts, ranks, crowding) = assign_ranks_and_crowding(&objs);
        for (i, ev) in combined.iter_mut().enumerate() {
            ev.rank = ranks[i];
            ev.crowding_distance = crowding[i];
        }
        combined.sort_by(|a, b| {
            a.rank.cmp(&b.rank).then_with(|| {
                b.crowding_distance
                    .partial_cmp(&a.crowding_distance)
                    .unwrap_or(Ordering::Equal)
            })
        });

        let mut next_pop = Vec::with_capacity(pop_size);
        let mut seen = FxHashSet::default();
        let mut duplicates = Vec::new();
        for ev in combined {
            if seen.insert(ev.structural_hash) {
                next_pop.push(ev);
                if next_pop.len() == pop_size {
                    break;
                }
            } else {
                duplicates.push(ev);
            }
        }
        for ev in duplicates {
            if next_pop.len() >= pop_size {
                break;
            }
            next_pop.push(ev);
        }
        Ok((next_pop, evals))
    } else {
        let mut sorted_idx: Vec<usize> = (0..pop.len()).collect();
        sorted_idx.sort_by(|&a, &b| {
            pop[b]
                .fitness
                .partial_cmp(&pop[a].fitness)
                .unwrap_or(Ordering::Equal)
        });
        let mut elites = Vec::new();
        let mut elite_hashes = FxHashSet::default();
        for idx in sorted_idx {
            if elite_hashes.insert(pop[idx].structural_hash) {
                elites.push(pop[idx].clone());
                if elites.len() >= config.elite_count.min(pop_size / 2) {
                    break;
                }
            }
        }

        let needed = pop_size.saturating_sub(elites.len());
        let offspring_genomes: Vec<StrategyGenome> = (0..needed)
            .into_par_iter()
            .map(|idx| {
                let mut rng =
                    ChaCha8Rng::seed_from_u64(individual_seed(config.seed, next_gen_idx, idx));
                let p1 = tournament_select(&pop, config.tournament_size, EvolutionMode::Scalar, &mut rng);
                let mut child = if rng.gen_bool(config.crossover_prob) {
                    let p2 = tournament_select(&pop, config.tournament_size, EvolutionMode::Scalar, &mut rng);
                    crossover_genome(&p1.genome, &p2.genome, &mut rng, registry, &config.grammar)
                } else {
                    p1.genome.clone()
                };
                if rng.gen_bool(config.mutation_prob) {
                    child = mutate_genome(&child, &mut rng, registry, &config.grammar);
                }
                child
            })
            .collect();

        let mut next_pop = elites;
        let offspring = evaluate_population(offspring_genomes, data, cache, registry, config)?;
        let evals = offspring.len();
        next_pop.extend(offspring);
        Ok((next_pop, evals))
    }
}

pub(crate) fn inject_fresh_blood(
    pop: &mut [EvaluatedGenome],
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
    config: &EvolutionConfig,
    gen_idx: usize,
    ratio: f64,
    island_name: Option<&str>,
) -> Result<(usize, usize)> {
    if pop.is_empty() || ratio <= 0.0 {
        return Ok((0, 0));
    }
    let protected = config.elite_count.max(1).min(pop.len());
    let max_replaceable = pop.len().saturating_sub(protected);
    let count = ((pop.len() as f64) * ratio.clamp(0.0, 0.9)).round() as usize;
    let count = count.min(max_replaceable);
    if count == 0 {
        return Ok((0, 0));
    }

    let fresh_genomes: Vec<StrategyGenome> = (0..count)
        .into_par_iter()
        .map(|idx| {
            let mut rng = ChaCha8Rng::seed_from_u64(individual_seed(
                config.seed ^ 0xFB10_0D5E_ED12_3456,
                gen_idx,
                idx,
            ));
            let mut g = random_genome(&mut rng, registry, &config.grammar);
            simplify_genome(&mut g);
            g
        })
        .collect();

    let mut fresh = evaluate_population(fresh_genomes, data, cache, registry, config)?;
    let evals = fresh.len();
    if let Some(name) = island_name {
        for ev in &mut fresh {
            ev.island_name = Some(name.to_string());
        }
    }

    let mut worst_order: Vec<usize> = (0..pop.len()).collect();
    worst_order.sort_by(|&a, &b| match config.fitness.mode {
        EvolutionMode::Scalar => pop[a]
            .fitness
            .partial_cmp(&pop[b].fitness)
            .unwrap_or(Ordering::Equal),
        EvolutionMode::Nsga2 => pop[b].rank.cmp(&pop[a].rank).then_with(|| {
            pop[a]
                .crowding_distance
                .partial_cmp(&pop[b].crowding_distance)
                .unwrap_or(Ordering::Equal)
        }),
    });

    for (slot_idx, item) in fresh.into_iter().enumerate() {
        let target = worst_order[slot_idx];
        pop[target] = item;
    }

    if config.fitness.mode == EvolutionMode::Nsga2 {
        let objs: Vec<Vec<f64>> = pop.iter().map(|e| e.objectives.clone()).collect();
        let (_fronts, ranks, crowding) = assign_ranks_and_crowding(&objs);
        for (idx, ev) in pop.iter_mut().enumerate() {
            ev.rank = ranks[idx];
            ev.crowding_distance = crowding[idx];
        }
    }

    Ok((count, evals))
}

pub(crate) fn initialize_gen0(
    data: &MarketData,
    cache: &IndicatorCache,
    registry: &IndicatorRegistry,
    config: &EvolutionConfig,
    island_name: Option<&str>,
) -> Result<(Vec<EvaluatedGenome>, usize)> {
    let pop_size = config.population_size.max(4);
    let mult = if config.initial_population_multiplier.is_finite() {
        config.initial_population_multiplier.max(1.0)
    } else {
        1.0
    };
    let init_size = ((pop_size as f64) * mult).round().max(pop_size as f64) as usize;

    let init_genomes: Vec<StrategyGenome> = (0..init_size)
        .into_par_iter()
        .map(|idx| {
            let mut rng = ChaCha8Rng::seed_from_u64(individual_seed(config.seed, 0, idx));
            let mut g = random_genome(&mut rng, registry, &config.grammar);
            simplify_genome(&mut g);
            g
        })
        .collect();

    let mut evaluated = evaluate_population(init_genomes, data, cache, registry, config)?;
    if let Some(name) = island_name {
        for ev in &mut evaluated {
            ev.island_name = Some(name.to_string());
        }
    }
    let evals = evaluated.len();

    if evaluated.len() <= pop_size {
        return Ok((evaluated, evals));
    }

    let mut order: Vec<usize> = (0..evaluated.len()).collect();
    order.sort_by(|&a, &b| match config.fitness.mode {
        EvolutionMode::Scalar => evaluated[b]
            .fitness
            .partial_cmp(&evaluated[a].fitness)
            .unwrap_or(Ordering::Equal),
        EvolutionMode::Nsga2 => evaluated[a]
            .rank
            .cmp(&evaluated[b].rank)
            .then_with(|| {
                evaluated[b]
                    .crowding_distance
                    .partial_cmp(&evaluated[a].crowding_distance)
                    .unwrap_or(Ordering::Equal)
            }),
    });

    let mut selected = Vec::with_capacity(pop_size);
    let mut picked = vec![false; evaluated.len()];
    let mut seen_hashes = FxHashSet::default();

    for &idx in &order {
        if seen_hashes.insert(evaluated[idx].structural_hash) {
            selected.push(evaluated[idx].clone());
            picked[idx] = true;
            if selected.len() >= pop_size {
                break;
            }
        }
    }
    if selected.len() < pop_size {
        for &idx in &order {
            if !picked[idx] {
                selected.push(evaluated[idx].clone());
                if selected.len() >= pop_size {
                    break;
                }
            }
        }
    }

    Ok((selected, evals))
}

#[inline]
fn behavior_key(m: &BacktestMetrics) -> (usize, i64, i64, i64) {
    (
        m.total_trades,
        (m.net_profit * 100.0).round() as i64,
        (m.gross_profit * 100.0).round() as i64,
        (m.max_drawdown_usd * 100.0).round() as i64,
    )
}

pub(crate) fn merge_into_hof(
    hof: &mut Vec<EvaluatedGenome>,
    candidates: &[EvaluatedGenome],
    max_size: usize,
    normalize_fitness: Option<&FitnessConfig>,
) {
    let mut rule_pos: FxHashMap<u64, usize> = FxHashMap::default();
    let mut behav_pos: FxHashMap<(usize, i64, i64, i64), usize> = FxHashMap::default();
    for (idx, e) in hof.iter().enumerate() {
        rule_pos.insert(e.genome.rule_hash(), idx);
        behav_pos.insert(behavior_key(&e.metrics), idx);
    }
    for ev in candidates {
        let rhash = ev.genome.rule_hash();
        let mut item = ev.clone();
        if let Some(fcfg) = normalize_fitness {
            let nodes = item.genome.total_nodes();
            item.fitness = score_scalar(&item.metrics, nodes, fcfg);
            item.objectives = objective_vector(&item.metrics, nodes, fcfg);
        }
        let bkey = behavior_key(&item.metrics);
        if let Some(&pos) = rule_pos.get(&rhash).or_else(|| behav_pos.get(&bkey)) {
            if item.fitness > hof[pos].fitness {
                hof[pos] = item;
                rule_pos.insert(rhash, pos);
                behav_pos.insert(bkey, pos);
            }
        } else {
            let pos = hof.len();
            rule_pos.insert(rhash, pos);
            behav_pos.insert(bkey, pos);
            hof.push(item);
        }
    }
    hof.sort_by(|a, b| b.fitness.partial_cmp(&a.fitness).unwrap_or(Ordering::Equal));
    hof.truncate(max_size.max(1));
}

pub struct EvolutionEngine;

impl EvolutionEngine {
    pub fn run<F>(
        data: &MarketData,
        registry: &IndicatorRegistry,
        config: &EvolutionConfig,
        mut on_generation: F,
    ) -> Result<EvolutionResult>
    where
        F: FnMut(&GenerationStats),
    {
        if let Some(ic) = &config.islands {
            if ic.enabled && !ic.islands.is_empty() {
                return crate::evolution::islands::run_islands(data, registry, config, on_generation);
            }
        }

        let cache = IndicatorCache::new();
        let _ = cache.prewarm_defaults(data, registry);

        let _pop_size = config.population_size.max(4);
        let gens = config.generations.max(1);
        let mut total_evals = 0usize;

        // Generation 0: Ramped Half-and-Half initialization (with optional oversampling & filtering)
        let (mut pop, init_evals) = initialize_gen0(data, &cache, registry, config, None)?;
        total_evals += init_evals;

        let mut hof: Vec<EvaluatedGenome> = Vec::new();
        let mut history = Vec::with_capacity(gens);
        let mut best_seen = f64::NEG_INFINITY;
        let mut stagnant_gens = 0usize;
        let mut pending_fb = 0usize;

        let update_hof = |hof: &mut Vec<EvaluatedGenome>, pop: &[EvaluatedGenome]| {
            merge_into_hof(hof, pop, config.hall_of_fame_size, None);
        };

        for gen_idx in 0..gens {
            update_hof(&mut hof, &pop);

            // Stats for current generation
            let mut fitnesses: Vec<f64> = pop.iter().map(|e| e.fitness).collect();
            fitnesses.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            let avg_fit = fitnesses.iter().sum::<f64>() / fitnesses.len() as f64;
            let med_fit = fitnesses[fitnesses.len() / 2];
            let avg_nodes = pop.iter().map(|e| e.genome.total_nodes() as f64).sum::<f64>()
                / pop.len() as f64;

            let best = pop
                .iter()
                .max_by(|a, b| a.fitness.partial_cmp(&b.fitness).unwrap_or(Ordering::Equal))
                .unwrap();

            if best.fitness > best_seen + 1e-9 {
                best_seen = best.fitness;
                stagnant_gens = 0;
            } else {
                stagnant_gens += 1;
            }

            let pareto_size = if config.fitness.mode == EvolutionMode::Nsga2 {
                pop.iter().filter(|e| e.rank == 0).count()
            } else {
                1
            };

            let stats = GenerationStats {
                generation: gen_idx,
                best_fitness: best.fitness,
                avg_fitness: avg_fit,
                median_fitness: med_fit,
                best_net_profit: best.metrics.net_profit,
                best_sharpe: best.metrics.sharpe,
                best_max_dd_pct: best.metrics.max_drawdown_pct,
                best_trades: best.metrics.total_trades,
                avg_nodes,
                pareto_front_size: pareto_size,
                fresh_blood_injected: pending_fb,
                island_stats: Vec::new(),
                best_metrics: best.metrics.clone(),
            };
            pending_fb = 0;
            on_generation(&stats);
            history.push(stats);

            if gen_idx + 1 == gens {
                break;
            }

            let next_gen = gen_idx + 1;
            let (mut next_pop, evals) =
                step_generation(pop, data, &cache, registry, config, next_gen)?;
            total_evals += evals;

            if config.stagnation_generations > 0 && stagnant_gens >= config.stagnation_generations {
                let (inj, fb_evals) = inject_fresh_blood(
                    &mut next_pop,
                    data,
                    &cache,
                    registry,
                    config,
                    next_gen,
                    config.stagnation_replace_ratio,
                    None,
                )?;
                stagnant_gens = 0;
                pending_fb = inj;
                total_evals += fb_evals;
            } else if config.fresh_blood_interval > 0 && next_gen % config.fresh_blood_interval == 0 {
                let (inj, fb_evals) = inject_fresh_blood(
                    &mut next_pop,
                    data,
                    &cache,
                    registry,
                    config,
                    next_gen,
                    config.fresh_blood_ratio,
                    None,
                )?;
                pending_fb = inj;
                total_evals += fb_evals;
            }

            pop = next_pop;
        }

        let pareto_front: Vec<EvaluatedGenome> = if config.fitness.mode == EvolutionMode::Nsga2 {
            let mut front: Vec<EvaluatedGenome> = pop.into_iter().filter(|e| e.rank == 0).collect();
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
}
