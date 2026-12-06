use crate::genome::ast::{
    BoolExpr, CmpOp, CrossDir, Operand, RiskParams, SeriesRef, StopSpec, StrategyGenome,
    TradeDirection,
};
use crate::genome::generator::{
    random_expr, random_leaf, random_params_for, random_risk, random_stop_loss,
    random_take_profit, GrammarConfig,
};
use crate::genome::mirror::sync_symmetric_genome;
use crate::genome::simplify::{simplify_expr, simplify_genome};
use crate::indicators::{IndicatorRegistry, SeriesDomain};
use rand::Rng;

fn collect_subtrees<'a>(expr: &'a BoolExpr, out: &mut Vec<&'a BoolExpr>) {
    out.push(expr);
    match expr {
        BoolExpr::And(a, b) | BoolExpr::Or(a, b) => {
            collect_subtrees(a, out);
            collect_subtrees(b, out);
        }
        BoolExpr::Not(a) => collect_subtrees(a, out),
        _ => {}
    }
}

fn replace_subtree_at(
    expr: &BoolExpr,
    target_idx: usize,
    replacement: &BoolExpr,
    cur: &mut usize,
) -> BoolExpr {
    if *cur == target_idx {
        *cur += 1;
        return replacement.clone();
    }
    *cur += 1;
    match expr {
        BoolExpr::And(a, b) => {
            let na = replace_subtree_at(a, target_idx, replacement, cur);
            let nb = replace_subtree_at(b, target_idx, replacement, cur);
            BoolExpr::And(Box::new(na), Box::new(nb))
        }
        BoolExpr::Or(a, b) => {
            let na = replace_subtree_at(a, target_idx, replacement, cur);
            let nb = replace_subtree_at(b, target_idx, replacement, cur);
            BoolExpr::Or(Box::new(na), Box::new(nb))
        }
        BoolExpr::Not(a) => {
            let na = replace_subtree_at(a, target_idx, replacement, cur);
            BoolExpr::Not(Box::new(na))
        }
        leaf => leaf.clone(),
    }
}

fn prune_to_depth<R: Rng + ?Sized>(
    expr: BoolExpr,
    max_depth: usize,
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> BoolExpr {
    if max_depth <= 1 {
        return match expr {
            BoolExpr::And(a, b) | BoolExpr::Or(a, b) => {
                let pick = if rng.gen_bool(0.5) { *a } else { *b };
                prune_to_depth(pick, 1, rng, registry, grammar)
            }
            BoolExpr::Not(a) => prune_to_depth(*a, 1, rng, registry, grammar),
            leaf => leaf,
        };
    }
    match expr {
        BoolExpr::And(a, b) => BoolExpr::And(
            Box::new(prune_to_depth(*a, max_depth - 1, rng, registry, grammar)),
            Box::new(prune_to_depth(*b, max_depth - 1, rng, registry, grammar)),
        ),
        BoolExpr::Or(a, b) => BoolExpr::Or(
            Box::new(prune_to_depth(*a, max_depth - 1, rng, registry, grammar)),
            Box::new(prune_to_depth(*b, max_depth - 1, rng, registry, grammar)),
        ),
        BoolExpr::Not(a) => BoolExpr::Not(Box::new(prune_to_depth(
            *a,
            max_depth - 1,
            rng,
            registry,
            grammar,
        ))),
        leaf => leaf,
    }
}

pub fn repair_expr<R: Rng + ?Sized>(
    expr: BoolExpr,
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> BoolExpr {
    let mut cur = simplify_expr(&expr);
    if cur.depth() > grammar.max_depth {
        cur = prune_to_depth(cur, grammar.max_depth, rng, registry, grammar);
        cur = simplify_expr(&cur);
    }
    let mut d = grammar.max_depth;
    while cur.node_count() > grammar.max_nodes && d > 1 {
        d -= 1;
        cur = prune_to_depth(cur, d, rng, registry, grammar);
        cur = simplify_expr(&cur);
    }
    if cur.node_count() > grammar.max_nodes {
        cur = random_leaf(rng, registry, grammar);
    }
    cur
}

pub fn crossover_expr<R: Rng + ?Sized>(
    a: &BoolExpr,
    b: &BoolExpr,
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> BoolExpr {
    let mut sub_a = Vec::new();
    let mut sub_b = Vec::new();
    collect_subtrees(a, &mut sub_a);
    collect_subtrees(b, &mut sub_b);
    let idx_a = rng.gen_range(0..sub_a.len());
    let idx_b = rng.gen_range(0..sub_b.len());
    let mut cur = 0;
    let raw = replace_subtree_at(a, idx_a, sub_b[idx_b], &mut cur);
    repair_expr(raw, rng, registry, grammar)
}

fn mutate_series_ref<R: Rng + ?Sized>(
    s: &SeriesRef,
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> SeriesRef {
    let mut out = s.clone();
    if let Some(plugin) = registry.get(&out.indicator) {
        let meta = plugin.metadata();
        if !meta.param_specs.is_empty() && rng.gen_bool(0.75) {
            out.params = random_params_for(rng, &meta);
        } else if grammar.max_shift > 0 {
            out.shift = rng.gen_range(0..=grammar.max_shift);
        }
    }
    out
}

fn point_mutate_node<R: Rng + ?Sized>(
    expr: &BoolExpr,
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> BoolExpr {
    match expr {
        BoolExpr::And(a, b) => BoolExpr::Or(a.clone(), b.clone()),
        BoolExpr::Or(a, b) => BoolExpr::And(a.clone(), b.clone()),
        BoolExpr::Not(a) => (**a).clone(),
        BoolExpr::Cmp { left, op, right } => {
            if registry.get(&left.indicator).map(|p| p.metadata().domain) == Some(SeriesDomain::Pattern) {
                let new_left = mutate_series_ref(left, rng, registry, grammar);
                return BoolExpr::Cmp {
                    left: new_left,
                    op: CmpOp::Gt,
                    right: Operand::Const(0.5),
                };
            }
            let new_op = if rng.gen_bool(0.4) {
                match op {
                    CmpOp::Gt => CmpOp::Lt,
                    CmpOp::Lt => CmpOp::Gt,
                }
            } else {
                *op
            };
            let new_left = if rng.gen_bool(0.5) {
                mutate_series_ref(left, rng, registry, grammar)
            } else {
                left.clone()
            };
            let new_right = match right {
                Operand::Series(rs) => {
                    if rng.gen_bool(0.5) {
                        Operand::Series(mutate_series_ref(rs, rng, registry, grammar))
                    } else {
                        Operand::Series(rs.clone())
                    }
                }
                Operand::Const(c) => {
                    let domain = registry.get(&new_left.indicator).map(|p| p.metadata().domain);
                    let nc = match domain {
                        Some(SeriesDomain::Oscillator100) => {
                            let delta = rng.gen_range(-15i32..=15i32) as f64;
                            (c + delta).clamp(5.0, 95.0)
                        }
                        Some(SeriesDomain::OscillatorCentered) => {
                            if new_left.indicator == "CCI" {
                                (c + rng.gen_range(-50.0..=50.0)).round()
                            } else if new_left.indicator == "WilliamsR" {
                                (c + rng.gen_range(-15.0..=15.0)).round().clamp(-95.0, -5.0)
                            } else if new_left.indicator == "ChaikinVolatility" {
                                (c + rng.gen_range(-10.0..=10.0)).round()
                            } else {
                                c + rng.gen_range(-1.0..=1.0)
                            }
                        }
                        _ => *c,
                    };
                    Operand::Const(nc)
                }
            };
            BoolExpr::Cmp {
                left: new_left,
                op: new_op,
                right: new_right,
            }
        }
        BoolExpr::Cross { left, dir, right } => {
            let new_dir = if rng.gen_bool(0.5) {
                match dir {
                    CrossDir::Above => CrossDir::Below,
                    CrossDir::Below => CrossDir::Above,
                }
            } else {
                *dir
            };
            let new_left = mutate_series_ref(left, rng, registry, grammar);
            BoolExpr::Cross {
                left: new_left,
                dir: new_dir,
                right: right.clone(),
            }
        }
        BoolExpr::Rising { series, bars } => {
            if rng.gen_bool(0.5) {
                BoolExpr::Falling {
                    series: series.clone(),
                    bars: *bars,
                }
            } else {
                BoolExpr::Rising {
                    series: mutate_series_ref(series, rng, registry, grammar),
                    bars: rng.gen_range(1..=3),
                }
            }
        }
        BoolExpr::Falling { series, bars } => {
            if rng.gen_bool(0.5) {
                BoolExpr::Rising {
                    series: series.clone(),
                    bars: *bars,
                }
            } else {
                BoolExpr::Falling {
                    series: mutate_series_ref(series, rng, registry, grammar),
                    bars: rng.gen_range(1..=3),
                }
            }
        }
    }
}

pub fn mutate_expr<R: Rng + ?Sized>(
    expr: &BoolExpr,
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> BoolExpr {
    let mut sub = Vec::new();
    collect_subtrees(expr, &mut sub);
    let idx = rng.gen_range(0..sub.len());
    let roll = rng.gen_range(0..10);

    let raw = if roll < 5 {
        let mutated = point_mutate_node(sub[idx], rng, registry, grammar);
        let mut cur = 0;
        replace_subtree_at(expr, idx, &mutated, &mut cur)
    } else if roll < 8 {
        let depth = rng.gen_range(1..=3.min(grammar.max_depth));
        let fresh = random_expr(rng, registry, grammar, depth, true);
        let mut cur = 0;
        replace_subtree_at(expr, idx, &fresh, &mut cur)
    } else {
        // Hoist/shrink: promote a random subtree to root
        sub[idx].clone()
    };
    repair_expr(raw, rng, registry, grammar)
}

fn mutate_risk<R: Rng + ?Sized>(
    risk: &RiskParams,
    rng: &mut R,
    grammar: &GrammarConfig,
) -> RiskParams {
    let mut out = risk.clone();
    match rng.gen_range(0..6) {
        0 => out.stop_loss = random_stop_loss(rng, grammar),
        1 => out.take_profit = random_take_profit(rng, grammar),
        2 => {
            if grammar.allow_trailing {
                out.trailing_stop = if rng.gen_bool(0.5) {
                    let (lo, hi) = grammar.sl_ticks_range;
                    StopSpec::Ticks(rng.gen_range(lo..=hi.max(lo)))
                } else {
                    StopSpec::None
                };
            }
        }
        3 => {
            if grammar.allow_breakeven {
                out.breakeven_trigger = if rng.gen_bool(0.5) {
                    let (lo, hi) = grammar.sl_ticks_range;
                    StopSpec::Ticks(rng.gen_range((lo / 2).max(4)..=hi.max(4)))
                } else {
                    StopSpec::None
                };
            }
        }
        4 => {
            if let Some((lo, hi)) = grammar.max_bars_range {
                let must_have = grammar.allow_pure_time_exit
                    && matches!(out.stop_loss, StopSpec::None)
                    && matches!(out.take_profit, StopSpec::None);
                out.max_bars_in_trade = if must_have || rng.gen_bool(0.8) {
                    Some(rng.gen_range(lo..=hi.max(lo)))
                } else {
                    None
                };
            }
        }
        _ => {
            out = random_risk(rng, grammar);
        }
    }
    out
}

pub fn crossover_genome<R: Rng + ?Sized>(
    p1: &StrategyGenome,
    p2: &StrategyGenome,
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> StrategyGenome {
    let cross_opt = |a: &Option<BoolExpr>, b: &Option<BoolExpr>, r: &mut R| match (a, b) {
        (Some(ea), Some(eb)) => Some(crossover_expr(ea, eb, r, registry, grammar)),
        (Some(ea), None) => Some(ea.clone()),
        (None, Some(eb)) => Some(eb.clone()),
        (None, None) => None,
    };

    let risk = RiskParams {
        stop_loss: if rng.gen_bool(0.5) { p1.risk.stop_loss.clone() } else { p2.risk.stop_loss.clone() },
        take_profit: if rng.gen_bool(0.5) { p1.risk.take_profit.clone() } else { p2.risk.take_profit.clone() },
        trailing_stop: if rng.gen_bool(0.5) { p1.risk.trailing_stop.clone() } else { p2.risk.trailing_stop.clone() },
        breakeven_trigger: if rng.gen_bool(0.5) { p1.risk.breakeven_trigger.clone() } else { p2.risk.breakeven_trigger.clone() },
        max_bars_in_trade: if rng.gen_bool(0.5) { p1.risk.max_bars_in_trade } else { p2.risk.max_bars_in_trade },
    };

    let mut child = StrategyGenome {
        schema_version: p1.schema_version.clone(),
        direction: grammar.direction,
        entry_long: cross_opt(&p1.entry_long, &p2.entry_long, rng),
        entry_short: cross_opt(&p1.entry_short, &p2.entry_short, rng),
        exit_long: if grammar.allow_exit_rules {
            cross_opt(&p1.exit_long, &p2.exit_long, rng)
        } else {
            None
        },
        exit_short: if grammar.allow_exit_rules {
            cross_opt(&p1.exit_short, &p2.exit_short, rng)
        } else {
            None
        },
        risk,
        session: p1.session.clone(),
    };
    simplify_genome(&mut child);
    enforce_direction_rules(&mut child, rng, registry, grammar);
    child
}

pub fn mutate_genome<R: Rng + ?Sized>(
    g: &StrategyGenome,
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> StrategyGenome {
    let mut out = g.clone();
    let choice = rng.gen_range(0..10);
    if choice < 4 || (grammar.direction == TradeDirection::LongShortSymmetric && choice < 8) {
        if let Some(el) = &out.entry_long {
            out.entry_long = Some(mutate_expr(el, rng, registry, grammar));
        }
    } else if choice < 8 {
        if let Some(es) = &out.entry_short {
            out.entry_short = Some(mutate_expr(es, rng, registry, grammar));
        } else if let Some(el) = &out.entry_long {
            out.entry_long = Some(mutate_expr(el, rng, registry, grammar));
        }
    } else if choice == 8 && grammar.allow_exit_rules {
        if let Some(xl) = &out.exit_long {
            out.exit_long = Some(mutate_expr(xl, rng, registry, grammar));
        }
        if grammar.direction != TradeDirection::LongShortSymmetric {
            if let Some(xs) = &out.exit_short {
                out.exit_short = Some(mutate_expr(xs, rng, registry, grammar));
            }
        }
    } else {
        out.risk = mutate_risk(&out.risk, rng, grammar);
    }
    simplify_genome(&mut out);
    enforce_direction_rules(&mut out, rng, registry, grammar);
    out
}

fn enforce_direction_rules<R: Rng + ?Sized>(
    g: &mut StrategyGenome,
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) {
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
            sync_symmetric_genome(g, registry);
        }
    }
}
