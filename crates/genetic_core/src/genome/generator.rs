use crate::genome::ast::{
    BoolExpr, CmpOp, CrossDir, Operand, RiskParams, SeriesRef, SessionFilter, StopSpec,
    StrategyGenome, TradeDirection, CURRENT_SCHEMA_VERSION,
};
use crate::genome::mirror::sync_symmetric_genome;
use crate::indicators::{IndicatorMetadata, IndicatorRegistry, SeriesDomain};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrammarConfig {
    #[serde(default = "default_max_depth")]
    pub max_depth: usize,
    #[serde(default = "default_max_nodes")]
    pub max_nodes: usize,
    #[serde(default = "default_max_shift")]
    pub max_shift: u8,
    #[serde(default)]
    pub allow_exit_rules: bool,
    #[serde(default)]
    pub direction: TradeDirection,
    #[serde(default)]
    pub entry_start_min: u16,
    #[serde(default = "default_entry_end")]
    pub entry_end_min: u16,
    #[serde(default)]
    pub eod_flat_min: Option<u16>,
    #[serde(default = "default_days_mask")]
    pub allowed_days_mask: u8,
    #[serde(default = "default_sl_range")]
    pub sl_ticks_range: (u32, u32),
    #[serde(default = "default_tp_range")]
    pub tp_ticks_range: (u32, u32),
    #[serde(default = "default_true")]
    pub allow_tick_stops: bool,
    #[serde(default = "default_true")]
    pub allow_atr_stops: bool,
    #[serde(default = "default_true")]
    pub allow_trailing: bool,
    #[serde(default = "default_true")]
    pub allow_breakeven: bool,
    #[serde(default)]
    pub max_bars_range: Option<(u32, u32)>,
    #[serde(default)]
    pub allow_pure_time_exit: bool,
    #[serde(default)]
    pub entry_windows: Vec<(u16, u16)>,
    #[serde(default)]
    pub enabled_indicators: Vec<String>,
}

fn default_max_depth() -> usize { 4 }
fn default_max_nodes() -> usize { 15 }
fn default_max_shift() -> u8 { 3 }
fn default_entry_end() -> u16 { 1439 }
fn default_days_mask() -> u8 { 0b0111_1111 }
fn default_sl_range() -> (u32, u32) { (8, 80) }
fn default_tp_range() -> (u32, u32) { (12, 160) }
fn default_true() -> bool { true }

impl Default for GrammarConfig {
    fn default() -> Self {
        Self {
            max_depth: 4,
            max_nodes: 15,
            max_shift: 3,
            allow_exit_rules: false,
            direction: TradeDirection::LongShort,
            entry_start_min: 0,
            entry_end_min: 1439,
            eod_flat_min: None,
            allowed_days_mask: 0b0111_1111,
            sl_ticks_range: (8, 80),
            tp_ticks_range: (12, 160),
            allow_tick_stops: true,
            allow_atr_stops: true,
            allow_trailing: true,
            allow_breakeven: true,
            max_bars_range: None,
            allow_pure_time_exit: false,
            entry_windows: Vec::new(),
            enabled_indicators: Vec::new(),
        }
    }
}

fn active_indicators(registry: &IndicatorRegistry, grammar: &GrammarConfig) -> Vec<IndicatorMetadata> {
    let all = registry.list_metadata();
    if grammar.enabled_indicators.is_empty() {
        all
    } else {
        all.into_iter()
            .filter(|m| grammar.enabled_indicators.iter().any(|e| e == &m.name))
            .collect()
    }
}

pub fn random_params_for<R: Rng + ?Sized>(rng: &mut R, meta: &IndicatorMetadata) -> Vec<f64> {
    if meta.param_specs.is_empty() {
        return Vec::new();
    }
    if rng.gen_bool(0.55) && !meta.default_param_sets.is_empty() {
        let idx = rng.gen_range(0..meta.default_param_sets.len());
        return meta.default_param_sets[idx].clone();
    }
    let mut params: Vec<f64> = meta
        .param_specs
        .iter()
        .map(|spec| {
            if spec.is_int {
                let lo = spec.min.ceil() as i64;
                let hi = spec.max.floor() as i64;
                rng.gen_range(lo..=hi.max(lo)) as f64
            } else {
                let raw = rng.gen_range(spec.min..=spec.max);
                if spec.max <= 0.2 {
                    (raw * 100.0).round() / 100.0
                } else {
                    (raw * 10.0).round() / 10.0
                }
            }
        })
        .collect();
    // Ensure MACD / PPO fast < slow invariant
    if (meta.name.starts_with("MACD") || meta.name == "PPO") && params.len() >= 2 && params[0] >= params[1] {
        params[0] = (params[1] - 4.0).max(2.0);
    }
    params
}

pub fn random_series_ref<R: Rng + ?Sized>(
    rng: &mut R,
    meta: &IndicatorMetadata,
    max_shift: u8,
) -> SeriesRef {
    let shift = if max_shift > 0 && rng.gen_bool(0.25) {
        rng.gen_range(1..=max_shift)
    } else {
        0
    };
    SeriesRef {
        indicator: meta.name.clone(),
        params: random_params_for(rng, meta),
        shift,
    }
}

pub fn random_leaf<R: Rng + ?Sized>(
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> BoolExpr {
    let pool = active_indicators(registry, grammar);
    let left_meta = &pool[rng.gen_range(0..pool.len())];
    let left = random_series_ref(rng, left_meta, grammar.max_shift);

    if left_meta.domain == SeriesDomain::Pattern {
        return BoolExpr::Cmp {
            left,
            op: CmpOp::Gt,
            right: Operand::Const(0.5),
        };
    }

    let same_domain: Vec<&IndicatorMetadata> = pool
        .iter()
        .filter(|m| {
            if m.domain != left_meta.domain {
                return false;
            }
            if left_meta.name == "RelativeVolume" {
                return m.name == "RelativeVolume";
            }
            if m.name == "RelativeVolume" {
                return false;
            }
            if left_meta.name == "ATRPct" {
                return m.name == "ATRPct";
            }
            if m.name == "ATRPct" {
                return false;
            }
            true
        })
        .collect();

    let kind = rng.gen_range(0..10);
    if kind < 2 {
        let bars = rng.gen_range(1..=3);
        if rng.gen_bool(0.5) {
            return BoolExpr::Rising { series: left, bars };
        } else {
            return BoolExpr::Falling { series: left, bars };
        }
    }

    let can_const = matches!(
        left_meta.domain,
        SeriesDomain::Oscillator100 | SeriesDomain::OscillatorCentered
    ) || matches!(left_meta.name.as_str(), "RelativeVolume" | "ATRPct");

    let right = if can_const && (same_domain.len() <= 1 || rng.gen_bool(0.65)) {
        let c = match left_meta.domain {
            SeriesDomain::Oscillator100 => (rng.gen_range(10..=90) / 5 * 5) as f64,
            SeriesDomain::OscillatorCentered => {
                if left_meta.name == "CCI" {
                    [-150.0, -100.0, 0.0, 100.0, 150.0][rng.gen_range(0..5)]
                } else if left_meta.name == "ROC" {
                    [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0][rng.gen_range(0..7)]
                } else if left_meta.name == "ZScoreClose" {
                    [-2.5, -2.0, -1.5, -1.0, 0.0, 1.0, 1.5, 2.0, 2.5][rng.gen_range(0..9)]
                } else if left_meta.name == "PPO" {
                    [-1.0, -0.5, 0.0, 0.5, 1.0][rng.gen_range(0..5)]
                } else if left_meta.name == "WilliamsR" {
                    [-80.0, -70.0, -50.0, -30.0, -20.0][rng.gen_range(0..5)]
                } else if left_meta.name == "ChaikinVolatility" {
                    [-20.0, -10.0, 0.0, 10.0, 20.0][rng.gen_range(0..5)]
                } else {
                    0.0
                }
            }
            _ => {
                if left_meta.name == "RelativeVolume" {
                    [0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5][rng.gen_range(0..7)]
                } else if left_meta.name == "ATRPct" {
                    [0.25, 0.5, 1.0, 1.5, 2.0, 3.0][rng.gen_range(0..6)]
                } else {
                    0.0
                }
            }
        };
        Operand::Const(c)
    } else {
        // Pick a second series from same domain (avoid identical series+params+shift if possible)
        let mut right_meta = same_domain[rng.gen_range(0..same_domain.len())];
        let mut right_s = random_series_ref(rng, right_meta, grammar.max_shift);
        if right_s.canonical_eq(&left) && same_domain.len() > 1 {
            for _ in 0..4 {
                right_meta = same_domain[rng.gen_range(0..same_domain.len())];
                right_s = random_series_ref(rng, right_meta, grammar.max_shift);
                if !right_s.canonical_eq(&left) {
                    break;
                }
            }
        }
        Operand::Series(right_s)
    };

    if kind < 5 {
        let dir = if rng.gen_bool(0.5) { CrossDir::Above } else { CrossDir::Below };
        BoolExpr::Cross { left, dir, right }
    } else {
        let op = if rng.gen_bool(0.5) { CmpOp::Gt } else { CmpOp::Lt };
        BoolExpr::Cmp { left, op, right }
    }
}

pub fn random_expr<R: Rng + ?Sized>(
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
    depth: usize,
    grow: bool,
) -> BoolExpr {
    if depth <= 1 || (grow && rng.gen_bool(0.35)) {
        return random_leaf(rng, registry, grammar);
    }
    match rng.gen_range(0..10) {
        0..=4 => BoolExpr::And(
            Box::new(random_expr(rng, registry, grammar, depth - 1, grow)),
            Box::new(random_expr(rng, registry, grammar, depth - 1, grow)),
        ),
        5..=7 => BoolExpr::Or(
            Box::new(random_expr(rng, registry, grammar, depth - 1, grow)),
            Box::new(random_expr(rng, registry, grammar, depth - 1, grow)),
        ),
        _ => BoolExpr::Not(Box::new(random_expr(rng, registry, grammar, depth - 1, grow))),
    }
}

pub fn random_stop_loss<R: Rng + ?Sized>(rng: &mut R, grammar: &GrammarConfig) -> StopSpec {
    if grammar.allow_pure_time_exit && grammar.max_bars_range.is_some() && rng.gen_bool(0.15) {
        return StopSpec::None;
    }
    if grammar.allow_atr_stops && (!grammar.allow_tick_stops || rng.gen_bool(0.4)) {
        let period = [7u16, 10, 14, 21][rng.gen_range(0..4)];
        let mult = (rng.gen_range(10..=40) as f64) / 10.0;
        StopSpec::AtrMultiple { period, mult }
    } else if grammar.allow_tick_stops {
        let (lo, hi) = grammar.sl_ticks_range;
        StopSpec::Ticks(rng.gen_range(lo..=hi.max(lo)))
    } else {
        StopSpec::None
    }
}

pub fn random_take_profit<R: Rng + ?Sized>(rng: &mut R, grammar: &GrammarConfig) -> StopSpec {
    if grammar.allow_pure_time_exit && grammar.max_bars_range.is_some() && rng.gen_bool(0.15) {
        return StopSpec::None;
    }
    let choice = rng.gen_range(0..10);
    if choice < 3 {
        let mult = (rng.gen_range(10..=40) as f64) / 10.0;
        StopSpec::RrMultiple(mult)
    } else if grammar.allow_atr_stops && (!grammar.allow_tick_stops || choice < 6) {
        let period = [7u16, 14, 21][rng.gen_range(0..3)];
        let mult = (rng.gen_range(15..=60) as f64) / 10.0;
        StopSpec::AtrMultiple { period, mult }
    } else if grammar.allow_tick_stops {
        let (lo, hi) = grammar.tp_ticks_range;
        StopSpec::Ticks(rng.gen_range(lo..=hi.max(lo)))
    } else {
        let mult = (rng.gen_range(10..=40) as f64) / 10.0;
        StopSpec::RrMultiple(mult)
    }
}

pub fn random_trailing_stop<R: Rng + ?Sized>(rng: &mut R, grammar: &GrammarConfig) -> StopSpec {
    if !grammar.allow_trailing {
        return StopSpec::None;
    }
    if grammar.allow_atr_stops && (!grammar.allow_tick_stops || rng.gen_bool(0.35)) {
        let period = [7u16, 10, 14, 21][rng.gen_range(0..4)];
        let mult = (rng.gen_range(10..=40) as f64) / 10.0;
        StopSpec::AtrMultiple { period, mult }
    } else if grammar.allow_tick_stops {
        let (lo, hi) = grammar.sl_ticks_range;
        StopSpec::Ticks(rng.gen_range(lo..=hi.max(lo)))
    } else {
        StopSpec::None
    }
}

pub fn random_breakeven_trigger<R: Rng + ?Sized>(rng: &mut R, grammar: &GrammarConfig) -> StopSpec {
    if !grammar.allow_breakeven {
        return StopSpec::None;
    }
    if grammar.allow_atr_stops && (!grammar.allow_tick_stops || rng.gen_bool(0.35)) {
        let period = [7u16, 10, 14, 21][rng.gen_range(0..4)];
        let mult = (rng.gen_range(5..=25) as f64) / 10.0;
        StopSpec::AtrMultiple { period, mult }
    } else if grammar.allow_tick_stops {
        let (lo, hi) = grammar.sl_ticks_range;
        StopSpec::Ticks(rng.gen_range((lo / 2).max(4)..=hi.max(4)))
    } else {
        StopSpec::None
    }
}

pub fn random_risk<R: Rng + ?Sized>(rng: &mut R, grammar: &GrammarConfig) -> RiskParams {
    let stop_loss = random_stop_loss(rng, grammar);
    let take_profit = random_take_profit(rng, grammar);
    let trailing_stop = if grammar.allow_trailing && rng.gen_bool(0.25) {
        random_trailing_stop(rng, grammar)
    } else {
        StopSpec::None
    };
    let breakeven_trigger = if grammar.allow_breakeven && rng.gen_bool(0.25) {
        random_breakeven_trigger(rng, grammar)
    } else {
        StopSpec::None
    };
    let max_bars_in_trade = grammar
        .max_bars_range
        .map(|(lo, hi)| rng.gen_range(lo..=hi.max(lo)));
    RiskParams {
        stop_loss,
        take_profit,
        trailing_stop,
        breakeven_trigger,
        max_bars_in_trade,
    }
}

pub fn random_genome<R: Rng + ?Sized>(
    rng: &mut R,
    registry: &IndicatorRegistry,
    grammar: &GrammarConfig,
) -> StrategyGenome {
    let d_init = rng.gen_range(2..=grammar.max_depth.max(2));
    let grow = rng.gen_bool(0.5);

    let (entry_long, entry_short) = match grammar.direction {
        TradeDirection::LongOnly | TradeDirection::LongShortSymmetric => (
            Some(random_expr(rng, registry, grammar, d_init, grow)),
            None,
        ),
        TradeDirection::ShortOnly => (
            None,
            Some(random_expr(rng, registry, grammar, d_init, grow)),
        ),
        TradeDirection::LongShort => (
            Some(random_expr(rng, registry, grammar, d_init, grow)),
            Some(random_expr(rng, registry, grammar, d_init, grow)),
        ),
    };

    let (exit_long, exit_short) = if grammar.allow_exit_rules && rng.gen_bool(0.35) {
        (
            entry_long
                .as_ref()
                .map(|_| random_expr(rng, registry, grammar, 2, true)),
            if grammar.direction == TradeDirection::LongShortSymmetric {
                None
            } else {
                entry_short
                    .as_ref()
                    .map(|_| random_expr(rng, registry, grammar, 2, true))
            },
        )
    } else {
        (None, None)
    };

    let mut genome = StrategyGenome {
        schema_version: CURRENT_SCHEMA_VERSION.to_string(),
        direction: grammar.direction,
        entry_long,
        entry_short,
        exit_long,
        exit_short,
        risk: random_risk(rng, grammar),
        session: SessionFilter {
            entry_start_min: grammar.entry_start_min,
            entry_end_min: grammar.entry_end_min,
            eod_flat_min: grammar.eod_flat_min,
            allowed_days_mask: grammar.allowed_days_mask,
            entry_windows: grammar.entry_windows.clone(),
        },
    };
    crate::genome::simplify::simplify_genome(&mut genome);
    sync_symmetric_genome(&mut genome, registry);
    genome
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_allow_tick_stops_false_forces_non_tick_stops() {
        let mut rng = ChaCha8Rng::seed_from_u64(12345);
        let reg = IndicatorRegistry::with_builtins();
        let grammar = GrammarConfig {
            allow_tick_stops: false,
            allow_atr_stops: true,
            allow_trailing: true,
            allow_breakeven: true,
            ..Default::default()
        };
        for _ in 0..200 {
            let g = random_genome(&mut rng, &reg, &grammar);
            assert!(
                !matches!(g.risk.stop_loss, StopSpec::Ticks(_)),
                "stop_loss must not be Ticks: {:?}",
                g.risk.stop_loss
            );
            assert!(
                !matches!(g.risk.take_profit, StopSpec::Ticks(_)),
                "take_profit must not be Ticks: {:?}",
                g.risk.take_profit
            );
            assert!(
                !matches!(g.risk.trailing_stop, StopSpec::Ticks(_)),
                "trailing_stop must not be Ticks: {:?}",
                g.risk.trailing_stop
            );
            assert!(
                !matches!(g.risk.breakeven_trigger, StopSpec::Ticks(_)),
                "breakeven_trigger must not be Ticks: {:?}",
                g.risk.breakeven_trigger
            );

            let mutated = crate::evolution::operators::mutate_risk(&g.risk, &mut rng, &grammar);
            assert!(!matches!(mutated.stop_loss, StopSpec::Ticks(_)));
            assert!(!matches!(mutated.take_profit, StopSpec::Ticks(_)));
            assert!(!matches!(mutated.trailing_stop, StopSpec::Ticks(_)));
            assert!(!matches!(mutated.breakeven_trigger, StopSpec::Ticks(_)));
        }
    }
}
