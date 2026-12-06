use crate::error::{GeneticError, Result};
use crate::indicators::{IndicatorRegistry, SeriesDomain};
use rustc_hash::FxHasher;
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};

pub const CURRENT_SCHEMA_VERSION: &str = "1.0";

fn default_schema_version() -> String {
    CURRENT_SCHEMA_VERSION.to_string()
}

fn default_days_mask() -> u8 {
    0b0111_1111
}

fn default_entry_end() -> u16 {
    1439
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeriesRef {
    pub indicator: String,
    #[serde(default)]
    pub params: Vec<f64>,
    #[serde(default)]
    pub shift: u8,
}

impl SeriesRef {
    pub fn structural_hash<H: Hasher>(&self, state: &mut H) {
        self.indicator.hash(state);
        self.params.len().hash(state);
        for &p in &self.params {
            ((p * 1000.0).round() as i64).hash(state);
        }
        self.shift.hash(state);
    }

    pub fn canonical_eq(&self, other: &Self) -> bool {
        if self.indicator != other.indicator || self.shift != other.shift || self.params.len() != other.params.len() {
            return false;
        }
        self.params
            .iter()
            .zip(other.params.iter())
            .all(|(a, b)| (a * 1000.0).round() as i64 == (b * 1000.0).round() as i64)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Operand {
    Series(SeriesRef),
    Const(f64),
}

impl Operand {
    pub fn structural_hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Operand::Series(s) => {
                0u8.hash(state);
                s.structural_hash(state);
            }
            Operand::Const(v) => {
                1u8.hash(state);
                ((v * 1000.0).round() as i64).hash(state);
            }
        }
    }

    pub fn canonical_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Operand::Series(a), Operand::Series(b)) => a.canonical_eq(b),
            (Operand::Const(a), Operand::Const(b)) => (a * 1000.0).round() as i64 == (b * 1000.0).round() as i64,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CmpOp {
    Gt,
    Lt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrossDir {
    Above,
    Below,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BoolExpr {
    And(Box<BoolExpr>, Box<BoolExpr>),
    Or(Box<BoolExpr>, Box<BoolExpr>),
    Not(Box<BoolExpr>),
    Cmp {
        left: SeriesRef,
        op: CmpOp,
        right: Operand,
    },
    Cross {
        left: SeriesRef,
        dir: CrossDir,
        right: Operand,
    },
    Rising {
        series: SeriesRef,
        bars: u8,
    },
    Falling {
        series: SeriesRef,
        bars: u8,
    },
}

impl BoolExpr {
    pub fn node_count(&self) -> usize {
        match self {
            BoolExpr::And(a, b) | BoolExpr::Or(a, b) => 1 + a.node_count() + b.node_count(),
            BoolExpr::Not(a) => 1 + a.node_count(),
            BoolExpr::Cmp { .. } | BoolExpr::Cross { .. } | BoolExpr::Rising { .. } | BoolExpr::Falling { .. } => 1,
        }
    }

    pub fn depth(&self) -> usize {
        match self {
            BoolExpr::And(a, b) | BoolExpr::Or(a, b) => 1 + a.depth().max(b.depth()),
            BoolExpr::Not(a) => 1 + a.depth(),
            BoolExpr::Cmp { .. } | BoolExpr::Cross { .. } | BoolExpr::Rising { .. } | BoolExpr::Falling { .. } => 1,
        }
    }

    pub fn structural_hash_into<H: Hasher>(&self, state: &mut H) {
        match self {
            BoolExpr::And(a, b) => {
                0u8.hash(state);
                a.structural_hash_into(state);
                b.structural_hash_into(state);
            }
            BoolExpr::Or(a, b) => {
                1u8.hash(state);
                a.structural_hash_into(state);
                b.structural_hash_into(state);
            }
            BoolExpr::Not(a) => {
                2u8.hash(state);
                a.structural_hash_into(state);
            }
            BoolExpr::Cmp { left, op, right } => {
                3u8.hash(state);
                left.structural_hash(state);
                op.hash(state);
                right.structural_hash(state);
            }
            BoolExpr::Cross { left, dir, right } => {
                4u8.hash(state);
                left.structural_hash(state);
                dir.hash(state);
                right.structural_hash(state);
            }
            BoolExpr::Rising { series, bars } => {
                5u8.hash(state);
                series.structural_hash(state);
                bars.hash(state);
            }
            BoolExpr::Falling { series, bars } => {
                6u8.hash(state);
                series.structural_hash(state);
                bars.hash(state);
            }
        }
    }

    pub fn canonical_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (BoolExpr::And(a1, b1), BoolExpr::And(a2, b2))
            | (BoolExpr::Or(a1, b1), BoolExpr::Or(a2, b2)) => a1.canonical_eq(a2) && b1.canonical_eq(b2),
            (BoolExpr::Not(a1), BoolExpr::Not(a2)) => a1.canonical_eq(a2),
            (
                BoolExpr::Cmp { left: l1, op: o1, right: r1 },
                BoolExpr::Cmp { left: l2, op: o2, right: r2 },
            ) => o1 == o2 && l1.canonical_eq(l2) && r1.canonical_eq(r2),
            (
                BoolExpr::Cross { left: l1, dir: d1, right: r1 },
                BoolExpr::Cross { left: l2, dir: d2, right: r2 },
            ) => d1 == d2 && l1.canonical_eq(l2) && r1.canonical_eq(r2),
            (
                BoolExpr::Rising { series: s1, bars: b1 },
                BoolExpr::Rising { series: s2, bars: b2 },
            )
            | (
                BoolExpr::Falling { series: s1, bars: b1 },
                BoolExpr::Falling { series: s2, bars: b2 },
            ) => b1 == b2 && s1.canonical_eq(s2),
            _ => false,
        }
    }

    pub fn validate_types(&self, registry: &IndicatorRegistry) -> Result<()> {
        match self {
            BoolExpr::And(a, b) | BoolExpr::Or(a, b) => {
                a.validate_types(registry)?;
                b.validate_types(registry)
            }
            BoolExpr::Not(a) => a.validate_types(registry),
            BoolExpr::Cmp { left, right, .. } | BoolExpr::Cross { left, right, .. } => {
                let left_meta = validate_series_ref(left, registry)?;
                match right {
                    Operand::Series(r) => {
                        let right_meta = validate_series_ref(r, registry)?;
                        if left_meta.domain != right_meta.domain {
                            return Err(GeneticError::InvalidGenome(format!(
                                "Domain mismatch: {} ({:?}) vs {} ({:?})",
                                left.indicator, left_meta.domain, r.indicator, right_meta.domain
                            )));
                        }
                    }
                    Operand::Const(c) => {
                        if !c.is_finite() {
                            return Err(GeneticError::InvalidGenome("Non-finite constant".into()));
                        }
                        match left_meta.domain {
                            SeriesDomain::Oscillator100
                            | SeriesDomain::OscillatorCentered
                            | SeriesDomain::Pattern => {}
                            _ if matches!(left.indicator.as_str(), "RelativeVolume" | "ATRPct") => {}
                            other => {
                                return Err(GeneticError::InvalidGenome(format!(
                                    "Constant comparison not allowed for domain {:?} ({})",
                                    other, left.indicator
                                )));
                            }
                        }
                    }
                }
                Ok(())
            }
            BoolExpr::Rising { series, bars } | BoolExpr::Falling { series, bars } => {
                if *bars == 0 {
                    return Err(GeneticError::InvalidGenome("bars must be >= 1".into()));
                }
                validate_series_ref(series, registry)?;
                Ok(())
            }
        }
    }
}

fn validate_series_ref(
    s: &SeriesRef,
    registry: &IndicatorRegistry,
) -> Result<crate::indicators::IndicatorMetadata> {
    let plugin = registry
        .get(&s.indicator)
        .ok_or_else(|| GeneticError::UnknownIndicator(s.indicator.clone()))?;
    plugin.validate_params(&s.params)?;
    Ok(plugin.metadata())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub enum StopSpec {
    #[default]
    None,
    Ticks(u32),
    AtrMultiple { period: u16, mult: f64 },
    RrMultiple(f64),
}

impl StopSpec {
    pub fn structural_hash<H: Hasher>(&self, state: &mut H) {
        match self {
            StopSpec::None => 0u8.hash(state),
            StopSpec::Ticks(t) => {
                1u8.hash(state);
                t.hash(state);
            }
            StopSpec::AtrMultiple { period, mult } => {
                2u8.hash(state);
                period.hash(state);
                ((mult * 1000.0).round() as i64).hash(state);
            }
            StopSpec::RrMultiple(r) => {
                3u8.hash(state);
                ((r * 1000.0).round() as i64).hash(state);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RiskParams {
    #[serde(default)]
    pub stop_loss: StopSpec,
    #[serde(default)]
    pub take_profit: StopSpec,
    #[serde(default)]
    pub trailing_stop: StopSpec,
    #[serde(default)]
    pub breakeven_trigger: StopSpec,
    #[serde(default)]
    pub max_bars_in_trade: Option<u32>,
}

impl Default for RiskParams {
    fn default() -> Self {
        Self {
            stop_loss: StopSpec::Ticks(20),
            take_profit: StopSpec::Ticks(40),
            trailing_stop: StopSpec::None,
            breakeven_trigger: StopSpec::None,
            max_bars_in_trade: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionFilter {
    #[serde(default)]
    pub entry_start_min: u16,
    #[serde(default = "default_entry_end")]
    pub entry_end_min: u16,
    #[serde(default)]
    pub eod_flat_min: Option<u16>,
    #[serde(default = "default_days_mask")]
    pub allowed_days_mask: u8,
    #[serde(default)]
    pub entry_windows: Vec<(u16, u16)>,
}

impl Default for SessionFilter {
    fn default() -> Self {
        Self {
            entry_start_min: 0,
            entry_end_min: 1439,
            eod_flat_min: None,
            allowed_days_mask: 0b0111_1111,
            entry_windows: Vec::new(),
        }
    }
}

impl SessionFilter {
    #[inline]
    pub fn allows_entry(&self, mod_: u16, dow: u8) -> bool {
        if (self.allowed_days_mask & (1u8 << (dow.min(6)))) == 0 {
            return false;
        }
        if !self.entry_windows.is_empty() {
            return self.entry_windows.iter().any(|&(s, e)| {
                if s <= e {
                    mod_ >= s && mod_ <= e
                } else {
                    mod_ >= s || mod_ <= e
                }
            });
        }
        if self.entry_start_min <= self.entry_end_min {
            mod_ >= self.entry_start_min && mod_ <= self.entry_end_min
        } else {
            // Overnight window (e.g., 18:00..09:30)
            mod_ >= self.entry_start_min || mod_ <= self.entry_end_min
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum TradeDirection {
    LongOnly,
    ShortOnly,
    #[default]
    LongShort,
    LongShortSymmetric,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyGenome {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    #[serde(default)]
    pub direction: TradeDirection,
    #[serde(default)]
    pub entry_long: Option<BoolExpr>,
    #[serde(default)]
    pub entry_short: Option<BoolExpr>,
    #[serde(default)]
    pub exit_long: Option<BoolExpr>,
    #[serde(default)]
    pub exit_short: Option<BoolExpr>,
    #[serde(default)]
    pub risk: RiskParams,
    #[serde(default)]
    pub session: SessionFilter,
}

impl StrategyGenome {
    pub fn total_nodes(&self) -> usize {
        let mut count = 0usize;
        if let Some(e) = &self.entry_long { count += e.node_count(); }
        if let Some(e) = &self.exit_long { count += e.node_count(); }
        if self.direction != TradeDirection::LongShortSymmetric {
            if let Some(e) = &self.entry_short { count += e.node_count(); }
            if let Some(e) = &self.exit_short { count += e.node_count(); }
        }
        count
    }

    pub fn max_depth(&self) -> usize {
        [
            self.entry_long.as_ref().map(|e| e.depth()).unwrap_or(0),
            self.entry_short.as_ref().map(|e| e.depth()).unwrap_or(0),
            self.exit_long.as_ref().map(|e| e.depth()).unwrap_or(0),
            self.exit_short.as_ref().map(|e| e.depth()).unwrap_or(0),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    pub fn validate_types(&self, registry: &IndicatorRegistry) -> Result<()> {
        match self.direction {
            TradeDirection::LongOnly if self.entry_long.is_none() => {
                return Err(GeneticError::InvalidGenome("LongOnly requires entry_long".into()));
            }
            TradeDirection::ShortOnly if self.entry_short.is_none() => {
                return Err(GeneticError::InvalidGenome("ShortOnly requires entry_short".into()));
            }
            TradeDirection::LongShort if self.entry_long.is_none() && self.entry_short.is_none() => {
                return Err(GeneticError::InvalidGenome("LongShort requires at least one entry rule".into()));
            }
            TradeDirection::LongShortSymmetric if self.entry_long.is_none() => {
                return Err(GeneticError::InvalidGenome("LongShortSymmetric requires entry_long".into()));
            }
            _ => {}
        }
        for expr in [
            &self.entry_long,
            &self.entry_short,
            &self.exit_long,
            &self.exit_short,
        ]
        .into_iter()
        .flatten()
        {
            expr.validate_types(registry)?;
        }
        Ok(())
    }

    pub fn structural_hash(&self) -> u64 {
        let mut h = FxHasher::default();
        self.direction.hash(&mut h);
        for (tag, expr) in [
            (0u8, &self.entry_long),
            (1u8, &self.entry_short),
            (2u8, &self.exit_long),
            (3u8, &self.exit_short),
        ] {
            tag.hash(&mut h);
            if let Some(e) = expr {
                1u8.hash(&mut h);
                e.structural_hash_into(&mut h);
            } else {
                0u8.hash(&mut h);
            }
        }
        self.risk.stop_loss.structural_hash(&mut h);
        self.risk.take_profit.structural_hash(&mut h);
        self.risk.trailing_stop.structural_hash(&mut h);
        self.risk.breakeven_trigger.structural_hash(&mut h);
        self.risk.max_bars_in_trade.hash(&mut h);
        self.session.entry_start_min.hash(&mut h);
        self.session.entry_end_min.hash(&mut h);
        self.session.eod_flat_min.hash(&mut h);
        self.session.allowed_days_mask.hash(&mut h);
        h.finish()
    }

    /// Hash only AST rules, direction, and session, ignoring risk parameters (SL/TP/trailing/BE/max_bars).
    pub fn rule_hash(&self) -> u64 {
        let mut h = FxHasher::default();
        self.direction.hash(&mut h);
        for (tag, expr) in [
            (0u8, &self.entry_long),
            (1u8, &self.entry_short),
            (2u8, &self.exit_long),
            (3u8, &self.exit_short),
        ] {
            tag.hash(&mut h);
            if let Some(e) = expr {
                1u8.hash(&mut h);
                e.structural_hash_into(&mut h);
            } else {
                0u8.hash(&mut h);
            }
        }
        self.session.entry_start_min.hash(&mut h);
        self.session.entry_end_min.hash(&mut h);
        self.session.eod_flat_min.hash(&mut h);
        self.session.allowed_days_mask.hash(&mut h);
        h.finish()
    }
}
