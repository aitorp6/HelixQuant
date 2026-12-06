use crate::genome::ast::{
    BoolExpr, CmpOp, CrossDir, Operand, SeriesRef, StrategyGenome, TradeDirection,
};
use crate::indicators::{IndicatorRegistry, SeriesDomain};

pub fn mirror_indicator_name(name: &str) -> &str {
    match name {
        "High" => "Low",
        "Low" => "High",
        "BBUpper" => "BBLower",
        "BBLower" => "BBUpper",
        "KeltnerUpper" => "KeltnerLower",
        "KeltnerLower" => "KeltnerUpper",
        "DonchianHigh" => "DonchianLow",
        "DonchianLow" => "DonchianHigh",
        "PrevSessionHigh" => "PrevSessionLow",
        "PrevSessionLow" => "PrevSessionHigh",
        "DIPlus" => "DIMinus",
        "DIMinus" => "DIPlus",
        "HighestPrev" => "LowestPrev",
        "LowestPrev" => "HighestPrev",
        "VWAPUpper" => "VWAPLower",
        "VWAPLower" => "VWAPUpper",
        "BullishEngulfing" => "BearishEngulfing",
        "BearishEngulfing" => "BullishEngulfing",
        "Hammer" => "ShootingStar",
        "ShootingStar" => "Hammer",
        "BullishThreeBarReversal" => "BearishThreeBarReversal",
        "BearishThreeBarReversal" => "BullishThreeBarReversal",
        "SessionGapUp" => "SessionGapDown",
        "SessionGapDown" => "SessionGapUp",
        other => other,
    }
}

pub fn is_non_directional(name: &str, registry: &IndicatorRegistry) -> bool {
    if name == "ADX" {
        return true;
    }
    matches!(
        registry.get(name).map(|p| p.metadata().domain),
        Some(SeriesDomain::Volatility | SeriesDomain::Volume)
    )
}

fn mirror_series_ref(s: &SeriesRef) -> SeriesRef {
    SeriesRef {
        indicator: mirror_indicator_name(&s.indicator).to_string(),
        params: s.params.clone(),
        shift: s.shift,
    }
}

pub fn mirror_expr(expr: &BoolExpr, registry: &IndicatorRegistry) -> BoolExpr {
    match expr {
        BoolExpr::And(a, b) => BoolExpr::And(
            Box::new(mirror_expr(a, registry)),
            Box::new(mirror_expr(b, registry)),
        ),
        BoolExpr::Or(a, b) => BoolExpr::Or(
            Box::new(mirror_expr(a, registry)),
            Box::new(mirror_expr(b, registry)),
        ),
        BoolExpr::Not(a) => BoolExpr::Not(Box::new(mirror_expr(a, registry))),
        BoolExpr::Cmp { left, op, right } => {
            if is_non_directional(&left.indicator, registry) {
                return expr.clone();
            }
            if registry.get(&left.indicator).map(|p| p.metadata().domain) == Some(SeriesDomain::Pattern) {
                return BoolExpr::Cmp {
                    left: mirror_series_ref(left),
                    op: *op,
                    right: right.clone(),
                };
            }
            let new_op = match op {
                CmpOp::Gt => CmpOp::Lt,
                CmpOp::Lt => CmpOp::Gt,
            };
            let new_right = match right {
                Operand::Series(rs) => Operand::Series(mirror_series_ref(rs)),
                Operand::Const(c) => {
                    let domain = registry.get(&left.indicator).map(|p| p.metadata().domain);
                    let nc = match domain {
                        Some(SeriesDomain::Oscillator100) => 100.0 - c,
                        Some(SeriesDomain::OscillatorCentered) => {
                            if left.indicator == "WilliamsR" { -100.0 - c } else { -c }
                        }
                        _ => *c,
                    };
                    Operand::Const(nc)
                }
            };
            BoolExpr::Cmp {
                left: mirror_series_ref(left),
                op: new_op,
                right: new_right,
            }
        }
        BoolExpr::Cross { left, dir, right } => {
            if is_non_directional(&left.indicator, registry) {
                return expr.clone();
            }
            let new_dir = match dir {
                CrossDir::Above => CrossDir::Below,
                CrossDir::Below => CrossDir::Above,
            };
            let new_right = match right {
                Operand::Series(rs) => Operand::Series(mirror_series_ref(rs)),
                Operand::Const(c) => {
                    let domain = registry.get(&left.indicator).map(|p| p.metadata().domain);
                    let nc = match domain {
                        Some(SeriesDomain::Oscillator100) => 100.0 - c,
                        Some(SeriesDomain::OscillatorCentered) => {
                            if left.indicator == "WilliamsR" { -100.0 - c } else { -c }
                        }
                        _ => *c,
                    };
                    Operand::Const(nc)
                }
            };
            BoolExpr::Cross {
                left: mirror_series_ref(left),
                dir: new_dir,
                right: new_right,
            }
        }
        BoolExpr::Rising { series, bars } => {
            if is_non_directional(&series.indicator, registry) {
                return expr.clone();
            }
            BoolExpr::Falling {
                series: mirror_series_ref(series),
                bars: *bars,
            }
        }
        BoolExpr::Falling { series, bars } => {
            if is_non_directional(&series.indicator, registry) {
                return expr.clone();
            }
            BoolExpr::Rising {
                series: mirror_series_ref(series),
                bars: *bars,
            }
        }
    }
}

pub fn sync_symmetric_genome(genome: &mut StrategyGenome, registry: &IndicatorRegistry) {
    if genome.direction == TradeDirection::LongShortSymmetric {
        genome.entry_short = genome.entry_long.as_ref().map(|e| mirror_expr(e, registry));
        genome.exit_short = genome.exit_long.as_ref().map(|e| mirror_expr(e, registry));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::generator::{random_expr, GrammarConfig};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_semantic_mirror_rules() {
        let reg = IndicatorRegistry::with_builtins();

        // 1. Price channels: Close > BBUpper -> Close < BBLower
        let bb = BoolExpr::Cmp {
            left: SeriesRef { indicator: "Close".into(), params: vec![], shift: 0 },
            op: CmpOp::Gt,
            right: Operand::Series(SeriesRef { indicator: "BBUpper".into(), params: vec![20.0, 2.0], shift: 0 }),
        };
        let bb_m = mirror_expr(&bb, &reg);
        assert_eq!(
            bb_m,
            BoolExpr::Cmp {
                left: SeriesRef { indicator: "Close".into(), params: vec![], shift: 0 },
                op: CmpOp::Lt,
                right: Operand::Series(SeriesRef { indicator: "BBLower".into(), params: vec![20.0, 2.0], shift: 0 }),
            }
        );

        // 2. Oscillator100: RSI < 30 -> RSI > 70
        let rsi = BoolExpr::Cmp {
            left: SeriesRef { indicator: "RSI".into(), params: vec![14.0], shift: 0 },
            op: CmpOp::Lt,
            right: Operand::Const(30.0),
        };
        assert_eq!(
            mirror_expr(&rsi, &reg),
            BoolExpr::Cmp {
                left: SeriesRef { indicator: "RSI".into(), params: vec![14.0], shift: 0 },
                op: CmpOp::Gt,
                right: Operand::Const(70.0),
            }
        );

        // 3. OscillatorCentered: CCI < -100 -> CCI > 100
        let cci = BoolExpr::Cmp {
            left: SeriesRef { indicator: "CCI".into(), params: vec![14.0], shift: 0 },
            op: CmpOp::Lt,
            right: Operand::Const(-100.0),
        };
        assert_eq!(
            mirror_expr(&cci, &reg),
            BoolExpr::Cmp {
                left: SeriesRef { indicator: "CCI".into(), params: vec![14.0], shift: 0 },
                op: CmpOp::Gt,
                right: Operand::Const(100.0),
            }
        );

        // 4. Rising(DonchianHigh) -> Falling(DonchianLow)
        let dc = BoolExpr::Rising {
            series: SeriesRef { indicator: "DonchianHigh".into(), params: vec![20.0], shift: 0 },
            bars: 2,
        };
        assert_eq!(
            mirror_expr(&dc, &reg),
            BoolExpr::Falling {
                series: SeriesRef { indicator: "DonchianLow".into(), params: vec![20.0], shift: 0 },
                bars: 2,
            }
        );

        // 5. Non-directional regime filters stay untouched: ADX > 25, ATR > ATRSMA, Volume > VolumeSMA
        let adx = BoolExpr::Cmp {
            left: SeriesRef { indicator: "ADX".into(), params: vec![14.0], shift: 0 },
            op: CmpOp::Gt,
            right: Operand::Const(25.0),
        };
        assert_eq!(mirror_expr(&adx, &reg), adx);

        let atr = BoolExpr::Cmp {
            left: SeriesRef { indicator: "ATR".into(), params: vec![14.0], shift: 0 },
            op: CmpOp::Gt,
            right: Operand::Series(SeriesRef { indicator: "ATRSMA".into(), params: vec![14.0, 50.0], shift: 0 }),
        };
        assert_eq!(mirror_expr(&atr, &reg), atr);

        let vol = BoolExpr::Cmp {
            left: SeriesRef { indicator: "Volume".into(), params: vec![], shift: 0 },
            op: CmpOp::Gt,
            right: Operand::Series(SeriesRef { indicator: "VolumeSMA".into(), params: vec![20.0], shift: 0 }),
        };
        assert_eq!(mirror_expr(&vol, &reg), vol);

        // 6. Pattern rules: directional patterns swap while keeping `> 0.5`; neutral patterns stay identical
        let bull_eng = BoolExpr::Cmp {
            left: SeriesRef { indicator: "BullishEngulfing".into(), params: vec![], shift: 0 },
            op: CmpOp::Gt,
            right: Operand::Const(0.5),
        };
        assert_eq!(
            mirror_expr(&bull_eng, &reg),
            BoolExpr::Cmp {
                left: SeriesRef { indicator: "BearishEngulfing".into(), params: vec![], shift: 0 },
                op: CmpOp::Gt,
                right: Operand::Const(0.5),
            }
        );
        let inside = BoolExpr::Cmp {
            left: SeriesRef { indicator: "InsideBar".into(), params: vec![], shift: 0 },
            op: CmpOp::Gt,
            right: Operand::Const(0.5),
        };
        assert_eq!(mirror_expr(&inside, &reg), inside);

        // 7. WilliamsR (-100..0): WilliamsR < -80 -> WilliamsR > -20
        let wr = BoolExpr::Cmp {
            left: SeriesRef { indicator: "WilliamsR".into(), params: vec![14.0], shift: 0 },
            op: CmpOp::Lt,
            right: Operand::Const(-80.0),
        };
        assert_eq!(
            mirror_expr(&wr, &reg),
            BoolExpr::Cmp {
                left: SeriesRef { indicator: "WilliamsR".into(), params: vec![14.0], shift: 0 },
                op: CmpOp::Gt,
                right: Operand::Const(-20.0),
            }
        );
    }

    #[test]
    fn test_mirror_is_involution() {
        let reg = IndicatorRegistry::with_builtins();
        let grammar = GrammarConfig::default();
        let mut rng = ChaCha8Rng::seed_from_u64(54321);
        for _ in 0..200 {
            let e = random_expr(&mut rng, &reg, &grammar, 4, true);
            let m1 = mirror_expr(&e, &reg);
            let m2 = mirror_expr(&m1, &reg);
            assert!(
                e.canonical_eq(&m2),
                "Double mirror did not restore original expr:\norig={e:?}\nm2={m2:?}"
            );
            m1.validate_types(&reg).unwrap();
        }
    }
}
