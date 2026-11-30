use crate::genome::ast::{BoolExpr, StrategyGenome, TradeDirection};
use rustc_hash::FxHasher;
use std::hash::Hasher;

fn expr_hash(expr: &BoolExpr) -> u64 {
    let mut h = FxHasher::default();
    expr.structural_hash_into(&mut h);
    h.finish()
}

fn collect_flat(expr: BoolExpr, is_and: bool, out: &mut Vec<BoolExpr>) {
    match (is_and, expr) {
        (true, BoolExpr::And(a, b)) | (false, BoolExpr::Or(a, b)) => {
            collect_flat(*a, is_and, out);
            collect_flat(*b, is_and, out);
        }
        (_, other) => out.push(other),
    }
}

fn build_min_depth_canonical(mut items: Vec<BoolExpr>, is_and: bool) -> BoolExpr {
    if items.len() == 1 {
        return items.pop().unwrap();
    }
    // Pair the two shallowest subtrees (tie-breaking by hash) so depth never exceeds the original tree.
    let mut nodes: Vec<(usize, u64, BoolExpr)> = items
        .into_iter()
        .map(|e| (e.depth(), expr_hash(&e), e))
        .collect();
    while nodes.len() > 1 {
        nodes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let (_, ha, ea) = nodes.remove(0);
        let (_, hb, eb) = nodes.remove(0);
        let (left, right) = if ha <= hb { (ea, eb) } else { (eb, ea) };
        let combined = if is_and {
            BoolExpr::And(Box::new(left), Box::new(right))
        } else {
            BoolExpr::Or(Box::new(left), Box::new(right))
        };
        nodes.push((combined.depth(), expr_hash(&combined), combined));
    }
    nodes.pop().unwrap().2
}

fn canonicalize_assoc(a: &BoolExpr, b: &BoolExpr, is_and: bool) -> BoolExpr {
    let sa = simplify_expr(a);
    let sb = simplify_expr(b);
    let mut flat = Vec::new();
    collect_flat(sa, is_and, &mut flat);
    collect_flat(sb, is_and, &mut flat);

    let mut keyed: Vec<(u64, BoolExpr)> = flat.into_iter().map(|e| (expr_hash(&e), e)).collect();
    keyed.sort_by_key(|(h, _)| *h);

    let mut unique: Vec<BoolExpr> = Vec::with_capacity(keyed.len());
    for (_, e) in keyed {
        if !unique.iter().any(|u| u.canonical_eq(&e)) {
            unique.push(e);
        }
    }
    build_min_depth_canonical(unique, is_and)
}

pub fn simplify_expr(expr: &BoolExpr) -> BoolExpr {
    match expr {
        BoolExpr::Not(inner) => {
            let s = simplify_expr(inner);
            match s {
                BoolExpr::Not(double_inner) => *double_inner,
                other => BoolExpr::Not(Box::new(other)),
            }
        }
        BoolExpr::And(a, b) => canonicalize_assoc(a, b, true),
        BoolExpr::Or(a, b) => canonicalize_assoc(a, b, false),
        leaf => leaf.clone(),
    }
}

pub fn simplify_genome(genome: &mut StrategyGenome) {
    genome.entry_long = genome.entry_long.as_ref().map(simplify_expr);
    genome.exit_long = genome.exit_long.as_ref().map(simplify_expr);
    if genome.direction != TradeDirection::LongShortSymmetric {
        genome.entry_short = genome.entry_short.as_ref().map(simplify_expr);
        genome.exit_short = genome.exit_short.as_ref().map(simplify_expr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::ast::{CmpOp, Operand, SeriesRef};

    #[test]
    fn test_simplify_double_negation_and_idempotence() {
        let leaf = BoolExpr::Cmp {
            left: SeriesRef { indicator: "RSI".into(), params: vec![14.0], shift: 0 },
            op: CmpOp::Lt,
            right: Operand::Const(30.0),
        };
        let redundant = BoolExpr::And(
            Box::new(BoolExpr::Not(Box::new(BoolExpr::Not(Box::new(leaf.clone()))))),
            Box::new(leaf.clone()),
        );
        let simplified = simplify_expr(&redundant);
        assert_eq!(simplified.node_count(), 1);
        assert!(simplified.canonical_eq(&leaf));
    }

    #[test]
    fn test_simplify_canonicalizes_and_or_permutations_and_preserves_depth() {
        let a = BoolExpr::Cmp {
            left: SeriesRef { indicator: "RSI".into(), params: vec![14.0], shift: 0 },
            op: CmpOp::Lt,
            right: Operand::Const(30.0),
        };
        let b = BoolExpr::Cmp {
            left: SeriesRef { indicator: "Close".into(), params: vec![], shift: 0 },
            op: CmpOp::Gt,
            right: Operand::Series(SeriesRef { indicator: "Open".into(), params: vec![], shift: 0 }),
        };
        let c = BoolExpr::Cmp {
            left: SeriesRef { indicator: "ADX".into(), params: vec![14.0], shift: 0 },
            op: CmpOp::Gt,
            right: Operand::Const(20.0),
        };
        let d = BoolExpr::Cmp {
            left: SeriesRef { indicator: "ATR".into(), params: vec![14.0], shift: 0 },
            op: CmpOp::Gt,
            right: Operand::Const(1.0),
        };

        // Different parenthesizations & orders of And(A, B, C) must canonicalize identically
        let p1 = simplify_expr(&BoolExpr::And(
            Box::new(BoolExpr::And(Box::new(a.clone()), Box::new(b.clone()))),
            Box::new(c.clone()),
        ));
        let p2 = simplify_expr(&BoolExpr::And(
            Box::new(c.clone()),
            Box::new(BoolExpr::And(Box::new(b.clone()), Box::new(a.clone()))),
        ));
        let p3 = simplify_expr(&BoolExpr::And(
            Box::new(b.clone()),
            Box::new(BoolExpr::And(Box::new(a.clone()), Box::new(c.clone()))),
        ));
        assert!(p1.canonical_eq(&p2));
        assert!(p1.canonical_eq(&p3));

        // 4-leaf balanced Or must stay depth 3 (not depth 4)
        let or4 = simplify_expr(&BoolExpr::Or(
            Box::new(BoolExpr::Or(Box::new(d), Box::new(c))),
            Box::new(BoolExpr::Or(Box::new(b), Box::new(a))),
        ));
        assert!(or4.depth() <= 3);
    }
}
