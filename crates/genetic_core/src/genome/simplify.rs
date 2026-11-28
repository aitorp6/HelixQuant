use crate::genome::ast::{BoolExpr, StrategyGenome};

pub fn simplify_expr(expr: &BoolExpr) -> BoolExpr {
    match expr {
        BoolExpr::Not(inner) => {
            let s = simplify_expr(inner);
            match s {
                BoolExpr::Not(double_inner) => *double_inner,
                other => BoolExpr::Not(Box::new(other)),
            }
        }
        BoolExpr::And(a, b) => {
            let sa = simplify_expr(a);
            let sb = simplify_expr(b);
            if sa.canonical_eq(&sb) {
                sa
            } else {
                BoolExpr::And(Box::new(sa), Box::new(sb))
            }
        }
        BoolExpr::Or(a, b) => {
            let sa = simplify_expr(a);
            let sb = simplify_expr(b);
            if sa.canonical_eq(&sb) {
                sa
            } else {
                BoolExpr::Or(Box::new(sa), Box::new(sb))
            }
        }
        leaf => leaf.clone(),
    }
}

pub fn simplify_genome(genome: &mut StrategyGenome) {
    genome.entry_long = genome.entry_long.as_ref().map(simplify_expr);
    genome.entry_short = genome.entry_short.as_ref().map(simplify_expr);
    genome.exit_long = genome.exit_long.as_ref().map(simplify_expr);
    genome.exit_short = genome.exit_short.as_ref().map(simplify_expr);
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
}
