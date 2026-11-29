pub mod ast;
pub mod bitset;
pub mod eval;
pub mod generator;
pub mod mirror;
pub mod simplify;

#[cfg(test)]
mod tests {
    use super::eval::eval_bool_expr;
    use super::generator::{random_genome, GrammarConfig};
    use super::simplify::simplify_genome;
    use crate::data::csv_loader::load_csv;
    use crate::indicators::{IndicatorCache, IndicatorRegistry};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::path::PathBuf;

    #[test]
    fn test_random_genomes_type_safety_serialization_and_eval() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let md = load_csv(root.join("data/MNQ_15min_2024_2026_sample.csv"), None).unwrap();
        let registry = IndicatorRegistry::with_builtins();
        let cache = IndicatorCache::new();
        let grammar = GrammarConfig::default();
        let mut rng = ChaCha8Rng::seed_from_u64(12345);

        for i in 0..200 {
            let g = random_genome(&mut rng, &registry, &grammar);
            g.validate_types(&registry)
                .unwrap_or_else(|e| panic!("Genome {i} failed type validation: {e}"));
            let json = serde_json::to_string(&g).unwrap();
            let roundtrip: super::ast::StrategyGenome = serde_json::from_str(&json).unwrap();
            assert_eq!(g.structural_hash(), roundtrip.structural_hash());

            if let Some(el) = &g.entry_long {
                let b1 = eval_bool_expr(el, &md, &cache, &registry).unwrap();
                let mut g2 = g.clone();
                simplify_genome(&mut g2);
                let b2 = eval_bool_expr(g2.entry_long.as_ref().unwrap(), &md, &cache, &registry).unwrap();
                assert_eq!(b1, b2, "Simplification changed evaluation on genome {i}");
            }
        }
    }
}
