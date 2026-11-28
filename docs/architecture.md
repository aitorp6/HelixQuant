# Architecture

GeneTrader separates compute-intensive search and simulation (**Rust**) from configuration, experiment management, HTML visualization, and code generation (**Python**).

## System Overview

```mermaid
flowchart TB
    subgraph Python["Python Layer (genetrader)"]
        Config["config.py\n(Pydantic v2 YAML)"]
        CLI["cli.py\n(Typer + Rich)"]
        Runner["runner.py\n(Splits, Validation, Artifacts)"]
        Reporting["reporting/\n(Plotly Charts + HTML)"]
        Exporters["exporters/\n(JSON/YAML/MD/Python/NT8)"]
    end

    subgraph Bridge["PyO3 Extension (genetic_py -> genetrader._engine)"]
        PyO3["lib.rs\n(GIL released via py.allow_threads)"]
    end

    subgraph Rust["Rust Core (genetic_core)"]
        Data["data/\nSoA MarketData + CSV Loader"]
        Ind["indicators/\nIndicatorPlugin + IndicatorCache"]
        Genome["genome/\nSTGP AST + BitSeries + Simplifier"]
        BT["backtest/\nOnBarClose CME Simulator"]
        Evo["evolution/\nScalar GA, NSGA-II, Islands (Rayon)"]
        Val["validation/\nWalk-Forward, Monte Carlo, Sensitivity"]
    end

    Config --> CLI --> Runner --> PyO3 --> Rust
    Runner --> Reporting
    Runner --> Exporters
```

---

## Key Design Decisions

1. **Struct-of-Arrays (`MarketData`):**
   OHLCV prices and precomputed time metadata (`timestamps`, `day_index`, `minutes_of_day`, `day_of_week`) live in contiguous `Vec`s for cache-friendly linear scans over 480k+ bars.
2. **Bitset Evaluation (`BitSeries`):**
   Boolean leaves evaluate into packed `Vec<u64>` words (64 bars per word). Logical `AND`, `OR`, and `NOT` combine hundreds of thousands of bars with tight bitwise loops (`~60 KB` per series at 480k bars).
3. **Strongly-Typed Genetic Programming (STGP):**
   `IndicatorRegistry` tags each indicator with a `SeriesDomain`. Both random generation (`Ramped Half-and-Half`) and mutation preserve domain safety, while `BoolExpr` subtrees remain freely composable across crossover.
4. **Zero-Serialization Native Bridge (`PyO3` + `Maturin`):**
   Python passes JSON configs and receives JSON results across a single call boundary, while Rust releases the Python GIL (`py.allow_threads`) during multi-core `rayon` evolution and re-acquires it briefly only for per-generation progress callbacks.
5. **Deterministic Parallelism:**
   `thread_rng()` is never used inside `rayon::par_iter()`. Every individual derives an independent `ChaCha8Rng` seed from `(global_seed, generation, index)` (and `island_idx` in island runs), guaranteeing identical results for a given `seed` regardless of thread scheduling.
6. **Heterogeneous Island Model (`evolution::islands`):**
   Multiple specialized sub-populations share one `IndicatorCache` in memory and exchange/hybridize top individuals across `ring`, `all_to_all`, or `star` topologies every `migration_interval` generations.
7. **Diversity Maintenance (Fresh Blood & Stagnation Restart):**
   Supports periodic random-immigrant injection (`fresh_blood_interval` / `fresh_blood_ratio`) and automatic stagnation-triggered replacement (`stagnation_generations` / `stagnation_replace_ratio`) while preserving elites and deterministic seeds.
