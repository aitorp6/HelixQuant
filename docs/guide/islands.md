# Heterogeneous Island Model

Standard single-population genetic search often suffers from **premature convergence**: once one moderately profitable pattern appears, tournament selection floods the population with variations of that single idea.

HelixQuant solves this with a **Heterogeneous Island Model** (`crates/genetic_core/src/evolution/islands.rs`), where multiple sub-populations evolve independently in parallel—each with its own grammar, indicator pool, mutation rate, or fitness objective—and periodically exchange or crossbreed elite strategies.

---

## How It Works

1. **Shared `IndicatorCache`:** All islands share a single thread-safe indicator cache in memory, so indicators computed on one island are reused at zero extra cost by others.
2. **Independent Local Evolution:** Each island runs its own selection, crossover, and mutation step (`Scalar` or `Nsga2`) using its configured `grammar` and `fitness`.
3. **Global Hall of Fame Normalization:** To compare candidates fairly across islands that use different local `fitness` weights, the global Hall of Fame scores every candidate using the top-level `fitness` configuration and tags it with `island_name`.
4. **Periodic Cross-Island Migration:** Every `migration_interval` generations, the top `migration_count` deduplicated individuals from each source island migrate according to the selected `topology` and `migration_mode`.

---

## Topologies

```mermaid
flowchart LR
    subgraph Ring["Ring (default)"]
        R0["Island 0"] --> R1["Island 1"] --> R2["Island 2"] --> R0
    end
    subgraph Star["Star (Hub = Island 0)"]
        S1["Island 1"] <--> S0["Hub (Island 0)"]
        S2["Island 2"] <--> S0
    end
    subgraph AllToAll["All-to-All"]
        A0["Island 0"] <--> A1["Island 1"]
        A1 <--> A2["Island 2"]
        A0 <--> A2
    end
```

- **`ring`:** Island `i` sends migrants to `(i + 1) % N`. Gradual diffusion that preserves niche diversity longest.
- **`all_to_all`:** Each destination island receives top candidates rotated from all other islands. Fastest cross-pollination.
- **`star`:** Spokes (`1..N-1`) send their best to the central hub (`0`), and the hub broadcasts back to all spokes.

---

## Migration Modes

Because every island's `StrategyGenome` uses the same strongly-typed `BoolExpr` AST, individuals from completely different indicator niches (or even different `direction` modes like `LongOnly`, `LongShort`, and `LongShortSymmetric`) can be hybridized directly without breaking type safety:

- **`crossover` (Recommended):** Each incoming migrant from a source island is crossed via `crossover_genome` with a tournament-selected local parent from the destination island. For example, a trend-following EMA/ADX filter from Island 0 can combine with an RSI/VWAP pullback trigger from Island 1.
- **`clone`:** Migrants enter the destination island directly (adapting `TradeDirection` if the destination island restricts direction).
- **`hybrid`:** Alternates `clone` and `crossover` across incoming migrants.

Incoming migrants are evaluated under the destination island's `fitness`, deduplicated by `structural_hash`, and replace the destination's worst-performing individuals.

---

## YAML Configuration Example

Each island supports **partial overrides**: any field omitted inside an island's `grammar` or `fitness` inherits cleanly from the top-level `grammar` and `fitness` blocks. Islands can also override `fresh_blood_interval`, `fresh_blood_ratio`, `stagnation_generations`, `stagnation_replace_ratio`, and `initial_population_multiplier` independently (and stagnation counters are tracked per island).

```yaml
islands:
  enabled: true
  migration_interval: 3
  migration_count: 2
  topology: ring           # ring | all_to_all | star
  migration_mode: crossover  # crossover | clone | hybrid
  islands:
    - name: trend
      population_size: 16
      mutation_prob: 0.25
      grammar:
        enabled_indicators: ["Close", "EMA", "SMA", "ADX", "DonchianHigh", "DonchianLow"]
      fitness:
        scalar_weights:
          - { metric: calmar, weight: 0.50 }
          - { metric: sharpe, weight: 0.30 }
          - { metric: equity_r2, weight: 0.20 }

    - name: mean_reversion
      population_size: 16
      mutation_prob: 0.30
      grammar:
        enabled_indicators: ["Close", "RSI", "BBUpper", "BBLower", "CCI", "VWAP"]
        allow_atr_stops: false
      fitness:
        scalar_weights:
          - { metric: profit_factor, weight: 0.50 }
          - { metric: win_rate, weight: 0.30 }
          - { metric: sharpe, weight: 0.20 }

    - name: volatility_breakout
      population_size: 16
      mutation_prob: 0.45
      grammar:
        enabled_indicators: ["Close", "ATR", "ATRSMA", "BBWidth", "PrevSessionHigh", "PrevSessionLow", "Volume", "VolumeSMA"]
```

See the ready-to-run preset at `configs/mnq_15m_islands.yaml`.
