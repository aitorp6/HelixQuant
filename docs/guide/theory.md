# Theory & Quantitative Concepts

This guide explains **how and why** HelixQuant works under the hood: how strategies are represented and evolved, why certain anti-overfitting safeguards exist, and how to interpret validation results objectively.

For parameter syntax and CLI commands, see [YAML Configuration](configuration.md), [Backtesting & Validation](validation.md), and [Architecture](../architecture.md).

---

## 1. Strongly-Typed Genetic Programming (STGP)

Classical strategy optimization fixes a rigid rule template (e.g., *EMA cross + RSI filter*) and sweeps a grid of numeric parameters. **Genetic Programming (GP)** goes one step further: it evolves the **structure of the rules themselves** as Abstract Syntax Trees (`BoolExpr`).

### Why "Strongly-Typed"?

Unconstrained GP can generate dimensionally invalid expressions such as `RSI(14) > Close` or `Volume > ATR(14)`. HelixQuant prevents this at generation and mutation time using **5 semantic domains**:

- `Price` (`Close`, `Open`, `High`, `Low`, `EMA`, `SMA`, `BBUpper`, `BBLower`, `Supertrend`, `HighestPrev`, `LowestPrev`, `VWAP`, etc.)
- `Oscillator100` (`RSI`, `ADX`, `DIPlus`, `DIMinus`, `MFI`, `StochK`, `StochD` — bounded `0..100`)
- `OscillatorCentered` (`MACD*`, `PPO`, `ZScoreClose`, `ROC`, `CCI` — centered around `0`)
- `Volatility` (`ATR`, `ATRSMA`, `ATRPct`, `BBWidth`, `BarRange`)
- `Volume` (`Volume`, `VolumeSMA`, `RelativeVolume`)

Every comparison operator (`Gt`, `Lt`, `CrossAbove`, `CrossBelow`) only connects series within the **same domain**, while logical combinators (`And`, `Or`, `Not`) compose boolean subtrees freely.

```mermaid
flowchart TD
    AND["AND"] --> CA["CrossAbove(Price)"]
    AND --> TH["Threshold(Oscillator100)"]
    CA --> EMA1["EMA(12)[0]"]
    CA --> EMA2["EMA(26)[0]"]
    TH --> RSI["RSI(14)[0] < 35"]
```

### Complexity Control (`max_depth`, `max_nodes`, `parsimony_coeff`)

Without size limits, GP suffers from **bloat**: trees grow arbitrarily large to memorize historical noise in the training set. HelixQuant enforces three complementary brakes:

1. **`max_depth`:** Caps how deeply nested logical conditions can be (e.g., `depth = 3–4` keeps rules readable).
2. **`max_nodes`:** Caps the total number of AST nodes per rule tree (`entry_long`, `entry_short`, etc.), preventing wide flat `AND/OR` chains.
3. **`parsimony_coeff`:** Subtracts `parsimony_coeff * node_count` from scalar fitness, acting as an Occam's Razor tie-breaker: when two strategies perform similarly, the simpler one wins.

### Symmetric Search (`LongShortSymmetric`)

Evolving separate `entry_long` and `entry_short` trees (`LongShort`) doubles the degrees of freedom and makes it easy for a strategy to overfit bull vs. bear regimes independently.

With `direction: LongShortSymmetric`, only `entry_long` (and optional `exit_long`) evolve; the Short side is derived automatically via semantic mirroring:

- Relational & directional operators flip (`Gt` $\leftrightarrow$ `Lt`, `CrossAbove` $\leftrightarrow$ `CrossBelow`, `Rising` $\leftrightarrow$ `Falling`).
- Symmetric price channels & directional pairs swap (`High` $\leftrightarrow$ `Low`, `BBUpper` $\leftrightarrow$ `BBLower`, `KeltnerUpper` $\leftrightarrow$ `KeltnerLower`, `DonchianHigh` $\leftrightarrow$ `DonchianLow`, `HighestPrev` $\leftrightarrow$ `LowestPrev`, `PrevSessionHigh` $\leftrightarrow$ `PrevSessionLow`, `DIPlus` $\leftrightarrow$ `DIMinus`).
- Bounded `0..100` oscillators reflect around `50` ($c \rightarrow 100 - c$), and centered oscillators negate thresholds ($c \rightarrow -c$).
- Non-directional regime filters (`ADX`, `Volatility`, `Volume`) remain **identical** for both directions.

This cuts the search space in half and enforces structural symmetry across market directions.

---

## 2. Evolutionary Dynamics & Diversity

Each generation transforms the current population into the next through four mechanisms:

| Mechanism | Parameter(s) | Role in Search |
|---|---|---|
| **Selection** | `tournament_size` | Picks the best among `K` random candidates. Higher `K` increases selection pressure (faster convergence, higher risk of premature lock-in). |
| **Crossover** | `crossover_prob` | Swaps compatible subtrees and risk genes (`SL`, `TP`, trailing, breakeven) between two parents to recombine working building blocks. |
| **Mutation** | `mutation_prob` | Perturbs indicator periods, shift offsets, thresholds, operators, or replaces a subtree with a newly generated one to explore nearby variants. |
| **Elitism & HoF** | `elite_count`, `hall_of_fame_size` | Copies the top deduplicated individuals unchanged into the next generation (`elite_count`) and archives top structurally distinct strategies across all generations (`hall_of_fame_size`). |

### Avoiding Premature Convergence

In noisy financial time series, a standard single-population GA often collapses around one early local optimum within 10–15 generations. HelixQuant provides three diversity tools:

1. **Heterogeneous Island Model (`islands`):** Splits search into specialized sub-populations (e.g., trend-following vs. mean-reversion vs. breakout) with their own indicator subsets or fitness weights. Every `migration_interval` generations, islands exchange top individuals via `ring`, `all_to_all`, or `star` topologies using `crossover`, `clone`, or `hybrid` migration. See [Heterogeneous Island Model](islands.md).
2. **Periodic Fresh Blood (`fresh_blood_interval`, `fresh_blood_ratio`):** Replaces the worst fraction of the population with newly generated random strategies every `K` generations while protecting elites and the Hall of Fame.
3. **Stagnation Restart (`stagnation_generations`, `stagnation_replace_ratio`):** Detects when best fitness plateaus for `N` consecutive generations and triggers a larger fresh-blood wave to escape local optima.

### Scalar Fitness vs. Multi-Objective Pareto (`NSGA-II`)

- **Scalar Mode:** Combines weighted metrics (e.g., Sharpe, Calmar, Profit Factor, Equity $R^2$) minus constraint penalties (`in_sample.filters`: `min_trades`, `max_drawdown_pct`, `min_profit_factor`) and parsimony. Fast and focused, but sensitive to chosen weights.
- **NSGA-II Mode:** Optimizes multiple conflicting objectives simultaneously (e.g., maximize `calmar`, minimize `max_drawdown_pct`, minimize `node_count`) using non-dominated sorting and crowding distance. Instead of a single winner, it outputs a **Pareto Front** of non-dominated trade-offs.

---

## 3. Realistic Execution & Look-Ahead Prevention

Backtest credibility depends on execution assumptions. HelixQuant's `OnBarClose` engine simulates futures trading conservatively:

1. **Signal vs. Fill Separation:** Rules evaluated at the close of bar `i` never fill at `Close[i]`; orders are queued and filled at `Open[i + 1]`.
2. **Adverse Slippage & Exact Limits:** Entries, stop losses, trailing stops, and EOD/signal market exits pay `slippage_ticks * tick_size` against you; limit `TakeProfit` orders fill at the exact target price.
3. **Gap-Stop Handling:** If the next bar opens beyond an active Stop Loss (`Open <= SL` for Long, `Open >= SL` for Short), the trade exits immediately at `Open` plus slippage rather than pretending the stop price was available.
4. **Conservative Intrabar Tie-Break:** When both Stop Loss and Take Profit fall within the same bar's `[Low, High]` range, **Stop Loss always executes first**.
5. **Daily Mark-to-Market Metrics:** Sharpe, Sortino, and Calmar are computed from daily ending equity (realized + unrealized PnL per trading day) and annualized with $\sqrt{252}$, making ratios directly comparable across 5-minute, 15-minute, and 60-minute bars.

---

## 4. Anti-Overfitting & Validation Pipeline

Finding a strategy that looks great in-sample is easy; finding one that survives unseen data is the real problem.

```mermaid
flowchart LR
    T["Train (IS)<br/>Evolutionary Search"] --> V["Validation + Synthetics<br/>Rank Hall of Fame<br/>(Gaussian-Center Selection)"]
    V --> H["Holdout Test<br/>Final Unseen Metrics"]
    H --> MC["Monte Carlo<br/>Path & Stress Risk"]
    H --> SN["Parameter Sensitivity<br/>Plateau vs. Spike"]
    H --> SY["Synthetic Bank (.hqsynth)<br/>IS / Val / Test Distribution"]
```

### Why Train / Validation / Test?

Selecting the single highest-fitness strategy directly from **Train** creates **selection bias** (picking the luckiest curve-fit). Evaluating the `hall_of_fame` on a separate **Validation** slice filters out Train-only flukes, while the **Holdout Test** slice measures true out-of-sample performance on data touched neither by evolution nor by candidate selection.

### Interpreting Validation Diagnostics

- **Walk-Forward Analysis & `WFE`:** Repeatedly evolves on window $k$ (In-Sample) and tests immediately on window $k+1$ (Out-of-Sample), stitching all OOS equity together. **Walk-Forward Efficiency (`WFE`)** is the ratio of annualized OOS return to annualized IS return across folds:
  - `WFE >= 0.50` suggests the search pipeline generalizes well across shifting regimes.
  - `WFE <= 0` or wide divergence across folds indicates overfitting or regime fragility.
- **Monte Carlo (`Bootstrap` vs. `Permutation`):**
  - **Permutation (`with_replacement: false`):** Reorders the exact historical trades to measure sequence risk (how bad Max Drawdown could have been if the same wins and losses arrived in a worse order).
  - **Bootstrap (`with_replacement: true`):** Resamples `N` trades with replacement—optionally adding `extra_slippage_ticks_max` and `trade_skip_prob`—to estimate confidence bands (`P5`–`P95`) and probability of ruin (`prob_ruin`).
- **Parameter Sensitivity:** Perturbs indicator periods and SL/TP distances by `±10%` and `±20%`. Robust strategies sit on a **broad plateau** (`profitable_ratio` close to `1.0` and `sharpe_stability` near `1.0`); fragile over-optimized strategies sit on a narrow spike that collapses under small parameter shifts.
- **Synthetic Market Data Validation (`.hqsynth`):** Evaluates strategies across an ensemble of statistically validated alternative OHLCV paths (passing Kolmogorov-Smirnov, return ACF, and squared-return ACF² gates, with `same_time_of_day` bar/volume swapping and exact tick rounding). Because synthetic curves preserve real market microstructure without replaying the exact historical path:
  - During candidate selection (`rank_hof_by_synthetic: true`), HelixQuant can favor strategies whose real **Validation** metric sits near the **center of their synthetic bell curve** (`zscore`, `iqr`, `gaussian`, or `blend`) with a positive synthetic mean—filtering out single-path flukes while keeping **Test** untouched.
  - Across **IS, Validation, and Test**, comparing real performance against the synthetic mean and `P25`–`P75` bands reveals whether an edge is structural rather than path-specific. See [Synthetic Market Data Validation](validation.md#synthetic-market-data-validation-hqsynth).

---

## 5. Practical Checklist for Evaluating a Strategy

Before trusting a strategy from `report.html` for paper or live trading, check:

1. **IS $\rightarrow$ Val $\rightarrow$ Test Consistency:** Does Sharpe/Profit Factor degrade gracefully, or does it collapse in Test?
2. **Directional Balance (`Long` vs. `Short`):** In `LongShort` / `LongShortSymmetric`, are both sides contributing positively, or is one side carrying the entire PnL?
3. **Trade Count & Outlier Dependency:** Are there enough trades (`>= 100–200+`) across multiple years/months, and does the equity curve remain positive if the top few winning trades are removed?
4. **Sensitivity Plateau:** Do `±10%` / `±20%` perturbations stay profitable?
5. **Monte Carlo Stress:** Is `P5` still acceptable and `prob_ruin` near `0%` under extra slippage and skipped fills?
6. **Rule Simplicity:** Can you read the exported Markdown/NinjaScript rules and understand *why* the strategy should have an edge?
