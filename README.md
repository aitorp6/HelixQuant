<p align="center">
  <img src="docs/assets/logo.png" alt="HelixQuant Logo" width="560" />
</p>

# HelixQuant 🧬

A high-performance, extensible **genetic trading strategy generator** built with a **Rust** evolutionary/backtesting core (`genetic_core` + `genetic_py` via PyO3/Maturin) and a **Python** orchestration, configuration, reporting, and code-export layer (`helixquant`).

Designed specifically for **CME futures** (e.g., `MES`, `MNQ`, `ES`, `NQ`) with strict no-lookahead execution, anti-overfitting validation, interactive Plotly HTML reports, and one-click export to standalone Python and **NinjaTrader 8 (NinjaScript C#)**.

---

## Key Highlights

- **Hybrid Rust + Python Architecture:** Heavy computation (CSV parsing, indicator calculation, bitset AST evaluation, futures bar-by-bar backtesting, evolutionary search, Walk-Forward, Monte Carlo, and parameter sensitivity) runs in compiled Rust with zero-serialization PyO3 bindings (`helixquant._engine`).
- **Strongly-Typed Genetic Programming (STGP):** Strategies evolve as typed Abstract Syntax Trees (`BoolExpr`) grouped by semantic domain (`Price`, `Oscillator100`, `OscillatorCentered`, `Volatility`, `Volume`, `Pattern`)—preventing dimensional mismatches like comparing `RSI` against `Close`.
- **Fast Bitset Evaluation & Caching:** Indicators are cached once in `IndicatorCache`; boolean leaves evaluate into packed `Vec<u64>` bitsets (`BitSeries`), enabling `AND`/`OR`/`NOT` tree evaluation over hundreds of thousands of bars in microseconds.
- **Deterministic Parallelism:** Uses `rayon` with per-individual `ChaCha8Rng` seeds derived from `(global_seed, generation, index)` for 100% reproducible parallel runs.
- **Realistic Futures Backtester (`OnBarClose`):**
  - Signals computed at bar `i` close execute at `Open[i+1]` with tick rounding and adverse slippage.
  - Exact contract multipliers (`MES`: `$5/pt`, `MNQ`: `$2/pt`, `BTCUSD`/`SPY`, etc.) and round-trip commissions.
  - Conservative intrabar resolution (Stop Loss checked before Take Profit when both fall inside `[Low, High]`), opening gap protection, ATR/Ticks/R:R stops, trailing stop, breakeven trigger, `max_bars_in_trade` (including optional pure time-exit mode), and flexible intraday session presets, `"HH:MM"` strings, multiple `entry_windows`, and EOD flat rules.
  - Annualized daily-return Sharpe, Sortino, and Calmar ratios, plus Profit Factor, SQN, Martin/Lake/K/Omega/Tail ratios, Ulcer Index, Recovery Factor, Monthly Win Rate, Directional Balance, Outlier Dependency (`net_profit_ex_top3`), MAE/MFE, and Long/Short breakdowns.
- **Dual Optimization Modes:** Weighted **Scalar Fitness** (with parsimony pressure and trade/drawdown constraints) or **Multi-Objective NSGA-II** (fast non-dominated sorting + crowding distance).
- **Heterogeneous Island Model:** Run multiple semi-isolated sub-populations with different indicator sets, grammars, mutation rates, and fitness objectives, exchanging and crossing top strategies across islands every `K` generations (`ring`, `all_to_all`, or `star` topologies).
- **Anti-Overfitting Validation Suite:**
  - Chronological Train (IS) / Validation / Holdout (OOS) splitting.
  - Rolling & Anchored **Walk-Forward Analysis** with Walk-Forward Efficiency (WFE) and stitched OOS equity.
  - **Synthetic Market Data (`.hqsynth`):** Parallel Rust generator (`Any` and `SameTimeOfDay` bar-swapping) with KS/ACF/ACF² statistical tests and multi-period IS/Val/Test validation & filtering.
  - **Benchmarks & Multiple-Testing:** Probabilistic & Deflated Sharpe Ratio (**PSR** / **DSR**), **Buy & Hold**, and directional **Random Entry** simulations.
  - Parallel **Monte Carlo** simulation (with/without replacement, random trade skipping, and extra slippage stress).
  - **Parameter Sensitivity** testing ($\pm 10\%$, $\pm 20\%$ perturbation on indicators and risk levels).
- **Extensible by Design:** Plugin traits for indicators (`IndicatorPlugin`), versioned JSON/YAML genome schemas (`schema_version: "1.0"`), metric registry by name, modular Plotly chart builders, and a decorator-based exporter registry (`@register_exporter`).

---

## Architecture

```mermaid
flowchart LR
    YAML["YAML Config\n(Pydantic v2)"] --> CLI["Python CLI / Runner\n(Typer + Rich)"]
    CSV["OHLCV CSVs\n(data/*.csv)"] --> RustCore
    CLI --> PyO3["genetic_py\n(PyO3 + Maturin)"]
    PyO3 --> RustCore["genetic_core (Rust)\n• SoA MarketData & CSV Loader\n• IndicatorRegistry (63 built-ins) & Cache\n• Typed AST (STGP) & BitSeries\n• OnBarClose Futures Backtester\n• Scalar GA + NSGA-II (Rayon)\n• Walk-Forward, Monte Carlo, Sensitivity\n• Synthetic Curves (.hqsynth) & Benchmarks"]
    RustCore --> Artifacts["Run Artifacts\n(runs/<timestamp>_<name>/)"]
    Artifacts --> Reports["Interactive HTML Report\n(Plotly)"]
    Artifacts --> Exporters["Pluggable Exporters\n• JSON / YAML / Readable MD\n• Python Standalone\n• NinjaScript (NT8 C#)"]
```

### Repository Structure

```text
.
├── Cargo.toml                     # Rust workspace (genetic_core + genetic_py)
├── pyproject.toml                 # Python package & Maturin build config
├── configs/
│   ├── instruments.yaml           # CME instrument presets (MES, MNQ, ES, NQ)
│   ├── mnq_15m_quick.yaml         # Fast MNQ 15-min starter config (uses included sample CSV)
│   ├── mnq_15m_islands.yaml       # Heterogeneous 3-island symmetric search
│   ├── mnq_15m_intraday.yaml      # MNQ 15-min RTH intraday NSGA-II config
│   └── local/                     # Gitignored personal configs
├── data/
│   ├── MNQ_15min_2024_2026_sample.csv  # Included 2024-2026 MNQ 15m sample (65,820 bars)
│   └── local/                     # Gitignored personal/full OHLCV CSVs
├── crates/
│   ├── genetic_core/              # Pure Rust core library (48 unit/integration tests)
│   │   └── src/
│   │       ├── data/              # UTF-8 BOM/CRLF CSV loader, SoA MarketData, splits
│   │       ├── indicators/        # IndicatorPlugin trait, IndicatorRegistry, IndicatorCache
│   │       ├── genome/            # Typed AST, BitSeries, Ramped Half-and-Half, simplifier
│   │       ├── backtest/          # Futures OnBarClose simulator & daily metrics
│   │       ├── evolution/         # Scalar GA, NSGA-II, typed operators, Rayon engine
│   │       └── validation/        # Walk-Forward, Monte Carlo, Sensitivity
│   └── genetic_py/                # PyO3 native extension module (`helixquant._engine`)
├── python/helixquant/
│   ├── cli.py                     # Typer + Rich CLI
│   ├── config.py                  # Pydantic v2 YAML schemas
│   ├── engine.py                  # Typed wrapper around helixquant._engine
│   ├── runner.py                  # End-to-end experiment & Walk-Forward orchestration
│   ├── reporting/                 # Modular Plotly chart builders & self-contained HTML
│   └── exporters/                 # BaseExporter registry, JSON/YAML/MD, Python, NinjaScript
├── docs/                          # Architecture, implementation plan & extension guide
├── data/                          # Place OHLCV CSV files here (CSVs git-ignored)
└── tests/python/                  # Pytest suite (config, CLI, HTML reports, Rust-Python parity)
```

---

## Prerequisites & Installation

- **Python** `>= 3.11`
- **Rust & Cargo** (tested with `rustc 1.95.0` / `cargo 1.95.0`)

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install Python dependencies and Maturin
pip install maturin "pydantic>=2.7" "typer>=0.12" "rich>=13.7" "plotly>=5.22" pyyaml numpy pandas pytest

# 3. Compile the Rust PyO3 extension in release mode
maturin develop --release
```

Verify the installation:

```bash
helixquant indicators
```

---

## Market Data Format

Place your OHLCV CSV files in `data/` (note: `data/*.csv` is excluded in `.gitignore` so large datasets are not committed).

Expected CSV columns (UTF-8 with or without BOM, CRLF or LF line endings supported):

```csv
Time,Open,High,Low,Close,Volume
2020-01-01 18:15:00,4046.75,4049.25,4044,4048.75,1777
```

Built-in instrument presets in [`configs/instruments.yaml`](configs/instruments.yaml):

| Symbol | Tick Size | Point Value | Commission / Side | Default Slippage |
|---|---:|---:|---:|---:|
| `MES` | `0.25` | `$5.00` | `$0.95` | `1` tick |
| `MNQ` | `0.25` | `$2.00` | `$0.95` | `1` tick |
| `ES` | `0.25` | `$50.00` | `$2.25` | `1` tick |
| `NQ` | `0.25` | `$20.00` | `$2.25` | `1` tick |
| `MBT` | `5.0` | `$0.10` | `$1.75` | `1` tick |
| `BTC` | `5.0` | `$5.00` | `$6.00` | `1` tick |
| `BTCUSD` | `0.01` | `$1.00` | `$0.00` | `1` tick |
| `SPY` | `0.01` | `$1.00` | `$0.00` | `1` tick |

You can also define a custom inline `instrument` block directly in any experiment YAML config.

---

## CLI Quickstart

### 1. Inspect available indicators, datasets, and configs

```bash
# List all 63 registered Rust indicators & candlestick patterns and their semantic domains
helixquant indicators

# Inspect the included sample CSV dataset using the Rust parser
helixquant inspect data/MNQ_15min_2024_2026_sample.csv

# Strictly validate a YAML config (schema, indicators, metrics, paths) before running
helixquant validate configs/mnq_15m_quick.yaml

# Generate a visual, self-contained HTML explainer of any YAML config
helixquant explain configs/mnq_15m_islands.yaml -o config_explained.html
```

### 2. Run a full genetic evolution experiment

```bash
helixquant run configs/mnq_15m_quick.yaml

# Override evolution seed from CLI with a fresh random seed or fixed integer
helixquant run configs/mnq_15m_quick.yaml --seed random
helixquant run configs/mnq_15m_quick.yaml --seed 12345
```

This runs:
1. Evolution on the chronological **Train (In-Sample)** split (resolved random seeds are saved to `config.yaml` and `summary.json` so every run remains reproducible).
2. Candidate evaluation/selection on **Validation** (`validation.enabled: true`).
3. Out-of-sample evaluation on **Test (Holdout)**.
4. **Monte Carlo** simulation and **Parameter Sensitivity** analysis.
5. Artifact generation under `runs/<timestamp>_<experiment_name>/`:
   - `config.yaml` — Resolved configuration snapshot
   - `summary.json` — IS/Val/OOS metrics and split boundaries
   - `hall_of_fame.json` & `pareto_front.json` — Top evolved strategies
   - `best_genome.json` — Serialized winning strategy genome
   - `history.csv` — Generation-by-generation evolutionary stats
   - `monte_carlo.json` & `sensitivity.json` — Robustness data
   - `report.html` — Self-contained interactive Plotly HTML report
   - `exports/` — Winning strategy exported to `.json`, `.md`, `.py`, and `.cs`

### 3. Run Walk-Forward Analysis

```bash
helixquant walk-forward configs/mnq_15m_quick.yaml
helixquant walk-forward configs/mnq_15m_quick.yaml --seed random
```

Evolves across rolling or anchored folds, computes Walk-Forward Efficiency (`WFE`), stitches the out-of-sample equity curve, runs Monte Carlo on combined OOS trades, and builds `report.html`.

### 4. Browse Runs, Backtest, Regenerate Reports, or Export Any Genome

```bash
# List historical runs and evolved Top-N strategies in a sortable Rich table
helixquant runs

# Inspect a specific run/strategy's rules, metrics, and seeds directly in terminal
helixquant show runs/<run_dir>

# Re-run a saved genome on any CSV dataset
helixquant backtest runs/<run_dir>/best_genome.json --csv data/MNQ_15min_2024_2026_sample.csv --instrument MNQ

# Cross-validate a saved genome across correlated markets or timeframes
helixquant cross-validate runs/<run_dir>/best_genome.json --target MES:data/local/MES_PriceData_15min.csv --target M2K:data/local/M2K_PriceData_15min.csv -o cross_report.html

# Regenerate the HTML report from saved payload
helixquant report runs/<run_dir>

# Export a genome to NinjaScript (NT8 C#), Python standalone, Markdown, YAML, or JSON
helixquant export runs/<run_dir>/best_genome.json -f ninjascript -o MyStrategy.cs --name MyStrategy
helixquant export runs/<run_dir>/best_genome.json -f python -o my_strategy.py
helixquant export runs/<run_dir>/best_genome.json -f readable -o my_strategy.md
```

### 5. Synthetic Market Data (`.hqsynth`) & Statistical Validation

```bash
# Generate a compact binary synthetic curve bank (passing KS/ACF/ACF^2 thresholds)
helixquant generate-synthetic data/MNQ_15min_2024_2026_sample.csv -o data/mnq_synth.hqsynth --count 100 --keep 30 --mode same_time_of_day

# Validate any evolved genome across IS, Val, and Test against the synthetic bank
helixquant validate-synthetic runs/<run_dir>/best_genome.json --bank data/mnq_synth.hqsynth

# Compare statistical properties (KS, ACF, ACF^2) between real and synthetic bars
helixquant compare-synthetic data/MNQ_15min_2024_2026_sample.csv --bank data/mnq_synth.hqsynth

# Verify synthetic methodology & statistical diagnostics
helixquant verify-methodology data/MNQ_15min_2024_2026_sample.csv
```

---

## Configuration Reference (YAML)

Experiments and Walk-Forward runs are driven by a single YAML file validated via Pydantic v2 (`python/helixquant/config.py`). Ready-to-use templates are included in `configs/`:

- [`configs/mnq_15m_quick.yaml`](configs/mnq_15m_quick.yaml) — Fast scalar GA starter on the included `MNQ` 15-min sample (2024–2026)
- [`configs/mnq_15m_islands.yaml`](configs/mnq_15m_islands.yaml) — Heterogeneous 3-island `LongShortSymmetric` search (`trend`, `mean_reversion`, `breakout`) with cross-island migration
- [`configs/mnq_15m_intraday.yaml`](configs/mnq_15m_intraday.yaml) — Intraday RTH NSGA-II search on `MNQ` 15-min sample

*(Place your private CSVs in `data/local/` and personal configs in `configs/local/` — both directories are gitignored).*

### Full Annotated Example

```yaml
experiment_name: mnq_15m_example
output_dir: runs

# Either a preset name from configs/instruments.yaml ("MES", "MNQ", "ES", "NQ")
# or an inline dictionary with custom specs:
instrument: MNQ
# instrument:
#   symbol: MYM
#   tick_size: 1.0
#   point_value: 0.5
#   commission_per_side: 0.62
#   slippage_ticks: 1

data:
  csv_path: data/MNQ_15min_2024_2026_sample.csv
  symbol: null           # Optional override; inferred from filename if omitted
  start_date: null       # Optional inclusive start bound ("YYYY-MM-DD" or "YYYY-MM-DD HH:MM:SS")
  end_date: null         # Optional inclusive end bound ("YYYY-MM-DD" or "YYYY-MM-DD HH:MM:SS")
  synthetic_bank_path: null

grammar:
  max_depth: 4           # Maximum AST depth
  max_nodes: 14          # Maximum boolean/leaf nodes per expression tree
  max_shift: 3           # Maximum bar lookback shift [0..max_shift]
  allow_exit_rules: true # Evolve signal-based exit_long/exit_short trees in addition to SL/TP
  direction: LongShort   # "LongOnly" | "ShortOnly" | "LongShort" | "LongShortSymmetric"
  session_preset: null   # Optional: "RTH" | "ETH" | "NY_AM" | "LONDON" | "FULL_DAY"
  entry_start_min: 570   # Minute (0..1439) or "HH:MM" string ("09:30"); overnight if start > end
  entry_end_min: 945     # 945 or "15:45"
  entry_windows: []      # Optional multiple windows, e.g. ["09:30-11:30", "14:00-15:45"]
  eod_flat_min: 960      # 960 or "16:00" forced EOD close; set to null to hold overnight
  allowed_days_mask: 127 # Bitmask Mon=1, Tue=2, Wed=4, Thu=8, Fri=16, Sat=32, Sun=64 (31=Mon-Fri, 127=All)
  sl_ticks_range: [12, 64]
  tp_ticks_range: [16, 128]
  allow_tick_stops: true   # Set false (with allow_atr_stops: true) for ATR/R:R-only stops
  allow_atr_stops: true
  allow_trailing: true
  allow_breakeven: true
  max_bars_range: null   # Optional [min_bars, max_bars] time stop, e.g. [10, 80]
  allow_pure_time_exit: false  # Allow strategies with max_bars_in_trade and no SL/TP
  enabled_indicators: [] # Empty = all 63 built-ins; or list e.g. ["Close", "EMA", "RSI", "ATR"]

in_sample:
  pct: 0.60              # Chronological In-Sample fraction (0 < pct)
  fitness:
    mode: scalar         # "scalar" | "nsga2"
    scalar_weights:      # Used when mode == "scalar"
      - { metric: sharpe, weight: 0.40 }
      - { metric: calmar, weight: 0.30 }
      - { metric: profit_factor, weight: 0.20 }
      - { metric: equity_r2, weight: 0.10 }
    nsga2_objectives:    # Used when mode == "nsga2"
      - { metric: calmar, direction: maximize }
      - { metric: max_drawdown_pct, direction: minimize }
      - { metric: node_count, direction: minimize }
    parsimony_coeff: 0.005 # Bloat penalty per AST node (scalar mode)
  filters:
    min_trades: 30       # Minimum trades required to avoid infeasibility penalty
    max_drawdown_pct: 30.0
    min_profit_factor: null
    min_trades_per_year: null
    max_trades_per_year: null
    max_outlier_dependency_pct: null  # Max % of net profit from top 3 trades
    synthetic:
      enabled: false     # Filter/rank against data.synthetic_bank_path
      ranking_mode: zscore  # "zscore" | "iqr" | "gaussian" | "blend"
      ranking_metric: sharpe  # "sharpe" | "net_profit" | "calmar" | "profit_factor"
      max_zscore: 1.0
      min_trades: 5
      min_pf_quantile: null  # "mean" | "median" | "p25" | "p10"
      min_pf: 1.0

validation:
  enabled: true
  pct: 0.20              # Validation fraction (in_sample.pct + validation.pct < 1.0)
  filters:
    enabled: false       # false = evaluate-only (keep IS ranking); true = apply Val filters

test:
  enabled: false         # false = Holdout Test is never evaluated or touched
  show_in_report: false

backtest:
  initial_capital: 25000.0
  contracts: 1
  warmup_bars: 60        # Bars skipped before signals are allowed

evolution:
  population_size: 80
  initial_population_multiplier: 1.0  # >1.0 oversamples Gen-0 and keeps top population_size
  live_metrics: ["fitness", "sharpe", "trades"]  # Metrics shown in CLI progress bar per generation
  generations: 25
  crossover_prob: 0.75
  mutation_prob: 0.30
  tournament_size: 3
  elite_count: 4         # Deduplicated elites kept per generation (scalar mode)
  hall_of_fame_size: 10
  seed: 42               # Fixed int for reproducible runs, or null / "random" for a fresh random seed per run
  fresh_blood_interval: 0      # Inject random immigrants every K gens (0 = disabled)
  fresh_blood_ratio: 0.15      # Fraction of worst individuals replaced periodically
  stagnation_generations: 0    # Trigger larger fresh-blood wave after N flat gens (0 = disabled)
  stagnation_replace_ratio: 0.50  # Fraction replaced on stagnation (elites always protected)

islands:
  enabled: false         # Set true to evolve multiple heterogeneous sub-populations
  migration_interval: 5  # Migrate/cross every K generations
  migration_count: 2     # Top individuals sent per migration event
  topology: ring         # "ring" | "all_to_all" | "star"
  migration_mode: crossover  # "crossover" (inter-island hybrid) | "clone" | "hybrid"
  islands:
    - name: trend
      population_size: 30
      mutation_prob: 0.25
      grammar:           # Partial override merged onto top-level grammar
        enabled_indicators: ["Close", "EMA", "SMA", "ADX"]
      fitness:           # Optional per-island fitness override
        scalar_weights:
          - { metric: calmar, weight: 0.6 }
          - { metric: sharpe, weight: 0.4 }
    - name: mean_reversion
      population_size: 30
      mutation_prob: 0.35
      grammar:
        enabled_indicators: ["Close", "RSI", "BBUpper", "BBLower", "VWAP"]

walk_forward:
  enabled: false
  n_splits: 5
  train_ratio: 0.70      # Used when in_sample_bars / out_of_sample_bars are null
  in_sample_bars: null   # Optional fixed IS window length in bars
  out_of_sample_bars: null
  anchored: false        # false = rolling window, true = expanding anchored IS

monte_carlo:
  enabled: true
  simulations: 1000
  with_replacement: true # false = trade-order permutation only
  extra_slippage_ticks_max: 1
  trade_skip_prob: 0.02  # Probability of randomly dropping fills (0.0..0.99)
  ruin_dd_pct: 30.0
  seed: 42               # Fixed int, or null / "random" for a fresh random seed per run

sensitivity:
  enabled: true
  perturbation_pcts: [-0.2, -0.1, 0.1, 0.2]

benchmarks:
  enabled: true
  random_entry_simulations: 200
  include_buy_and_hold: true
  include_random_entry: true
  include_dsr: true
  seed: 42

cross_validation:
  enabled: false
  align_dates: true
  targets: []              # e.g. [{ name: "MES 15m", instrument: MES, csv_path: data/local/MES_PriceData_15min.csv }]

top_n_strategies: 5      # Save & render tabs for the top N strategies (1..50)
top_n_dedup_rules: true  # Deduplicate Top-N by rule_hash
top_n_max_correlation: 0.85  # Max daily PnL correlation among Top-N tabs (null = off)
retry_until_top_n: false
max_seed_retries: 5
export_formats: ["json", "readable", "python", "ninjascript"]
plotly_include_js: true  # true = fully offline HTML; "cdn" = smaller HTML via CDN
```

### Section Notes

- **Time & Day Filters (`grammar`):** `entry_start_min`, `entry_end_min`, and `eod_flat_min` accept either integer **minutes from midnight** (`570 = 09:30`, `945 = 15:45`, `960 = 16:00`) or `"HH:MM"` strings (`"09:30"`, `"15:45"`, `"16:00"`). You can also use a `session_preset` (`RTH`, `ETH`, `NY_AM`, `LONDON`, `FULL_DAY`) or define multiple intraday `entry_windows` (e.g., `["09:30-11:30", "14:00-15:45"]`). If `entry_start_min > entry_end_min` (e.g., `"18:00"` to `"09:30"`), an overnight entry window is allowed. `allowed_days_mask` is a 7-bit mask where Monday=`1`, Tuesday=`2`, Wednesday=`4`, Thursday=`8`, Friday=`16`, Saturday=`32`, Sunday=`64` (`31` = Mon–Fri, `127` = all days).
- **Available Fitness Metrics (`fitness`):** Any of the following snake_case metric names can be used in `scalar_weights` or `nsga2_objectives`:
  `sharpe`, `sortino`, `calmar`, `profit_factor`, `sqn`, `net_profit`, `equity_r2`, `max_drawdown_pct`, `max_drawdown_usd`, `win_rate`, `expectancy`, `node_count`, `trade_count`, `ulcer_index`, `martin_ratio`, `lake_ratio`, `recovery_factor`, `k_ratio`, `omega_ratio`, `tail_ratio`, `max_dd_duration_days`, `monthly_win_rate`, `directional_balance`, `payoff_ratio`.
- **Scalar vs. NSGA-II:** Set `fitness.mode: scalar` to optimize a single weighted score (with deduplicated elitism), or `fitness.mode: nsga2` to evolve a non-dominated Pareto front balancing multiple competing objectives (e.g., `calmar` vs. `max_drawdown_pct` vs. `node_count`).
- **Symmetric Long/Short (`LongShortSymmetric`):** Evolves only the Long entry/exit rules and derives the Short side automatically via semantic AST mirroring (`>` $\leftrightarrow$ `<`, `BBUpper` $\leftrightarrow$ `BBLower`, `RSI < 30` $\leftrightarrow$ `RSI > 70`, `CCI < -100` $\leftrightarrow$ `CCI > 100`), while keeping non-directional regime filters (`ADX`, `ATR`, `Volume`) identical for both sides.
- **Walk-Forward Windows:** When `in_sample_bars` and `out_of_sample_bars` are omitted (`null`), `helixquant walk-forward` automatically sizes `n_splits` windows across your dataset according to `train_ratio`.

---

## Built-in Indicators & Patterns (63 Series Across 6 Domains)

| Domain | Indicators |
|---|---|
| `Price` | `Open`, `High`, `Low`, `Close`, `SMA`, `EMA`, `WMA`, `HMA`, `KAMA`, `ParabolicSAR`, `BBUpper`, `BBMid`, `BBLower`, `KeltnerUpper`, `KeltnerLower`, `DonchianHigh`, `DonchianLow`, `VWAP`, `VWAPUpper`, `VWAPLower`, `PrevSessionHigh`, `PrevSessionLow`, `Supertrend`, `HighestPrev`, `LowestPrev`, `IchimokuTenkan`, `IchimokuKijun` |
| `Oscillator100` | `RSI`, `ADX`, `StochK`, `StochD`, `DIPlus`, `DIMinus`, `MFI` |
| `OscillatorCentered` | `MACDLine`, `MACDSignal`, `MACDHist`, `ROC`, `CCI`, `ZScoreClose`, `PPO`, `WilliamsR`, `ChaikinVolatility`, `SqueezeMomentum` |
| `Volatility` | `BarRange`, `ATR`, `ATRSMA`, `BBWidth`, `ATRPct` |
| `Volume` | `Volume`, `VolumeSMA`, `RelativeVolume` |
| `Pattern` | `BullishEngulfing`, `BearishEngulfing`, `Hammer`, `ShootingStar`, `Doji`, `InsideBar`, `OutsideBar`, `BullishThreeBarReversal`, `BearishThreeBarReversal`, `SessionGapUp`, `SessionGapDown` |

---

## Exporters

- **`json` / `yaml`**: Portable structured representation (`schema_version: "1.0"`) for re-importing into `helixquant backtest` or `helixquant export`.
- **`readable` (`.md`)**: Human-readable strategy sheet with entry/exit pseudocode, risk settings, session filters, and performance metrics.
- **`python` (`.py`)**: Self-contained NumPy/Pandas script implementing identical indicator math and `OnBarClose` futures accounting (verified against Rust in automated parity tests).
- **`ninjascript` (`.cs`)**: Ready-to-compile NinjaTrader 8 `Strategy` class with `Calculate.OnBarClose`, `[NinjaScriptProperty]` parameters, `SetStopLoss`/`SetProfitTarget`/`SetTrailStop`, `max_bars_in_trade` time exits, session time/window filters, EOD exit, run-derived class/file naming, and **self-contained inline indicator formulas** matching Rust identically (without relying on NT8 built-in indicators).

---

## Extending HelixQuant

See [`docs/extending.md`](docs/extending.md) and [`docs/architecture.md`](docs/architecture.md) for detailed instructions on adding:
1. **New Rust Indicators:** Implement `IndicatorPlugin` and register one line in `IndicatorRegistry::with_builtins()`.
2. **New Fitness Metrics:** Add a field to `BacktestMetrics` and a branch in `MetricName` (`evolution/fitness.rs`).
3. **New Exporters (e.g., PineScript, MQL5):** Subclass `BaseExporter` with `@register_exporter("format")` in `python/helixquant/exporters/`.
4. **New Report Charts:** Add a Plotly figure builder in `python/helixquant/reporting/charts.py` and include it in `html_builder.py`.

---

## Running Tests

```bash
# Rust core tests (data parsing, indicator accuracy, backtester edge cases,
# deterministic evolution, NSGA-II, Monte Carlo, Walk-Forward)
cargo test --workspace

# Python suite (configs, CLI, HTML report generation, NinjaScript validation,
# and exact Rust vs. exported Python standalone parity)
.venv/bin/pytest tests/python -v
```

---

## Documentation Website

Full English documentation lives under `docs/` and is built with **Material for MkDocs** (`mkdocs.yml`) into a standalone static website with client-side search and Mermaid diagrams:

```bash
# 1. Install the docs dependency (if not already installed in .venv)
.venv/bin/pip install "mkdocs-material>=9.5"
# Or, with the virtual environment activated:
# pip install -e ".[docs]"

# 2. Live local preview with auto-reload (http://127.0.0.1:8000)
.venv/bin/mkdocs serve

# 3. Export the static website to ./site/ (open ./site/index.html or host anywhere)
.venv/bin/mkdocs build --strict
```

### Automatic GitHub Pages Deployment

A GitHub Actions workflow (`.github/workflows/docs.yml`) is included to build and deploy `site/` automatically on every push to `main` or `master`:

1. Push the repository to GitHub.
2. Open **Settings → Pages** in your GitHub repository.
3. Under **Build and deployment → Source**, select **GitHub Actions**.

---

## Disclaimer

This software is provided strictly for **quantitative research, backtesting, and educational purposes**. Historical and simulated performance does not guarantee future results. Always validate exported strategies thoroughly in a paper/simulated trading environment before deploying live capital.
