# HelixQuant Roadmap & TODO

A living backlog of planned features, research ideas, and quality-of-life improvements for **HelixQuant**.

---

## High Priority (Requested)

### Indicators & Candlestick Patterns
- [x] **Additional Technical Indicators (52 technical + 11 patterns = 63 total):**
  - [x] **Implemented Batch 1 (10 added):** `Supertrend`, `Money Flow Index (MFI)`, `ZScoreClose`, `PPO`, `ATRPct`, `DIPlus` / `DIMinus`, `RelativeVolume`, `HighestPrev` / `LowestPrev` (with full Python & self-contained NinjaScript parity).
  - [x] **Implemented Batch 2 (10 added):** `HMA`, `KAMA`, `ParabolicSAR`, `VWAPUpper` / `VWAPLower`, `WilliamsR`, `ChaikinVolatility`, `SqueezeMomentum`, `IchimokuTenkan`, `IchimokuKijun` (with full Python & self-contained NinjaScript parity).
  - [ ] Remaining optional: `Ichimoku Senkou A/B`, `OBV`, `Floor / Camarilla Pivot Points`, `Opening Range Breakout (ORB)`.
- [x] **Candlestick Pattern Primitives (`SeriesDomain::Pattern`, 11 patterns):**
  - `BullishEngulfing` / `BearishEngulfing`
  - `Hammer` / `ShootingStar`
  - `Doji`, `InsideBar`, `OutsideBar`, `BullishThreeBarReversal` / `BearishThreeBarReversal`
  - `SessionGapUp` / `SessionGapDown` (relative to prior `day_index` close)

### Human-Readable Trading Session Hours (`HH:MM`)
- [x] **Time String Support in YAML:** Accept `"HH:MM"` strings (e.g., `"09:30"`, `"15:45"`, `"16:00"`) for `entry_start`, `entry_end`, and `eod_flat` alongside existing integer minutes (`570`, `945`, `960`) for full backward compatibility.
- [x] **Named Session Presets:** Built-in presets such as `RTH` (`09:30–16:00`), `ETH`, `NY_AM`, and `LONDON` (`FULL_DAY` also included; timezone metadata awareness remains optional future work).
- [x] **Multiple Intraday Windows:** Allow a list of active entry windows per day (e.g., `["09:30-11:30", "14:00-15:45"]`) to skip low-liquidity lunch chop.

### Additional Optimizer & Fitness Metrics
- [x] **Risk-Adjusted & Drawdown Metrics:**
  - `ulcer_index` & `martin_ratio` (Ulcer Performance Index)
  - `lake_ratio` (drawdown area vs. total equity area)
  - `recovery_factor` (`net_profit / max_dd_usd`)
  - `sqn` (Van Tharp System Quality Number)
  - `k_ratio` (equity curve slope consistency)
  - `omega_ratio` & `tail_ratio` (95th gain / 5th loss percentile)
  - `max_dd_duration_days` (longest underwater / stagnation period)
- [x] **Consistency & Balance Metrics:**
  - `monthly_win_rate` (% of profitable calendar months)
  - `directional_balance` (penalizes strategies in `LongShort` where profits come almost entirely from one side)
  - `payoff_ratio` (`avg_win / avg_loss`)
- [x] **Trade-Frequency & Outlier-Dependency Penalties:** Soft penalties or bounds for annualized trade frequency (`min_trades_per_year`, `max_trades_per_year`) and outlier-trade dependency (`net_profit_ex_top3`, `max_outlier_dependency_pct`).

### Graphical User Interface (Streamlit)
- [ ] **Visual YAML Config Builder:** Interactive sidebar/forms to configure instruments, session hours (`HH:MM`), indicator subsets, island topologies, fitness weights, and fresh-blood parameters without manually editing YAML.
- [ ] **Live Evolution Monitor:** Real-time streaming convergence charts (global fitness, per-island fitness, Fresh Blood events, AST node count) with progress metrics and graceful stop/cancel control.
- [ ] **Run & Strategy Explorer:** Filterable dashboard across all historical `runs/` and `strategies/rank_XX/` with side-by-side Plotly curves, Long/Short comparisons, readable AST rules, and one-click code exports (`.cs`, `.py`, `.md`, `.json`).
- [ ] **Interactive Portfolio Simulator:** Select Top-N strategies across multiple runs/instruments, adjust contract weights, and inspect live correlation heatmaps and combined equity/drawdown curves.
- [ ] **Standalone Synthetic Market Data Studio (Streamlit):** Independent Streamlit app (decoupled from the main HelixQuant evolution framework) to upload/select OHLCV CSVs, configure synthetic generation parameters (`count`, `keep`, `mode`, `tick_size`, thresholds), generate `.hqsynth`/CSV synthetic curves, and interactively visualize real vs. synthetic price paths, return distributions, and KS/ACF diagnostics.

---

## Validation & Anti-Overfitting

- [x] **Walk-Forward Report & CLI Integration:**
  - Honor `walk_forward.enabled: true` directly inside `helixquant run` (adding a per-strategy `Walk-Forward` sub-tab inside each Top-N strategy tab, respecting OOS lockbox boundaries).
  - Add per-fold IS vs. OOS summary table, `WFE` KPI card, IS vs. OOS fold chart & per-fold rules, `report_payload.json` persistence, `initial_capital` in `summary.json`, and automatic `exports/` in `helixquant walk-forward`.
- [ ] **Walk-Forward Matrix:** Grid evaluation across multiple `(n_splits, train_ratio)` combinations plus side-by-side Rolling vs. Anchored comparison.
- [x] **Cross-Market & Cross-Timeframe Validation:** Automatically re-test top evolved strategies on correlated instruments (e.g., `MNQ` → `MES`, `M2K`) or adjacent timeframes (`5m` ↔ `15m` ↔ `60m`) via `cross_validation:` in YAML (`Cross-Market` sub-tab in `report.html`) and standalone `helixquant cross-validate` CLI.
- [x] **Multiple-Testing & Overfitting Statistics (DSR / PSR & Benchmarks):**
  - [x] **Deflated Sharpe Ratio (DSR)** and **Probabilistic Sharpe Ratio (PSR)** adjusted for `total_evaluations`.
  - [ ] **Combinatorial Purged Cross-Validation (CPCV)** and **Probability of Backtest Overfitting (PBO)**.
  - [x] **Random-Entry & Noise-Bar Benchmarks:** Compare evolved strategies against random entries using the same SL/TP/session structure (`benchmarks.random_entry_simulations` in Rust/`rayon`).
  - [x] **Buy & Hold (Risk-Adjusted) & Directional Random-Entry Benchmarks:** Overlay Buy & Hold equity/Sharpe/Calmar/Return-on-Exposure in reports and benchmark Long/Short/All strategies against same-direction random entries.
- [x] **Synthetic Market Data Generator & Multi-Period Validation (Rust):**
  - [x] **Rust Core Generator (`crates/genetic_core/src/data/synthetic.rs`):** Adapted to `MarketData` with `SwapMode::Any` and `SwapMode::SameTimeOfDay` (swapping OHLC + `volume` within matching `minutes_of_day`), exact `tick_size` rounding, KS/ACF/ACF² statistical validation, and parallel `rayon` generation.
  - [x] **Step 1 — Compact Binary Persistence (`.hqsynth`) & PyO3 Evaluator:** Save/load synthetic curve banks in a single compact binary `.hqsynth` file (JSON header + contiguous binary `O/H/L/C/V` arrays sharing timestamps/session metadata with the source CSV, plus optional `--export-csv` to dump individual curves) and expose parallel `generate_synthetic_datasets` / `evaluate_on_synthetics` (IS/Val/Test slices) via `genetic_py` and `engine.py`.
  - [x] **Step 2 — CLI Commands (`generate-synthetic`, `validate-synthetic`):** Generate reusable `.hqsynth` curve banks once (`--count`, `--keep`, `--mode same_time_of_day`, `--tick-size`) and validate any existing `genome.json` across **IS, Val, and Test** against synthetic mean/median/percentiles.
  - [x] **Step 3 — `helixquant run` Integration & HTML Report:** Optional `synthetic_validation:` YAML block to rank/filter `hall_of_fame` (using Validation + saved synthetic curves while keeping real `Test` untouched) and render a Real vs. Synthetic distribution comparison chart/table per period in `report.html`.
  - [x] **Step 4 — Documentation:** Document the synthetic generator (`SwapMode::Any` vs. `SameTimeOfDay`, KS/ACF/ACF² statistical tests, `.hqsynth` format), CLI commands, YAML config, and recommended post-evolution validation workflow in `docs/` (`validation.md`, `cli.md`, `configuration.md`) and `README.md` (`mkdocs build --strict`).

---

## Backtester, Execution & Risk Management

- [ ] **Limit & Stop-Market Entry Orders:** Support breakout stop entries (e.g., `High[1] + N ticks`) and pullback limit entries in addition to `OnBarClose` market fills.
- [ ] **Dynamic Position Sizing & Daily Circuit Breakers:**
  - Fixed-fractional risk `%` per trade (contracts dynamically sized from Stop Loss distance).
  - Equity-based compounding / notional-leverage sizing (e.g., % of current equity for multi-year Spot Crypto `BTCUSD` & ETF `SPY` backtests).
  - ATR-normalized volatility targeting.
  - `max_daily_loss` and `max_trades_per_day` intraday risk limits.
- [ ] **Percentage / Basis-Points Commissions (`commission_bps`):** Support percentage/bps fee models alongside flat `commission_per_side` USD for accurate multi-year Spot Crypto and Equity/ETF simulations.
- [ ] **Partial Exits / Scale-Out:** Close a fraction of contracts at target #1 (e.g., 1R) while letting the remainder trail.
- [x] **Full Time-Based Exit (`max_bars_in_trade`) Optimization & Export:** Extend existing `grammar.max_bars_range` with dedicated `mutate_risk` mutation (plus toggling `None` vs. bounded bars), optional pure time-exit mode (`allow_pure_time_exit` without mandatory SL/TP), **NinjaScript `.cs` exporter support**, and `sensitivity.rs` perturbation.
- [ ] **Volatility-Scaled Slippage:** Model increased slippage during high-ATR bars or market open/close minutes.

---

## Evolutionary Engine & Strategy Diversity

- [ ] **Multi-Timeframe (MTF) Context:** Combine fast-timeframe entry triggers (e.g., `5m`) with higher-timeframe trend/regime filters (`60m` or `Daily` resampled without look-ahead bias).
- [x] **Top-N & Rust HoF Rule/Behavioral Deduplication:** Deduplicate Rust `Hall of Fame` by `rule_hash` (keeping only the highest-fitness SL/TP variant per rule) and deduplicate Python Top-N strategies by `rule_hash` and daily PnL correlation (`top_n_dedup_rules`, `top_n_max_correlation`) so report tabs represent distinct trading edges.
- [ ] **In-Evolution Fitness Sharing / Phenotypic Deduplication:** Penalize or deduplicate correlated daily PnL curves *during* evolution generations and inside Hall of Fame maintenance.
- [ ] **Warm-Start / Seeded Populations:** Seed Generation 0 from previously saved `best_genome.json` strategies or user-defined templates.
- [x] **Oversampled Initial Generation (Gen-0 Filtering):** Generate a much larger Generation 0 (e.g., via `initial_population_size` or a multiplier), evaluate all initial candidates, and select only the top percentage (or `population_size` survivors) to seed Generation 1, keeping `population_size` constant from Generation 1 onward.
- [ ] **Selective Parameter Fine-Tuning (`helixquant tune`):** Load an existing `genome.json`, lock its AST rule structure (and any user-pinned parameters), and run genetic/evolutionary optimization strictly over a chosen subset of parameters (indicator periods, shifts, thresholds, SL/TP/trailing/breakeven/`max_bars_in_trade`, or session windows).
- [ ] **Checkpointing & Resume:** Periodically checkpoint population state during long runs so interrupted experiments can resume cleanly.

---

## Portfolio, Exporters & Workflow UX

- [ ] **Multi-Strategy Portfolio Builder (`helixquant portfolio`):** CLI command to select Top-N strategies from one or multiple runs inside `runs/` (across islands or instruments like `MES` + `MNQ`) and build a combined portfolio with a daily PnL correlation matrix, combined equity/drawdown curve, equal or risk-parity contract weights, and a unified HTML report.
- [ ] **Additional Code Exporters:**
  - TradingView **Pine Script** (v5/v6)
  - MultiCharts / TradeStation **EasyLanguage / PowerLanguage**
  - **QuantConnect Lean** (Python)
- [x] **Self-Contained Indicator Implementations in NinjaScript (`.cs`):** Implement HelixQuant's exact Rust indicator formulas (`builtins.rs`) directly inside the exported NinjaScript `.cs` strategy (instead of calling NinjaTrader's built-in `EMA`/`RSI`/`ATR`/`ADX`/`MACD`/etc.) so NinjaScript execution matches the Rust backtester identically without indicator-formula drift.
- [x] **NinjaScript Export Verification & Parity Fixes:** Verify exported `.cs` strategies inside NinjaTrader 8 (Strategy Analyzer) against HelixQuant's Rust backtest trade-for-trade across `OnBarClose` fills, `Breakeven`, `TrailingStop` (ticks & `AtrMultiple`), `max_bars_in_trade`, `allowed_days_mask`, `EodFlatTime`, overnight sessions, and `LongShortSymmetric`, and fix any discrepancies found.
- [x] **Run-Named Strategy Exports:** Derive exported strategy names and NinjaTrader `.cs` class/file names from the parent run/strategy folder name (sanitized to a valid identifier, e.g., `<run_name>_rank_01`) instead of using a generic default name.
- [ ] **Run Comparator (`helixquant compare`):** Generate a unified leaderboard & comparison report across multiple historical runs in `runs/`.
- [x] **Expanded CLI UX & Strategy Browser (`helixquant runs`, `show`, richer `--help`):** Add commands to list historical runs and evolved Top-N strategies in a Rich table (sortable/filterable by OOS Sharpe, Net Profit, PF, DD, direction, date), inspect a strategy's readable rules/metrics/seeds directly in terminal (`helixquant show`), and enrich `--help` with subcommand examples.
- [x] **Pre-Run Evolution Summary Banner:** Print a structured Rich summary at the start of `helixquant run` and `walk-forward` showing key GA parameters (generations, population size, Gen-0 multiplier, islands/topology/migration, fitness mode, direction, session hours, and resolved seed).
- [x] **Cleaner Pre-Run Banner & In-Place Retry Progress:** Redesign the startup summary panel in `cli.py` for cleaner alignment and readability, and update seed-retry status (`Retry N/...`) in place (overwriting the previous status line instead of appending a new scrolling line on every retry).
- [x] **Strict Upfront YAML Config Validation (`helixquant validate` + Pre-Run Checks):** Reject unknown/misspelled YAML keys (`extra="forbid"`), invalid `enabled_indicators` or fitness metric names, missing `csv_path`, inverted min/max ranges, or invalid `elite_count`/`population_size`/island overrides **before** execution starts, printing clean formatted validation errors instead of Python tracebacks.
- [ ] **Project Landing Page on GitHub Pages:** Create a dedicated public project website/showcase (custom landing page or enhanced `docs/index.md` hero) featuring project overview, Rust+Python architecture highlights, sample Plotly report screenshots/live demo, benchmarks, quickstart, and direct links to documentation and repository.
- [x] **Full English Localization (`cli.py`, HTML Reports, Starter Configs):** Translate all remaining Spanish strings in Typer CLI help/output messages (`cli.py`), HTML report tabs/tables/chart titles (`reporting/html_builder.py`, `reporting/charts.py`), and starter YAML comments (`configs/*.yaml`) to consistent English (optionally allowing `report_language: en | es` later).
- [ ] **MCP Server for AI Agents:** Expose HelixQuant over Model Context Protocol (`FastMCP`) with typed tools (`list_indicators`, `inspect_csv`, `run_backtest`, async `start_evolution` / `get_run_status`, `list_runs`, `export_strategy`), path/resource guardrails, and compact JSON outputs for autonomous strategy research.

---

## Data Pipeline & Market Context

- [x] **Dataset Date-Range Filtering (`data.start_date` / `data.end_date`):** Optional start/end date bounds (e.g., `"2022-01-01"`, `"2025-12-31"`) to slice the loaded OHLCV dataset before computing Train/Validation/Test splits or Walk-Forward windows; when omitted (`null`), use the full dataset as today.
- [ ] **Binary / Parquet Dataset Caching & Auto-Resampling:** Cache parsed OHLCV datasets for instant startup and resample raw lower-timeframe data (e.g., `1m` → `5m`, `15m`, `60m`, `Daily`) on the fly.
- [ ] **Economic News Blackout Filter:** Optional macro-event calendar CSV (FOMC, CPI, NFP) to block new entries or flatten positions around scheduled volatility spikes.
- [ ] **Verify Synthetic Generation Against Original HTML:** Cross-check `.hqsynth` synthetic curve generation and statistical checks against the original reference HTML (`synthetic_vs_original.html`).
- [ ] **MT5 CSV Export Support (`<DATE>\t<TIME>...`):** Support MetaTrader 5 tab/semicolon-separated OHLCV exports directly in `crates/genetic_core/src/data/csv_loader.rs`.

---

## Diagnostics, Strategy Registry & Live Lifecycle

- [ ] **Regime-Stratified Performance Diagnostics:** Automatically break down PnL, Win Rate, and Sharpe by volatility regime (Low/Mid/High ATR) and trend regime (Trending vs. Ranging ADX).
- [x] **Indicator & Gene Importance Report:** Aggregate indicator, operator, and stop-type frequencies across the Hall of Fame to reveal which signals consistently drive edge.
- [ ] **SQLite / DuckDB Strategy Registry:** Persistent catalog of evolved strategies across all runs with tags, notes, and lifecycle states (`candidate`, `incubating`, `paper`, `live`, `retired`).
- [ ] **Live / Paper vs. Backtest Drift Monitor:** Import NinjaTrader 8 / broker execution logs and compare actual fills, slippage, and PnL against theoretical HelixQuant backtest execution over the same dates.
- [ ] **Overnight Batch Runner & Notifications (`helixquant batch`):** Queue multiple configs or random seeds sequentially overnight and send completion summaries via Telegram, Discord, or Webhook.

---

## Testing & Quality Assurance

### Backtest Engine & Metrics (`crates/genetic_core/src/backtest/`)
- [x] **Breakeven & Trailing Stop Tests:** Verify exact trigger thresholds, offset handling, monotonic trailing ratcheting (never moves backward), and `j + 1` next-bar activation for both Long and Short.
- [x] **ATR Stops, Time Stops & Signal Exits:** Test `StopSpec::AtrMultiple` tick-rounding, `max_bars` forced exit, and `exit_long` / `exit_short` queuing on bar `i` close with `Open[i + 1]` fill + slippage.
- [x] **Short-Side, Gap & Session Edge Cases:** Explicit Short gap-stop (`Open >= SL`), Short conservative tie-break (SL before TP), `contracts > 1` scaling, overnight windows (`entry_start_min > entry_end_min`), `allowed_days_mask` day filtering, and open-at-end-of-data MTM behavior.
- [x] **Metrics Edge Cases (`metrics.rs`):** Verify 0 trades, 1 trade, all-win / all-loss runs, and zero-variance daily equity (Sharpe, Sortino, Calmar, Profit Factor, Equity $R^2$ without NaN/Inf).

### Genetic Engine & AST Operators (`crates/genetic_core/src/evolution/`, `genome/`)
- [x] **Operator Invariant Fuzz/Property Tests:** Run 1,000+ crossover and mutation cycles verifying `max_depth`, `max_nodes`, `max_shift`, domain type-safety, `enabled_indicators` whitelist, and `sl_ticks_range` / `tp_ticks_range` / `allow_*` bounds are never violated.
- [x] **Elitism, HoF & Penalty Tests:** Assert elites never regress in scalar mode (even with Fresh Blood / Stagnation active), HoF retains the all-time best without duplicate `structural_hash`es, and `min_trades` / `max_drawdown_pct_limit` / `parsimony_coeff` penalties behave deterministically.
- [x] **Island Model Coverage:** Test `clone` migration mode, `star` / `all_to_all` topologies, and per-island `stagnation_generations` + `grammar`/`fitness` override isolation.

### Indicators & Data Loader (`crates/genetic_core/src/indicators/`, `data/`)
- [x] **Full 32-Indicator Reference & No-Lookahead Tests:** Add numerical reference tests for remaining indicators (`StochK`/`StochD`, `CCI`, `ROC`, `Donchian*`, `Keltner*`, `BBWidth`, `ATRSMA`, `VolumeSMA`, `BarRange`) and verify appending/mutating future bars `> i` never alters values at bar `i`.
- [x] **CSV & Split Edge Cases:** Malformed rows, non-monotonic timestamps, short datasets, and `anchored: true` Walk-Forward window boundaries.

### Python CLI, Runner & Exporter Parity (`tests/python/`)
- [x] **CLI End-to-End Tests:** Cover `helixquant walk-forward`, `helixquant backtest`, `helixquant report`, and `helixquant export` (all 5 formats) via `CliRunner`.
- [x] **Expanded Rust ↔ Python Parity Tests:** Verify exact trade-for-trade parity when strategies use `Breakeven`, `TrailingStop`, `AtrMultiple` SL/TP, `exit_long`/`exit_short` rules, `max_bars`, `ShortOnly`, and overnight sessions (plus NinjaScript `.cs` output checks).
- [x] **Runner Edge Cases:** Test `val_pct=0.0`, `top_n_strategies > len(hall_of_fame)`, and `run_walk_forward_experiment` (`anchored=false`, 2-fold CLI run).

---

## Notes & Future Ideas

- [ ] _(Add new ideas here as they come up)_
