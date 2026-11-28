# GeneTrader Roadmap & TODO

A living backlog of planned features, research ideas, and quality-of-life improvements for **GeneTrader**.

---

## High Priority (Requested)

### Indicators & Candlestick Patterns
- [ ] **Additional Technical Indicators:**
  - Trend / Smoothing: `Supertrend`, `Ichimoku Cloud` (Tenkan, Kijun, Senkou A/B), `Hull Moving Average (HMA)`, `KAMA`, `Parabolic SAR`.
  - Momentum / Volume / Volatility: `Williams %R`, `OBV`, `Money Flow Index (MFI)`, `Chaikin Volatility`, `Squeeze Momentum` (Bollinger inside Keltner).
  - Structural Levels: `Floor / Camarilla Pivot Points`, `Opening Range Breakout (ORB)` highs/lows, and `VWAP` standard deviation bands.
- [ ] **Candlestick Pattern Primitives (Boolean / Signal Domain):**
  - `BullishEngulfing` / `BearishEngulfing`
  - `PinBar` / `Hammer` / `ShootingStar` (configurable wick-to-body ratio)
  - `Doji`, `InsideBar`, `OutsideBar`, `ThreeBarReversal`
  - `SessionGapUp` / `SessionGapDown` (relative to prior session close)

### Human-Readable Trading Session Hours (`HH:MM`)
- [ ] **Time String Support in YAML:** Accept `"HH:MM"` strings (e.g., `"09:30"`, `"15:45"`, `"16:00"`) for `entry_start`, `entry_end`, and `eod_flat` alongside existing integer minutes (`570`, `945`, `960`) for full backward compatibility.
- [ ] **Named Session Presets:** Built-in presets such as `RTH` (`09:30–16:00`), `ETH`, `NY_AM`, and `LONDON` (plus timezone metadata awareness).
- [ ] **Multiple Intraday Windows:** Allow a list of active entry windows per day (e.g., `["09:30-11:30", "14:00-15:45"]`) to skip low-liquidity lunch chop.

### Additional Optimizer & Fitness Metrics
- [ ] **Risk-Adjusted & Drawdown Metrics:**
  - `ulcer_index` & `martin_ratio` (Ulcer Performance Index)
  - `lake_ratio` (drawdown area vs. total equity area)
  - `recovery_factor` (`net_profit / max_dd_usd`)
  - `sqn` (Van Tharp System Quality Number)
  - `k_ratio` (equity curve slope consistency)
  - `omega_ratio` & `tail_ratio` (95th gain / 5th loss percentile)
  - `max_dd_duration_days` (longest underwater / stagnation period)
- [ ] **Consistency & Balance Metrics:**
  - `monthly_win_rate` (% of profitable calendar months)
  - `directional_balance` (penalizes strategies in `LongShort` where profits come almost entirely from one side)
  - `payoff_ratio` (`avg_win / avg_loss`)
  - Soft penalties or bounds for annualized trade frequency and outlier-trade dependency (e.g., PnL excluding top 3–5 trades)

### Graphical User Interface (Streamlit)
- [ ] **Visual YAML Config Builder:** Interactive sidebar/forms to configure instruments, session hours (`HH:MM`), indicator subsets, island topologies, fitness weights, and fresh-blood parameters without manually editing YAML.
- [ ] **Live Evolution Monitor:** Real-time streaming convergence charts (global fitness, per-island fitness, Fresh Blood events, AST node count) with progress metrics and graceful stop/cancel control.
- [ ] **Run & Strategy Explorer:** Filterable dashboard across all historical `runs/` and `strategies/rank_XX/` with side-by-side Plotly curves, Long/Short comparisons, readable AST rules, and one-click code exports (`.cs`, `.py`, `.md`, `.json`).
- [ ] **Interactive Portfolio Simulator:** Select Top-N strategies across multiple runs/instruments, adjust contract weights, and inspect live correlation heatmaps and combined equity/drawdown curves.

---

## Validation & Anti-Overfitting

- [ ] **Walk-Forward Report & CLI Integration:**
  - Honor `walk_forward.enabled: true` directly inside `genetrader run`.
  - Add per-fold IS vs. OOS summary table, `WFE` KPI card, fold-by-fold tabs/charts, `report_payload.json` persistence, automatic `exports/`, and per-generation progress updates.
- [ ] **Walk-Forward Matrix:** Grid evaluation across multiple `(n_splits, train_ratio)` combinations plus side-by-side Rolling vs. Anchored comparison.
- [ ] **Cross-Market & Cross-Timeframe Validation:** Automatically re-test top evolved strategies on correlated instruments (e.g., `MNQ` → `MES`, `NQ`, `ES`) or adjacent timeframes (`5m` ↔ `15m`) to reject curve-fitted rules.
- [ ] **Multiple-Testing & Overfitting Statistics:**
  - **Deflated Sharpe Ratio (DSR)** and **Probabilistic Sharpe Ratio (PSR)** adjusted for `total_evaluations`.
  - **Combinatorial Purged Cross-Validation (CPCV)** and **Probability of Backtest Overfitting (PBO)**.
  - **Random-Entry & Noise-Bar Benchmarks:** Compare evolved strategies against random entries using the same SL/TP/session structure and shuffled-return synthetic bars.

---

## Backtester, Execution & Risk Management

- [ ] **Limit & Stop-Market Entry Orders:** Support breakout stop entries (e.g., `High[1] + N ticks`) and pullback limit entries in addition to `OnBarClose` market fills.
- [ ] **Dynamic Position Sizing & Daily Circuit Breakers:**
  - Fixed-fractional risk `%` per trade (contracts dynamically sized from Stop Loss distance).
  - ATR-normalized volatility targeting.
  - `max_daily_loss` and `max_trades_per_day` intraday risk limits.
- [ ] **Partial Exits / Scale-Out:** Close a fraction of contracts at target #1 (e.g., 1R) while letting the remainder trail.
- [ ] **Volatility-Scaled Slippage:** Model increased slippage during high-ATR bars or market open/close minutes.

---

## Evolutionary Engine & Strategy Diversity

- [ ] **Multi-Timeframe (MTF) Context:** Combine fast-timeframe entry triggers (e.g., `5m`) with higher-timeframe trend/regime filters (`60m` or `Daily` resampled without look-ahead bias).
- [ ] **Behavioral / Phenotypic Deduplication:** Deduplicate Hall of Fame and Top-N strategies by daily PnL / trade-overlap correlation (not just AST `structural_hash`) so every report tab represents a genuinely distinct trading edge.
- [ ] **Warm-Start / Seeded Populations:** Seed Generation 0 from previously saved `best_genome.json` strategies or user-defined templates.
- [ ] **Checkpointing & Resume:** Periodically checkpoint population state during long runs so interrupted experiments can resume cleanly.

---

## Portfolio, Exporters & Workflow UX

- [ ] **Multi-Strategy Portfolio Builder:** Combine uncorrelated Top-N strategies across islands or instruments (`MES` + `MNQ`) with a daily PnL correlation matrix, combined equity/drawdown curve, and risk-parity/equal weights.
- [ ] **Additional Code Exporters:**
  - TradingView **Pine Script** (v5/v6)
  - MultiCharts / TradeStation **EasyLanguage / PowerLanguage**
  - **QuantConnect Lean** (Python)
- [ ] **Run Comparator (`genetrader compare`):** Generate a unified leaderboard & comparison report across multiple historical runs in `runs/`.

---

## Data Pipeline & Market Context

- [ ] **Binary / Parquet Dataset Caching & Auto-Resampling:** Cache parsed OHLCV datasets for instant startup and resample raw lower-timeframe data (e.g., `1m` → `5m`, `15m`, `60m`, `Daily`) on the fly.
- [ ] **Economic News Blackout Filter:** Optional macro-event calendar CSV (FOMC, CPI, NFP) to block new entries or flatten positions around scheduled volatility spikes.

---

## Diagnostics, Strategy Registry & Live Lifecycle

- [ ] **Regime-Stratified Performance Diagnostics:** Automatically break down PnL, Win Rate, and Sharpe by volatility regime (Low/Mid/High ATR) and trend regime (Trending vs. Ranging ADX).
- [ ] **Indicator & Gene Importance Report:** Aggregate indicator, operator, and stop-type frequencies across the Hall of Fame to reveal which signals consistently drive edge.
- [ ] **SQLite / DuckDB Strategy Registry:** Persistent catalog of evolved strategies across all runs with tags, notes, and lifecycle states (`candidate`, `incubating`, `paper`, `live`, `retired`).
- [ ] **Live / Paper vs. Backtest Drift Monitor:** Import NinjaTrader 8 / broker execution logs and compare actual fills, slippage, and PnL against theoretical GeneTrader backtest execution over the same dates.
- [ ] **Overnight Batch Runner & Notifications (`genetrader batch`):** Queue multiple configs or random seeds sequentially overnight and send completion summaries via Telegram, Discord, or Webhook.

---

## Notes & Future Ideas

- [ ] _(Add new ideas here as they come up)_
