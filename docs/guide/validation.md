# Backtesting & Anti-Overfitting Validation

## Futures Execution Model (`OnBarClose`)

The backtester (`crates/genetic_core/src/backtest/engine.rs`) is strictly free of look-ahead bias and mirrors NinjaTrader 8 `Calculate.OnBarClose` semantics:

1. **Signal vs. Fill Timing:** Entry and signal-exit rules evaluated at bar `i` close are queued and executed at `Open[i + 1]`.
2. **Tick Rounding & Slippage:**
   - Entries and stop/market exits pay adverse slippage (`slippage_ticks * tick_size`), rounded to `tick_size`.
   - Limit `TakeProfit` orders fill at the exact target price without adverse slippage.
3. **Commissions:** `2 * commission_per_side * contracts` is deducted per round-trip trade.
4. **Intrabar Order Management (per bar `j`):**
   - **Gap Check:** If a position carried from an earlier bar opens beyond its active stop (`Open[j] <= SL` for Long, `Open[j] >= SL` for Short), it exits immediately at `Open[j]` plus adverse slippage.
   - **Conservative Tie-Break:** If both Stop Loss and Take Profit fall inside `[Low[j], High[j]]`, **Stop Loss always executes first**.
   - **Breakeven & Trailing Updates:** Evaluated after checking the bar's existing stop, so updated stop levels take effect starting on bar `j + 1`.
   - **Intraday EOD Flat & Max Bars:** If `eod_flat_min` is configured and `minutes_of_day[j] >= eod_flat_min`, the position is closed at `Close[j]` plus adverse slippage (and new entries are blocked on EOD bars).
5. **Daily Mark-to-Market Metrics:** Daily ending equity (realized + unrealized PnL at each `day_index` close) is used to compute annualized Sharpe, Sortino, and Calmar ratios (`sqrt(252)`), making metrics comparable across 5m, 15m, and 60m timeframes.

---

## Chronological 3-Stage Pipeline (`in_sample` / `validation` / `test`)

In `helixquant run`, the dataset is split chronologically into three stages with independent controls:

- **`in_sample` (`pct: 0.60`):** Evolutionary search runs exclusively on this earliest block using `in_sample.fitness` and `in_sample.filters` (`min_trades`, `max_drawdown_pct`, `min_profit_factor`, and optional `synthetic` center filter).
- **`validation` (`enabled: true`, `pct: 0.20`):** All candidates in the Hall of Fame are evaluated on the Validation slice:
  - When `validation.filters.enabled: false` (evaluate-only), HelixQuant **preserves the In-Sample fitness ranking** and simply computes Validation metrics.
  - When `validation.filters.enabled: true`, candidates are filtered/ranked using `validation.filters` (`min_trades`, `min_profit_factor`, `min_net_profit`, `min_sharpe`, `min_calmar`, `max_drawdown_pct`, and/or `synthetic`).
- **`test` (`enabled: false` by default):** Held-out remainder (`1 - in_sample.pct - validation.pct`). When `test.enabled: false`, Test is **never evaluated or touched at all**. When `test.enabled: true` and `test.show_in_report: false`, it stays sealed in OOS Lockbox Mode until `--reveal-oos`.

---

## Walk-Forward Analysis

HelixQuant supports Walk-Forward analysis in two complementary modes:

1. **Per-Strategy Walk-Forward in `helixquant run` (`walk_forward.enabled: true`):**
   - Evaluates each evolved Top-N strategy across `n_splits` rolling (`anchored: false`) or expanding (`anchored: true`) IS/OOS windows and renders a dedicated **`Walk-Forward` sub-tab** inside each strategy's tab in `report.html` (saving `strategies/rank_XX/walk_forward.json`).
   - **OOS Lockbox safe:** when `test.show_in_report` is `false`, Walk-Forward windows run strictly over `Train + Val` so the holdout `Test` slice stays untouched.
2. **Full Walk-Forward Re-Evolution (`helixquant walk-forward`):**
   - Re-evolves a fresh strategy on each rolling/anchored IS window to validate whether the evolutionary pipeline itself consistently discovers profitable out-of-sample rules.
   - **Outputs:** per-fold `is_metrics`, `oos_metrics`, and `best_genome`, stitched `combined_oos_equity` / `combined_oos_metrics`, **Walk-Forward Efficiency (`WFE`)**, `report_payload.json`, automatic `exports/`, and an IS vs. OOS fold comparison table + per-fold rules in `report.html`.

---

## Monte Carlo Stress Testing

Implemented in `crates/genetic_core/src/validation/monte_carlo.rs` and parallelized with `rayon`:

- **Bootstrap (`with_replacement: true`):** Samples `N` trades with replacement across `simulations` runs to estimate confidence bands (`P5`, `P25`, `P50`, `P75`, `P95`) for equity and Max Drawdown.
- **Permutation (`with_replacement: false`):** Randomly reorders the exact trade sequence (preserving final PnL when stress is 0 while measuring path-dependent drawdown risk).
- **Execution Stress:**
  - `extra_slippage_ticks_max`: Adds random extra adverse slippage `0..=max` ticks per trade.
  - `trade_skip_prob`: Randomly omits fills (simulating missed limit/latency fills).
- **Risk Summaries:** Computes `prob_positive` and `prob_ruin` (probability of hitting `ruin_dd_pct`).

---

## Cross-Market & Cross-Timeframe Validation

Tests whether an evolved strategy's edge transfers across correlated instruments (e.g., `MNQ` → `MES`, `M2K`) or adjacent timeframes (`5m` ↔ `15m` ↔ `60m`) without re-optimizing rules or stops:

- **In `helixquant run` (`cross_validation.enabled: true`):** Evaluates each Top-N strategy against `cross_validation.targets`, saves `strategies/rank_XX/cross_validation.json`, and renders a **`Cross-Market` sub-tab** in `report.html` with normalized `%` return curves, Sharpe retention, and a `PASS` / `MIXED` / `FAIL` verdict.
- **OOS Lockbox safe:** When `align_dates: true` and `test.show_in_report` is `false`, target CSVs are sliced to the same timestamp window as `Train + Val`.
- **Standalone CLI:** Run `helixquant cross-validate <genome.json> --target MES:data/local/MES_PriceData_15min.csv ...` anytime on saved strategies.

---

## Parameter Sensitivity Analysis

`crates/genetic_core/src/validation/sensitivity.rs` perturbs the selected strategy by `perturbation_pcts` (default `[-20%, -10%, +10%, +20%]`) across two dimensions independently:

1. All indicator periods/parameters inside the AST (clamped to valid `ParamSpec` bounds).
2. Stop Loss and Take Profit distances.

It reports `profitable_ratio` (fraction of perturbed variants remaining net profitable) and `sharpe_stability` (average perturbed Sharpe divided by base Sharpe), exposing fragile over-optimized parameters at a glance.

---

## Synthetic Market Data Validation (`.hqsynth`)

HelixQuant includes a Rust-native synthetic OHLCV generator (`crates/genetic_core/src/data/synthetic.rs`) that creates statistically faithful alternative market paths while preserving real market microstructure:

- **Bar Swapping Modes (`SwapMode`):**
  - `any`: replaces `(1 - keep)` of relative bars (`O/H/L/C` + `Volume`) with random bars from the dataset.
  - `same_time_of_day`: swaps each selected bar **only with bars sharing the exact same `minutes_of_day`** (preserving intraday seasonality for any timeframe: 5m, 15m, 60m, etc.).
- **Exact Tick Rounding (`tick_size`):** rounds synthetic `O/H/L/C` prices to exact instrument ticks (e.g. `0.25` for `MNQ`/`MES`) while enforcing `High >= max(O, C)` and `Low <= min(O, C)`.
- **3-Gate Statistical Validation:** each synthetic curve is accepted only if it passes Kolmogorov-Smirnov (`KS_P = 0.95`), return autocorrelation (`ACF > 0.80`, 20 lags), and squared-return autocorrelation (`ACF² > 0.80`, volatility clustering).
- **Compact Binary Bank (`.hqsynth`):** stores shared timestamps/session columns once followed by contiguous `f64` OHLCV arrays for fast parallel loading (with optional `--export-csv` to inspect individual curves).

### Recommended Post-Evolution Workflow

1. Generate a reusable `.hqsynth` bank once with `helixquant generate-synthetic`.
2. Evolve strategies on **real In-Sample (`Train`)** data (avoiding in-generation synthetic evaluation to prevent ~100× compute overhead and overfitting to generator artifacts).
3. Validate evolved strategies across **IS (Train), OOS (Val), and Test** via `helixquant validate-synthetic` or by enabling `synthetic_validation:` in YAML, checking whether real `Test` performance aligns with the synthetic distribution (mean, median, P25–P75).

### End-to-End Example

```bash
# 1. Generate a reusable bank of 50 synthetic curves (same time-of-day swaps, exact 0.25 tick)
helixquant generate-synthetic data/MNQ_15min_2024_2026_sample.csv \
  -o data/local/synthetic/mnq_15m_50.hqsynth \
  --count 50 \
  --keep 0.85 \
  --mode same_time_of_day \
  --tick-size 0.25 \
  --seed 42

# (Optional) Also export individual CSVs for visual inspection:
#   add --export-csv data/local/synthetic/mnq_15m_csv/

# 2. Validate any previously evolved strategy across IS, Val, and Test
helixquant validate-synthetic runs/<run_dir>/best_genome.json \
  --bank data/local/synthetic/mnq_15m_50.hqsynth \
  --instrument MNQ \
  --train-pct 0.70 \
  --val-pct 0.20
```

To run synthetic validation automatically during `helixquant run` (and render Real vs. Synthetic boxplots in `report.html`), set `data.synthetic_bank_path` and enable `synthetic` inside `in_sample.filters` and/or `validation.filters`:

```yaml
data:
  csv_path: data/MNQ_15min_2024_2026_sample.csv
  synthetic_bank_path: data/local/synthetic/mnq_15m_50.hqsynth

retry_until_top_n: false      # If true, re-run evolution with new random seeds until top_n_strategies are filled
max_seed_retries: 5           # Maximum extra random-seed runs when retry_until_top_n is true

in_sample:
  pct: 0.60
  filters:
    min_trades: 30
    max_drawdown_pct: 30.0
    min_profit_factor: 1.0
    min_equity_r2: null         # Optional: e.g. 0.80
    min_k_ratio: null           # Optional: e.g. 1.0
    max_dd_duration_days: null  # Optional: e.g. 90
    max_ulcer_index: null
    max_lake_ratio: null
    min_sqn: null
    min_directional_balance: null
    synthetic:
      enabled: false            # Set true to require IS (Train) synthetic center
      ranking_mode: zscore
      ranking_metric: sharpe
      max_zscore: 1.5
      min_trades: 5
      min_pf_quantile: null     # Optional: null | mean | median | p25 | p10
      min_pf: 1.0
  strict_discard: false         # Also supported directly on in_sample

validation:
  enabled: true
  pct: 0.20
  filters:
    enabled: true
    min_trades: 5
    min_profit_factor: null     # Optional real-Val floor (e.g. 1.05)
    min_net_profit: null        # Optional real-Val floor (e.g. 0.0)
    min_sharpe: null
    min_calmar: null
    max_drawdown_pct: null
    min_equity_r2: null
    min_k_ratio: null
    max_dd_duration_days: null
    max_ulcer_index: null
    max_lake_ratio: null
    min_sqn: null
    min_directional_balance: null
    synthetic:
      enabled: true
      ranking_mode: zscore      # zscore | iqr | gaussian | blend
      ranking_metric: sharpe    # sharpe | net_profit | calmar | profit_factor
      max_zscore: 1.0
      min_trades: 5
      min_pf_quantile: null     # Optional: null | mean | median | p25 | p10
      min_pf: 1.0
  strict_discard: false         # If true, discard non-passing HoF candidates even if < top_n_strategies remain

test:
  enabled: false                # false = Test is never evaluated or touched
  show_in_report: false
```

### Synthetic HoF Ranking Modes (`validation.filters.synthetic.enabled: true`)

All modes first enforce a **quality gate** on Validation: `total_trades >= min_trades`, a **positive synthetic mean** (`mean > 0`, or `mean > 1.0` for `profit_factor`), and optionally a **synthetic Profit Factor quantile floor** (`min_pf_quantile: p25` with `min_pf: 1.0` requires at least 75% of synthetic Validation curves to be profitable), preventing losing or fragile strategies from entering the Top-N even if centered.

| `ranking_mode` | Criterion | Behavior |
|---|---|---|
| `zscore` *(default)* | $\lvert\text{real} - \mu_{\text{synth}}\rvert / \sigma_{\text{synth}} \le \text{max\_zscore}$ | Prioritizes strategies whose real Validation metric sits within $\pm \text{max\_zscore}\cdot\sigma$ of the synthetic bell-curve center, ranked by highest $\mu_{\text{synth}}$. If fewer than `top_n_strategies` pass, remaining positive candidates are ordered by closeness to the center ($-\lvert z\rvert$). |
| `iqr` | $P_{25} \le \text{real} \le P_{75}$ | Outlier-robust interquartile center gate (central 50% of synthetic curves), ranked by highest $\mu_{\text{synth}}$ with closeness fallback. |
| `gaussian` | $\mu_{\text{synth}} \cdot \exp(-0.5 z^2)$ | Continuous Gaussian bell weighting with no hard cutoff: rewards both high synthetic mean and proximity to $z \approx 0$. |
| `blend` | $0.5 \cdot \text{real} + 0.5 \cdot \mu_{\text{synth}}$ | Simple 50/50 average of real Validation metric and synthetic Validation mean. |

In all modes, the **Test** split remains untouched during evolution and ranking.

- **`retry_until_top_n: true`** (with `max_seed_retries: 5` or `null` / `"unlimited"`): When `rank_hof_by_synthetic: true` and an evolution run yields fewer than `top_n_strategies` passing (and deduplicated/uncorrelated) strategies, HelixQuant automatically launches additional evolution runs with fresh random seeds, **accumulating** passing strategies into a shared pool until `top_n_strategies` is filled or `max_seed_retries` is reached (if `null` / `"unlimited"`, it keeps retrying until `top_n_strategies` is reached). If zero candidates pass after all retries under `strict_discard: true`, HelixQuant returns the single best fallback candidate with an explicit warning in the CLI and HTML report.

---

## Benchmarks & Anti-Overfitting Statistics (DSR, Buy & Hold, Random Entry)

HelixQuant evaluates three complementary anti-overfitting benchmarks **independently on each active split** (`IS (Train)`, `Validation (OOS)`, and `Test` when unlocked) via `crates/genetic_core/src/validation/benchmarks.rs`:

### 1. Probabilistic & Deflated Sharpe Ratio (PSR / DSR)

Following Bailey & López de Prado, standard Sharpe ratios can be inflated both by **non-normal return tails** (negative skewness / fat tails) and **multiple testing** (evaluating thousands of candidates during evolution).

From the strategy's daily equity returns $r_t$ over $T$ trading days, Rust computes sample daily Sharpe $\widehat{SR}$, skewness $\gamma_3$, raw kurtosis $\gamma_4$, and the Sharpe standard error:

$$\sigma_{\widehat{SR}} = \sqrt{\frac{1 - \gamma_3 \widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2}{T - 1}}$$

- **Probabilistic Sharpe Ratio ($\text{PSR}(0)$):** Probability that the true Sharpe exceeds $0$:
  $$\text{PSR}(0) = \Phi\!\left(\frac{\widehat{SR}}{\sigma_{\widehat{SR}}}\right) \times 100\%$$
  *(Also computed against Buy & Hold's daily Sharpe as $\text{PSR vs B\&H}$).*
- **Deflated Sharpe Ratio ($\text{DSR}$):** Adjusts the null threshold $SR_0$ upward for $N = \text{total\_evaluations}$ trials:
  $$SR_0 = \sigma_{\text{trials}} \left[(1 - \gamma)\Phi^{-1}\!\left(1 - \frac{1}{N}\right) + \gamma\Phi^{-1}\!\left(1 - \frac{1}{Ne}\right)\right], \qquad \text{DSR} = \Phi\!\left(\frac{\widehat{SR} - SR_0}{\sigma_{\widehat{SR}}}\right) \times 100\%$$

!!! note "Interpreting DSR in In-Sample vs. Out-of-Sample"
    - **In-Sample (`IS`):** $N$ equals `total_evaluations` from the genetic search. Because GA candidates are correlated mutations rather than $N$ strictly independent strategies, In-Sample DSR acts as a **strict conservative lower bound** (especially on short datasets).
    - **Out-of-Sample (`Validation` / `Test`):** Because no optimization is performed on OOS splits, $N = 1$ ($SR_0 = 0$), so $\text{DSR} = \text{PSR}$ directly measures statistical significance on unseen data ($\ge 95\%$ = strong).

### 2. Buy & Hold Benchmark

Simulates buying `contracts` at the first post-warmup bar's open (`Open[warmup_bars] + slippage`) and closing at the end of the slice (`Close[n - 1] - slippage`) with the same commission schedule, producing full `BacktestMetrics`, a daily equity curve overlay, and **`strategy_exposure_pct`** (% of bars the strategy is actually in the market vs. 100% for Buy & Hold).

- **Intraday strategies (`5m` / `15m`):** Typically hold `5%–25%` exposure and skip overnight moves, so comparing **risk-adjusted ratios (`Sharpe`, `Calmar`, `Max DD%`)** is far more meaningful than raw `Net Profit`.
- **Daily / Swing strategies (`1D`, e.g., `SPY` or `BTCUSD`):** Exposure and holding horizon are closer to Buy & Hold, so outperforming (or matching with substantially lower drawdown) in `Sharpe` and `Calmar` is a key sanity check.

### 3. Random Entry Benchmark

Measures how much alpha comes from the **AST entry rules** versus the **risk/session structure alone** (`StopLoss`, `TakeProfit`, `Breakeven`, `TrailingStop`, `max_bars_in_trade`, session hours, and `allowed_days_mask`):

- Runs $M$ parallel simulations (`benchmarks.random_entry_simulations`, default `200`) in Rust/`rayon` using `ChaCha8Rng`.
- Each simulation samples the **exact same count of `Long` and `Short` entries** uniformly at random from valid session bars and executes them through the exact same `OnBarClose` engine (`run_backtest_with_signals`).
- Works uniformly for `LongOnly`, `LongShort`, `LongShortSymmetric`, and `ShortOnly`, reporting the strategy's percentile (`Beat X%`) and empirical $p$-value on `Sharpe`, `Net Profit`, and `Profit Factor`.
