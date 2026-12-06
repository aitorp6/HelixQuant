# Fitness & Backtest Metrics

All metrics are computed in `crates/genetic_core/src/backtest/metrics.rs` and mapped in `crates/genetic_core/src/evolution/fitness.rs`.

## Available `MetricName` Identifiers

Use any of the following snake_case names inside `fitness.scalar_weights` or `fitness.nsga2_objectives`:

| Metric Name | Definition / Formula | Clamp in Fitness |
|---|---|---|
| `sharpe` | Annualized Sharpe over daily returns: $(\bar{r} / s_r)\sqrt{252}$ | `[-5.0, 10.0]` |
| `sortino` | Annualized Sortino using downside deviation ($\sqrt{252}$) | `[-5.0, 12.0]` |
| `calmar` | Annualized CAGR % divided by `max_drawdown_pct` | `[-5.0, 10.0]` |
| `profit_factor` | `gross_profit / gross_loss` (capped at `99.0` in report) | `[0.0, 5.0]` |
| `sqn` | System Quality Number: $\sqrt{\min(N, 100)} \cdot \bar{P} / \sigma_P$ | `[-5.0, 10.0]` |
| `net_profit` | Total net PnL in USD after commissions & slippage | Unclamped |
| `equity_r2` | Linear trend $R^2$ of daily equity curve (`0.0` if negative slope) | `[0.0, 1.0]` |
| `max_drawdown_pct` | Maximum peak-to-trough percentage drawdown of daily equity | Unclamped |
| `max_drawdown_usd` | Maximum peak-to-trough dollar drawdown of daily equity | Unclamped |
| `win_rate` | `winning_trades / total_trades` in `[0.0, 1.0]` | `[0.0, 1.0]` |
| `expectancy` | Average net profit per trade (`net_profit / total_trades`) | Unclamped |
| `node_count` | Total AST nodes across active entry/exit trees | Unclamped |
| `trade_count` | Total closed trades (`total_trades`) | Unclamped |
| `ulcer_index` | Root-mean-square of daily percentage drawdowns | Unclamped |
| `martin_ratio` | Ulcer Performance Index: annualized CAGR % divided by `ulcer_index` | `[-5.0, 10.0]` |
| `lake_ratio` | Underwater drawdown area divided by total daily equity area (`0.0..1.0`) | Unclamped |
| `recovery_factor` | `net_profit / max_drawdown_usd` | `[-5.0, 10.0]` |
| `k_ratio` | Kestner equity slope consistency: $\text{slope} / (\text{SE}_{\text{slope}} \sqrt{N})$ | `[-5.0, 10.0]` |
| `omega_ratio` | Ratio of positive daily return sum to absolute negative daily return sum | `[0.0, 10.0]` |
| `tail_ratio` | 95th percentile daily return divided by absolute 5th percentile | `[0.0, 10.0]` |
| `max_dd_duration_days` | Longest consecutive underwater period in trading days | Unclamped |
| `monthly_win_rate` | Fraction of profitable calendar months (`0.0..1.0`) | Unclamped |
| `directional_balance` | Long vs. Short net profit balance in `[0.0, 1.0]` (`0.0` if single-sided or losing on one side) | Unclamped |
| `payoff_ratio` | `avg_win / avg_loss` | `[0.0, 10.0]` |

---

## Scalar Fitness & Penalties (`mode: scalar`)

1. **Insufficient Trades (`total_trades < min_trades`):**
   Returns `-1000.0 + (total_trades / min_trades) * 500.0`, giving evolution a smooth gradient toward strategies that trade frequently enough.
2. **Excessive Drawdown (`max_drawdown_pct > in_sample.filters.max_drawdown_pct`):**
   Returns `-500.0 - (max_drawdown_pct - max_drawdown_pct_limit) * 10.0`.
3. **Low Profit Factor (`profit_factor < in_sample.filters.min_profit_factor`, when set):**
   Returns `-250.0 - (min_profit_factor - profit_factor) * 100.0`.
3. **Feasible Strategies:**
   $$\text{fitness} = \left(\sum_k w_k \cdot \text{metric}_k\right) - \text{parsimony\_coeff} \times \text{node\_count}$$

---

## Multi-Objective NSGA-II (`mode: nsga2`)

Each objective is converted to minimization internally (negating `maximize` objectives). Infeasible candidates (`total_trades < min_trades`, `max_drawdown_pct > in_sample.filters.max_drawdown_pct`, or `profit_factor < min_profit_factor`) receive a large penalty vector so feasible candidates always dominate them. Survivors are selected by Pareto **non-dominated rank** first and **crowding distance** second, preserving a diverse trade-off frontier.

---

## Outlier-Dependency & Trade-Frequency Metrics

In addition to standard curve and trade ratios, `BacktestMetrics` computes:

- **`net_profit_ex_top3`:** Total `net_profit` minus the sum of the 3 largest winning trades.
- **`outlier_dependency_pct`:** Share (`0..100%`) of positive `net_profit` concentrated in the top 3 winning trades (filterable via `max_outlier_dependency_pct`).
- **`trades_per_year`:** Annualized trade count (`total_trades / (trading_days / 252.0)`), filterable via `min_trades_per_year` and `max_trades_per_year`.
