# Reports & Artifacts

Each run creates an isolated timestamped directory under `runs/<YYYYMMDD_HHMMSS>_<experiment_name>/`:

## Output Directory Layout

| File | Description |
|---|---|
| `config.yaml` | Exact Pydantic-resolved configuration snapshot |
| `summary.json` | Splits, total evaluations, `best_island` (if islands enabled), and IS/Val/Test metrics |
| `best_genome.json` | Serialized `StrategyGenome` of the selected winner |
| `hall_of_fame.json` | Deduplicated top strategies ranked under global fitness |
| `pareto_front.json` | Non-dominated Pareto front (or HoF in scalar mode) |
| `history.csv` | Per-generation evolutionary statistics (`best_fitness`, `avg_fitness`, `avg_nodes`, plus `island_<name>_fit` columns when islands are active) |
| `monte_carlo.json` | Percentile equity curves and drawdown/ruin probabilities |
| `sensitivity.json` | Metrics across all parameter & SL/TP perturbations |
| `report_payload.json` | Combined payload used to render or regenerate `report.html` |
| `strategies_summary.json` | Compact comparison metrics across the persisted Top-N strategies |
| `strategies/rank_XX/` | Individual directory per saved strategy (`genome.json`, `metrics.json`, `monte_carlo.json`, `sensitivity.json`, and `exports/strategy_rank_XX.*`) |
| `report.html` | Self-contained multi-tab interactive Plotly HTML report (`Resumen Global` + `#1..#N`) |
| `exports/` | Rank `#1` strategy exported in every format listed in `export_formats` |

---

## Interactive HTML Report (`report.html`)

By default, **`test.enabled` is `false`** (Test is untouched) and **`test.show_in_report` is `false`** (OOS Lockbox Mode), so `report.html` shows only **Train (IS)**, **Validation (Val)**, and **Synthetic** results to prevent selection bias. See [Research Methodology & OOS Lockbox](methodology.md) for the full workflow and how to unlock Test with `--reveal-oos`.

Built modularly by `python/helixquant/reporting/stats.py`, `charts.py`, and `html_builder.py`:

1. **Performance Summary Cards:** Extended KPIs (Net Profit, Sharpe, Sortino, Calmar, Profit Factor, Max DD %, Trades, Win Rate, Expectancy, Payoff Ratio, SQN, Equity $R^2$, Ulcer Index, Avg Bars, and Long/Short summaries) across Train, Validation, Test, or Walk-Forward OOS.
2. **Total vs. Long vs. Short Breakdown Table:** Side-by-side comparison of 23 trade/risk metrics (including commissions, largest win/loss, max consecutive wins/losses, recovery factor, average MAE/MFE, and MFE efficiency).
3. **Selected Strategy Sheet:** Origin island badge (if applicable), readable entry/exit pseudocode, SL/TP/Trailing/Breakeven settings, and session hours.
4. **Evolutionary Convergence & Per-Island Evolution:** Best/average/median fitness and AST node counts, plus per-island fitness trajectories when `islands.enabled: true`.
5. **Pareto Front & Gene Importance:** Calmar vs. Max Drawdown % scatter, plus **Indicator & Gene Importance Across Hall of Fame** (indicator presence %, AST operator share, and stop/risk gene frequencies).
6. **Equity Curve & Underwater Drawdown:** Continuous rebased equity and drawdown % across Train / Validation / Test (or Walk-Forward OOS).
7. **Directional Equity & Drawdown (Total vs. Long vs. Short):** Separate cumulative PnL and drawdown curves isolating Long and Short contributions.
8. **Monthly PnL Heatmap & Exit/Calendar Breakdown:** Year $\times$ Month grid, PnL by `exit_reason`, and grouped Long vs. Short PnL by day of week and year.
9. **Trade Diagnostics & Edge Stability:** PnL distribution (overlaid Long vs. Short), MAE vs. MFE scatter, PnL by entry hour, Rolling Expectancy, and duration (`bars_held`) vs. PnL.
10. **Monte Carlo & Parameter Sensitivity:** `P5`–`P95` equity bands, Max DD histogram, and sensitivity bars under $\pm 10\%$ / $\pm 20\%$ perturbations.
11. **Hall of Fame & Extreme Trades Tables:** Top 10 candidate strategies plus side-by-side Top Winning and Top Losing trade logs.

---

## Regenerating Reports

You can tweak layout or re-render `report.html` from any existing run directory without re-running Rust evolution:

```bash
helixquant report runs/20261128_204137_mnq_60m_islands
```

Set `plotly_include_js: true` (default) for 100% offline self-contained HTML files, or `"cdn"` for lightweight files when an internet connection is available.
