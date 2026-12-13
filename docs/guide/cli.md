# CLI Reference

All commands are exposed via the `helixquant` entry point (`python/helixquant/cli.py`).

```bash
helixquant --help
```

---

## `helixquant validate`

Validates a YAML configuration upfront (schema, unknown/misspelled keys, parameter bounds, metric names, `enabled_indicators`, island overrides, and CSV readability) without running evolution.

```bash
helixquant validate CONFIG_PATH [--skip-csv]
```

**Example:**

```bash
helixquant validate configs/mnq_15m_quick.yaml
```

---

## `helixquant explain`

Generates a self-contained visual HTML explainer for any YAML configuration (dataset splits, 24h session timeline, SL/TP conversion to points & USD, island topology diagram, indicator domain breakdown, fitness weights, anti-overfitting filters, and automated configuration diagnostics).

```bash
helixquant explain CONFIG_PATH [--output OUT.html] [--skip-csv]
```

**Example:**

```bash
helixquant explain configs/mnq_15m_islands.yaml -o mnq_islands_explained.html
```

---

## `helixquant runs`

Lists completed experiments in `runs/` with their OOS Net Profit, Sharpe, Profit Factor, Max Drawdown %, trade count, and resolved evolution seed.

```bash
helixquant runs [--dir runs] [--limit 20] [--sort date|sharpe|net_profit|calmar|pf]
```

---

## `helixquant show`

Displays Train / Validation / Test metrics, resolved seeds, and human-readable entry/exit rules for a saved run and strategy rank right in the terminal.

```bash
helixquant show RUN_DIR [--rank 1]
```

---

## `helixquant indicators`

Lists every indicator registered in `IndicatorRegistry`, along with its semantic domain (`SeriesDomain`), parameter names, and warmup hint.

```bash
helixquant indicators
```

---

## `helixquant inspect`

Parses and validates a CSV dataset using the Rust CSV loader and prints summary metadata as JSON.

```bash
helixquant inspect CSV_PATH [--symbol TEXT]
```

**Example:**

```bash
helixquant inspect data/MNQ_15min_2024_2026_sample.csv --symbol MES
```

---

## `helixquant run`

Executes the full evolutionary pipeline from a YAML configuration: Train evolution, Validation candidate selection, Holdout OOS evaluation, Monte Carlo simulation, Parameter Sensitivity, Plotly HTML reporting, and automatic strategy exports.

```bash
helixquant run CONFIG_PATH [--seed INT|random]
```

**Examples:**

```bash
helixquant run configs/mnq_15m_islands.yaml
helixquant run configs/mnq_15m_islands.yaml --seed random
```

> Resolved `evolution` and `monte_carlo` seeds are printed and saved in `runs/<run>/config.yaml` and `summary.json` so any random run can be reproduced later.

---

## `helixquant walk-forward`

Runs rolling or anchored Walk-Forward evolution across multiple chronological folds, computes Walk-Forward Efficiency (`WFE`), runs Monte Carlo on combined OOS trades, and writes a stitched OOS HTML report.

```bash
helixquant walk-forward CONFIG_PATH [--seed INT|random]
```

**Examples:**

```bash
helixquant walk-forward configs/mnq_15m_quick.yaml
helixquant walk-forward configs/mnq_15m_quick.yaml --seed random
```

---

## `helixquant backtest`

Evaluates any saved genome JSON file (either `best_genome.json` or an exported `best_strategy.json` with `{"genome": ...}`) on any CSV file and instrument preset.

```bash
helixquant backtest GENOME_PATH --csv CSV_PATH [--instrument MES] [--contracts 1] [--capital 25000.0]
```

**Example:**

```bash
helixquant backtest runs/20261128_204137_mnq_60m_islands/best_genome.json \
  --csv data/MNQ_15min_2024_2026_sample.csv \
  --instrument MES \
  --contracts 2
```

---

## `helixquant report`

Regenerates `report.html` from a run directory's saved `report_payload.json` without re-running evolution or backtesting.

```bash
helixquant report RUN_DIR

# Reveal Out-of-Sample (Test) metrics, equity, and trades once selection is finalized
helixquant report RUN_DIR --reveal-oos

# Re-lock OOS visibility
helixquant report RUN_DIR --hide-oos
```

---

## `helixquant cross-validate`

Re-evaluates any saved `genome.json` (with fixed rules and stops) across multiple correlated instruments or adjacent timeframes without re-optimizing:

```bash
helixquant cross-validate GENOME_PATH \
  --target MES_15m=MES:data/local/MES_PriceData_15min.csv \
  --target M2K_15m=M2K:data/local/M2K_PriceData_15min.csv \
  --csv data/local/MNQ_PriceData_15min.csv --instrument MNQ \
  -o cross_report.html --json-out cross_report.json
```

---

## `helixquant verify-methodology`

Aggregates **blind Rank #1 Out-of-Sample outcomes** across multiple independent random seeds without revealing individual strategies or run names (see [Research Methodology & OOS Lockbox](methodology.md)):

```bash
# Run 10 independent random-seed experiments and print the aggregate OOS verdict
helixquant verify-methodology --config configs/mnq_15m_intraday.yaml --seeds 10 -o verdict.json

# Or aggregate existing run directories
helixquant verify-methodology runs/mnq_exp_*
```

---

## `helixquant export`

Exports a saved genome JSON file to any registered format (`json`, `yaml`, `readable`, `python`, `ninjascript`).

```bash
helixquant export GENOME_PATH [--format/-f FORMAT] [--output/-o OUT_PATH] [--name STRATEGY_NAME]
```

**Examples:**

```bash
helixquant export runs/<run_dir>/best_genome.json -f ninjascript -o MyStrat.cs --name MyStrat
helixquant export runs/<run_dir>/best_genome.json -f python -o my_strat.py
helixquant export runs/<run_dir>/best_genome.json -f yaml -o my_strat.yaml
```

---

## `helixquant generate-synthetic`

Generates a reusable compact `.hqsynth` binary bank of statistically validated synthetic OHLCV curves, streaming one status line per completed curve with its statistical quality metrics (`KS`, `ACF`, `ACF2`).

```bash
helixquant generate-synthetic CSV_PATH -o OUTPUT.hqsynth [--count 50] [--keep 0.85] [--mode same_time_of_day|any] [--tick-size 0.25] [--seed 42] [--max-attempts 500|unlimited] [--export-csv DIR]
```

Use `--max-attempts 0` or `--max-attempts unlimited` to keep switching to new seeds (after 500 failed attempts per seed) until all `--count` valid curves are generated.

**Example:**

```bash
helixquant generate-synthetic data/MNQ_15min_2024_2026_sample.csv \
  -o data/local/synthetic/mnq_15m_50.hqsynth \
  --count 50 --keep 0.85 --mode same_time_of_day --tick-size 0.25
```

---

## `helixquant validate-synthetic`

Evaluates any saved strategy `genome.json` across **IS (Train), OOS (Val), and Test** periods against a `.hqsynth` synthetic bank and prints a Real vs. Synthetic comparison table.

```bash
helixquant validate-synthetic GENOME_PATH --bank BANK.hqsynth [--csv REAL.csv] [--instrument MNQ] [--train-pct 0.70] [--val-pct 0.20]
```

**Example:**

```bash
helixquant validate-synthetic runs/<run_dir>/best_genome.json \
  --bank data/local/synthetic/mnq_15m_50.hqsynth \
  --instrument MNQ \
  --train-pct 0.70 --val-pct 0.20
```

---

## `helixquant compare-synthetic`

Generates an interactive HTML comparison dashboard and terminal diagnostics table comparing one or more `.hqsynth` synthetic curves against the original CSV (`Close` price overview & zoom, **Volume vs. Time** overview & zoom, `KS D`, `ACF(1..20)`, and `ACF²(1..20)`):

```bash
helixquant compare-synthetic data/local/synthetic/mnq_15m_50.hqsynth \
  --curves 1,2,3 \
  --zoom-bars 300 \
  --output runs/synth_compare.html
```
