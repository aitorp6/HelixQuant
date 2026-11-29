# CLI Reference

All commands are exposed via the `genetrader` entry point (`python/genetrader/cli.py`).

```bash
genetrader --help
```

---

## `genetrader validate`

Validates a YAML configuration upfront (schema, unknown/misspelled keys, parameter bounds, metric names, `enabled_indicators`, island overrides, and CSV readability) without running evolution.

```bash
genetrader validate CONFIG_PATH [--skip-csv]
```

**Example:**

```bash
genetrader validate configs/mnq_15m_quick.yaml
```

---

## `genetrader runs`

Lists completed experiments in `runs/` with their OOS Net Profit, Sharpe, Profit Factor, Max Drawdown %, trade count, and resolved evolution seed.

```bash
genetrader runs [--dir runs] [--limit 20] [--sort date|sharpe|net_profit|calmar|pf]
```

---

## `genetrader show`

Displays Train / Validation / Test metrics, resolved seeds, and human-readable entry/exit rules for a saved run and strategy rank right in the terminal.

```bash
genetrader show RUN_DIR [--rank 1]
```

---

## `genetrader indicators`

Lists every indicator registered in `IndicatorRegistry`, along with its semantic domain (`SeriesDomain`), parameter names, and warmup hint.

```bash
genetrader indicators
```

---

## `genetrader inspect`

Parses and validates a CSV dataset using the Rust CSV loader and prints summary metadata as JSON.

```bash
genetrader inspect CSV_PATH [--symbol TEXT]
```

**Example:**

```bash
genetrader inspect data/MNQ_15min_2024_2026_sample.csv --symbol MES
```

---

## `genetrader run`

Executes the full evolutionary pipeline from a YAML configuration: Train evolution, Validation candidate selection, Holdout OOS evaluation, Monte Carlo simulation, Parameter Sensitivity, Plotly HTML reporting, and automatic strategy exports.

```bash
genetrader run CONFIG_PATH [--seed INT|random]
```

**Examples:**

```bash
genetrader run configs/mnq_15m_islands.yaml
genetrader run configs/mnq_15m_islands.yaml --seed random
```

> Resolved `evolution` and `monte_carlo` seeds are printed and saved in `runs/<run>/config.yaml` and `summary.json` so any random run can be reproduced later.

---

## `genetrader walk-forward`

Runs rolling or anchored Walk-Forward evolution across multiple chronological folds, computes Walk-Forward Efficiency (`WFE`), runs Monte Carlo on combined OOS trades, and writes a stitched OOS HTML report.

```bash
genetrader walk-forward CONFIG_PATH [--seed INT|random]
```

**Examples:**

```bash
genetrader walk-forward configs/mnq_15m_quick.yaml
genetrader walk-forward configs/mnq_15m_quick.yaml --seed random
```

---

## `genetrader backtest`

Evaluates any saved genome JSON file (either `best_genome.json` or an exported `best_strategy.json` with `{"genome": ...}`) on any CSV file and instrument preset.

```bash
genetrader backtest GENOME_PATH --csv CSV_PATH [--instrument MES] [--contracts 1] [--capital 25000.0]
```

**Example:**

```bash
genetrader backtest runs/20261128_204137_mnq_60m_islands/best_genome.json \
  --csv data/MNQ_15min_2024_2026_sample.csv \
  --instrument MES \
  --contracts 2
```

---

## `genetrader report`

Regenerates `report.html` from a run directory's saved `report_payload.json` without re-running evolution or backtesting.

```bash
genetrader report RUN_DIR
```

---

## `genetrader export`

Exports a saved genome JSON file to any registered format (`json`, `yaml`, `readable`, `python`, `ninjascript`).

```bash
genetrader export GENOME_PATH [--format/-f FORMAT] [--output/-o OUT_PATH] [--name STRATEGY_NAME]
```

**Examples:**

```bash
genetrader export runs/<run_dir>/best_genome.json -f ninjascript -o MyStrat.cs --name MyStrat
genetrader export runs/<run_dir>/best_genome.json -f python -o my_strat.py
genetrader export runs/<run_dir>/best_genome.json -f yaml -o my_strat.yaml
```
