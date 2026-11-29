# Quickstart

This guide walks through inspecting a CSV dataset, running both single-population and multi-island strategy searches, running Walk-Forward analysis, and exporting a winning strategy to NinjaTrader 8.

---

## 1. Inspect Your Market Data

GeneTrader reads OHLCV CSV files directly in Rust. Verify a file in `data/` using:

```bash
genetrader inspect data/MNQ_15min_2024_2026_sample.csv
```

Example output:

```json
{
  "symbol": "MNQ",
  "rows": 43231,
  "timeframe_minutes": 60,
  "first_timestamp": 1561939200,
  "last_timestamp": 1761757200,
  "trading_days": 2284
}
```

---

## 2. Run a Standard Evolution Experiment

Start with the lightweight starter config `configs/mnq_15m_quick.yaml`:

```bash
genetrader run configs/mnq_15m_quick.yaml
```

GeneTrader will:

1. Split the included `data/MNQ_15min_2024_2026_sample.csv` dataset chronologically into **Train (60%)**, **Validation (20%)**, and **Test / Holdout (20%)**.
2. Evolve strategies on the Train split across parallel worker threads.
3. Pick the best candidate from the Hall of Fame using the Validation split.
4. Evaluate the winning strategy out-of-sample on the Test split.
5. Run **Monte Carlo** stress simulations and **Parameter Sensitivity** perturbations.
6. Write all artifacts into `runs/<timestamp>_mnq_15m_quick/`.

Open `runs/<timestamp>_mnq_15m_quick/report.html` in your browser to explore the interactive Plotly charts.

---

## 3. Run a Heterogeneous Island Search

To evolve multiple specialized sub-populations (e.g., *trend*, *mean reversion*, and *breakout*) with periodic cross-island crossover:

```bash
genetrader run configs/mnq_15m_islands.yaml
```

In addition to all standard charts, the generated `report.html` includes the **Per-Island Evolution** chart and records `best_island` in `summary.json` plus `island_<name>_fit` columns in `history.csv`.

---

## 4. Run Walk-Forward Analysis

Test how well the evolutionary process adapts over time across rolling or anchored windows:

```bash
genetrader walk-forward configs/mnq_15m_quick.yaml
```

This outputs **Walk-Forward Efficiency (`WFE`)**, stitches together the out-of-sample equity curve across all folds, runs Monte Carlo on the combined OOS trades, and builds `report.html`.

---

## 5. Export the Winning Strategy

Every `genetrader run` automatically exports the top strategy to `runs/<run_dir>/exports/` in the formats listed under `export_formats`. You can also manually export any saved genome at any time:

=== "NinjaTrader 8 (C#)"
    ```bash
    genetrader export runs/<run_dir>/best_genome.json \
      -f ninjascript \
      -o MyMnqStrategy.cs \
      --name MyMnqStrategy
    ```

=== "Python Standalone"
    ```bash
    genetrader export runs/<run_dir>/best_genome.json \
      -f python \
      -o my_mnq_strategy.py

    python my_mnq_strategy.py --csv data/MNQ_15min_2024_2026_sample.csv
    ```

=== "Readable Markdown"
    ```bash
    genetrader export runs/<run_dir>/best_genome.json \
      -f readable \
      -o my_mnq_strategy.md
    ```
