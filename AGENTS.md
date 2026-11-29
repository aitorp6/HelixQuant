# AGENTS.md — GeneTrader Project Memory & Engineering Guide

> Persistent onboarding and architectural memory for AI coding agents and contributors working on **GeneTrader**.
> If starting a fresh session from zero, read this file first together with [README.md](README.md) and [TODO.md](TODO.md).

---

## 1. Project Purpose & High-Level Architecture

**GeneTrader** is an extensible genetic programming futures trading strategy generator with a hybrid **Rust + Python** architecture:

1. **Compute, Backtest & Evolution Engine (`crates/genetic_core`):**
   Pure Rust core using `rayon` for deterministic parallel evolution, packed `Vec<u64>` (`BitSeries`) evaluation for boolean ASTs, cached indicator calculation, exact `OnBarClose` futures simulation, Monte Carlo stress testing, parameter sensitivity, and Walk-Forward analysis.
2. **PyO3 Bridge (`crates/genetic_py` → `genetrader._engine`):**
   Exposes `genetic_core` directly to Python as an in-process native extension built via `maturin` (`python/genetrader/_engine.cpython-311-x86_64-linux-gnu.so`), wrapped ergonomically by `python/genetrader/engine.py`.
3. **Orchestration, Config, CLI, Reporting & Exporters (`python/genetrader`):**
   Pydantic v2 YAML configuration (`config.py`), Typer/Rich CLI (`cli.py`), artifact orchestration (`runner.py`), interactive multi-tab Plotly HTML reports (`reporting/`), and 5 strategy code/doc exporters (`exporters/`).

---

## 2. Repository Map

```text
/home/aitor/GeneradorGenético
├── Cargo.toml / Cargo.lock           # Rust workspace (genetic_core + genetic_py)
├── pyproject.toml                    # Python package + maturin build backend
├── mkdocs.yml                        # Material for MkDocs static doc site config
├── .github/workflows/docs.yml        # Auto-builds & deploys docs/ to GitHub Pages on push
├── TODO.md                           # Living English roadmap & user feature backlog
├── AGENTS.md                         # This file (persistent agent memory & invariants)
├── configs/
│   ├── instruments.yaml              # Presets: MES, MNQ, ES, NQ
│   ├── mnq_15m_*.yaml                # Public sample configs (use MNQ_15min_2024_2026_sample.csv)
│   └── local/                        # Personal configs (gitignored)
├── data/
│   ├── MNQ_15min_2024_2026_sample.csv # Tracked 2024-2026 MNQ 15m sample (65,820 bars)
│   └── local/                        # Personal/full OHLCV CSVs (gitignored)
├── runs/                             # Experiment outputs (gitignored)
├── site/                             # Built MkDocs site output (gitignored)
├── docs/                             # 16 English documentation pages (MkDocs Material)
├── crates/
│   ├── genetic_core/src/
│   │   ├── config.rs                 # InstrumentConfig & BacktestConfig
│   │   ├── data/                     # CSV loader (UTF-8 BOM + CRLF safe), MarketData, splits
│   │   ├── indicators/               # IndicatorRegistry trait + 32 built-in indicators + IndicatorCache
│   │   ├── genome/
│   │   │   ├── ast.rs                # Strongly-Typed GP AST (StrategyGenome, BoolExpr, SeriesRef, StopSpec...)
│   │   │   ├── bitset.rs             # Packed u64 BitSeries boolean evaluation
│   │   │   ├── eval.rs               # AST evaluation over MarketData + IndicatorCache
│   │   │   ├── generator.rs          # Ramped Half-and-Half random AST & risk-gene generation
│   │   │   ├── mirror.rs             # Semantic AST mirroring for LongShortSymmetric
│   │   │   └── simplify.rs           # Rule pruning & structural hashing for deduplication
│   │   ├── backtest/
│   │   │   ├── engine.rs             # Strictly look-ahead-free OnBarClose futures engine
│   │   │   └── metrics.rs            # Daily MTM Sharpe/Sortino/Calmar (sqrt(252)), Profit Factor, R², etc.
│   │   ├── evolution/
│   │   │   ├── engine.rs             # EvolutionEngine (Scalar GA, Fresh Blood, Stagnation Restart, HoF)
│   │   │   ├── fitness.rs            # Weighted scalar & multi-objective scoring + penalties
│   │   │   ├── nsga2.rs              # NSGA-II non-dominated sorting & crowding distance
│   │   │   ├── operators.rs          # Subtree/risk crossover & mutation operators
│   │   │   └── islands.rs            # Heterogeneous Island Model (ring/all_to_all/star, crossover/clone/hybrid)
│   │   └── validation/
│   │       ├── walk_forward.rs       # Rolling/anchored Walk-Forward + WFE
│   │       ├── monte_carlo.rs        # Parallel bootstrap/permutation + slippage/skip stress
│   │       └── sensitivity.rs        # +/- percentage perturbations on indicator params & SL/TP
│   └── genetic_py/src/lib.rs         # PyO3 module exporting list_indicators, inspect_csv, run_evolution, run_backtest, ...
├── python/genetrader/
│   ├── cli.py                        # Typer commands: indicators, inspect, run, walk-forward, backtest, report, export
│   ├── config.py                     # Pydantic v2 models, island config partial merge, seed parsing/resolution
│   ├── engine.py                     # Thin Python wrapper over genetrader._engine
│   ├── runner.py                     # Orchestrates Train/Val/Test, Top-N persistence, WF, MC, Sensitivity, exports
│   ├── reporting/
│   │   ├── stats.py                  # Directional (All vs Long vs Short) metrics & equity series
│   │   ├── charts.py                 # Plotly subplots (evolution, islands, pareto, equity/DD, heatmap, Long/Short, etc.)
│   │   └── html_builder.py           # Sticky-tabbed HTML report (Global Summary + Top-N strategy tabs #1..#N)
│   └── exporters/
│       ├── base.py / __init__.py     # Exporter registry (json, yaml, readable, python, ninjascript)
│       ├── readable.py               # Human-readable Markdown rules & parameters
│       ├── python_code.py            # Self-contained standalone Python/NumPy/Pandas backtester
│       └── ninjascript.py            # NinjaTrader 8 Strategy (.cs) with Calculate.OnBarClose
└── tests/python/
    ├── test_config.py                # Config, presets, islands merge, fresh blood, top_n, random seed tests
    ├── test_cli_and_reporting.py     # CLI, report HTML, Long/Short stats, deleted-dir resilience, Top-N tabs, seeds
    └── test_exporters.py             # NinjaScript/Markdown exporters & Rust-vs-Python standalone exact parity
```

---

## 3. Summary of Implemented Features

- **Strongly-Typed Genetic Programming (STGP):** 32 built-in indicators grouped into 5 semantic domains (`Price`, `Oscillator100`, `OscillatorCentered`, `Volatility`, `Volume`) with `max_depth`, `max_nodes`, `max_shift`, and domain-safe comparisons (`Gt`, `Lt`, `CrossAbove`, `CrossBelow`, `Rising`, `Falling`, `Threshold`, `And`, `Or`, `Not`).
- **4 Trade Directions (`grammar.direction`):** `LongOnly`, `ShortOnly`, `LongShort`, and **`LongShortSymmetric`** (`genome/mirror.rs` mirrors channel/price/oscillator rules semantically from Long → Short while keeping non-directional regime filters such as `ADX`, `ATR`, `BBWidth`, `Volume` unchanged).
- **Exact `OnBarClose` Futures Backtester:** Signals evaluated on bar `i` close fill at `Open[i + 1]`; adverse slippage on entries/stops, exact fills on limit TP, gap-stop checks, conservative tie-break (SL before TP when both lie in `[Low, High]`), SL/TP (ticks or ATR multiples), Breakeven, Trailing Stop, Max Bars, allowed days bitmask (`allowed_days_mask`), intraday session windows (`entry_start_min..entry_end_min` including overnight wrap-around), and `eod_flat_min`.
- **Evolution & Diversity Controls:**
  - Scalar GA (weighted metrics + parsimony) and **NSGA-II** Pareto optimization.
  - **Heterogeneous Island Model:** multiple sub-populations with custom partial `grammar`/`fitness` overrides, `ring` / `all_to_all` / `star` topologies, and `crossover` / `clone` / `hybrid` migration.
  - **Periodic Fresh Blood** (`fresh_blood_interval`, `fresh_blood_ratio`) and **Stagnation Restart** (`stagnation_generations`, `stagnation_replace_ratio`), globally or per island, while protecting elites and updating Hall of Fame (`hall_of_fame_size`).
  - **Reproducible & Random Seeds:** deterministic `ChaCha8Rng` per `(global_seed, generation, idx)`. Supports fixed integers, `null`, or `"random"` in YAML and `--seed` CLI override (`run` & `walk-forward`), resolving to a 53-bit positive int saved in `runs/<run>/config.yaml` and `summary.json`.
- **Validation & Persistence:**
  - Train / Validation / Holdout Test pipeline (`run_experiment`) + Top-N strategy persistence (`top_n_strategies`, default `5`, stored under `strategies/rank_XX/`) + full `report_payload.json` so `genetrader report <run_dir>` can rebuild reports anytime.
  - Self-contained sticky-tabbed Plotly HTML report (`Resumen Global` + `#1..#N` tabs) featuring Long vs. Short equity/drawdown curves, 23-metric directional comparison table, exit-reason/weekday/year subplots, Rolling Expectancy, MAE/MFE, Monthly Heatmap, Monte Carlo fan, Parameter Sensitivity, and Hall of Fame.
  - **5 Exporters** (`json`, `yaml`, `readable`, `python`, `ninjascript`) verified against Rust via exact Python-standalone parity tests (`test_exporters.py`).

---

## 4. Build, Test, Run & Docs Commands

> **Virtualenv & Rust extension note:** All Python tooling lives in `/home/aitor/GeneradorGenético/.venv`. Whenever Rust files under `crates/` change, you **must** rebuild the PyO3 extension with `VIRTUAL_ENV` explicitly set so `maturin` finds `.venv`.

```bash
cd /home/aitor/GeneradorGenético

# 1. Rebuild Rust PyO3 extension after ANY edit in crates/
VIRTUAL_ENV=/home/aitor/GeneradorGenético/.venv \
  .venv/bin/maturin develop --release -m crates/genetic_py/Cargo.toml

# 2. Run Rust test suite (offline)
cargo test --workspace --offline

# 3. Run Python test suite
.venv/bin/pytest tests/python -v
# Note: if running in a read-only sandbox, pass: -o cache_dir=/tmp/pytest_cache

# 4. Serve or strictly validate MkDocs Material docs
.venv/bin/mkdocs serve
.venv/bin/mkdocs build --strict

# 5. CLI usage examples
.venv/bin/genetrader indicators
.venv/bin/genetrader inspect data/MNQ_15min_2024_2026_sample.csv
.venv/bin/genetrader run configs/mnq_15m_quick.yaml --seed random
.venv/bin/genetrader walk-forward configs/mnq_15m_quick.yaml
.venv/bin/genetrader report runs/<run_dir>
.venv/bin/genetrader export runs/<run_dir>/best_genome.json -f ninjascript -o MyStrat.cs
```

### Data Files (`data/MNQ_15min_2024_2026_sample.csv` tracked; `data/local/` gitignored)
- Tracked public sample: `data/MNQ_15min_2024_2026_sample.csv` (65,820 bars, 2024–2026) used by all public example configs and Rust/Python tests.
- Local private datasets under `data/local/`: `MES_PriceData_5min.csv`, `MES_PriceData_15min.csv`, `MNQ_PriceData_5min.csv`, `MNQ_PriceData_15min.csv`, `MNQ_PriceData_60min.csv`.

---

## 5. Key Engineering Invariants & Pitfalls

1. **Rust ↔ Python Exporter Parity (`tests/python/test_exporters.py`):**
   - If you change execution semantics (`backtest/engine.rs`), indicator formulas (`indicators/builtins.rs`), or AST mirroring (`genome/mirror.rs`), you **must** update `python/genetrader/exporters/python_code.py` (and `ninjascript.py`) so parity tests continue matching trade-for-trade.
   - In `python_code.py`, keep `pprint.pformat(...)` (never `json.dumps`, which emits `null`/`true`) and `dt.day_of_week` (avoid deprecated `dt.dayofweek`).
2. **Run Directory Resilience (`python/genetrader/runner.py`):**
   - `_ensure_run_dir(run_dir, cfg)` recreates `run_dir`, `exports/`, and `config.yaml` before saving end-of-run artifacts so long runs survive accidental cleanup of `runs/` mid-evolution. Keep `_save_json` creating parent directories.
3. **Random Seeds (`python/genetrader/config.py`):**
   - Generated random seeds use `secrets.randbelow(2**53 - 1) + 1` so values are positive `u64` in Rust, valid in Python/YAML, and exact integers in JSON/JavaScript.
   - Always call `cfg = cfg.resolve_seeds()` at the start of any runner entrypoint so `config.yaml` and `summary.json` preserve the exact seed for reproducibility.
4. **Plotly Subplot Headers (`python/genetrader/reporting/charts.py`):**
   - 3-column `make_subplots` charts with horizontal legends (`Long`, `Short`) must align the title on the left (`x=0.01, y=0.96`), set top margin `margin=dict(t=120, b=65)`, and anchor the horizontal legend on the right (`x=1.0, xanchor="right", y=1.15, yanchor="bottom"`) so the legend never covers subplot titles.
   - When switching tabs in `html_builder.py`, trigger `Plotly.Plots.resize(...)` so hidden Plotly divs render at full width.
5. **PyO3 / `crates/` Compilation Environment:**
   - Remember offline mode (`cargo test --workspace --offline`) when network access is restricted; tests run against the tracked `data/MNQ_15min_2024_2026_sample.csv`.

---

## 6. Project Conventions & Git Setup

- **Languages:** User conversation is in **Spanish**, while codebase identifiers, `README.md`, `docs/`, `TODO.md`, `AGENTS.md`, and Git commit messages are in **English** (HTML report labels and Typer CLI help strings are currently in Spanish).
- **Documentation Sync:** Keep `README.md` and `docs/` (`mkdocs build --strict` with 0 errors) updated whenever adding config fields, CLI options, indicators, metrics, or validation workflows.
- **Git & GitHub Remote:**
  - Branch: `main`
  - Local repo author: `aitorp6 <aitorp@gmail.com>`
  - SSH remote alias: `git@github-trading:aitorp6/GeneTrader.git` (`~/.ssh/config` uses `Host github-trading` to separate accounts from global user config).
  - Do **not** stage or revert the user's personal experimental `configs/*.yaml` edits (e.g., `configs/mnq_islands.yaml`, `configs/mnq_intraday.yaml`, `configs/mes_islands.yaml`) unless explicitly asked.

---

## 7. Known Current Gaps & Roadmap Pointer

See [TODO.md](TODO.md) for the full backlog. Notable known gaps in the current codebase:
- `walk_forward.enabled: true` in YAML is currently **ignored** by `genetrader run`; Walk-Forward only executes via `genetrader walk-forward <config.yaml>`.
- `run_walk_forward_experiment` (`runner.py`) does not yet generate per-fold IS/OOS tabs, a `WFE` KPI card, `report_payload.json`, automatic `exports/`, `initial_capital` in `summary.json`, or per-generation terminal progress updates.
