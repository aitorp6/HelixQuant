# AGENTS.md — HelixQuant Project Memory & Engineering Guide

> Persistent onboarding and architectural memory for AI coding agents and contributors working on **HelixQuant**.
> If starting a fresh session from zero, read this file first together with [README.md](README.md) and [TODO.md](TODO.md).

---

## 1. Project Purpose & High-Level Architecture

**HelixQuant** is an extensible genetic programming futures trading strategy generator with a hybrid **Rust + Python** architecture:

1. **Compute, Backtest & Evolution Engine (`crates/genetic_core`):**
   Pure Rust core using `rayon` for deterministic parallel evolution, packed `Vec<u64>` (`BitSeries`) evaluation for boolean ASTs, cached indicator calculation, exact `OnBarClose` futures simulation, Monte Carlo stress testing, parameter sensitivity, and Walk-Forward analysis.
2. **PyO3 Bridge (`crates/genetic_py` → `helixquant._engine`):**
   Exposes `genetic_core` directly to Python as an in-process native extension built via `maturin` (`python/helixquant/_engine.cpython-311-x86_64-linux-gnu.so`), wrapped ergonomically by `python/helixquant/engine.py`.
3. **Orchestration, Config, CLI, Reporting & Exporters (`python/helixquant`):**
   Pydantic v2 YAML configuration (`config.py`), Typer/Rich CLI (`cli.py`), artifact orchestration (`runner.py`), interactive multi-tab Plotly HTML reports (`reporting/`), and 5 strategy code/doc exporters (`exporters/`).

---

## 2. Repository Map

```text
/home/aitor/HelixQuant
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
├── python/helixquant/
│   ├── cli.py                        # Typer commands: indicators, inspect, run, walk-forward, backtest, report, export
│   ├── config.py                     # Pydantic v2 models, island config partial merge, seed parsing/resolution
│   ├── engine.py                     # Thin Python wrapper over helixquant._engine
│   ├── runner.py                     # Orchestrates Train/Val/Test, Top-N persistence, WF, MC, Sensitivity, exports
│   ├── reporting/
│   │   ├── stats.py                  # Directional (All vs Long vs Short) metrics & equity series
│   │   ├── charts.py                 # Plotly subplots (evolution, islands, pareto, equity/DD, heatmap, Long/Short, etc.)
│   │   ├── config_explainer.py       # Visual YAML config explainer (HTML fragment + standalone `helixquant explain`)
│   │   └── html_builder.py           # Sticky-tabbed HTML report (Global Summary + #1..#N + Config (YAML))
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

- **Strongly-Typed Genetic Programming (STGP):** 63 built-in series (52 technical indicators + 11 candlestick patterns) grouped into 6 semantic domains (`Price`, `Oscillator100`, `OscillatorCentered`, `Volatility`, `Volume`, `Pattern`) with `max_depth`, `max_nodes`, `max_shift`, and domain-safe comparisons (`Gt`, `Lt`, `CrossAbove`, `CrossBelow`, `Rising`, `Falling`, `Threshold`, `And`, `Or`, `Not`). `Pattern` leaves always evaluate canonically as `Pattern > 0.5`.
- **4 Trade Directions (`grammar.direction`):** `LongOnly`, `ShortOnly`, `LongShort`, and **`LongShortSymmetric`** (`genome/mirror.rs` mirrors channel/price/oscillator/directional-pattern rules semantically from Long → Short while keeping non-directional regime filters such as `ADX`, `ATR`, `BBWidth`, `Volume`, `Doji`, `InsideBar`, `OutsideBar` unchanged).
- **Exact `OnBarClose` Futures Backtester:** Signals evaluated on bar `i` close fill at `Open[i + 1]`; adverse slippage on entries/stops, exact fills on limit TP, gap-stop checks, conservative tie-break (SL before TP when both lie in `[Low, High]`), SL/TP (ticks or ATR multiples), Breakeven, Trailing Stop, Max Bars (`max_bars_range`, `allow_pure_time_exit`), allowed days bitmask (`allowed_days_mask`), intraday session presets/`"HH:MM"`/multiple `entry_windows`, and `eod_flat_min`.
- **Evolution & Diversity Controls:**
  - Scalar GA (weighted metrics + parsimony, 24 `MetricName`s) and **NSGA-II** Pareto optimization.
  - Configurable `evolution.live_metrics` in YAML for real-time Rich CLI progress bars (`win_rate` / `monthly_win_rate` scaled ×100).
  - **Heterogeneous Island Model:** multiple sub-populations with custom partial `grammar`/`fitness` overrides, `ring` / `all_to_all` / `star` topologies, and `crossover` / `clone` / `hybrid` migration.
  - **Periodic Fresh Blood**, **Stagnation Restart**, **Gen-0 Oversampling** (`initial_population_multiplier`), and **Hall of Fame / Top-N Rule & Correlation Deduplication** (`top_n_dedup_rules`, `top_n_max_correlation`).
  - **Reproducible & Random Seeds + Retry Cap:** deterministic `ChaCha8Rng` per `(global_seed, generation, idx)`. `max_seed_retries` accepts any integer `>= 0` or `null` / `"unlimited"` (`Retry N/∞`).
- **Validation & Persistence:**
  - Train / Validation / Holdout Test pipeline (`run_experiment`) + **OOS Lockbox Mode** (`show_oos: false` by default, `--reveal-oos` to unlock).
  - **Synthetic Market Data (`.hqsynth`):** parallel Rust bar-swapping (`any` / `same_time_of_day` with KS/ACF/ACF²), `generate-synthetic` / `validate-synthetic` / `compare-synthetic` / `verify-methodology`.
  - **Benchmarks & Multiple-Testing:** **PSR**, **DSR**, **Buy & Hold** (with exposure comparison), and directional **Random Entry** simulations.
  - **Walk-Forward:** per-strategy `Walk-Forward` sub-tab inside `helixquant run` (when `walk_forward.enabled: true`, OOS Lockbox safe) and full re-evolution in `helixquant walk-forward` with WFE KPI card, IS vs. OOS fold table, fold rules, `report_payload.json`, and `exports/`.
  - **Cross-Market / Cross-Timeframe Validation:** `cross_validation:` YAML block (`Cross-Market` sub-tab in `report.html`, OOS Lockbox safe via `align_dates`) and standalone `helixquant cross-validate` CLI.
  - **Config Explainer & Tab:** `helixquant explain` CLI + embedded **`Config (YAML)`** tab in `report.html` by default (with legacy fallback from `config.yaml` in `helixquant report`).
  - **5 Self-Contained Exporters** (`json`, `yaml`, `readable`, `python`, `ninjascript`) verified against Rust via exact Python-standalone parity tests (`test_exporters.py`).

---

## 4. Build, Test, Run & Docs Commands

> **Virtualenv & Rust extension note:** All Python tooling lives in `/home/aitor/HelixQuant/.venv`. Whenever Rust files under `crates/` change, you **must** rebuild the PyO3 extension with `VIRTUAL_ENV` explicitly set so `maturin` finds `.venv`.

```bash
cd /home/aitor/HelixQuant

# 1. Rebuild Rust PyO3 extension after ANY edit in crates/
VIRTUAL_ENV=/home/aitor/HelixQuant/.venv \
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
.venv/bin/helixquant indicators
.venv/bin/helixquant inspect data/MNQ_15min_2024_2026_sample.csv
.venv/bin/helixquant run configs/mnq_15m_quick.yaml --seed random
.venv/bin/helixquant walk-forward configs/mnq_15m_quick.yaml
.venv/bin/helixquant report runs/<run_dir>
.venv/bin/helixquant export runs/<run_dir>/best_genome.json -f ninjascript -o MyStrat.cs
```

### Data Files (`data/MNQ_15min_2024_2026_sample.csv` tracked; `data/local/` gitignored)
- Tracked public sample: `data/MNQ_15min_2024_2026_sample.csv` (65,820 bars, 2024–2026) used by all public example configs and Rust/Python tests.
- Local private datasets under `data/local/`: `MES_PriceData_5min.csv`, `MES_PriceData_15min.csv`, `MNQ_PriceData_5min.csv`, `MNQ_PriceData_15min.csv`, `MNQ_PriceData_60min.csv`.

---

## 5. Key Engineering Invariants & Pitfalls

1. **Rust ↔ Python Exporter Parity (`tests/python/test_exporters.py`):**
   - If you change execution semantics (`backtest/engine.rs`), indicator formulas (`indicators/builtins.rs`), or AST mirroring (`genome/mirror.rs`), you **must** update `python/helixquant/exporters/python_code.py` (and `ninjascript.py`) so parity tests continue matching trade-for-trade.
   - In `python_code.py`, keep `pprint.pformat(...)` (never `json.dumps`, which emits `null`/`true`) and `dt.day_of_week` (avoid deprecated `dt.dayofweek`).
2. **Run Directory Resilience (`python/helixquant/runner.py`):**
   - `_ensure_run_dir(run_dir, cfg)` recreates `run_dir`, `exports/`, and `config.yaml` before saving end-of-run artifacts so long runs survive accidental cleanup of `runs/` mid-evolution. Keep `_save_json` creating parent directories.
3. **Random Seeds (`python/helixquant/config.py`):**
   - Generated random seeds use `secrets.randbelow(2**53 - 1) + 1` so values are positive `u64` in Rust, valid in Python/YAML, and exact integers in JSON/JavaScript.
   - Always call `cfg = cfg.resolve_seeds()` at the start of any runner entrypoint so `config.yaml` and `summary.json` preserve the exact seed for reproducibility.
4. **Plotly Subplot Headers (`python/helixquant/reporting/charts.py`):**
   - 3-column `make_subplots` charts with horizontal legends (`Long`, `Short`) must align the title on the left (`x=0.01, y=0.96`), set top margin `margin=dict(t=120, b=65)`, and anchor the horizontal legend on the right (`x=1.0, xanchor="right", y=1.15, yanchor="bottom"`) so the legend never covers subplot titles.
   - When switching tabs in `html_builder.py`, trigger `Plotly.Plots.resize(...)` so hidden Plotly divs render at full width.
5. **PyO3 / `crates/` Compilation Environment:**
   - Remember offline mode (`cargo test --workspace --offline`) when network access is restricted; tests run against the tracked `data/MNQ_15min_2024_2026_sample.csv`.

---

## 6. Project Conventions & Git Setup

- **Languages:** User conversation is in **Spanish**, while codebase identifiers, `README.md`, `docs/`, `TODO.md`, `AGENTS.md`, and Git commit messages are in **English** (HTML reports and Typer CLI help/messages are localized in English).
- **Documentation Sync:** Keep `README.md` and `docs/` (`mkdocs build --strict` with 0 errors) updated whenever adding config fields, CLI options, indicators, metrics, or validation workflows.
- **Git & GitHub Remote:**
  - Branch: `main`
  - Local repo author: `aitorp6 <aitorp@gmail.com>`
  - SSH remote alias: `git@github-trading:aitorp6/HelixQuant.git` (`~/.ssh/config` uses `Host github-trading` to separate accounts from global user config).
  - Do **not** stage or revert the user's personal experimental `configs/*.yaml` edits (e.g., `configs/mnq_islands.yaml`, `configs/mnq_intraday.yaml`, `configs/mes_islands.yaml`) unless explicitly asked.

---

## 7. Known Current Gaps & Roadmap Pointer

See [TODO.md](TODO.md) for the full backlog. As of `2026-12-13` (HEAD after `3245b19`), Rust (`49` tests), Python (`55` tests), and `mkdocs build --strict` all pass. Remaining notable items in [TODO.md](TODO.md):
- `walk_forward` CLI currently updates progress per fold (`on_fold`) rather than per generation inside each fold.
- Upcoming high-value items requested by the user: `data.start_date` / `data.end_date` range slicing, cleaner pre-run summary banner + in-place seed-retry progress (`Retry N/...`), `helixquant portfolio`, `helixquant compare`, `helixquant tune`, and CPCV/PBO.
