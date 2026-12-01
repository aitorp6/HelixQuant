# HelixQuant 🧬

**HelixQuant** is an extensible, high-performance **genetic trading strategy generator** combining a compiled **Rust** compute core (`genetic_core` + `genetic_py`) with a **Python** configuration, orchestration, reporting, and code-export layer (`helixquant`).

Built for **CME futures** (`MES`, `MNQ`, `ES`, `NQ`, or any custom contract), HelixQuant evolves strongly-typed trading rule trees, validates them with realistic `OnBarClose` execution and anti-overfitting checks, visualizes everything in self-contained Plotly HTML reports, and exports winning strategies to **NinjaTrader 8 (NinjaScript C#)** or **standalone Python**.

---

## Core Capabilities

<div class="grid cards" markdown>

-   :material-dna: **Strongly-Typed Genetic Programming (STGP)**

    Strategies evolve as domain-safe Abstract Syntax Trees (`BoolExpr`), preventing invalid comparisons like `RSI(14) > Close` while evaluating 480k+ bars in microseconds via packed `Vec<u64>` bitsets.

-   :material-island: **Heterogeneous Island Model**

    Run specialized sub-populations (e.g., *trend*, *mean reversion*, *volatility breakout*) with distinct indicator pools, mutation rates, and fitness objectives, exchanging and crossing top strategies every `K` generations.

-   :material-chart-line: **Realistic CME Futures Backtester**

    Strict `OnBarClose` execution on `Open[i+1]`, tick-size rounding, adverse slippage, round-trip commissions, conservative SL-before-TP tie-breaking, gap handling, trailing/breakeven stops, and EOD flat rules.

-   :material-shield-check: **Anti-Overfitting Validation**

    Built-in chronological Train/Validation/Test splits, Rolling & Anchored Walk-Forward Analysis (with WFE), parallel Monte Carlo stress testing, and parameter sensitivity perturbations.

-   :material-file-export: **Pluggable Exporters & Reports**

    Generate interactive offline Plotly HTML reports and export strategies to `json`, `yaml`, `readable` Markdown, parity-tested `python` standalone scripts, and `ninjascript` (NT8 C#).

-   :material-puzzle: **Extensible by Design**

    Add new indicators with one Rust `IndicatorPlugin` struct, new metrics in `MetricName`, new exporters via `@register_exporter`, and new report charts as modular Plotly builders.

</div>

---

## High-Level Architecture

```mermaid
flowchart LR
    YAML["YAML Config\n(Pydantic v2)"] --> CLI["Python CLI / Runner\n(Typer + Rich)"]
    CSV["OHLCV CSVs\n(data/*.csv)"] --> RustCore
    CLI --> PyO3["genetic_py\n(PyO3 + Maturin)"]
    PyO3 --> RustCore["genetic_core (Rust)\n• SoA MarketData & CSV Loader\n• IndicatorRegistry (32 built-ins) & Cache\n• Typed AST (STGP) & BitSeries\n• OnBarClose Futures Backtester\n• Scalar GA, NSGA-II & Island Model\n• Walk-Forward, Monte Carlo, Sensitivity"]
    RustCore --> Artifacts["Run Artifacts\n(runs/<timestamp>_<name>/)"]
    Artifacts --> Reports["Interactive HTML Report\n(Plotly)"]
    Artifacts --> Exporters["Pluggable Exporters\n• JSON / YAML / Readable MD\n• Python Standalone\n• NinjaScript (NT8 C#)"]
```

---

## Next Steps

- New to HelixQuant? Start with [Installation](getting-started/installation.md) and the [Quickstart](getting-started/quickstart.md).
- Configuring experiments? Jump to the [YAML Configuration Reference](guide/configuration.md) or [Heterogeneous Island Model](guide/islands.md).
- Extending the engine? Read [Architecture](architecture.md) and [Extending HelixQuant](extending.md).
