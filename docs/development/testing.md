# Testing & Building Documentation

## Running the Test Suites

### Rust Core Suite (`genetic_core`)

Tests cover CSV loading (across the 5 real `MES`/`MNQ` datasets in `data/`), indicator accuracy (Wilder RSI/ATR/ADX, SMA/EMA/WMA, Bollinger, MACD, VWAP, PrevSessionHigh/Low), `BitSeries`, AST type safety & algebraic simplification, futures `OnBarClose` accounting (SL-before-TP, gaps, EOD flat), deterministic single-population & island evolution, NSGA-II, Monte Carlo, and Walk-Forward.

```bash
cargo test --workspace
```

### Python Suite (`tests/python`)

Tests cover Pydantic YAML validation, island partial config merging, CLI commands (`indicators`, `inspect`), Plotly HTML generation (including island charts), NinjaScript structural validation, and **exact Rust vs. exported Python standalone parity** on real market data.

```bash
.venv/bin/pytest tests/python -v
```

---

## Previewing & Exporting This Documentation Site

Documentation is authored in Markdown under `docs/` and configured in `mkdocs.yml` using **Material for MkDocs**.

### Live Local Preview

```bash
.venv/bin/mkdocs serve
```

Then open `http://127.0.0.1:8000` in your browser. Changes to any file in `docs/` reload automatically.

### Export as a Static Website

```bash
.venv/bin/mkdocs build --strict
```

This generates a standalone static website in `site/` (with full client-side search index `site/search/search_index.json` and Mermaid diagram rendering). You can host `site/` on any static web server, S3 bucket, or deploy automatically to **GitHub Pages** via the included `.github/workflows/docs.yml` workflow.
