# Installation

GeneTrader consists of a Rust workspace (`genetic_core` + `genetic_py`) compiled into a native Python extension (`genetrader._engine`) using **PyO3** and **Maturin**.

## System Prerequisites

| Tool | Minimum Version | Tested Version | Notes |
|---|---|---|---|
| **Python** | `3.11+` | `3.11.2` | With `venv` and `pip` available |
| **Rust / Cargo** | `1.80+` | `1.95.0` | Install via [rustup.rs](https://rustup.rs/) |
| **Git** | Any modern | `2.39+` | Recommended for tracking configs/extensions |

---

## Step-by-Step Setup

### 1. Clone the repository and create a virtual environment

```bash
git clone <your-repo-url>
cd GeneradorGenético

python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies and Maturin

```bash
pip install maturin "pydantic>=2.7" "typer>=0.12" "rich>=13.7" "plotly>=5.22" pyyaml numpy pandas pytest
```

If you also want to build or preview this documentation website locally:

```bash
pip install "mkdocs-material>=9.5"
```

### 3. Build and install the Rust PyO3 extension

Run `maturin develop --release` so the Rust backtester and evolutionary engine compile with full `opt-level = 3` and `lto = "thin"` optimizations:

```bash
maturin develop --release
```

!!! tip "Non-activated virtual environments"
    If you invoke `.venv/bin/maturin` directly without running `source .venv/bin/activate`, pass `VIRTUAL_ENV` explicitly:
    ```bash
    VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release
    ```

### 4. Verify the installation

```bash
genetrader indicators
```

You should see a table listing **32 registered indicators** across 5 semantic domains (`Price`, `Oscillator100`, `OscillatorCentered`, `Volatility`, `Volume`).

---

## Rebuilding After Rust Changes

Whenever you modify Rust files inside `crates/genetic_core` or `crates/genetic_py`, re-run:

```bash
maturin develop --release
```

Pure Python edits under `python/genetrader/` take effect immediately because Maturin installs the Python package in editable mode.
