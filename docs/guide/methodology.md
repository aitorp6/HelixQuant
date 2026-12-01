# Research Methodology & OOS Lockbox

When evolving trading strategies with Genetic Programming, **human selection bias** is just as dangerous as algorithmic overfitting. If you inspect Out-of-Sample (**Test**) metrics, equity curves, or trades after every run—or compare Top-N candidates by their Test Sharpe—your brain inevitably optimizes against the Test split, turning it into a second Validation set.

HelixQuant enforces a **strict OOS Lockbox workflow** by default so you can design, filter, and select strategies using only **In-Sample (Train)**, **Validation (Val)**, and **Synthetic Market Curves**, while still being able to verify statistically that your methodology works.

---

## Recommended 4-Step Workflow

```mermaid
flowchart LR
    A["1. Evolve & Select<br/>(Train + Val + Synthetic)<br/>OOS Hidden"] --> B["2. Verify Methodology<br/>(Multi-Seed Aggregate OOS)<br/>No Strategy Leakage"]
    B -->|Methodology generalizes| C["3. Freeze Candidate<br/>(Rank #1..#N via Research Only)"]
    C --> D["4. Open Sealed OOS<br/>(--reveal-oos Once)"]
```

### 1. Evolve & Inspect with Test Disabled or Locked (Default)

By default, **`test.enabled` is `false`** (Test is not even backtested or touched) and **`test.show_in_report` is `false`** (Lockbox Mode when enabled):

- **`helixquant run <config.yaml> --seed random`** prints a Rich summary table containing **only Train, Validation, and Synthetic stats** (`Synth Mean`, `Synth Z`, `Synth %+`). Raw `test_metrics` JSON is **not** printed.
- **`report.html`** hides all Test (OOS) metrics, equity segments, trades, and synthetic rows, displaying **🔒 Test (Out-of-Sample) Disabled** (when `test.enabled: false`) or **🔒 OOS Lockbox Mode** (when `test.enabled: true` and `test.show_in_report: false`).
- **Monte Carlo & Parameter Sensitivity** inside `run_experiment` are computed on **Validation / Research** data rather than Test, preventing indirect OOS leakage through stress-test charts.

Use this stage to evaluate:

- Rule simplicity and economic intuition (`Entry Long` / `Entry Short` pseudocode).
- Consistency between **Train** and **Validation**.
- **Synthetic centering** (positive synthetic mean, low $|Z\text{-score}|$, high `% profitable` across perturbed curves).
- Diversification across islands and low daily PnL correlation among Top-N candidates.

---

### 2. Verify That Your Methodology Works (Without Cherry-Picking)

Before trusting a pipeline (fitness function, grammar, synthetic ranking mode, strict filtering), you want to know: *"If I follow this exact methodology blindly, does the Rank #1 strategy perform well Out-of-Sample?"*

Use **`helixquant verify-methodology`** to test your pipeline across multiple independent random seeds while keeping individual strategies anonymous:

```bash
# Option A: Run 10 independent random-seed experiments and aggregate blind Rank-#1 OOS outcomes
.venv/bin/helixquant verify-methodology --config configs/mnq_15m_intraday.yaml --seeds 10 -o runs/methodology_verdict.json

# Option B: Aggregate an existing batch of run directories
.venv/bin/helixquant verify-methodology runs/mnq_exp_*
```

What `verify-methodology` reports:

| Metric | What It Tells You |
| :--- | :--- |
| **OOS Positive Rate** | Fraction of independent runs where the blind Rank #1 strategy was profitable (`net_profit > 0`) in Test. |
| **OOS Sharpe / PF / Net / Max DD** | Mean, Median, IQR (`P25..P75`), and `Min..Max` across all runs—**never** tied to specific run IDs or genomes. |
| **Val → OOS Sharpe Retention** | Median ratio $\text{Sharpe}_{\text{Test}} / \text{Sharpe}_{\text{Val}}$ across runs (analogous to Walk-Forward Efficiency). |
| **Ranks #2+ OOS Sharpe (Cohort)** | Aggregated OOS Sharpe of lower-ranked saved candidates (`#2..#N`), letting you verify that your Rank #1 selection criterion adds genuine selection edge over the rest of the Top-N cohort. |

Because no individual strategy rules or run names are shown, you can safely evaluate **whether the methodology generalizes** without leaking which specific strategy won.

---

### 3. Finalize Your Selection

Once your methodology is validated and you have completed your research run, pick the strategy (or Top-N portfolio) based strictly on **Train + Validation + Synthetic + MC + Sensitivity**.

---

### 4. Open the Sealed OOS Envelope (`--reveal-oos`)

Only **after** finalizing your choice, regenerate the HTML report with `--reveal-oos` to inspect the held-out Test split as a final sanity check:

```bash
.venv/bin/helixquant report runs/<run_dir> --reveal-oos
```

You can hide it again anytime with `--hide-oos`, or permanently enable OOS display in YAML if needed:

```yaml
test:
  enabled: true
  show_in_report: true   # Default is false (and test.enabled is false by default)
```

> [!WARNING]
> If you open `--reveal-oos` and decide to tweak your config or pick a different rank because of Test results, that Test split is no longer truly Out-of-Sample. Prefer iterating on **Validation + Synthetic** and validating changes with **`verify-methodology`**.
