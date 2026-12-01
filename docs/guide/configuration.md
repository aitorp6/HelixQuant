# YAML Configuration Reference

Every experiment (`helixquant run`) and Walk-Forward study (`helixquant walk-forward`) is configured via a YAML file validated by **Pydantic v2** (`python/helixquant/config.py`).

Starter templates are located in `configs/`:

- `configs/mnq_15m_quick.yaml` — Fast scalar GA starter on the included `MNQ` 15-minute sample (`2024–2026`)
- `configs/mnq_15m_islands.yaml` — 3-island heterogeneous symmetric search with periodic ring crossover
- `configs/mnq_15m_intraday.yaml` — RTH intraday NSGA-II search on `MNQ` 15-minute sample

*(Place your private datasets in `data/local/` and personal configs in `configs/local/` — both are gitignored).*

---

## Complete Annotated Example

```yaml
experiment_name: mes_15m_example
output_dir: runs

# Preset name from configs/instruments.yaml ("MES", "MNQ", "ES", "NQ")
# or an inline dictionary with custom instrument fields.
instrument: MES

data:
  csv_path: data/MNQ_15min_2024_2026_sample.csv
  symbol: null
  train_pct: 0.60
  val_pct: 0.20

grammar:
  max_depth: 4
  max_nodes: 14
  max_shift: 3
  allow_exit_rules: true
  direction: LongShort
  entry_start_min: 570
  entry_end_min: 945
  eod_flat_min: 960
  allowed_days_mask: 127
  sl_ticks_range: [12, 64]
  tp_ticks_range: [16, 128]
  allow_atr_stops: true
  allow_trailing: true
  allow_breakeven: true
  max_bars_range: null
  enabled_indicators: []

fitness:
  mode: scalar
  scalar_weights:
    - { metric: sharpe, weight: 0.40 }
    - { metric: calmar, weight: 0.30 }
    - { metric: profit_factor, weight: 0.20 }
    - { metric: equity_r2, weight: 0.10 }
  nsga2_objectives:
    - { metric: calmar, direction: maximize }
    - { metric: max_drawdown_pct, direction: minimize }
    - { metric: node_count, direction: minimize }
  min_trades: 30
  max_drawdown_pct_limit: 30.0
  parsimony_coeff: 0.005
  min_profit_factor: null   # Optional hard floor during evolution (e.g. 1.0)

backtest:
  initial_capital: 25000.0
  contracts: 1
  warmup_bars: 60

evolution:
  population_size: 80
  generations: 25
  crossover_prob: 0.75
  mutation_prob: 0.30
  tournament_size: 3
  elite_count: 4
  hall_of_fame_size: 10
  seed: 42               # Fixed int, or null / "random" for a fresh random seed per run
  fresh_blood_interval: 0
  fresh_blood_ratio: 0.15
  stagnation_generations: 0
  stagnation_replace_ratio: 0.50
  initial_population_multiplier: 1.0

islands:
  enabled: false
  migration_interval: 5
  migration_count: 2
  topology: ring
  migration_mode: crossover
  islands: []

walk_forward:
  enabled: false
  n_splits: 5
  train_ratio: 0.70
  in_sample_bars: null
  out_of_sample_bars: null
  anchored: false

monte_carlo:
  enabled: true
  simulations: 1000
  with_replacement: true
  extra_slippage_ticks_max: 1
  trade_skip_prob: 0.0
  ruin_dd_pct: 30.0
  seed: 42               # Fixed int, or null / "random" for a fresh random seed per run

sensitivity:
  enabled: true
  perturbation_pcts: [-0.2, -0.1, 0.1, 0.2]

reporting:
  show_oos: false        # OOS Lockbox Mode: hide Test metrics/equity/trades by default

export_formats: ["json", "readable", "python", "ninjascript"]
plotly_include_js: true
```

---

## Section-by-Section Reference

### Top-Level & `data`

| Field | Type / Default | Description |
|---|---|---|
| `experiment_name` | `str` (`"experiment"`) | Name suffix for `runs/YYYYMMDD_HHMMSS_<name>/` |
| `output_dir` | `str` (`"runs"`) | Base output directory |
| `instrument` | `str \| dict` (`"MES"`) | Instrument preset key or custom `InstrumentConfig` |
| `data.csv_path` | `str` (required) | Path to OHLCV CSV file |
| `data.symbol` | `str \| null` (`null`) | Override inferred ticker symbol |
| `data.train_pct` | `float` (`0.60`) | In-Sample training fraction (`> 0.0`) |
| `data.val_pct` | `float` (`0.20`) | Validation fraction (`>= 0.0`, `train_pct + val_pct < 1.0`). Test is the remainder. |
| `top_n_strategies` | `int` (`5`) | Number of top strategies (`1..50`) persisted under `strategies/rank_XX/` and rendered as individual tabs in `report.html` |
| `top_n_dedup_rules` | `bool` (`true`) | Prioritize at most one strategy per unique AST `rule_hash` (ignoring SL/TP tweaks) when selecting Top-N |
| `top_n_max_correlation` | `float \| null` (`0.85`) | Maximum Pearson correlation of daily PnL allowed between selected Top-N strategies (`0.0..1.0`, or `null` to disable) |
| `export_formats` | `list[str]` | Formats exported automatically (`json`, `yaml`, `readable`, `python`, `ninjascript`) |
| `plotly_include_js` | `bool \| str` (`true`) | `true` embeds Plotly.js for offline HTML; `"cdn"` produces smaller HTML files |

---

### `grammar`

Controls the STGP search space, trading direction, risk-management genes, and intraday session rules.

| Field | Type / Default | Description |
|---|---|---|
| `max_depth` | `int` (`4`) | Maximum AST depth |
| `max_nodes` | `int` (`15`) | Maximum nodes per boolean expression tree |
| `max_shift` | `int` (`3`) | Maximum bar shift `[0..max_shift]` for indicator references |
| `allow_exit_rules` | `bool` (`false`) | Also evolve signal-based `exit_long` / `exit_short` trees |
| `direction` | `"LongOnly" \| "ShortOnly" \| "LongShort" \| "LongShortSymmetric"` | Allowed trading direction (`"LongShort"` evolves independent trees; `"LongShortSymmetric"` evolves Long rules and mirrors Short rules semantically) |
| `session_preset` | `str \| null` (`null`) | Optional preset: `"RTH"` (`09:30–15:45`, flat `16:00`), `"ETH"`, `"NY_AM"`, `"LONDON"`, `"FULL_DAY"` |
| `entry_start_min` / `entry_start` | `int \| "HH:MM"` (`0`) | Entry window start in minutes (`570`) or `"HH:MM"` string (`"09:30"`) |
| `entry_end_min` / `entry_end` | `int \| "HH:MM"` (`1439`) | Entry window end in minutes (`945`) or `"HH:MM"` string (`"15:45"`). Overnight windows supported when `start > end`. |
| `eod_flat_min` / `eod_flat` | `int \| "HH:MM" \| null` (`null`) | Forced intraday close in minutes (`960`) or `"HH:MM"` (`"16:00"`). `null` allows overnight holds. |
| `allowed_days_mask` | `int` (`127`) | 7-bit mask: Mon=`1`, Tue=`2`, Wed=`4`, Thu=`8`, Fri=`16`, Sat=`32`, Sun=`64` (`31` = Mon–Fri, `127` = all days) |
| `sl_ticks_range` | `[int, int]` (`[8, 80]`) | Min/max Stop Loss ticks when using tick stops |
| `tp_ticks_range` | `[int, int]` (`[12, 160]`) | Min/max Take Profit ticks when using tick targets |
| `allow_atr_stops` | `bool` (`true`) | Allow `AtrMultiple` stops/targets |
| `allow_trailing` | `bool` (`true`) | Allow evolving `TrailingStop` |
| `allow_breakeven` | `bool` (`true`) | Allow evolving `BreakevenTrigger` |
| `max_bars_range` | `[int, int] \| null` (`null`) | Optional `[min, max]` time-stop bar range |
| `enabled_indicators` | `list[str]` (`[]`) | Empty list enables all 32 indicators; otherwise restrict to named indicators |

!!! info "Semantic Mirroring in `LongShortSymmetric`"
    When `direction: LongShortSymmetric` is active, only `entry_long` (and optional `exit_long`) evolve and count toward `max_nodes` / parsimony penalties. `entry_short` and `exit_short` are derived automatically:

    - **Price / Trend & Channels:** `Gt` $\leftrightarrow$ `Lt`, `CrossAbove` $\leftrightarrow$ `CrossBelow`, `Rising` $\leftrightarrow$ `Falling`, and mirror pairs (`High` $\leftrightarrow$ `Low`, `BBUpper` $\leftrightarrow$ `BBLower`, `KeltnerUpper` $\leftrightarrow$ `KeltnerLower`, `DonchianHigh` $\leftrightarrow$ `DonchianLow`, `PrevSessionHigh` $\leftrightarrow$ `PrevSessionLow`).
    - **Directional Oscillators:** `Oscillator100` (`RSI`, `StochK`, `StochD`) transforms constants $c \rightarrow 100 - c$ (e.g., `RSI < 30` $\rightarrow$ `RSI > 70`); `OscillatorCentered` (`MACD*`, `ROC`, `CCI`) negates constants $c \rightarrow -c$.
    - **Non-Directional Regime Filters Preserved:** `ADX`, `Volatility` (`ATR`, `ATRSMA`, `BBWidth`, `BarRange`), and `Volume` (`Volume`, `VolumeSMA`) comparisons remain **unchanged** for both Long and Short entries.

---

### `fitness`

| Field | Type / Default | Description |
|---|---|---|
| `mode` | `"scalar" \| "nsga2"` (`"scalar"`) | Optimization mode |
| `scalar_weights` | `list[{metric, weight}]` | Weighted linear combination used when `mode == "scalar"` |
| `nsga2_objectives` | `list[{metric, direction}]` | Pareto objectives (`maximize` / `minimize`) when `mode == "nsga2"` |
| `min_trades` | `int` (`20`) | Minimum trades required before applying infeasibility penalty |
| `max_drawdown_pct_limit` | `float` (`35.0`) | Maximum allowed drawdown % before penalty |
| `parsimony_coeff` | `float` (`0.005`) | Penalty subtracted per AST node in scalar mode |
| `min_profit_factor` | `float \| null` (`null`) | Optional minimum Profit Factor required during evolution before applying penalty (e.g. `1.0`) |

See [Metrics Reference](../reference/metrics.md) for the full list of 14 available `metric` names.

---

### `backtest` & `evolution`

| Field | Default | Description |
|---|---|---|
| `backtest.initial_capital` | `25000.0` | Starting account equity ($) |
| `backtest.contracts` | `1` | Fixed contract quantity per trade |
| `backtest.warmup_bars` | `60` | Minimum bar index before entry signals can trigger |
| `evolution.population_size` | `80` | Population size (or total default across islands) |
| `evolution.generations` | `20` | Number of evolutionary generations |
| `evolution.crossover_prob` | `0.75` | Crossover probability |
| `evolution.mutation_prob` | `0.30` | Mutation probability |
| `evolution.tournament_size` | `3` | Tournament selection size |
| `evolution.elite_count` | `4` | Deduplicated elites preserved per generation (scalar mode) |
| `evolution.hall_of_fame_size` | `10` | Number of unique top strategies retained |
| `evolution.seed` | `42` | Global RNG seed (`int`, `null`, or `"random"`). When `null`/`"random"`, a fresh random seed is generated at runtime and persisted to `runs/<run>/config.yaml` and `summary.json` for reproducibility. |
| `evolution.fresh_blood_interval` | `0` | Inject new random individuals every `K` generations (`0` = disabled; e.g., `5`–`10` for long runs) |
| `evolution.fresh_blood_ratio` | `0.15` | Fraction of worst individuals replaced during periodic Fresh Blood (`0.0..0.9`; elites always protected) |
| `evolution.stagnation_generations` | `0` | Trigger a fresh-blood restart wave if best fitness fails to improve for `N` consecutive generations (`0` = disabled) |
| `evolution.stagnation_replace_ratio` | `0.50` | Fraction of worst individuals replaced when stagnation triggers (elites always protected) |
| `evolution.initial_population_multiplier` | `1.0` | Oversample Generation 0 by `M × population_size` (`>= 1.0`), then filter the top unique strategies down to `population_size` for Generation 1 onward |

---

### `islands`, `walk_forward`, `monte_carlo`, `sensitivity`

- **`islands`:** Detailed in [Heterogeneous Island Model](islands.md).
- **`walk_forward`:** `n_splits` (`5`), `train_ratio` (`0.70`), optional fixed `in_sample_bars` / `out_of_sample_bars`, and `anchored` (`false` = rolling, `true` = expanding).
- **`monte_carlo`:** `simulations` (`1000`), `with_replacement` (`true`), `extra_slippage_ticks_max` (`1`), `trade_skip_prob` (`0.0`), `ruin_dd_pct` (`30.0`), `seed` (`42`; also supports `null` or `"random"` and saves the resolved seed to `config.yaml` and `summary.json`).
- **`sensitivity`:** `perturbation_pcts` (`[-0.2, -0.1, 0.1, 0.2]`).
- **`synthetic_validation`:** `enabled` (`false`), `bank_path` (path to `.hqsynth` file), `rank_hof_by_synthetic` (`false`), `ranking_mode` (`zscore` | `iqr` | `gaussian` | `blend`), `ranking_metric` (`sharpe` | `net_profit` | `calmar` | `profit_factor`), `max_zscore` (`1.0`), `require_is_center` (`false`; also checks IS against IS synthetics), `max_zscore_is` (optional separate IS z-score margin), `strict_discard` (`false`; drops non-passing strategies from Top-N), `retry_until_top_n` (`false`; accumulates passing strategies across new random seeds until `top_n_strategies` is filled), `max_seed_retries` (`5`), `min_val_trades` (`5`), `min_val_synth_pf_quantile` (`null` | `mean` | `median` | `p25` | `p10`), and `min_val_synth_pf` (`1.0`). Enforces positive synthetic mean (`> 0`, or `> 1.0` for `profit_factor`) and keeps real `Test` untouched. See [Backtesting & Validation](validation.md#synthetic-hof-ranking-modes-rank_hof_by_synthetic-true).
