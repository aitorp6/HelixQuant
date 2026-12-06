# Data Format & Instruments

## CSV File Schema

Place historical bar files in `data/` (note that `data/*.csv` is excluded in `.gitignore`).

The Rust CSV loader (`crates/genetic_core/src/data/csv_loader.rs`) expects the following 6-column header (case-insensitive):

```csv
Time,Open,High,Low,Close,Volume
2020-01-01 18:15:00,4046.75,4049.25,4044,4048.75,1777
2020-01-01 18:30:00,4048.75,4050.25,4048.25,4049.75,587
```

### Parsing & Validation Rules

- **BOM & Line Endings:** Automatically strips UTF-8 BOM (`\u{feff}`) and handles both CRLF (`\r\n`) and LF (`\n`).
- **Timestamp Format:** `YYYY-MM-DD HH:MM:SS` (space or `T` separator). Timestamps are converted to Unix seconds, `minutes_of_day` (`0..1439`), `day_of_week` (`0=Mon..6=Sun`), and a monotonic `day_index` used for daily return metrics and intraday `VWAP` / `PrevSessionHigh` / `PrevSessionLow` resets.
- **OHLCV Invariants:** Every row is checked for finite numbers, `High >= max(Open, Close)`, `Low <= min(Open, Close)`, `High >= Low`, and `Volume >= 0`. Malformed rows fail loudly with the exact line number.
- **Symbol Inference:** If `data.symbol` is `null`, the loader infers the symbol from the filename prefix before the first `_` (e.g., `MES_PriceData_15min.csv` $\rightarrow$ `MES`).
- **Timeframe Inference:** Automatically inferred from the median positive delta across the first 200 bars.

---

## Instrument Specifications

Futures contract accounting is controlled by `InstrumentSpec`:

- `symbol`: Ticker identifier (e.g., `"MES"`).
- `tick_size`: Minimum price increment (e.g., `0.25`). Entry/exit prices, trailing stops, and ATR stop distances are rounded to `tick_size`.
- `point_value`: Dollar value of a `1.00` point move per contract (`tick_value = tick_size * point_value`).
- `commission_per_side`: Commission per contract per side (deducted twice per round-trip trade).
- `slippage_ticks`: Adverse slippage in ticks applied to market/stop entries and exits (limit `TakeProfit` fills at target price without adverse slippage).

### Built-in Presets (`configs/instruments.yaml`)

| Preset | Tick Size | Point Value | Tick Value | Commission / Side | Default Slippage |
|---|---:|---:|---:|---:|---:|
| `MES` | `0.25` | `$5.00` | `$1.25` | `$0.62` | `1` tick |
| `MNQ` | `0.25` | `$2.00` | `$0.50` | `$0.62` | `1` tick |
| `ES` | `0.25` | `$50.00` | `$12.50` | `$2.25` | `1` tick |
| `NQ` | `0.25` | `$20.00` | `$5.00` | `$2.25` | `1` tick |
| `MBT` | `5.0` | `$0.10` | `$0.50` | `$1.75` | `1` tick |
| `BTC` | `5.0` | `$5.00` | `$25.00` | `$6.00` | `1` tick |
| `BTCUSD` | `0.01` | `$1.00` | `$0.01` | `$0.00` | `1` tick |
| `SPY` | `0.01` | `$1.00` | `$0.01` | `$0.00` | `1` tick |

### Custom Inline Instrument

To trade any other contract (e.g., `MYM`, `MCL`, `M2K`), pass an inline dictionary in your experiment YAML instead of a preset name:

```yaml
instrument:
  symbol: MYM
  tick_size: 1.0
  point_value: 0.5
  commission_per_side: 0.62
  slippage_ticks: 1
```
