# Built-in Indicators (32 Series)

All indicators are implemented in `crates/genetic_core/src/indicators/builtins.rs` and registered in `IndicatorRegistry::with_builtins()`.

## Semantic Domains (`SeriesDomain`)

To enforce strongly-typed rule trees (STGP), comparisons (`Cmp`, `Cross`) only compare two series of the **same domain**, and constant thresholds are only allowed on oscillator domains:

- `Price`: Price-level series (`Open`, `Close`, moving averages, bands, `VWAP`, session highs/lows).
- `Oscillator100`: Bounded `[0..100]` oscillators (`RSI`, `ADX`, `StochK`, `StochD`). Constants `[5..95]` allowed.
- `OscillatorCentered`: Unbounded oscillators centered around `0` (`MACD*`, `ROC`, `CCI`). Constants allowed.
- `Volatility`: Volatility/range series (`BarRange`, `ATR`, `ATRSMA`, `BBWidth`).
- `Volume`: Volume series (`Volume`, `VolumeSMA`).

---

## Complete Catalog

### `Price` Domain (17 series)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `Open` | — | `[]` | Bar open price |
| `High` | — | `[]` | Bar high price |
| `Low` | — | `[]` | Bar low price |
| `Close` | — | `[]` | Bar close price |
| `SMA` | `period` `[2..300]` | `[10], [20], [50], [100], [200]` | Simple moving average of `Close` |
| `EMA` | `period` `[2..300]` | `[9], [12], [21], [50], [200]` | Exponential MA seeded with `SMA(period)` ($\alpha = \frac{2}{p+1}$) |
| `WMA` | `period` `[2..200]` | `[10], [20], [50]` | Linearly weighted moving average of `Close` |
| `BBUpper` | `period` `[5..100]`, `mult` `[1.0..3.5]` | `[20, 2.0], [20, 2.5]` | `SMA(Close, p) + mult * PopStdDev(Close, p)` |
| `BBMid` | `period` `[5..100]`, `mult` `[1.0..3.5]` | `[20, 2.0]` | `SMA(Close, p)` |
| `BBLower` | `period` `[5..100]`, `mult` `[1.0..3.5]` | `[20, 2.0], [20, 2.5]` | `SMA(Close, p) - mult * PopStdDev(Close, p)` |
| `KeltnerUpper` | `period` `[5..100]`, `mult` `[1.0..3.5]` | `[20, 1.5], [20, 2.0]` | `EMA(Close, p) + mult * ATR(p)` |
| `KeltnerLower` | `period` `[5..100]`, `mult` `[1.0..3.5]` | `[20, 1.5], [20, 2.0]` | `EMA(Close, p) - mult * ATR(p)` |
| `DonchianHigh` | `period` `[2..200]` | `[10], [20], [50]` | Rolling `max(High)` over `period` bars |
| `DonchianLow` | `period` `[2..200]` | `[10], [20], [50]` | Rolling `min(Low)` over `period` bars |
| `VWAP` | — | `[]` | Intraday VWAP using typical price `(H+L+C)/3`, resets on `day_index` change |
| `PrevSessionHigh` | — | `[]` | Previous `day_index` session high (`NaN` on day 0) |
| `PrevSessionLow` | — | `[]` | Previous `day_index` session low (`NaN` on day 0) |

### `Oscillator100` Domain (4 series)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `RSI` | `period` `[2..50]` | `[7], [14], [21]` | Wilder's smoothed RSI on `Close` |
| `ADX` | `period` `[5..50]` | `[14], [20]` | Wilder's Average Directional Index |
| `StochK` | `k_period` `[5..30]`, `d_period` `[2..10]` | `[14, 3]` | Raw %K over `k_period` |
| `StochD` | `k_period` `[5..30]`, `d_period` `[2..10]` | `[14, 3]` | `SMA(%K, d_period)` |

### `OscillatorCentered` Domain (5 series)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `MACDLine` | `fast` `[4..30]`, `slow` `[15..60]`, `signal` `[3..20]` | `[12, 26, 9]` | `EMA(fast) - EMA(slow)` |
| `MACDSignal` | `fast` `[4..30]`, `slow` `[15..60]`, `signal` `[3..20]` | `[12, 26, 9]` | `EMA(MACDLine, signal)` |
| `MACDHist` | `fast` `[4..30]`, `slow` `[15..60]`, `signal` `[3..20]` | `[12, 26, 9]` | `MACDLine - MACDSignal` |
| `ROC` | `period` `[2..100]` | `[10], [20]` | `100 * (Close[t] - Close[t-p]) / Close[t-p]` |
| `CCI` | `period` `[5..60]` | `[14], [20]` | `(TP - SMA(TP, p)) / (0.015 * MeanDev)` |

### `Volatility` Domain (4 series)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `BarRange` | — | `[]` | `High - Low` |
| `ATR` | `period` `[2..100]` | `[7], [14], [21]` | Wilder's Average True Range |
| `ATRSMA` | `atr_period` `[2..50]`, `sma_period` `[5..200]` | `[14, 20], [14, 50]` | `SMA(ATR(atr_period), sma_period)` |
| `BBWidth` | `period` `[5..100]`, `mult` `[1.0..3.5]` | `[20, 2.0]` | `(BBUpper - BBLower) / BBMid` |

### `Volume` Domain (2 series)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `Volume` | — | `[]` | Bar volume |
| `VolumeSMA` | `period` `[2..200]` | `[10], [20], [50]` | Simple moving average of `Volume` |

!!! note "Warmup handling"
    All warmup bars return `f64::NAN`. Any comparison, cross, or trend leaf referencing a `NaN` value evaluates to `false` (never triggers spurious signals).
