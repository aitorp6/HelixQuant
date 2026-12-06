# Built-in Indicators (42 Series)

All indicators are implemented in `crates/genetic_core/src/indicators/builtins.rs` and registered in `IndicatorRegistry::with_builtins()`.

## Semantic Domains & Generator Comparison Rules (`SeriesDomain`)

To enforce strongly-typed rule trees (STGP) and avoid dimensionally invalid expressions, the genetic generator (`crates/genetic_core/src/genome/generator.rs`) builds leaf nodes as either **trend checks** (`20%` `Rising`/`Falling` over `1..=3` bars) or **comparisons/crosses** (`80%` `Cmp`/`Cross` within compatible series or valid constants):

- `Price` (`20` series): Price-level series (`Open`, `Close`, moving averages, bands, `VWAP`, `Supertrend`, session & previous-bar highs/lows). **Compared only against other `Price` series** (no constants).
- `Oscillator100` (`7` series): Bounded `[0..100]` oscillators (`RSI`, `ADX`, `DIPlus`, `DIMinus`, `MFI`, `StochK`, `StochD`). Compared against constants `[10..90]` in steps of `5` (`65%`) or another `Oscillator100` series (`35%`).
- `OscillatorCentered` (`7` series): Oscillators centered around `0` (`MACD*`, `PPO`, `ZScoreClose`, `ROC`, `CCI`). Compared against indicator-specific constants (`65%`: `CCI` `[-150, -100, 0, 100, 150]`, `ROC` `[-2, -1, -0.5, 0, 0.5, 1, 2]`, `ZScoreClose` `[-2.5..2.5]`, `PPO` `[-1, -0.5, 0, 0.5, 1]`, `MACD*` `0.0`) or another `OscillatorCentered` series (`35%`).
- `Volatility` (`5` series): `ATR`, `ATRSMA`, `BarRange`, and `BBWidth` compare only against each other (no constants). **`ATRPct`** is scale-isolated and compares only against itself (different periods/shifts) or percentage constants `[0.25, 0.5, 1.0, 1.5, 2.0, 3.0]` (`65%`).
- `Volume` (`3` series): `Volume` and `VolumeSMA` compare only against each other (no constants). **`RelativeVolume`** is scale-isolated and compares only against itself (different periods/shifts) or ratio constants `[0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5]` (`65%`).

---

## Complete Catalog

### `Price` Domain (20 series)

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
| `Supertrend` | `period` `[5..50]`, `mult` `[1.0..5.0]` | `[10, 3.0], [14, 2.0]` | ATR-ratcheting trend line around `(H+L)/2` |
| `HighestPrev` | `period` `[2..200]` | `[10], [20], [50]` | `max(High)` over previous `period` bars (excluding current bar) |
| `LowestPrev` | `period` `[2..200]` | `[10], [20], [50]` | `min(Low)` over previous `period` bars (excluding current bar) |

### `Oscillator100` Domain (7 series)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `RSI` | `period` `[2..50]` | `[7], [14], [21]` | Wilder's smoothed RSI on `Close` |
| `ADX` | `period` `[5..50]` | `[14], [20]` | Wilder's Average Directional Index |
| `DIPlus` | `period` `[5..50]` | `[14], [20]` | Wilder's `+DI` (`100 * DM+ / TR`) |
| `DIMinus` | `period` `[5..50]` | `[14], [20]` | Wilder's `-DI` (`100 * DM- / TR`) |
| `MFI` | `period` `[2..50]` | `[14], [21]` | Volume-weighted Money Flow Index (`0..100`) |
| `StochK` | `k_period` `[5..30]`, `d_period` `[2..10]` | `[14, 3]` | Raw %K over `k_period` |
| `StochD` | `k_period` `[5..30]`, `d_period` `[2..10]` | `[14, 3]` | `SMA(%K, d_period)` |

### `OscillatorCentered` Domain (7 series)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `MACDLine` | `fast` `[4..30]`, `slow` `[15..60]`, `signal` `[3..20]` | `[12, 26, 9]` | `EMA(fast) - EMA(slow)` |
| `MACDSignal` | `fast` `[4..30]`, `slow` `[15..60]`, `signal` `[3..20]` | `[12, 26, 9]` | `EMA(MACDLine, signal)` |
| `MACDHist` | `fast` `[4..30]`, `slow` `[15..60]`, `signal` `[3..20]` | `[12, 26, 9]` | `MACDLine - MACDSignal` |
| `PPO` | `fast` `[4..30]`, `slow` `[15..60]` | `[12, 26]` | `100 * (EMA(fast) - EMA(slow)) / EMA(slow)` |
| `ZScoreClose` | `period` `[5..200]` | `[20], [50]` | `(Close - SMA(Close, p)) / PopStdDev(Close, p)` |
| `ROC` | `period` `[2..100]` | `[10], [20]` | `100 * (Close[t] - Close[t-p]) / Close[t-p]` |
| `CCI` | `period` `[5..60]` | `[14], [20]` | `(TP - SMA(TP, p)) / (0.015 * MeanDev)` |

### `Volatility` Domain (5 series)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `BarRange` | — | `[]` | `High - Low` |
| `ATR` | `period` `[2..100]` | `[7], [14], [21]` | Wilder's Average True Range |
| `ATRSMA` | `atr_period` `[2..50]`, `sma_period` `[5..200]` | `[14, 20], [14, 50]` | `SMA(ATR(atr_period), sma_period)` |
| `ATRPct` | `period` `[2..100]` | `[14], [21]` | `100 * ATR(period) / Close` |
| `BBWidth` | `period` `[5..100]`, `mult` `[1.0..3.5]` | `[20, 2.0]` | `(BBUpper - BBLower) / BBMid` |

### `Volume` Domain (3 series)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `Volume` | — | `[]` | Bar volume |
| `VolumeSMA` | `period` `[2..200]` | `[10], [20], [50]` | Simple moving average of `Volume` |
| `RelativeVolume` | `period` `[5..100]` | `[20], [50]` | `Volume / VolumeSMA(period)` |

!!! note "Warmup handling"
    All warmup bars return `f64::NAN`. Any comparison, cross, or trend leaf referencing a `NaN` value evaluates to `false` (never triggers spurious signals).
