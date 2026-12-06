# Built-in Indicators & Candlestick Patterns (63 Series)

All indicators are implemented in `crates/genetic_core/src/indicators/builtins.rs` and registered in `IndicatorRegistry::with_builtins()`.

## Semantic Domains & Generator Comparison Rules (`SeriesDomain`)

To enforce strongly-typed rule trees (STGP) and avoid dimensionally invalid expressions, the genetic generator (`crates/genetic_core/src/genome/generator.rs`) builds leaf nodes as either **trend checks** (`20%` `Rising`/`Falling` over `1..=3` bars) or **comparisons/crosses** (`80%` `Cmp`/`Cross` within compatible series or valid constants):

- `Price` (`27` series): Price-level series (`Open`, `Close`, moving averages including `HMA`/`KAMA`/`ParabolicSAR`, bands, `VWAP`/`VWAPUpper`/`VWAPLower`, `IchimokuTenkan`/`IchimokuKijun`, `Supertrend`, session & previous-bar highs/lows). **Compared only against other `Price` series** (no constants).
- `Oscillator100` (`7` series): Bounded `[0..100]` oscillators (`RSI`, `ADX`, `DIPlus`, `DIMinus`, `MFI`, `StochK`, `StochD`). Compared against constants `[10..90]` in steps of `5` (`65%`) or another `Oscillator100` series (`35%`).
- `OscillatorCentered` (`10` series): Oscillators centered around `0` or negative/positive bounds (`MACD*`, `PPO`, `ZScoreClose`, `ROC`, `CCI`, `WilliamsR`, `ChaikinVolatility`, `SqueezeMomentum`). Compared against indicator-specific constants (`65%`: `CCI` `[-150..150]`, `ROC` `[-2..2]`, `ZScoreClose` `[-2.5..2.5]`, `PPO` `[-1..1]`, `WilliamsR` `[-80, -70, -50, -30, -20]`, `ChaikinVolatility` `[-20..20]`, `MACD*`/`SqueezeMomentum` `0.0`) or another `OscillatorCentered` series (`35%`).
- `Volatility` (`5` series): `ATR`, `ATRSMA`, `BarRange`, and `BBWidth` compare only against each other (no constants). **`ATRPct`** is scale-isolated and compares only against itself (different periods/shifts) or percentage constants `[0.25, 0.5, 1.0, 1.5, 2.0, 3.0]` (`65%`).
- `Volume` (`3` series): `Volume` and `VolumeSMA` compare only against each other (no constants). **`RelativeVolume`** is scale-isolated and compares only against itself (different periods/shifts) or ratio constants `[0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5]` (`65%`).
- `Pattern` (`11` series): Boolean candlestick & gap primitives (`1.0` when active, `0.0` otherwise). Always generated and mutated canonically as `Pattern > 0.5` (negated via `Not(Pattern > 0.5)`). In `LongShortSymmetric`, directional patterns mirror (`BullishEngulfing` $\leftrightarrow$ `BearishEngulfing`, `Hammer` $\leftrightarrow$ `ShootingStar`, `BullishThreeBarReversal` $\leftrightarrow$ `BearishThreeBarReversal`, `SessionGapUp` $\leftrightarrow$ `SessionGapDown`) while neutral patterns (`Doji`, `InsideBar`, `OutsideBar`) stay identical.

---

## Complete Catalog

### `Price` Domain (27 series)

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
| `HMA` | `period` `[4..200]` | `[9], [20], [50]` | Hull Moving Average: `WMA(2*WMA(n/2) - WMA(n), floor(sqrt(n)))` |
| `KAMA` | `period` `[2..100]` | `[10], [20]` | Kaufman Adaptive Moving Average (`fast=2`, `slow=30`) |
| `ParabolicSAR` | `step` `[0.01..0.05]`, `max_af` `[0.10..0.40]` | `[0.02, 0.20]` | Wilder's Parabolic Stop-and-Reverse |
| `VWAPUpper` | `mult` `[0.5..3.5]` | `[1.0], [2.0]` | Intraday `VWAP + mult * StdDev(TP, session)` |
| `VWAPLower` | `mult` `[0.5..3.5]` | `[1.0], [2.0]` | Intraday `VWAP - mult * StdDev(TP, session)` |
| `IchimokuTenkan` | `period` `[5..30]` | `[9]` | Tenkan-sen conversion line: `(HH_p + LL_p) / 2` |
| `IchimokuKijun` | `period` `[15..80]` | `[26]` | Kijun-sen base line: `(HH_p + LL_p) / 2` |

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

### `OscillatorCentered` Domain (10 series)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `MACDLine` | `fast` `[4..30]`, `slow` `[15..60]`, `signal` `[3..20]` | `[12, 26, 9]` | `EMA(fast) - EMA(slow)` |
| `MACDSignal` | `fast` `[4..30]`, `slow` `[15..60]`, `signal` `[3..20]` | `[12, 26, 9]` | `EMA(MACDLine, signal)` |
| `MACDHist` | `fast` `[4..30]`, `slow` `[15..60]`, `signal` `[3..20]` | `[12, 26, 9]` | `MACDLine - MACDSignal` |
| `PPO` | `fast` `[4..30]`, `slow` `[15..60]` | `[12, 26]` | `100 * (EMA(fast) - EMA(slow)) / EMA(slow)` |
| `ZScoreClose` | `period` `[5..200]` | `[20], [50]` | `(Close - SMA(Close, p)) / PopStdDev(Close, p)` |
| `ROC` | `period` `[2..100]` | `[10], [20]` | `100 * (Close[t] - Close[t-p]) / Close[t-p]` |
| `CCI` | `period` `[5..60]` | `[14], [20]` | `(TP - SMA(TP, p)) / (0.015 * MeanDev)` |
| `WilliamsR` | `period` `[5..50]` | `[14], [21]` | `-100 * (HH_p - Close) / (HH_p - LL_p)` (`-100..0`, mirrored as `-100 - c`) |
| `ChaikinVolatility` | `ema_period` `[5..30]`, `roc_period` `[5..30]` | `[10, 10]` | `100 * ROC(EMA(High - Low, ema_period), roc_period)` |
| `SqueezeMomentum` | `period` `[10..50]` | `[20]` | Linear regression value of `Close - avg(DonchianMid, SMA)` |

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

### `Pattern` Domain (11 series, `1.0` or `0.0`)

| Name | Parameters & Bounds | Default Sets | Notes / Formula |
|---|---|---|---|
| `BullishEngulfing` | — | `[]` | Bearish prior bar engulfed by bullish current body (`Open <= Close[1]` & `Close >= Open[1]`) |
| `BearishEngulfing` | — | `[]` | Bullish prior bar engulfed by bearish current body (`Open >= Close[1]` & `Close <= Open[1]`) |
| `Hammer` | — | `[]` | Long lower wick ($\ge 2\times$ body), small upper wick, body in top $35\%$ |
| `ShootingStar` | — | `[]` | Long upper wick ($\ge 2\times$ body), small lower wick, body in bottom $35\%$ |
| `Doji` | — | `[]` | Indecision bar with body $\le 10\%$ of bar range |
| `InsideBar` | — | `[]` | `High <= High[1]` and `Low >= Low[1]` |
| `OutsideBar` | — | `[]` | `High > High[1]` and `Low < Low[1]` |
| `BullishThreeBarReversal` | — | `[]` | Pivot low at `[1]` (`Low[1] < Low[2]` & `Low[1] < Low[0]`) confirmed by `Close > High[1]` |
| `BearishThreeBarReversal` | — | `[]` | Pivot high at `[1]` (`High[1] > High[2]` & `High[1] > High[0]`) confirmed by `Close < Low[1]` |
| `SessionGapUp` | — | `[]` | First bar of new `day_index` with `Open > Close[1]` |
| `SessionGapDown` | — | `[]` | First bar of new `day_index` with `Open < Close[1]` |

!!! note "Warmup handling"
    All warmup bars return `f64::NAN`. Any comparison, cross, or trend leaf referencing a `NaN` value evaluates to `false` (never triggers spurious signals).
