# Strategy Exporters

HelixQuant uses a pluggable exporter registry (`python/helixquant/exporters/base.py`) with 5 built-in formats.

## Built-in Formats

| Format Key | Extension | Purpose |
|---|---|---|
| `json` | `.json` | Portable `StrategyGenome` JSON (`schema_version: "1.0"`) + optional metadata |
| `yaml` | `.yaml` | Human-editable YAML representation of genome + metadata |
| `readable` | `.md` | Clean Markdown strategy specification with boolean pseudocode, risk settings, and metrics |
| `python` | `.py` | Self-contained executable Python script (`numpy`/`pandas`) with verified Rust parity |
| `ninjascript` | `.cs` | Ready-to-compile **NinjaTrader 8** C# `Strategy` class |

---

## Python Standalone Exporter (`-f python`)

Generates an independent Python script containing:

- Embedded `GENOME`, `INSTRUMENT`, `CONTRACTS`, `INITIAL_CAPITAL`, and `WARMUP_BARS` constants.
- Pure NumPy/Pandas implementations of all 32 indicators matching Rust's exact warmup (`NaN`) and Wilder smoothing rules.
- Identical `OnBarClose` futures backtest loop (gap checks, SL-before-TP, tick rounding, slippage, commissions, EOD flat).
- A CLI entry point so you can run it anywhere without the Rust extension:

```bash
python best_strategy.py --csv data/MNQ_15min_2024_2026_sample.csv
```

Automated parity tests in `tests/python/test_exporters.py` assert exact equality of `total_trades` and `net_profit` between the Rust core and the exported Python script.

---

## NinjaScript NT8 Exporter (`-f ninjascript`)

Generates a C# strategy under `namespace NinjaTrader.NinjaScript.Strategies`:

- Sets `Calculate = Calculate.OnBarClose;` and `EntriesPerDirection = 1;`.
- Exposes `[NinjaScriptProperty]` properties for `WarmupBars`, `EntryStartTime`, `EntryEndTime`, and `EodFlatTime` (formatted as NT8 `HHMMSS` integers).
- Uses **Managed explicit exit orders** (`ExitLongStopMarket`, `ExitLongLimit`, `ExitShortStopMarket`, `ExitShortLimit`) with a constant `signalName` (`"StopExit"` / `"TP"`) initialized in `OnExecutionUpdate` and updated in `OnBarUpdate`, ensuring full NT8 parity for fixed `Ticks`, `AtrMultiple`, `RrMultiple`, `Breakeven`, `TrailingStop`, `max_bars_in_trade`, `allowed_days_mask`, overnight sessions, and `EodFlatTime` entry blocking.
- Emits **self-contained `Hq*` indicator implementations** matching Rust `builtins.rs` (only for the indicators actually used by the strategy) so indicator values match HelixQuant identically without NinjaTrader built-in indicator drift.

### Importing into NinjaTrader 8

1. Export the `.cs` file with a valid C# identifier class name:
   ```bash
   helixquant export runs/<run_dir>/best_genome.json \
     -f ninjascript \
     -o ~/Documents/NinjaTrader\ 8/bin/Custom/Strategies/HelixQuantAlpha.cs \
     --name HelixQuantAlpha
   ```
2. Open **NinjaTrader 8 $\rightarrow$ NinjaScript Editor**, press **F5** to compile, and run it in Strategy Analyzer or Playback before live deployment.
