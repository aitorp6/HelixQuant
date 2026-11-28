# Genome JSON Schema (`schema_version: "1.0"`)

Strategies are serialized as versioned JSON/YAML structures (`crates/genetic_core/src/genome/ast.rs`) with `#[serde(default)]` for forward compatibility.

## Structure Overview

- **`StrategyGenome`:**
  - `schema_version`: `"1.0"`
  - `direction`: `"LongOnly" | "ShortOnly" | "LongShort" | "LongShortSymmetric"`
  - `entry_long`, `entry_short`, `exit_long`, `exit_short`: `BoolExpr | null`
  - `risk`: `RiskParams`
  - `session`: `SessionFilter`
- **`BoolExpr` Nodes:**
  - `{"And": [BoolExpr, BoolExpr]}`
  - `{"Or": [BoolExpr, BoolExpr]}`
  - `{"Not": BoolExpr}`
  - `{"Cmp": {"left": SeriesRef, "op": "Gt" | "Lt", "right": Operand}}`
  - `{"Cross": {"left": SeriesRef, "dir": "Above" | "Below", "right": Operand}}`
  - `{"Rising": {"series": SeriesRef, "bars": u8}}`
  - `{"Falling": {"series": SeriesRef, "bars": u8}}`
- **`SeriesRef`:** `{"indicator": "EMA", "params": [12.0], "shift": 0}`
- **`Operand`:** `{"Series": SeriesRef}` or `{"Const": 30.0}`
- **`StopSpec`:** `"None"`, `{"Ticks": 24}`, `{"AtrMultiple": {"period": 14, "mult": 1.5}}`, or `{"RrMultiple": 2.0}`

---

## Concrete Example

```json
{
  "schema_version": "1.0",
  "direction": "LongShort",
  "entry_long": {
    "And": [
      {
        "Cross": {
          "left": { "indicator": "EMA", "params": [12.0], "shift": 0 },
          "dir": "Above",
          "right": { "Series": { "indicator": "EMA", "params": [26.0], "shift": 0 } }
        }
      },
      {
        "Cmp": {
          "left": { "indicator": "RSI", "params": [14.0], "shift": 0 },
          "op": "Lt",
          "right": { "Const": 65.0 }
        }
      }
    ]
  },
  "entry_short": {
    "Cmp": {
      "left": { "indicator": "Close", "params": [], "shift": 0 },
      "op": "Lt",
      "right": { "Series": { "indicator": "VWAP", "params": [], "shift": 0 } }
    }
  },
  "exit_long": null,
  "exit_short": null,
  "risk": {
    "stop_loss": { "AtrMultiple": { "period": 14, "mult": 1.5 } },
    "take_profit": { "RrMultiple": 2.0 },
    "trailing_stop": { "Ticks": 24 },
    "breakeven_trigger": { "Ticks": 16 },
    "max_bars_in_trade": 48
  },
  "session": {
    "entry_start_min": 570,
    "entry_end_min": 945,
    "eod_flat_min": 960,
    "allowed_days_mask": 127
  }
}
```
