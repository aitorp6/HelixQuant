from __future__ import annotations

from pathlib import Path
import pandas as pd

from genetrader import engine
from genetrader.exporters import export_strategy

ROOT = Path(__file__).resolve().parents[2]


def _sample_genome() -> dict:
    return {
        "schema_version": "1.0",
        "direction": "LongShort",
        "entry_long": {
            "And": [
                {
                    "Cross": {
                        "left": {"indicator": "EMA", "params": [12.0], "shift": 0},
                        "dir": "Above",
                        "right": {"Series": {"indicator": "EMA", "params": [26.0], "shift": 0}},
                    }
                },
                {
                    "Cmp": {
                        "left": {"indicator": "RSI", "params": [14.0], "shift": 0},
                        "op": "Lt",
                        "right": {"Const": 65.0},
                    }
                },
            ]
        },
        "entry_short": {
            "And": [
                {
                    "Cmp": {
                        "left": {"indicator": "Close", "params": [], "shift": 0},
                        "op": "Lt",
                        "right": {"Series": {"indicator": "VWAP", "params": [], "shift": 0}},
                    }
                },
                {
                    "Falling": {
                        "series": {"indicator": "SMA", "params": [20.0], "shift": 0},
                        "bars": 2,
                    }
                },
            ]
        },
        "exit_long": None,
        "exit_short": None,
        "risk": {
            "stop_loss": {"AtrMultiple": {"period": 14, "mult": 1.5}},
            "take_profit": {"RrMultiple": 2.0},
            "trailing_stop": {"Ticks": 24},
            "breakeven_trigger": {"Ticks": 16},
            "max_bars_in_trade": 48,
        },
        "session": {
            "entry_start_min": 570,
            "entry_end_min": 945,
            "eod_flat_min": 960,
            "allowed_days_mask": 127,
        },
    }


def test_ninjascript_and_readable_exporters():
    g = _sample_genome()
    meta = {"strategy_name": "TestEmaVwap", "warmup_bars": 60}

    md_text, md_ext = export_strategy("readable", g, meta)
    assert md_ext == ".md"
    assert "Entry Long" in md_text
    assert "CrossAbove(EMA(12), EMA(26))" in md_text

    cs_code, cs_ext = export_strategy("ninjascript", g, meta)
    assert cs_ext == ".cs"
    assert "public class TestEmaVwap : Strategy" in cs_code
    assert "Calculate = Calculate.OnBarClose;" in cs_code
    assert "protected override void OnStateChange()" in cs_code
    assert "protected override void OnBarUpdate()" in cs_code
    assert "vVwap" in cs_code
    assert "TODO" not in cs_code and "TBD" not in cs_code
    # Check balanced braces
    assert cs_code.count("{") == cs_code.count("}")


def test_rust_vs_python_standalone_parity():
    csv_path = ROOT / "data" / "MNQ_PriceData_60min.csv"
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    inst = {
        "symbol": "MNQ",
        "tick_size": 0.25,
        "point_value": 2.0,
        "commission_per_side": 0.62,
        "slippage_ticks": 1,
    }
    bt_cfg = {
        "instrument": inst,
        "initial_capital": 25000.0,
        "contracts": 1,
        "warmup_bars": 60,
        "record_trades": True,
        "record_equity": False,
    }

    genome = _sample_genome()
    rust_res = engine.run_backtest(str(csv_path), genome, bt_cfg, start_idx=0, end_idx=5000)

    py_code, _ = export_strategy(
        "python",
        genome,
        {"instrument": inst, "contracts": 1, "initial_capital": 25000.0, "warmup_bars": 60},
    )
    ns: dict = {}
    exec(py_code, ns)
    py_res = ns["run_strategy"](df, 0, 5000)

    assert py_res["total_trades"] == rust_res["metrics"]["total_trades"]
    assert py_res["total_trades"] > 10
    assert abs(py_res["net_profit"] - rust_res["metrics"]["net_profit"]) < 1e-4


def test_symmetric_direction_exporters_and_parity():
    csv_path = ROOT / "data" / "MNQ_PriceData_60min.csv"
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    inst = {
        "symbol": "MNQ",
        "tick_size": 0.25,
        "point_value": 2.0,
        "commission_per_side": 0.62,
        "slippage_ticks": 1,
    }
    bt_cfg = {
        "instrument": inst,
        "initial_capital": 25000.0,
        "contracts": 1,
        "warmup_bars": 60,
        "record_trades": True,
        "record_equity": False,
    }
    genome = _sample_genome()
    genome["direction"] = "LongShortSymmetric"

    cs_code, _ = export_strategy("ninjascript", genome, {"strategy_name": "SymStrat"})
    assert "EnterLong(" in cs_code and "EnterShort(" in cs_code
    assert "longSig = ((EMA" in cs_code
    assert "shortSig = ((Close" in cs_code

    rust_res = engine.run_backtest(str(csv_path), genome, bt_cfg, start_idx=0, end_idx=4000)
    py_code, _ = export_strategy(
        "python",
        genome,
        {"instrument": inst, "contracts": 1, "initial_capital": 25000.0, "warmup_bars": 60},
    )
    ns: dict = {}
    exec(py_code, ns)
    py_res = ns["run_strategy"](df, 0, 4000)
    assert py_res["total_trades"] == rust_res["metrics"]["total_trades"]
    assert py_res["total_trades"] > 5
    assert abs(py_res["net_profit"] - rust_res["metrics"]["net_profit"]) < 1e-4
