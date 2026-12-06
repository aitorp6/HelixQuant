from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from helixquant import engine
from helixquant.exporters import export_strategy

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
    assert "s_VWAP" in cs_code
    assert "TODO" not in cs_code and "TBD" not in cs_code
    # Check balanced braces
    assert cs_code.count("{") == cs_code.count("}")


def test_rust_vs_python_standalone_parity():
    csv_path = ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"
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
    csv_path = ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"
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
    assert "longSig = ((s_EMA_12" in cs_code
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


def _assert_rust_python_parity(genome: dict, start_idx: int = 0, end_idx: int = 4500) -> None:
    csv_path = ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"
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
    rust_res = engine.run_backtest(str(csv_path), genome, bt_cfg, start_idx=start_idx, end_idx=end_idx)
    py_code, _ = export_strategy(
        "python",
        genome,
        {"instrument": inst, "contracts": 1, "initial_capital": 25000.0, "warmup_bars": 60},
    )
    ns: dict = {}
    exec(py_code, ns)
    py_res = ns["run_strategy"](df, start_idx, end_idx)

    assert py_res["total_trades"] == rust_res["metrics"]["total_trades"]
    assert py_res["total_trades"] > 5
    assert abs(py_res["net_profit"] - rust_res["metrics"]["net_profit"]) < 1e-4
    assert len(py_res["trades"]) == len(rust_res["trades"])
    for pt, rt in zip(py_res["trades"], rust_res["trades"]):
        assert pt["side"] == rt["side"]
        assert pt["entry_bar"] == rt["entry_bar"]
        assert pt["exit_bar"] == rt["exit_bar"]
        assert pt["exit_reason"] == rt["exit_reason"]
        assert abs(pt["entry_price"] - rt["entry_price"]) < 1e-4
        assert abs(pt["exit_price"] - rt["exit_price"]) < 1e-4
        assert abs(pt["net_pnl"] - rt["net_pnl"]) < 1e-4


@pytest.mark.parametrize(
    "variant",
    [
        "short_only_atr",
        "exit_rules_and_max_bars",
        "breakeven_and_trailing_atr",
        "overnight_and_days_mask",
    ],
)
def test_expanded_rust_vs_python_parity_variants(variant: str):
    g = _sample_genome()
    if variant == "short_only_atr":
        g["direction"] = "ShortOnly"
        g["entry_long"] = None
        g["risk"] = {
            "stop_loss": {"AtrMultiple": {"period": 14, "mult": 1.5}},
            "take_profit": {"Ticks": 48},
            "trailing_stop": "None",
            "breakeven_trigger": "None",
            "max_bars_in_trade": None,
        }
    elif variant == "exit_rules_and_max_bars":
        g["exit_long"] = {
            "Cmp": {
                "left": {"indicator": "RSI", "params": [14.0], "shift": 0},
                "op": "Gt",
                "right": {"Const": 60.0},
            }
        }
        g["exit_short"] = {
            "Cmp": {
                "left": {"indicator": "RSI", "params": [14.0], "shift": 0},
                "op": "Lt",
                "right": {"Const": 40.0},
            }
        }
        g["risk"] = {
            "stop_loss": {"Ticks": 80},
            "take_profit": {"Ticks": 120},
            "trailing_stop": "None",
            "breakeven_trigger": "None",
            "max_bars_in_trade": 12,
        }
    elif variant == "breakeven_and_trailing_atr":
        g["risk"] = {
            "stop_loss": {"Ticks": 40},
            "take_profit": "None",
            "trailing_stop": {"AtrMultiple": {"period": 14, "mult": 2.0}},
            "breakeven_trigger": {"Ticks": 12},
            "max_bars_in_trade": None,
        }
    elif variant == "overnight_and_days_mask":
        g["session"] = {
            "entry_start_min": 1080,  # 18:00
            "entry_end_min": 570,     # 09:30 (overnight wrap)
            "eod_flat_min": None,
            "allowed_days_mask": 31,  # Mon-Fri
        }

    _assert_rust_python_parity(g)


def test_ninjascript_covers_short_only_exit_rules_and_overnight():
    g = _sample_genome()
    g["direction"] = "ShortOnly"
    g["entry_long"] = None
    g["exit_short"] = {
        "Cmp": {
            "left": {"indicator": "RSI", "params": [14.0], "shift": 0},
            "op": "Lt",
            "right": {"Const": 40.0},
        }
    }
    g["risk"]["trailing_stop"] = {"Ticks": 24}
    g["session"] = {
        "entry_start_min": 1080,
        "entry_end_min": 570,
        "eod_flat_min": None,
        "allowed_days_mask": 31,
    }
    cs_code, _ = export_strategy("ninjascript", g, {"strategy_name": "ShortOvernight"})
    assert "bool longSig = false;" in cs_code
    assert "EnterShort(" in cs_code
    assert "ExitShort(" in cs_code
    assert "ExitShortStopMarket(" in cs_code
    assert '"StopExit"' in cs_code
    assert "RoundToTickSize(" in cs_code
    assert "AllowedDaysMask = 31;" in cs_code
    assert "EntryStartTime = 180000;" in cs_code
    assert "EntryEndTime = 93000;" in cs_code
    assert "EodFlatTime = 235959;" in cs_code
    assert cs_code.count("{") == cs_code.count("}")


def test_ninjascript_self_contained_indicators_all_families():
    g = _sample_genome()
    g["entry_long"] = {
        "And": [
            {"Cmp": {"left": {"indicator": "ADX", "params": [14.0], "shift": 0}, "op": "Gt", "right": {"Const": 20.0}}},
            {
                "And": [
                    {"Cmp": {"left": {"indicator": "MACDLine", "params": [12.0, 26.0, 9.0], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "MACDSignal", "params": [12.0, 26.0, 9.0], "shift": 0}}}},
                    {
                        "And": [
                            {"Cmp": {"left": {"indicator": "StochK", "params": [14.0, 3.0], "shift": 0}, "op": "Lt", "right": {"Series": {"indicator": "StochD", "params": [14.0, 3.0], "shift": 0}}}},
                            {"Cmp": {"left": {"indicator": "CCI", "params": [20.0], "shift": 0}, "op": "Gt", "right": {"Const": 0.0}}},
                        ]
                    },
                ]
            },
        ]
    }
    g["entry_short"] = {
        "And": [
            {"Cmp": {"left": {"indicator": "BBWidth", "params": [20.0, 2.0], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "ATRSMA", "params": [14.0, 20.0], "shift": 0}}}},
            {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Lt", "right": {"Series": {"indicator": "PrevSessionLow", "params": [], "shift": 0}}}},
        ]
    }
    cs_code, _ = export_strategy("ninjascript", g, {"strategy_name": "AllIndsProbe"})
    assert "HqAdxStep(" in cs_code
    assert "HqStochK(" in cs_code
    assert "HqCci(" in cs_code
    assert "HqBb(" in cs_code
    assert "HqAtrStep(" in cs_code
    assert "Bollinger(" not in cs_code
    assert "Stochastics(" not in cs_code
    assert cs_code.count("{") == cs_code.count("}")


def test_ninjascript_all_risk_modes_and_remaining_indicators():
    g = _sample_genome()
    g["entry_long"] = {
        "And": [
            {"Cmp": {"left": {"indicator": "KeltnerUpper", "params": [20.0, 1.5], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "DonchianHigh", "params": [20.0], "shift": 1}}}},
            {
                "And": [
                    {"Cmp": {"left": {"indicator": "WMA", "params": [10.0], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "KeltnerLower", "params": [20.0, 1.5], "shift": 0}}}},
                    {"Cmp": {"left": {"indicator": "Volume", "params": [], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "VolumeSMA", "params": [20.0], "shift": 0}}}},
                ]
            },
        ]
    }
    g["entry_short"] = {
        "And": [
            {"Cmp": {"left": {"indicator": "ROC", "params": [10.0], "shift": 0}, "op": "Lt", "right": {"Const": 0.0}}},
            {"Cmp": {"left": {"indicator": "BarRange", "params": [], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "ATR", "params": [14.0], "shift": 0}}}},
        ]
    }
    g["risk"] = {
        "stop_loss": {"AtrMultiple": {"period": 14, "mult": 1.5}},
        "take_profit": {"RrMultiple": 2.0},
        "trailing_stop": {"AtrMultiple": {"period": 10, "mult": 1.2}},
        "breakeven_trigger": {"AtrMultiple": {"period": 14, "mult": 0.8}},
        "max_bars_in_trade": 15,
    }
    cs_code, _ = export_strategy("ninjascript", g, {"strategy_name": "FullRiskAndInds"})
    assert "HqWma(" in cs_code
    assert "HqHighest(" in cs_code
    assert "HqAtrStep(" in cs_code
    assert "pendingAtr_10 = s_ATR_10[0];" in cs_code
    assert "pendingAtr_14 = s_ATR_14[0];" in cs_code
    assert "(CurrentBar - entryBarIdx + 1) >= 15" in cs_code
    assert '"MaxBars"' in cs_code
    assert cs_code.count("{") == cs_code.count("}")


def test_new_indicators_rust_python_and_ninjascript_parity():
    g = _sample_genome()
    g["direction"] = "LongShortSymmetric"
    g["entry_long"] = {
        "And": [
            {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "Supertrend", "params": [10.0, 2.0], "shift": 0}}}},
            {
                "And": [
                    {"Cmp": {"left": {"indicator": "DIPlus", "params": [14.0], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "DIMinus", "params": [14.0], "shift": 0}}}},
                    {
                        "And": [
                            {"Cmp": {"left": {"indicator": "MFI", "params": [14.0], "shift": 0}, "op": "Lt", "right": {"Const": 75.0}}},
                            {
                                "And": [
                                    {"Cmp": {"left": {"indicator": "ZScoreClose", "params": [20.0], "shift": 0}, "op": "Gt", "right": {"Const": -1.5}}},
                                    {
                                        "And": [
                                            {"Cmp": {"left": {"indicator": "PPO", "params": [12.0, 26.0], "shift": 0}, "op": "Gt", "right": {"Const": -0.5}}},
                                            {
                                                "And": [
                                                    {"Cmp": {"left": {"indicator": "ATRPct", "params": [14.0], "shift": 0}, "op": "Gt", "right": {"Const": 0.01}}},
                                                    {
                                                        "And": [
                                                            {"Cmp": {"left": {"indicator": "RelativeVolume", "params": [20.0], "shift": 0}, "op": "Gt", "right": {"Const": 0.5}}},
                                                            {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "LowestPrev", "params": [10.0], "shift": 0}}}},
                                                        ]
                                                    },
                                                ]
                                            },
                                        ]
                                    },
                                ]
                            },
                        ]
                    },
                ]
            },
        ]
    }
    g["entry_short"] = {
        "And": [
            {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Lt", "right": {"Series": {"indicator": "Supertrend", "params": [10.0, 2.0], "shift": 0}}}},
            {
                "And": [
                    {"Cmp": {"left": {"indicator": "DIMinus", "params": [14.0], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "DIPlus", "params": [14.0], "shift": 0}}}},
                    {
                        "And": [
                            {"Cmp": {"left": {"indicator": "MFI", "params": [14.0], "shift": 0}, "op": "Gt", "right": {"Const": 25.0}}},
                            {
                                "And": [
                                    {"Cmp": {"left": {"indicator": "ZScoreClose", "params": [20.0], "shift": 0}, "op": "Lt", "right": {"Const": 1.5}}},
                                    {
                                        "And": [
                                            {"Cmp": {"left": {"indicator": "PPO", "params": [12.0, 26.0], "shift": 0}, "op": "Lt", "right": {"Const": 0.5}}},
                                            {
                                                "And": [
                                                    {"Cmp": {"left": {"indicator": "ATRPct", "params": [14.0], "shift": 0}, "op": "Gt", "right": {"Const": 0.01}}},
                                                    {
                                                        "And": [
                                                            {"Cmp": {"left": {"indicator": "RelativeVolume", "params": [20.0], "shift": 0}, "op": "Gt", "right": {"Const": 0.5}}},
                                                            {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Lt", "right": {"Series": {"indicator": "HighestPrev", "params": [10.0], "shift": 0}}}},
                                                        ]
                                                    },
                                                ]
                                            },
                                        ]
                                    },
                                ]
                            },
                        ]
                    },
                ]
            },
        ]
    }
    _assert_rust_python_parity(g)

    cs_code, _ = export_strategy("ninjascript", g, {"strategy_name": "New10Inds"})
    for helper in ("HqSupertrendStep(", "HqDiStep(", "HqMfi(", "HqZScoreClose(", "HqHighestPrev(", "HqLowestPrev("):
        assert helper in cs_code
    assert cs_code.count("{") == cs_code.count("}")


def test_entry_windows_rust_python_and_ninjascript_parity():
    g = _sample_genome()
    g["session"] = {
        "entry_start_min": 570,
        "entry_end_min": 945,
        "eod_flat_min": 960,
        "allowed_days_mask": 31,
        "entry_windows": [(570, 690), (840, 930)],
    }
    _assert_rust_python_parity(g)

    cs_code, _ = export_strategy("ninjascript", g, {"strategy_name": "MultiWindowStrat"})
    assert "(t >= 93000 && t <= 113000) || (t >= 140000 && t <= 153000)" in cs_code
    assert cs_code.count("{") == cs_code.count("}")


def test_batch2_indicators_and_patterns_rust_python_ninjascript_parity():
    g = _sample_genome()
    g["direction"] = "LongShort"
    g["entry_long"] = {
        "And": [
            {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "HMA", "params": [9.0], "shift": 0}}}},
            {
                "And": [
                    {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "KAMA", "params": [10.0], "shift": 0}}}},
                    {
                        "And": [
                            {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "ParabolicSAR", "params": [0.02, 0.2], "shift": 0}}}},
                            {
                                "And": [
                                    {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "VWAPLower", "params": [1.0], "shift": 0}}}},
                                    {
                                        "And": [
                                            {"Cmp": {"left": {"indicator": "WilliamsR", "params": [14.0], "shift": 0}, "op": "Gt", "right": {"Const": -80.0}}},
                                            {
                                                "And": [
                                                    {"Cmp": {"left": {"indicator": "SqueezeMomentum", "params": [20.0], "shift": 0}, "op": "Gt", "right": {"Const": 0.0}}},
                                                    {
                                                        "Or": [
                                                            {"Cmp": {"left": {"indicator": "BullishEngulfing", "params": [], "shift": 0}, "op": "Gt", "right": {"Const": 0.5}}},
                                                            {"Cmp": {"left": {"indicator": "InsideBar", "params": [], "shift": 0}, "op": "Gt", "right": {"Const": 0.5}}},
                                                        ]
                                                    },
                                                ]
                                            },
                                        ]
                                    },
                                ]
                            },
                        ]
                    },
                ]
            },
        ]
    }
    g["entry_short"] = {
        "And": [
            {"Cmp": {"left": {"indicator": "IchimokuTenkan", "params": [9.0], "shift": 0}, "op": "Lt", "right": {"Series": {"indicator": "IchimokuKijun", "params": [26.0], "shift": 0}}}},
            {
                "And": [
                    {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Lt", "right": {"Series": {"indicator": "VWAPUpper", "params": [1.0], "shift": 0}}}},
                    {
                        "And": [
                            {"Cmp": {"left": {"indicator": "ChaikinVolatility", "params": [10.0, 10.0], "shift": 0}, "op": "Gt", "right": {"Const": -50.0}}},
                            {
                                "Or": [
                                    {"Cmp": {"left": {"indicator": "BearishEngulfing", "params": [], "shift": 0}, "op": "Gt", "right": {"Const": 0.5}}},
                                    {"Cmp": {"left": {"indicator": "Doji", "params": [], "shift": 0}, "op": "Gt", "right": {"Const": 0.5}}},
                                ]
                            },
                        ]
                    },
                ]
            },
        ]
    }
    _assert_rust_python_parity(g)

    cs_code, _ = export_strategy("ninjascript", g, {"strategy_name": "Batch2AndPatterns"})
    for helper in ("HqKamaStep(", "HqPsarStep(", "HqWilliamsR(", "HqMidpoint(", "HqSqueezeMomStep("):
        assert helper in cs_code
    assert cs_code.count("{") == cs_code.count("}")
