from __future__ import annotations

import re
from typing import Any

from genetrader.exporters.base import BaseExporter, register_exporter


def _to_nt8_hhmmss(minutes: int) -> int:
    h, m = divmod(int(minutes), 60)
    return h * 10000 + m * 100


def _collect_indicators(expr: dict[str, Any] | None, out: set[str]) -> None:
    if expr is None:
        return
    if "And" in expr:
        _collect_indicators(expr["And"][0], out)
        _collect_indicators(expr["And"][1], out)
    elif "Or" in expr:
        _collect_indicators(expr["Or"][0], out)
        _collect_indicators(expr["Or"][1], out)
    elif "Not" in expr:
        _collect_indicators(expr["Not"], out)
    elif "Cmp" in expr or "Cross" in expr:
        node = expr.get("Cmp") or expr.get("Cross")
        out.add(node["left"]["indicator"])
        if "Series" in node["right"]:
            out.add(node["right"]["Series"]["indicator"])
    elif "Rising" in expr or "Falling" in expr:
        node = expr.get("Rising") or expr.get("Falling")
        out.add(node["series"]["indicator"])


def _series_expr(ref: dict[str, Any], shift_offset: int = 0) -> str:
    ind = ref["indicator"]
    p = ref.get("params") or []
    sh = int(ref.get("shift") or 0) + shift_offset

    def _i(idx: int) -> int:
        return int(round(p[idx]))

    def _f(idx: int) -> str:
        return f"{float(p[idx]):g}"

    if ind in ("Open", "High", "Low", "Close", "Volume"):
        return f"{ind}[{sh}]"
    if ind == "BarRange":
        return f"(High[{sh}] - Low[{sh}])"
    if ind == "SMA":
        return f"SMA(Close, {_i(0)})[{sh}]"
    if ind == "EMA":
        return f"EMA(Close, {_i(0)})[{sh}]"
    if ind == "WMA":
        return f"WMA(Close, {_i(0)})[{sh}]"
    if ind == "RSI":
        return f"RSI(Close, {_i(0)}, 1)[{sh}]"
    if ind == "ATR":
        return f"ATR(Close, {_i(0)})[{sh}]"
    if ind == "ATRSMA":
        return f"SMA(ATR(Close, {_i(0)}), {_i(1)})[{sh}]"
    if ind == "ADX":
        return f"ADX(Close, {_i(0)})[{sh}]"
    if ind == "BBUpper":
        return f"Bollinger(Close, {_f(1)}, {_i(0)}).Upper[{sh}]"
    if ind == "BBMid":
        return f"Bollinger(Close, {_f(1)}, {_i(0)}).Middle[{sh}]"
    if ind == "BBLower":
        return f"Bollinger(Close, {_f(1)}, {_i(0)}).Lower[{sh}]"
    if ind == "BBWidth":
        return f"((Bollinger(Close, {_f(1)}, {_i(0)}).Upper[{sh}] - Bollinger(Close, {_f(1)}, {_i(0)}).Lower[{sh}]) / Math.Max(Bollinger(Close, {_f(1)}, {_i(0)}).Middle[{sh}], 1e-6))"
    if ind == "KeltnerUpper":
        return f"(EMA(Close, {_i(0)})[{sh}] + {_f(1)} * ATR(Close, {_i(0)})[{sh}])"
    if ind == "KeltnerLower":
        return f"(EMA(Close, {_i(0)})[{sh}] - {_f(1)} * ATR(Close, {_i(0)})[{sh}])"
    if ind == "DonchianHigh":
        return f"MAX(High, {_i(0)})[{sh}]"
    if ind == "DonchianLow":
        return f"MIN(Low, {_i(0)})[{sh}]"
    if ind == "MACDLine":
        return f"MACD(Close, {_i(0)}, {_i(1)}, {_i(2)}).Default[{sh}]"
    if ind == "MACDSignal":
        return f"MACD(Close, {_i(0)}, {_i(1)}, {_i(2)}).Avg[{sh}]"
    if ind == "MACDHist":
        return f"MACD(Close, {_i(0)}, {_i(1)}, {_i(2)}).Diff[{sh}]"
    if ind == "StochK":
        return f"Stochastics(Close, 1, {_i(0)}, {_i(1)}).K[{sh}]"
    if ind == "StochD":
        return f"Stochastics(Close, 1, {_i(0)}, {_i(1)}).D[{sh}]"
    if ind == "ROC":
        return f"ROC(Close, {_i(0)})[{sh}]"
    if ind == "CCI":
        return f"CCI(Close, {_i(0)})[{sh}]"
    if ind == "VolumeSMA":
        return f"SMA(Volume, {_i(0)})[{sh}]"
    if ind == "VWAP":
        return f"vVwap[{sh}]"
    if ind == "PrevSessionHigh":
        return "prevSessionHigh"
    if ind == "PrevSessionLow":
        return "prevSessionLow"
    return f"Close[{sh}] /* unsupported: {ind} */"


def _operand_expr(op: dict[str, Any], shift_offset: int = 0) -> str:
    if "Series" in op:
        return _series_expr(op["Series"], shift_offset=shift_offset)
    return f"{float(op['Const']):g}"


def _translate_ast(expr: dict[str, Any] | None) -> str:
    if expr is None:
        return "false"
    if "And" in expr:
        return f"({_translate_ast(expr['And'][0])} && {_translate_ast(expr['And'][1])})"
    if "Or" in expr:
        return f"({_translate_ast(expr['Or'][0])} || {_translate_ast(expr['Or'][1])})"
    if "Not" in expr:
        return f"!({_translate_ast(expr['Not'])})"
    if "Cmp" in expr:
        c = expr["Cmp"]
        op = ">" if c["op"] == "Gt" else "<"
        return f"({_series_expr(c['left'])} {op} {_operand_expr(c['right'])})"
    if "Cross" in expr:
        c = expr["Cross"]
        l0 = _series_expr(c["left"], 0)
        l1 = _series_expr(c["left"], 1)
        r0 = _operand_expr(c["right"], 0)
        r1 = _operand_expr(c["right"], 1)
        if c["dir"] == "Above":
            return f"({l1} <= {r1} && {l0} > {r0})"
        return f"({l1} >= {r1} && {l0} < {r0})"
    if "Rising" in expr:
        r = expr["Rising"]
        bars = max(1, int(r["bars"]))
        parts = [f"({_series_expr(r['series'], k)} > {_series_expr(r['series'], k + 1)})" for k in range(bars)]
        return "(" + " && ".join(parts) + ")"
    if "Falling" in expr:
        f_node = expr["Falling"]
        bars = max(1, int(f_node["bars"]))
        parts = [f"({_series_expr(f_node['series'], k)} < {_series_expr(f_node['series'], k + 1)})" for k in range(bars)]
        return "(" + " && ".join(parts) + ")"
    return "false"


@register_exporter("ninjascript")
class NinjaScriptExporter(BaseExporter):
    file_extension = ".cs"

    def export(self, genome: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
        meta = metadata or {}
        raw_name = str(meta.get("strategy_name", "GeneTraderStrategy"))
        class_name = re.sub(r"[^A-Za-z0-9_]", "", raw_name) or "GeneTraderStrategy"
        if not class_name[0].isalpha():
            class_name = "Strat" + class_name

        used_inds: set[str] = set()
        for key in ("entry_long", "entry_short", "exit_long", "exit_short"):
            _collect_indicators(genome.get(key), used_inds)

        uses_vwap = "VWAP" in used_inds
        uses_prev_hl = "PrevSessionHigh" in used_inds or "PrevSessionLow" in used_inds

        sess = genome.get("session", {})
        risk = genome.get("risk", {})
        direction = genome.get("direction", "LongShort")
        start_hhmmss = _to_nt8_hhmmss(sess.get("entry_start_min", 0))
        end_hhmmss = _to_nt8_hhmmss(sess.get("entry_end_min", 1439))
        eod_min = sess.get("eod_flat_min")
        eod_hhmmss = _to_nt8_hhmmss(eod_min) if eod_min is not None else 235959

        # Risk setup lines
        sl_spec = risk.get("stop_loss", "None")
        tp_spec = risk.get("take_profit", "None")
        tr_spec = risk.get("trailing_stop", "None")
        warmup = int(meta.get("warmup_bars", 60))

        sl_configure = ""
        tp_configure = ""
        tr_configure = ""
        dynamic_risk_lines = []

        if isinstance(sl_spec, dict) and "Ticks" in sl_spec:
            sl_configure = f'                SetStopLoss(CalculationMode.Ticks, {int(sl_spec["Ticks"])});'
        elif isinstance(sl_spec, dict) and "AtrMultiple" in sl_spec:
            am = sl_spec["AtrMultiple"]
            dynamic_risk_lines.append(
                f'            double dynSl = Math.Max(TickSize, Math.Round((ATR(Close, {int(am["period"])})[0] * {float(am["mult"]):g}) / TickSize) * TickSize);'
            )
            dynamic_risk_lines.append("            SetStopLoss(CalculationMode.Currency, 0); // Replaced dynamically via SetStopLoss Price below")
            dynamic_risk_lines[-1] = "            // Dynamic ATR Stop Loss applied at entry signal bar"
            dynamic_risk_lines.append('            SetStopLoss("LongEntry", CalculationMode.Ticks, (int)Math.Max(1, Math.Round(dynSl / TickSize)), false);')
            dynamic_risk_lines.append('            SetStopLoss("ShortEntry", CalculationMode.Ticks, (int)Math.Max(1, Math.Round(dynSl / TickSize)), false);')

        if isinstance(tp_spec, dict) and "Ticks" in tp_spec:
            tp_configure = f'                SetProfitTarget(CalculationMode.Ticks, {int(tp_spec["Ticks"])});'
        elif isinstance(tp_spec, dict) and "AtrMultiple" in tp_spec:
            am = tp_spec["AtrMultiple"]
            dynamic_risk_lines.append(
                f'            double dynTp = Math.Max(TickSize, Math.Round((ATR(Close, {int(am["period"])})[0] * {float(am["mult"]):g}) / TickSize) * TickSize);'
            )
            dynamic_risk_lines.append('            SetProfitTarget("LongEntry", CalculationMode.Ticks, (int)Math.Max(1, Math.Round(dynTp / TickSize)));')
            dynamic_risk_lines.append('            SetProfitTarget("ShortEntry", CalculationMode.Ticks, (int)Math.Max(1, Math.Round(dynTp / TickSize)));')

        if isinstance(tr_spec, dict) and "Ticks" in tr_spec:
            tr_configure = f'                SetTrailStop(CalculationMode.Ticks, {int(tr_spec["Ticks"])});'

        long_cond = _translate_ast(genome.get("entry_long")) if direction in ("LongOnly", "LongShort", "LongShortSymmetric") and genome.get("entry_long") else "false"
        short_cond = _translate_ast(genome.get("entry_short")) if direction in ("ShortOnly", "LongShort", "LongShortSymmetric") and genome.get("entry_short") else "false"
        exit_long_cond = _translate_ast(genome.get("exit_long")) if genome.get("exit_long") else "false"
        exit_short_cond = _translate_ast(genome.get("exit_short")) if genome.get("exit_short") else "false"

        helper_fields = []
        helper_init = []
        helper_update = []
        if uses_vwap:
            helper_fields += ["        private Series<double> vVwap;", "        private double cumPv;", "        private double cumVol;"]
            helper_init += ["                vVwap = new Series<double>(this);"]
            helper_update += [
                "            if (Bars.IsFirstBarOfSession) { cumPv = 0; cumVol = 0; }",
                "            double tpBar = (High[0] + Low[0] + Close[0]) / 3.0;",
                "            cumPv += tpBar * Volume[0]; cumVol += Volume[0];",
                "            vVwap[0] = cumVol > 0 ? cumPv / cumVol : tpBar;",
            ]
        if uses_prev_hl:
            helper_fields += [
                "        private double curSessionHigh = double.NaN;",
                "        private double curSessionLow = double.NaN;",
                "        private double prevSessionHigh = double.NaN;",
                "        private double prevSessionLow = double.NaN;",
            ]
            helper_update += [
                "            if (Bars.IsFirstBarOfSession)",
                "            {",
                "                prevSessionHigh = curSessionHigh;",
                "                prevSessionLow = curSessionLow;",
                "                curSessionHigh = High[0];",
                "                curSessionLow = Low[0];",
                "            }",
                "            else",
                "            {",
                "                curSessionHigh = double.IsNaN(curSessionHigh) ? High[0] : Math.Max(curSessionHigh, High[0]);",
                "                curSessionLow = double.IsNaN(curSessionLow) ? Low[0] : Math.Min(curSessionLow, Low[0]);",
                "            }",
            ]

        eod_block = ""
        if eod_min is not None:
            eod_block = f"""
            if (ToTime(Time[0]) >= EodFlatTime)
            {{
                if (Position.MarketPosition == MarketPosition.Long) ExitLong();
                if (Position.MarketPosition == MarketPosition.Short) ExitShort();
                return;
            }}"""

        cs = f"""#region Using declarations
using System;
using System.ComponentModel.DataAnnotations;
using NinjaTrader.Cbi;
using NinjaTrader.Gui.NinjaScript;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Indicators;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{{
    public class {class_name} : Strategy
    {{
{chr(10).join(helper_fields)}

        protected override void OnStateChange()
        {{
            if (State == State.SetDefaults)
            {{
                Name = "{class_name}";
                Description = "Generated by GeneTrader";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = {"true" if eod_min is not None else "false"};
                WarmupBars = {warmup};
                EntryStartTime = {start_hhmmss};
                EntryEndTime = {end_hhmmss};
                EodFlatTime = {eod_hhmmss};
            }}
            else if (State == State.Configure)
            {{
{sl_configure}
{tp_configure}
{tr_configure}
            }}
            else if (State == State.DataLoaded)
            {{
{chr(10).join(helper_init)}
            }}
        }}

        protected override void OnBarUpdate()
        {{
{chr(10).join(helper_update)}
            if (CurrentBar < WarmupBars)
                return;
{eod_block}

            if (Position.MarketPosition == MarketPosition.Long && ({exit_long_cond}))
            {{
                ExitLong();
                return;
            }}
            if (Position.MarketPosition == MarketPosition.Short && ({exit_short_cond}))
            {{
                ExitShort();
                return;
            }}

            int t = ToTime(Time[0]);
            bool inWindow = EntryStartTime <= EntryEndTime
                ? (t >= EntryStartTime && t <= EntryEndTime)
                : (t >= EntryStartTime || t <= EntryEndTime);

            if (Position.MarketPosition == MarketPosition.Flat && inWindow)
            {{
                bool longSig = {long_cond};
                bool shortSig = {short_cond};
{chr(10).join(dynamic_risk_lines)}
                if (longSig && !shortSig)
                    EnterLong("LongEntry");
                else if (shortSig && !longSig)
                    EnterShort("ShortEntry");
            }}
        }}

        #region Properties
        [NinjaScriptProperty]
        [Display(Name = "WarmupBars", Order = 1, GroupName = "Parameters")]
        public int WarmupBars {{ get; set; }}

        [NinjaScriptProperty]
        [Display(Name = "EntryStartTime", Order = 2, GroupName = "Session")]
        public int EntryStartTime {{ get; set; }}

        [NinjaScriptProperty]
        [Display(Name = "EntryEndTime", Order = 3, GroupName = "Session")]
        public int EntryEndTime {{ get; set; }}

        [NinjaScriptProperty]
        [Display(Name = "EodFlatTime", Order = 4, GroupName = "Session")]
        public int EodFlatTime {{ get; set; }}
        #endregion
    }}
}}
"""
        return cs
