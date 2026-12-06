from __future__ import annotations

import math
import re
from typing import Any

from helixquant.exporters.base import BaseExporter, register_exporter


def _to_nt8_hhmmss(minutes: int) -> int:
    h, m = divmod(int(minutes), 60)
    return h * 10000 + m * 100


def _series_key(ind: str, params: list[Any]) -> tuple[str, tuple[float, ...]]:
    return (ind, tuple(float(p) for p in params))


def _series_var_name(ind: str, params: list[Any]) -> str:
    if not params:
        return f"s_{ind}"
    p_str = "_".join(f"{float(p):g}".replace(".", "p").replace("-", "m") for p in params)
    return f"s_{ind}_{p_str}"


def _collect_series(expr: dict[str, Any] | None, out: dict[str, tuple[str, tuple[float, ...]]]) -> None:
    if expr is None:
        return
    if "And" in expr:
        _collect_series(expr["And"][0], out)
        _collect_series(expr["And"][1], out)
    elif "Or" in expr:
        _collect_series(expr["Or"][0], out)
        _collect_series(expr["Or"][1], out)
    elif "Not" in expr:
        _collect_series(expr["Not"], out)
    elif "Cmp" in expr or "Cross" in expr:
        node = expr.get("Cmp") or expr.get("Cross")
        for side_ref in (node["left"], node["right"].get("Series") if isinstance(node["right"], dict) else None):
            if side_ref is not None:
                ind = side_ref["indicator"]
                params = side_ref.get("params") or []
                vname = _series_var_name(ind, params)
                out[vname] = _series_key(ind, params)
    elif "Rising" in expr or "Falling" in expr:
        node = expr.get("Rising") or expr.get("Falling")
        ref = node["series"]
        ind = ref["indicator"]
        params = ref.get("params") or []
        vname = _series_var_name(ind, params)
        out[vname] = _series_key(ind, params)


def _series_expr(ref: dict[str, Any], shift_offset: int = 0) -> str:
    ind = ref["indicator"]
    p = ref.get("params") or []
    sh = int(ref.get("shift") or 0) + shift_offset
    if ind in ("Open", "High", "Low", "Close", "Volume"):
        return f"{ind}[{sh}]"
    if ind == "BarRange":
        return f"(High[{sh}] - Low[{sh}])"
    return f"{_series_var_name(ind, p)}[{sh}]"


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


def _build_indicator_helpers_and_updates(
    used_series: dict[str, tuple[str, tuple[float, ...]]],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Generate self-contained C# Series<double> fields, init, update calls, and math helpers matching Rust builtins.rs."""
    raw_names = {"Open", "High", "Low", "Close", "Volume", "BarRange"}
    computed = {v: spec for v, spec in used_series.items() if spec[0] not in raw_names}
    if not computed:
        return [], [], [], []

    fields: list[str] = [
        "        private readonly List<double> hqOpen = new List<double>();",
        "        private readonly List<double> hqHigh = new List<double>();",
        "        private readonly List<double> hqLow = new List<double>();",
        "        private readonly List<double> hqClose = new List<double>();",
        "        private readonly List<double> hqVol = new List<double>();",
    ]
    init_lines: list[str] = []
    update_lines: list[str] = [
        "            hqOpen.Add(Open[0]);",
        "            hqHigh.Add(High[0]);",
        "            hqLow.Add(Low[0]);",
        "            hqClose.Add(Close[0]);",
        "            hqVol.Add(Volume[0]);",
        "            int n = hqClose.Count;",
    ]
    helpers_needed: set[str] = set()

    for vname, (ind, params) in sorted(computed.items()):
        fields.append(f"        private Series<double> {vname};")
        init_lines.append(f"                {vname} = new Series<double>(this);")

        if ind == "SMA":
            p = int(round(params[0]))
            helpers_needed.add("SMA")
            update_lines.append(f"            {vname}[0] = HqSma(hqClose, {p});")
        elif ind == "VolumeSMA":
            p = int(round(params[0]))
            helpers_needed.add("SMA")
            update_lines.append(f"            {vname}[0] = HqSma(hqVol, {p});")
        elif ind == "EMA":
            p = int(round(params[0]))
            helpers_needed.add("EMA")
            fields.append(f"        private double st_{vname}_prev = double.NaN;")
            fields.append(f"        private bool st_{vname}_seeded = false;")
            update_lines.append(f"            {vname}[0] = HqEmaStep(hqClose, {p}, ref st_{vname}_prev, ref st_{vname}_seeded);")
        elif ind == "WMA":
            p = int(round(params[0]))
            helpers_needed.add("WMA")
            update_lines.append(f"            {vname}[0] = HqWma(hqClose, {p});")
        elif ind == "RSI":
            p = int(round(params[0]))
            helpers_needed.add("RSI")
            fields.append(f"        private double st_{vname}_ag = 0.0, st_{vname}_al = 0.0;")
            fields.append(f"        private bool st_{vname}_seeded = false;")
            update_lines.append(f"            {vname}[0] = HqRsiStep(hqClose, {p}, ref st_{vname}_ag, ref st_{vname}_al, ref st_{vname}_seeded);")
        elif ind == "ATR":
            p = int(round(params[0]))
            helpers_needed.add("ATR")
            fields.append(f"        private double st_{vname}_prev = double.NaN;")
            fields.append(f"        private bool st_{vname}_seeded = false;")
            update_lines.append(f"            {vname}[0] = HqAtrStep(hqHigh, hqLow, hqClose, {p}, ref st_{vname}_prev, ref st_{vname}_seeded);")
        elif ind == "ATRSMA":
            ap, sp = int(round(params[0])), int(round(params[1]))
            helpers_needed.update({"ATR", "SMA"})
            fields.append(f"        private double st_{vname}_atrPrev = double.NaN;")
            fields.append(f"        private bool st_{vname}_atrSeeded = false;")
            fields.append(f"        private readonly List<double> st_{vname}_atrBuf = new List<double>();")
            update_lines.append(
                f"            st_{vname}_atrBuf.Add(HqAtrStep(hqHigh, hqLow, hqClose, {ap}, ref st_{vname}_atrPrev, ref st_{vname}_atrSeeded));"
            )
            update_lines.append(f"            {vname}[0] = HqSma(st_{vname}_atrBuf, {sp});")
        elif ind == "ADX":
            p = int(round(params[0]))
            helpers_needed.add("ADX")
            fields.append(f"        private HqAdxState st_{vname} = new HqAdxState();")
            update_lines.append(f"            {vname}[0] = HqAdxStep(hqHigh, hqLow, hqClose, {p}, st_{vname});")
        elif ind in ("BBUpper", "BBMid", "BBLower", "BBWidth"):
            p, mult = int(round(params[0])), float(params[1])
            helpers_needed.add("BB")
            mode = {"BBUpper": 0, "BBMid": 1, "BBLower": 2, "BBWidth": 3}[ind]
            update_lines.append(f"            {vname}[0] = HqBb(hqClose, {p}, {mult:g}, {mode});")
        elif ind in ("KeltnerUpper", "KeltnerLower"):
            p, mult = int(round(params[0])), float(params[1])
            sign = "+" if ind == "KeltnerUpper" else "-"
            helpers_needed.update({"EMA", "ATR"})
            fields.append(f"        private double st_{vname}_emaPrev = double.NaN, st_{vname}_atrPrev = double.NaN;")
            fields.append(f"        private bool st_{vname}_emaSeeded = false, st_{vname}_atrSeeded = false;")
            update_lines.append(
                f"            {vname}[0] = HqEmaStep(hqClose, {p}, ref st_{vname}_emaPrev, ref st_{vname}_emaSeeded) "
                f"{sign} {mult:g} * HqAtrStep(hqHigh, hqLow, hqClose, {p}, ref st_{vname}_atrPrev, ref st_{vname}_atrSeeded);"
            )
        elif ind == "DonchianHigh":
            p = int(round(params[0]))
            helpers_needed.add("DONCHIAN")
            update_lines.append(f"            {vname}[0] = HqHighest(hqHigh, {p});")
        elif ind == "DonchianLow":
            p = int(round(params[0]))
            helpers_needed.add("DONCHIAN")
            update_lines.append(f"            {vname}[0] = HqLowest(hqLow, {p});")
        elif ind in ("MACDLine", "MACDSignal", "MACDHist"):
            fast, slow, sig = int(round(params[0])), int(round(params[1])), int(round(params[2]))
            helpers_needed.add("EMA")
            mode = {"MACDLine": 0, "MACDSignal": 1, "MACDHist": 2}[ind]
            fields.append(f"        private double st_{vname}_fPrev = double.NaN, st_{vname}_sPrev = double.NaN, st_{vname}_sigPrev = double.NaN;")
            fields.append(f"        private bool st_{vname}_fSeeded = false, st_{vname}_sSeeded = false, st_{vname}_sigSeeded = false;")
            fields.append(f"        private readonly List<double> st_{vname}_lineBuf = new List<double>();")
            update_lines.extend([
                f"            double _ef_{vname} = HqEmaStep(hqClose, {fast}, ref st_{vname}_fPrev, ref st_{vname}_fSeeded);",
                f"            double _es_{vname} = HqEmaStep(hqClose, {slow}, ref st_{vname}_sPrev, ref st_{vname}_sSeeded);",
                f"            double _ln_{vname} = (!double.IsNaN(_ef_{vname}) && !double.IsNaN(_es_{vname})) ? (_ef_{vname} - _es_{vname}) : double.NaN;",
                f"            st_{vname}_lineBuf.Add(_ln_{vname});",
                f"            double _sg_{vname} = HqEmaStep(st_{vname}_lineBuf, {sig}, ref st_{vname}_sigPrev, ref st_{vname}_sigSeeded);",
                f"            {vname}[0] = ({mode} == 0) ? _ln_{vname} : (({mode} == 1) ? _sg_{vname} : ((!double.IsNaN(_ln_{vname}) && !double.IsNaN(_sg_{vname})) ? (_ln_{vname} - _sg_{vname}) : double.NaN));",
            ])
        elif ind in ("StochK", "StochD"):
            kp, dp = int(round(params[0])), int(round(params[1]))
            helpers_needed.update({"STOCH", "SMA"})
            if ind == "StochK":
                update_lines.append(f"            {vname}[0] = HqStochK(hqHigh, hqLow, hqClose, {kp});")
            else:
                fields.append(f"        private readonly List<double> st_{vname}_kBuf = new List<double>();")
                update_lines.append(f"            st_{vname}_kBuf.Add(HqStochK(hqHigh, hqLow, hqClose, {kp}));")
                update_lines.append(f"            {vname}[0] = HqSma(st_{vname}_kBuf, {dp});")
        elif ind == "ROC":
            p = int(round(params[0]))
            update_lines.append(
                f"            {vname}[0] = (n > {p} && Math.Abs(hqClose[n - 1 - {p}]) > 1e-12) ? 100.0 * (hqClose[n - 1] - hqClose[n - 1 - {p}]) / hqClose[n - 1 - {p}] : double.NaN;"
            )
        elif ind == "CCI":
            p = int(round(params[0]))
            helpers_needed.update({"CCI", "SMA"})
            fields.append(f"        private readonly List<double> st_{vname}_tpBuf = new List<double>();")
            update_lines.append(f"            st_{vname}_tpBuf.Add((High[0] + Low[0] + Close[0]) / 3.0);")
            update_lines.append(f"            {vname}[0] = HqCci(st_{vname}_tpBuf, {p});")
        elif ind == "VWAP":
            fields.extend([
                f"        private DateTime st_{vname}_day = DateTime.MinValue;",
                f"        private double st_{vname}_cumPv = 0.0, st_{vname}_cumVol = 0.0;",
            ])
            update_lines.extend([
                f"            if (Time[0].Date != st_{vname}_day) {{ st_{vname}_cumPv = 0.0; st_{vname}_cumVol = 0.0; st_{vname}_day = Time[0].Date; }}",
                f"            double _tp_{vname} = (High[0] + Low[0] + Close[0]) / 3.0;",
                f"            st_{vname}_cumPv += _tp_{vname} * Volume[0]; st_{vname}_cumVol += Volume[0];",
                f"            {vname}[0] = st_{vname}_cumVol > 0.0 ? st_{vname}_cumPv / st_{vname}_cumVol : _tp_{vname};",
            ])
        elif ind == "PrevSessionHigh":
            fields.extend([
                f"        private DateTime st_{vname}_day = DateTime.MinValue;",
                f"        private double st_{vname}_cur = double.NaN, st_{vname}_prev = double.NaN;",
            ])
            update_lines.extend([
                f"            if (Time[0].Date != st_{vname}_day) {{ st_{vname}_prev = st_{vname}_cur; st_{vname}_cur = High[0]; st_{vname}_day = Time[0].Date; }}",
                f"            else if (High[0] > st_{vname}_cur) st_{vname}_cur = High[0];",
                f"            {vname}[0] = st_{vname}_prev;",
            ])
        elif ind == "PrevSessionLow":
            fields.extend([
                f"        private DateTime st_{vname}_day = DateTime.MinValue;",
                f"        private double st_{vname}_cur = double.NaN, st_{vname}_prev = double.NaN;",
            ])
            update_lines.extend([
                f"            if (Time[0].Date != st_{vname}_day) {{ st_{vname}_prev = st_{vname}_cur; st_{vname}_cur = Low[0]; st_{vname}_day = Time[0].Date; }}",
                f"            else if (Low[0] < st_{vname}_cur) st_{vname}_cur = Low[0];",
                f"            {vname}[0] = st_{vname}_prev;",
            ])
        elif ind == "ZScoreClose":
            p = int(round(params[0]))
            helpers_needed.add("ZSCORE")
            update_lines.append(f"            {vname}[0] = HqZScoreClose(hqClose, {p});")
        elif ind == "PPO":
            fast, slow = int(round(params[0])), int(round(params[1]))
            helpers_needed.add("EMA")
            fields.append(f"        private double st_{vname}_fPrev = double.NaN, st_{vname}_sPrev = double.NaN;")
            fields.append(f"        private bool st_{vname}_fSeeded = false, st_{vname}_sSeeded = false;")
            update_lines.extend([
                f"            double _ef_{vname} = HqEmaStep(hqClose, {fast}, ref st_{vname}_fPrev, ref st_{vname}_fSeeded);",
                f"            double _es_{vname} = HqEmaStep(hqClose, {slow}, ref st_{vname}_sPrev, ref st_{vname}_sSeeded);",
                f"            {vname}[0] = (!double.IsNaN(_ef_{vname}) && !double.IsNaN(_es_{vname}) && Math.Abs(_es_{vname}) > 1e-12) ? 100.0 * (_ef_{vname} - _es_{vname}) / _es_{vname} : double.NaN;",
            ])
        elif ind == "ATRPct":
            p = int(round(params[0]))
            helpers_needed.add("ATR")
            fields.append(f"        private double st_{vname}_atrPrev = double.NaN;")
            fields.append(f"        private bool st_{vname}_atrSeeded = false;")
            update_lines.extend([
                f"            double _atr_{vname} = HqAtrStep(hqHigh, hqLow, hqClose, {p}, ref st_{vname}_atrPrev, ref st_{vname}_atrSeeded);",
                f"            {vname}[0] = (!double.IsNaN(_atr_{vname}) && Math.Abs(Close[0]) > 1e-12) ? 100.0 * _atr_{vname} / Close[0] : double.NaN;",
            ])
        elif ind in ("DIPlus", "DIMinus"):
            p = int(round(params[0]))
            helpers_needed.add("DI")
            is_plus = "true" if ind == "DIPlus" else "false"
            fields.append(f"        private HqDiState st_{vname} = new HqDiState();")
            update_lines.append(f"            {vname}[0] = HqDiStep(hqHigh, hqLow, hqClose, {p}, st_{vname}, {is_plus});")
        elif ind == "MFI":
            p = int(round(params[0]))
            helpers_needed.add("MFI")
            fields.append(f"        private readonly List<double> st_{vname}_tp = new List<double>();")
            update_lines.append(f"            st_{vname}_tp.Add((High[0] + Low[0] + Close[0]) / 3.0);")
            update_lines.append(f"            {vname}[0] = HqMfi(st_{vname}_tp, hqVol, {p});")
        elif ind == "Supertrend":
            p, mult = int(round(params[0])), float(params[1])
            helpers_needed.update({"ATR", "SUPERTREND"})
            fields.append(f"        private HqSupertrendState st_{vname} = new HqSupertrendState();")
            update_lines.append(f"            {vname}[0] = HqSupertrendStep(hqHigh, hqLow, hqClose, {p}, {mult:g}, st_{vname});")
        elif ind == "RelativeVolume":
            p = int(round(params[0]))
            helpers_needed.add("SMA")
            update_lines.extend([
                f"            double _vs_{vname} = HqSma(hqVol, {p});",
                f"            {vname}[0] = (!double.IsNaN(_vs_{vname}) && _vs_{vname} > 1e-12) ? Volume[0] / _vs_{vname} : double.NaN;",
            ])
        elif ind == "HighestPrev":
            p = int(round(params[0]))
            helpers_needed.add("PREV_EXT")
            update_lines.append(f"            {vname}[0] = HqHighestPrev(hqHigh, {p});")
        elif ind == "LowestPrev":
            p = int(round(params[0]))
            helpers_needed.add("PREV_EXT")
            update_lines.append(f"            {vname}[0] = HqLowestPrev(hqLow, {p});")
        elif ind == "HMA":
            p = max(2, int(round(params[0])))
            half = max(1, p // 2)
            sqrt_p = max(1, int(math.floor(math.sqrt(p))))
            helpers_needed.add("WMA")
            fields.append(f"        private readonly List<double> st_{vname}_diff = new List<double>();")
            update_lines.extend([
                f"            double _wh_{vname} = HqWma(hqClose, {half});",
                f"            double _wf_{vname} = HqWma(hqClose, {p});",
                f"            st_{vname}_diff.Add((!double.IsNaN(_wh_{vname}) && !double.IsNaN(_wf_{vname})) ? 2.0 * _wh_{vname} - _wf_{vname} : double.NaN);",
                f"            {vname}[0] = HqWma(st_{vname}_diff, {sqrt_p});",
            ])
        elif ind == "KAMA":
            p = max(1, int(round(params[0])))
            helpers_needed.add("KAMA")
            fields.append(f"        private double st_{vname}_prev = double.NaN;")
            update_lines.append(f"            {vname}[0] = HqKamaStep(hqClose, {p}, ref st_{vname}_prev);")
        elif ind == "ParabolicSAR":
            step = max(0.005, float(params[0]))
            max_af = max(step, float(params[1]))
            helpers_needed.add("PSAR")
            fields.append(f"        private HqPsarState st_{vname} = new HqPsarState();")
            update_lines.append(f"            {vname}[0] = HqPsarStep(hqHigh, hqLow, hqClose, {step:g}, {max_af:g}, st_{vname});")
        elif ind in ("VWAPUpper", "VWAPLower"):
            mult = float(params[0])
            sign = "+" if ind == "VWAPUpper" else "-"
            fields.extend([
                f"        private DateTime st_{vname}_day = DateTime.MinValue;",
                f"        private double st_{vname}_cumPv = 0.0, st_{vname}_cumPv2 = 0.0, st_{vname}_cumVol = 0.0;",
            ])
            update_lines.extend([
                f"            if (Time[0].Date != st_{vname}_day) {{ st_{vname}_cumPv = 0.0; st_{vname}_cumPv2 = 0.0; st_{vname}_cumVol = 0.0; st_{vname}_day = Time[0].Date; }}",
                f"            double _tp_{vname} = (High[0] + Low[0] + Close[0]) / 3.0;",
                f"            double _v_{vname} = Math.Max(0.0, Volume[0]);",
                f"            st_{vname}_cumPv += _tp_{vname} * _v_{vname}; st_{vname}_cumPv2 += _tp_{vname} * _tp_{vname} * _v_{vname}; st_{vname}_cumVol += _v_{vname};",
                f"            if (st_{vname}_cumVol > 0.0) {{ double _vw = st_{vname}_cumPv / st_{vname}_cumVol; double _sd = Math.Sqrt(Math.Max(0.0, st_{vname}_cumPv2 / st_{vname}_cumVol - _vw * _vw)); {vname}[0] = _vw {sign} {mult:g} * _sd; }} else {vname}[0] = _tp_{vname};",
            ])
        elif ind == "WilliamsR":
            p = max(1, int(round(params[0])))
            helpers_needed.add("WILLR")
            update_lines.append(f"            {vname}[0] = HqWilliamsR(hqHigh, hqLow, hqClose, {p});")
        elif ind == "ChaikinVolatility":
            ep, rp = max(1, int(round(params[0]))), max(1, int(round(params[1])))
            helpers_needed.add("EMA")
            fields.extend([
                f"        private readonly List<double> st_{vname}_hl = new List<double>();",
                f"        private readonly List<double> st_{vname}_ema = new List<double>();",
                f"        private double st_{vname}_prev = 0.0; private bool st_{vname}_seeded = false;",
            ])
            update_lines.extend([
                f"            st_{vname}_hl.Add(High[0] - Low[0]);",
                f"            double _e_{vname} = HqEmaStep(st_{vname}_hl, {ep}, ref st_{vname}_prev, ref st_{vname}_seeded);",
                f"            st_{vname}_ema.Add(_e_{vname});",
                f"            int _cn_{vname} = st_{vname}_ema.Count;",
                f"            {vname}[0] = (_cn_{vname} > {rp} && !double.IsNaN(_e_{vname}) && !double.IsNaN(st_{vname}_ema[_cn_{vname} - 1 - {rp}]) && Math.Abs(st_{vname}_ema[_cn_{vname} - 1 - {rp}]) > 1e-12) ? 100.0 * (_e_{vname} - st_{vname}_ema[_cn_{vname} - 1 - {rp}]) / st_{vname}_ema[_cn_{vname} - 1 - {rp}] : double.NaN;",
            ])
        elif ind == "SqueezeMomentum":
            p = max(2, int(round(params[0])))
            helpers_needed.update({"SMA", "SQUEEZE"})
            fields.append(f"        private readonly List<double> st_{vname}_delta = new List<double>();")
            update_lines.append(f"            {vname}[0] = HqSqueezeMomStep(hqHigh, hqLow, hqClose, {p}, st_{vname}_delta);")
        elif ind in ("IchimokuTenkan", "IchimokuKijun"):
            p = max(1, int(round(params[0])))
            helpers_needed.add("MIDPOINT")
            update_lines.append(f"            {vname}[0] = HqMidpoint(hqHigh, hqLow, {p});")
        elif ind == "BullishEngulfing":
            update_lines.append(f"            {vname}[0] = (CurrentBar >= 1 && Close[1] < Open[1] && Close[0] > Open[0] && Open[0] <= Close[1] && Close[0] >= Open[1] && (Close[0] - Open[0]) > (Open[1] - Close[1])) ? 1.0 : 0.0;")
        elif ind == "BearishEngulfing":
            update_lines.append(f"            {vname}[0] = (CurrentBar >= 1 && Close[1] > Open[1] && Close[0] < Open[0] && Open[0] >= Close[1] && Close[0] <= Open[1] && (Open[0] - Close[0]) > (Close[1] - Open[1])) ? 1.0 : 0.0;")
        elif ind == "Hammer":
            update_lines.extend([
                f"            double _r_{vname} = High[0] - Low[0], _bhi_{vname} = Math.Max(Open[0], Close[0]), _blo_{vname} = Math.Min(Open[0], Close[0]), _b_{vname} = _bhi_{vname} - _blo_{vname};",
                f"            {vname}[0] = (_r_{vname} > 1e-12 && (_blo_{vname} - Low[0]) >= 2.0 * Math.Max(_b_{vname}, _r_{vname} * 0.05) && (High[0] - _bhi_{vname}) <= 0.15 * _r_{vname} && (_bhi_{vname} - Low[0]) >= 0.65 * _r_{vname}) ? 1.0 : 0.0;",
            ])
        elif ind == "ShootingStar":
            update_lines.extend([
                f"            double _r_{vname} = High[0] - Low[0], _bhi_{vname} = Math.Max(Open[0], Close[0]), _blo_{vname} = Math.Min(Open[0], Close[0]), _b_{vname} = _bhi_{vname} - _blo_{vname};",
                f"            {vname}[0] = (_r_{vname} > 1e-12 && (High[0] - _bhi_{vname}) >= 2.0 * Math.Max(_b_{vname}, _r_{vname} * 0.05) && (_blo_{vname} - Low[0]) <= 0.15 * _r_{vname} && (High[0] - _blo_{vname}) >= 0.65 * _r_{vname}) ? 1.0 : 0.0;",
            ])
        elif ind == "Doji":
            update_lines.append(f"            {vname}[0] = ((High[0] - Low[0]) > 1e-12 && Math.Abs(Close[0] - Open[0]) <= 0.10 * (High[0] - Low[0])) ? 1.0 : 0.0;")
        elif ind == "InsideBar":
            update_lines.append(f"            {vname}[0] = (CurrentBar >= 1 && High[0] <= High[1] && Low[0] >= Low[1]) ? 1.0 : 0.0;")
        elif ind == "OutsideBar":
            update_lines.append(f"            {vname}[0] = (CurrentBar >= 1 && High[0] > High[1] && Low[0] < Low[1]) ? 1.0 : 0.0;")
        elif ind == "BullishThreeBarReversal":
            update_lines.append(f"            {vname}[0] = (CurrentBar >= 2 && Low[1] < Low[2] && Low[1] < Low[0] && Close[0] > High[1]) ? 1.0 : 0.0;")
        elif ind == "BearishThreeBarReversal":
            update_lines.append(f"            {vname}[0] = (CurrentBar >= 2 && High[1] > High[2] && High[1] > High[0] && Close[0] < Low[1]) ? 1.0 : 0.0;")
        elif ind == "SessionGapUp":
            update_lines.append(f"            {vname}[0] = (CurrentBar >= 1 && Time[0].Date != Time[1].Date && Open[0] > Close[1]) ? 1.0 : 0.0;")
        elif ind == "SessionGapDown":
            update_lines.append(f"            {vname}[0] = (CurrentBar >= 1 && Time[0].Date != Time[1].Date && Open[0] < Close[1]) ? 1.0 : 0.0;")

    helper_methods: list[str] = []
    if "SMA" in helpers_needed:
        helper_methods.append("""
        private static double HqSma(List<double> src, int period)
        {
            int n = src.Count;
            if (period <= 0 || n < period) return double.NaN;
            double sum = 0.0;
            for (int i = n - period; i < n; i++)
            {
                if (double.IsNaN(src[i])) return double.NaN;
                sum += src[i];
            }
            return sum / period;
        }""")
    if "EMA" in helpers_needed:
        helper_methods.append("""
        private static double HqEmaStep(List<double> src, int period, ref double prev, ref bool seeded)
        {
            int n = src.Count;
            if (period <= 0 || n == 0) return double.NaN;
            double cur = src[n - 1];
            if (!seeded)
            {
                if (n < period) return double.NaN;
                double sum = 0.0;
                for (int i = n - period; i < n; i++)
                {
                    if (double.IsNaN(src[i])) return double.NaN;
                    sum += src[i];
                }
                prev = sum / period;
                seeded = true;
                return prev;
            }
            if (double.IsNaN(cur)) return double.NaN;
            double alpha = 2.0 / (period + 1.0);
            prev = cur * alpha + prev * (1.0 - alpha);
            return prev;
        }""")
    if "WMA" in helpers_needed:
        helper_methods.append("""
        private static double HqWma(List<double> src, int period)
        {
            int n = src.Count;
            if (period <= 0 || n < period) return double.NaN;
            double num = 0.0;
            double denom = period * (period + 1) / 2.0;
            for (int j = 0; j < period; j++)
            {
                double v = src[n - period + j];
                if (double.IsNaN(v)) return double.NaN;
                num += v * (j + 1);
            }
            return num / denom;
        }""")
    if "RSI" in helpers_needed:
        helper_methods.append("""
        private static double HqRsiStep(List<double> close, int period, ref double avgGain, ref double avgLoss, ref bool seeded)
        {
            int n = close.Count;
            if (period <= 0 || n <= period) return double.NaN;
            if (!seeded)
            {
                double sg = 0.0, sl = 0.0;
                for (int i = 1; i <= period; i++)
                {
                    double d = close[i] - close[i - 1];
                    if (d > 0.0) sg += d; else sl -= d;
                }
                avgGain = sg / period;
                avgLoss = sl / period;
                seeded = true;
            }
            else
            {
                double d = close[n - 1] - close[n - 2];
                double g = d > 0.0 ? d : 0.0;
                double l = d < 0.0 ? -d : 0.0;
                avgGain = (avgGain * (period - 1.0) + g) / period;
                avgLoss = (avgLoss * (period - 1.0) + l) / period;
            }
            if (avgLoss == 0.0) return avgGain == 0.0 ? 50.0 : 100.0;
            return 100.0 - 100.0 / (1.0 + avgGain / avgLoss);
        }""")
    if "ATR" in helpers_needed:
        helper_methods.append("""
        private static double HqAtrStep(List<double> high, List<double> low, List<double> close, int period, ref double prev, ref bool seeded)
        {
            int n = close.Count;
            if (period <= 0 || n == 0) return double.NaN;
            if (!seeded)
            {
                if (n < period) return double.NaN;
                double sum = 0.0;
                for (int i = 0; i < period; i++)
                {
                    double tr = (i == 0)
                        ? (high[0] - low[0])
                        : Math.Max(high[i] - low[i], Math.Max(Math.Abs(high[i] - close[i - 1]), Math.Abs(low[i] - close[i - 1])));
                    sum += tr;
                }
                prev = sum / period;
                seeded = true;
                return prev;
            }
            int idx = n - 1;
            double curTr = Math.Max(high[idx] - low[idx], Math.Max(Math.Abs(high[idx] - close[idx - 1]), Math.Abs(low[idx] - close[idx - 1])));
            prev = (prev * (period - 1.0) + curTr) / period;
            return prev;
        }""")
    if "ADX" in helpers_needed:
        helper_methods.append("""
        private class HqAdxState
        {
            public double trS = 0.0, dmPS = 0.0, dmMS = 0.0, adx = 0.0;
            public readonly List<double> dxHist = new List<double>();
        }
        private static double HqAdxStep(List<double> high, List<double> low, List<double> close, int period, HqAdxState st)
        {
            int i = close.Count - 1;
            if (period <= 0 || i == 0) { st.dxHist.Add(double.NaN); return double.NaN; }
            double p = period;
            double hl = high[i] - low[i];
            double hc = Math.Abs(high[i] - close[i - 1]);
            double lc = Math.Abs(low[i] - close[i - 1]);
            double tr = Math.Max(hl, Math.Max(hc, lc));
            double up = high[i] - high[i - 1];
            double dn = low[i - 1] - low[i];
            double dmP = (up > dn && up > 0.0) ? up : 0.0;
            double dmM = (dn > up && dn > 0.0) ? dn : 0.0;
            if (i <= period)
            {
                st.trS += tr; st.dmPS += dmP; st.dmMS += dmM;
                if (i < period) { st.dxHist.Add(double.NaN); return double.NaN; }
            }
            else
            {
                st.trS = st.trS - (st.trS / p) + tr;
                st.dmPS = st.dmPS - (st.dmPS / p) + dmP;
                st.dmMS = st.dmMS - (st.dmMS / p) + dmM;
            }
            double dx = 0.0;
            if (st.trS > 0.0)
            {
                double diP = 100.0 * st.dmPS / st.trS;
                double diM = 100.0 * st.dmMS / st.trS;
                double sumDi = diP + diM;
                dx = sumDi > 0.0 ? 100.0 * Math.Abs(diP - diM) / sumDi : 0.0;
            }
            st.dxHist.Add(dx);
            int firstAdx = 2 * period - 1;
            if (i < firstAdx) return double.NaN;
            if (i == firstAdx)
            {
                double sum = 0.0;
                for (int k = period; k <= firstAdx; k++) sum += st.dxHist[k];
                st.adx = sum / p;
                return st.adx;
            }
            st.adx = (st.adx * (p - 1.0) + dx) / p;
            return st.adx;
        }""")
    if "BB" in helpers_needed:
        helper_methods.append("""
        private static double HqBb(List<double> close, int period, double mult, int mode)
        {
            int n = close.Count;
            if (period <= 0 || n < period) return double.NaN;
            double sum = 0.0, sumSq = 0.0;
            for (int i = n - period; i < n; i++) { sum += close[i]; sumSq += close[i] * close[i]; }
            double m = sum / period;
            double var = Math.Max(0.0, (sumSq / period) - m * m);
            double sd = Math.Sqrt(var);
            double u = m + mult * sd;
            double l = m - mult * sd;
            if (mode == 0) return u;
            if (mode == 1) return m;
            if (mode == 2) return l;
            return Math.Abs(m) < 1e-12 ? double.NaN : (u - l) / m;
        }""")
    if "DONCHIAN" in helpers_needed:
        helper_methods.append("""
        private static double HqHighest(List<double> src, int period)
        {
            int n = src.Count;
            if (period <= 0 || n < period) return double.NaN;
            double hh = double.NegativeInfinity;
            for (int i = n - period; i < n; i++) if (src[i] > hh) hh = src[i];
            return hh;
        }
        private static double HqLowest(List<double> src, int period)
        {
            int n = src.Count;
            if (period <= 0 || n < period) return double.NaN;
            double ll = double.PositiveInfinity;
            for (int i = n - period; i < n; i++) if (src[i] < ll) ll = src[i];
            return ll;
        }""")
    if "STOCH" in helpers_needed:
        helper_methods.append("""
        private static double HqStochK(List<double> high, List<double> low, List<double> close, int kPeriod)
        {
            int n = close.Count;
            if (kPeriod <= 0 || n < kPeriod) return double.NaN;
            double hh = double.NegativeInfinity, ll = double.PositiveInfinity;
            for (int i = n - kPeriod; i < n; i++)
            {
                if (high[i] > hh) hh = high[i];
                if (low[i] < ll) ll = low[i];
            }
            double rng = hh - ll;
            return rng > 0.0 ? 100.0 * (close[n - 1] - ll) / rng : 50.0;
        }""")
    if "CCI" in helpers_needed:
        helper_methods.append("""
        private static double HqCci(List<double> tp, int period)
        {
            int n = tp.Count;
            if (period <= 0 || n < period) return double.NaN;
            double m = HqSma(tp, period);
            double dev = 0.0;
            for (int i = n - period; i < n; i++) dev += Math.Abs(tp[i] - m);
            dev /= period;
            return dev > 1e-12 ? (tp[n - 1] - m) / (0.015 * dev) : 0.0;
        }""")
    if "ZSCORE" in helpers_needed:
        helper_methods.append("""
        private static double HqZScoreClose(List<double> close, int period)
        {
            int n = close.Count;
            if (period <= 0 || n < period) return double.NaN;
            double sum = 0.0, sumSq = 0.0;
            for (int i = n - period; i < n; i++) { sum += close[i]; sumSq += close[i] * close[i]; }
            double m = sum / period;
            double sd = Math.Sqrt(Math.Max(0.0, (sumSq / period) - m * m));
            return sd > 1e-12 ? (close[n - 1] - m) / sd : 0.0;
        }""")
    if "DI" in helpers_needed:
        helper_methods.append("""
        private class HqDiState { public double trS = 0.0, dmPS = 0.0, dmMS = 0.0; }
        private static double HqDiStep(List<double> high, List<double> low, List<double> close, int period, HqDiState st, bool wantPlus)
        {
            int i = close.Count - 1;
            if (period <= 0 || i == 0) return double.NaN;
            double p = period;
            double tr = Math.Max(high[i] - low[i], Math.Max(Math.Abs(high[i] - close[i - 1]), Math.Abs(low[i] - close[i - 1])));
            double up = high[i] - high[i - 1];
            double dn = low[i - 1] - low[i];
            double dmP = (up > dn && up > 0.0) ? up : 0.0;
            double dmM = (dn > up && dn > 0.0) ? dn : 0.0;
            if (i <= period)
            {
                st.trS += tr; st.dmPS += dmP; st.dmMS += dmM;
                if (i < period) return double.NaN;
            }
            else
            {
                st.trS = st.trS - (st.trS / p) + tr;
                st.dmPS = st.dmPS - (st.dmPS / p) + dmP;
                st.dmMS = st.dmMS - (st.dmMS / p) + dmM;
            }
            if (st.trS <= 0.0) return 0.0;
            return wantPlus ? (100.0 * st.dmPS / st.trS) : (100.0 * st.dmMS / st.trS);
        }""")
    if "MFI" in helpers_needed:
        helper_methods.append("""
        private static double HqMfi(List<double> tp, List<double> vol, int period)
        {
            int n = tp.Count;
            if (period <= 0 || n <= period) return double.NaN;
            double pos = 0.0, neg = 0.0;
            for (int j = n - period; j < n; j++)
            {
                double mf = tp[j] * vol[j];
                if (tp[j] > tp[j - 1]) pos += mf;
                else if (tp[j] < tp[j - 1]) neg += mf;
            }
            if (neg == 0.0) return pos == 0.0 ? 50.0 : 100.0;
            return 100.0 - 100.0 / (1.0 + pos / neg);
        }""")
    if "SUPERTREND" in helpers_needed:
        helper_methods.append("""
        private class HqSupertrendState
        {
            public double atrPrev = double.NaN, prevU = double.NaN, prevL = double.NaN;
            public bool atrSeeded = false;
            public int dir = 1;
        }
        private static double HqSupertrendStep(List<double> high, List<double> low, List<double> close, int period, double mult, HqSupertrendState st)
        {
            double atr = HqAtrStep(high, low, close, period, ref st.atrPrev, ref st.atrSeeded);
            if (double.IsNaN(atr)) return double.NaN;
            int i = close.Count - 1;
            double hl2 = 0.5 * (high[i] + low[i]);
            double bu = hl2 + mult * atr;
            double bl = hl2 - mult * atr;
            if (double.IsNaN(st.prevU))
            {
                st.prevU = bu; st.prevL = bl;
                st.dir = close[i] >= hl2 ? 1 : -1;
            }
            else
            {
                double fu = (bu < st.prevU || close[i - 1] > st.prevU) ? bu : st.prevU;
                double fl = (bl > st.prevL || close[i - 1] < st.prevL) ? bl : st.prevL;
                if (st.dir == 1 && close[i] < fl) st.dir = -1;
                else if (st.dir == -1 && close[i] > fu) st.dir = 1;
                st.prevU = fu; st.prevL = fl;
            }
            return st.dir == 1 ? st.prevL : st.prevU;
        }""")
    if "PREV_EXT" in helpers_needed:
        helper_methods.append("""
        private static double HqHighestPrev(List<double> src, int period)
        {
            int n = src.Count;
            if (period <= 0 || n <= period) return double.NaN;
            double hh = double.NegativeInfinity;
            for (int i = n - 1 - period; i < n - 1; i++) if (src[i] > hh) hh = src[i];
            return hh;
        }
        private static double HqLowestPrev(List<double> src, int period)
        {
            int n = src.Count;
            if (period <= 0 || n <= period) return double.NaN;
            double ll = double.PositiveInfinity;
            for (int i = n - 1 - period; i < n - 1; i++) if (src[i] < ll) ll = src[i];
            return ll;
        }""")
    if "KAMA" in helpers_needed:
        helper_methods.append("""
        private static double HqKamaStep(List<double> close, int period, ref double prev)
        {
            int n = close.Count;
            if (n < period) return double.NaN;
            if (n == period) { prev = close[n - 1]; return prev; }
            double change = Math.Abs(close[n - 1] - close[n - 1 - period]);
            double vol = 0.0;
            for (int j = n - period; j < n; j++) vol += Math.Abs(close[j] - close[j - 1]);
            double er = vol > 1e-12 ? change / vol : 0.0;
            double fastSc = 2.0 / 3.0, slowSc = 2.0 / 31.0;
            double sc = Math.Pow(er * (fastSc - slowSc) + slowSc, 2.0);
            prev = prev + sc * (close[n - 1] - prev);
            return prev;
        }""")
    if "PSAR" in helpers_needed:
        helper_methods.append("""
        private class HqPsarState { public bool init = false, isLong = true; public double sar = 0, ep = 0, af = 0.02; }
        private static double HqPsarStep(List<double> high, List<double> low, List<double> close, double step, double maxAf, HqPsarState st)
        {
            int n = close.Count;
            if (n < 2) return double.NaN;
            if (!st.init)
            {
                st.init = true;
                st.isLong = close[1] >= close[0];
                st.sar = st.isLong ? low[0] : high[0];
                st.ep = st.isLong ? high[1] : low[1];
                st.af = step;
                return st.sar;
            }
            int i = n - 1;
            double sar = st.sar + st.af * (st.ep - st.sar);
            if (st.isLong)
            {
                sar = Math.Min(sar, Math.Min(low[i - 1], low[i - 2]));
                if (low[i] < sar) { st.isLong = false; sar = st.ep; st.ep = low[i]; st.af = step; }
                else if (high[i] > st.ep) { st.ep = high[i]; st.af = Math.Min(st.af + step, maxAf); }
            }
            else
            {
                sar = Math.Max(sar, Math.Max(high[i - 1], high[i - 2]));
                if (high[i] > sar) { st.isLong = true; sar = st.ep; st.ep = high[i]; st.af = step; }
                else if (low[i] < st.ep) { st.ep = low[i]; st.af = Math.Min(st.af + step, maxAf); }
            }
            st.sar = sar;
            return sar;
        }""")
    if "WILLR" in helpers_needed:
        helper_methods.append("""
        private static double HqWilliamsR(List<double> high, List<double> low, List<double> close, int period)
        {
            int n = close.Count;
            if (period <= 0 || n < period) return double.NaN;
            double hh = double.NegativeInfinity, ll = double.PositiveInfinity;
            for (int i = n - period; i < n; i++) { if (high[i] > hh) hh = high[i]; if (low[i] < ll) ll = low[i]; }
            double span = hh - ll;
            return span > 1e-12 ? -100.0 * (hh - close[n - 1]) / span : -50.0;
        }""")
    if "MIDPOINT" in helpers_needed:
        helper_methods.append("""
        private static double HqMidpoint(List<double> high, List<double> low, int period)
        {
            int n = high.Count;
            if (period <= 0 || n < period) return double.NaN;
            double hh = double.NegativeInfinity, ll = double.PositiveInfinity;
            for (int i = n - period; i < n; i++) { if (high[i] > hh) hh = high[i]; if (low[i] < ll) ll = low[i]; }
            return 0.5 * (hh + ll);
        }""")
    if "SQUEEZE" in helpers_needed:
        helper_methods.append("""
        private static double HqSqueezeMomStep(List<double> high, List<double> low, List<double> close, int period, List<double> deltaBuf)
        {
            int n = close.Count;
            double sma = HqSma(close, period);
            if (double.IsNaN(sma)) { deltaBuf.Add(double.NaN); return double.NaN; }
            double hh = double.NegativeInfinity, ll = double.PositiveInfinity;
            for (int i = n - period; i < n; i++) { if (high[i] > hh) hh = high[i]; if (low[i] < ll) ll = low[i]; }
            deltaBuf.Add(close[n - 1] - 0.5 * (0.5 * (hh + ll) + sma));
            if (deltaBuf.Count < period) return double.NaN;
            double pf = period, sumX = pf * (pf - 1.0) * 0.5, sumX2 = pf * (pf - 1.0) * (2.0 * pf - 1.0) / 6.0;
            double denom = pf * sumX2 - sumX * sumX;
            if (Math.Abs(denom) < 1e-12) return double.NaN;
            double sumY = 0.0, sumXY = 0.0;
            for (int k = 0; k < period; k++)
            {
                double y = deltaBuf[deltaBuf.Count - period + k];
                if (double.IsNaN(y)) return double.NaN;
                sumY += y; sumXY += k * y;
            }
            double slope = (pf * sumXY - sumX * sumY) / denom;
            double intercept = (sumY - slope * sumX) / pf;
            return intercept + slope * (pf - 1.0);
        }""")

    return fields, init_lines, update_lines, helper_methods


def _format_stop_spec_code(
    spec: Any,
    var_name: str,
    sl_var: str | None = None,
    atr_capture_map: dict[int, str] | None = None,
) -> str:
    if spec == "None" or spec is None:
        return f"double {var_name} = double.NaN;"
    if isinstance(spec, dict) and "Ticks" in spec:
        return f"double {var_name} = {int(spec['Ticks'])} * TickSize;"
    if isinstance(spec, dict) and "AtrMultiple" in spec:
        am = spec["AtrMultiple"]
        p = int(am["period"])
        mult = float(am["mult"])
        atr_var = atr_capture_map[p] if atr_capture_map is not None else "double.NaN"
        return f"double {var_name} = HqAtrDist({atr_var}, {mult:g});"
    if isinstance(spec, dict) and "RrMultiple" in spec and sl_var is not None:
        r = float(spec["RrMultiple"])
        return (
            f"double {var_name} = (!double.IsNaN({sl_var}) && {sl_var} > 0.0) "
            f"? Math.Max(1.0, Math.Round(({sl_var} * {r:g}) / TickSize)) * TickSize : double.NaN;"
        )
    return f"double {var_name} = double.NaN;"


@register_exporter("ninjascript")
class NinjaScriptExporter(BaseExporter):
    file_extension = ".cs"

    def export(self, genome: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
        meta = metadata or {}
        raw_name = str(meta.get("strategy_name", "HelixQuantStrategy"))
        class_name = re.sub(r"[^A-Za-z0-9_]", "", raw_name) or "HelixQuantStrategy"
        if not class_name[0].isalpha():
            class_name = "Strat" + class_name

        used_series: dict[str, tuple[str, tuple[float, ...]]] = {}
        for key in ("entry_long", "entry_short", "exit_long", "exit_short"):
            _collect_series(genome.get(key), used_series)

        sess = genome.get("session", {})
        risk = genome.get("risk", {})
        direction = genome.get("direction", "LongShort")
        start_hhmmss = _to_nt8_hhmmss(sess.get("entry_start_min", 0))
        end_hhmmss = _to_nt8_hhmmss(sess.get("entry_end_min", 1439))
        eod_min = sess.get("eod_flat_min")
        eod_hhmmss = _to_nt8_hhmmss(eod_min) if eod_min is not None else 235959
        allowed_days_mask = int(sess.get("allowed_days_mask", 127))
        entry_windows = sess.get("entry_windows") or []
        if entry_windows:
            win_parts = []
            for s_m, e_m in entry_windows:
                s_h, e_h = _to_nt8_hhmmss(s_m), _to_nt8_hhmmss(e_m)
                if s_h <= e_h:
                    win_parts.append(f"(t >= {s_h} && t <= {e_h})")
                else:
                    win_parts.append(f"(t >= {s_h} || t <= {e_h})")
            in_time_expr = " || ".join(win_parts)
        else:
            in_time_expr = (
                "EntryStartTime <= EntryEndTime "
                "? (t >= EntryStartTime && t <= EntryEndTime) "
                ": (t >= EntryStartTime || t <= EntryEndTime)"
            )
        max_bars = risk.get("max_bars_in_trade")
        warmup = int(meta.get("warmup_bars", 60))

        sl_spec = risk.get("stop_loss", "None")
        tp_spec = risk.get("take_profit", "None")
        tr_spec = risk.get("trailing_stop", "None")
        be_spec = risk.get("breakeven_trigger", "None")

        # Ensure any ATR(period) needed by risk specs is also computed in used_series
        atr_capture_map: dict[int, str] = {}
        for sp in (sl_spec, tp_spec, tr_spec, be_spec):
            if isinstance(sp, dict) and "AtrMultiple" in sp:
                p = int(sp["AtrMultiple"]["period"])
                vname = _series_var_name("ATR", [float(p)])
                used_series[vname] = _series_key("ATR", [float(p)])
                atr_capture_map[p] = f"pendingAtr_{p}"

        fields, init_lines, update_lines, helper_methods = _build_indicator_helpers_and_updates(used_series)

        for p, pvar in sorted(atr_capture_map.items()):
            fields.append(f"        private double {pvar} = double.NaN;")

        capture_atr_lines = [
            f"                    {pvar} = {_series_var_name('ATR', [float(p)])}[0];"
            for p, pvar in sorted(atr_capture_map.items())
        ]

        sl_code = _format_stop_spec_code(sl_spec, "slDist", atr_capture_map=atr_capture_map)
        tp_code = _format_stop_spec_code(tp_spec, "tpDist", sl_var="slDist", atr_capture_map=atr_capture_map)
        tr_code = _format_stop_spec_code(tr_spec, "trDist", sl_var="slDist", atr_capture_map=atr_capture_map)
        be_code = _format_stop_spec_code(be_spec, "beDist", sl_var="slDist", atr_capture_map=atr_capture_map)

        long_cond = _translate_ast(genome.get("entry_long")) if direction in ("LongOnly", "LongShort", "LongShortSymmetric") and genome.get("entry_long") else "false"
        short_cond = _translate_ast(genome.get("entry_short")) if direction in ("ShortOnly", "LongShort", "LongShortSymmetric") and genome.get("entry_short") else "false"
        exit_long_cond = _translate_ast(genome.get("exit_long")) if genome.get("exit_long") else "false"
        exit_short_cond = _translate_ast(genome.get("exit_short")) if genome.get("exit_short") else "false"

        eod_check_block = ""
        eod_entry_guard = "true"
        if eod_min is not None:
            eod_check_block = """
                if (t >= EodFlatTime)
                {
                    if (activeSide == MarketPosition.Long) ExitLong("EOD", "LongEntry");
                    else ExitShort("EOD", "ShortEntry");
                    return;
                }"""
            eod_entry_guard = "(nextBarTime < EodFlatTime)"

        max_bars_block = ""
        if max_bars is not None:
            max_bars_block = f"""
                if ((CurrentBar - entryBarIdx + 1) >= {int(max_bars)})
                {{
                    if (activeSide == MarketPosition.Long) ExitLong("MaxBars", "LongEntry");
                    else ExitShort("MaxBars", "ShortEntry");
                    return;
                }}"""

        cs = f"""#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel.DataAnnotations;
using NinjaTrader.Cbi;
using NinjaTrader.Data;
using NinjaTrader.Gui.NinjaScript;
using NinjaTrader.NinjaScript;
using NinjaTrader.NinjaScript.Strategies;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{{
    public class {class_name} : Strategy
    {{
{chr(10).join(fields)}

        private bool hasActivePos = false;
        private MarketPosition activeSide = MarketPosition.Flat;
        private int entryBarIdx = -1;
        private double activeSl = double.NaN;
        private double activeTp = double.NaN;
        private double activeTrailDist = double.NaN;
        private double activeBeDist = double.NaN;
        private bool beArmed = false;

        protected override void OnStateChange()
        {{
            if (State == State.SetDefaults)
            {{
                Name = "{class_name}";
                Description = "Generated by HelixQuant (Self-Contained Indicators + Managed Exits)";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = false;
                IsInstantiatedOnEachOptimizationIteration = false;
                WarmupBars = {warmup};
                EntryStartTime = {start_hhmmss};
                EntryEndTime = {end_hhmmss};
                EodFlatTime = {eod_hhmmss};
                AllowedDaysMask = {allowed_days_mask};
            }}
            else if (State == State.DataLoaded)
            {{
{chr(10).join(init_lines)}
            }}
        }}

        private void UpdateIndicators()
        {{
{chr(10).join(update_lines)}
        }}
{"".join(helper_methods)}

        private double HqAtrDist(double atr, double mult)
        {{
            if (double.IsNaN(atr) || atr <= 0.0) return double.NaN;
            return Math.Max(1.0, Math.Round(atr * mult / TickSize)) * TickSize;
        }}

        private bool IsAllowedDay(DateTime dt)
        {{
            int bit = ((int)dt.DayOfWeek + 6) % 7; // Mon=0..Sun=6
            return (AllowedDaysMask & (1 << bit)) != 0;
        }}

        private void ResetPosState()
        {{
            hasActivePos = false;
            activeSide = MarketPosition.Flat;
            entryBarIdx = -1;
            activeSl = double.NaN;
            activeTp = double.NaN;
            activeTrailDist = double.NaN;
            activeBeDist = double.NaN;
            beArmed = false;
        }}

        private void SubmitActiveExits()
        {{
            // Keep Managed exit signalName constant ("StopExit" / "TP") so NT8 modifies existing stops cleanly
            if (Position.MarketPosition == MarketPosition.Long)
            {{
                if (!double.IsNaN(activeSl))
                    ExitLongStopMarket(0, true, Position.Quantity, activeSl, "StopExit", "LongEntry");
                if (!double.IsNaN(activeTp))
                    ExitLongLimit(0, true, Position.Quantity, activeTp, "TP", "LongEntry");
            }}
            else if (Position.MarketPosition == MarketPosition.Short)
            {{
                if (!double.IsNaN(activeSl))
                    ExitShortStopMarket(0, true, Position.Quantity, activeSl, "StopExit", "ShortEntry");
                if (!double.IsNaN(activeTp))
                    ExitShortLimit(0, true, Position.Quantity, activeTp, "TP", "ShortEntry");
            }}
        }}

        protected override void OnExecutionUpdate(Execution execution, string executionId, double price, int quantity, MarketPosition marketPosition, string orderId, DateTime time)
        {{
            if (execution.Order == null || execution.Order.OrderState != OrderState.Filled)
                return;

            if (Position.MarketPosition == MarketPosition.Flat)
            {{
                ResetPosState();
                return;
            }}

            if ((execution.Order.Name == "LongEntry" || execution.Order.Name == "ShortEntry") && !hasActivePos)
            {{
                {sl_code}
                {tp_code}
                {tr_code}
                {be_code}

                hasActivePos = true;
                activeSide = Position.MarketPosition;
                entryBarIdx = CurrentBar;
                activeTrailDist = trDist;
                activeBeDist = beDist;
                beArmed = false;

                if (activeSide == MarketPosition.Long)
                {{
                    activeSl = double.IsNaN(slDist) ? double.NaN : Instrument.MasterInstrument.RoundToTickSize(Position.AveragePrice - slDist);
                    activeTp = double.IsNaN(tpDist) ? double.NaN : Instrument.MasterInstrument.RoundToTickSize(Position.AveragePrice + tpDist);
                }}
                else
                {{
                    activeSl = double.IsNaN(slDist) ? double.NaN : Instrument.MasterInstrument.RoundToTickSize(Position.AveragePrice + slDist);
                    activeTp = double.IsNaN(tpDist) ? double.NaN : Instrument.MasterInstrument.RoundToTickSize(Position.AveragePrice - tpDist);
                }}
                SubmitActiveExits();
            }}
        }}

        private double bestFavorable = double.NaN;

        protected override void OnBarUpdate()
        {{
            if (CurrentBar < 0)
                return;

            UpdateIndicators();

            if (CurrentBar < WarmupBars)
                return;

            int t = ToTime(Time[0]);

            if (Position.MarketPosition != MarketPosition.Flat && hasActivePos)
            {{
                if (double.IsNaN(bestFavorable)) bestFavorable = Position.AveragePrice;
                if (activeSide == MarketPosition.Long)
                {{
                    if (High[0] > bestFavorable) bestFavorable = High[0];
                    if (!beArmed && !double.IsNaN(activeBeDist) && (bestFavorable - Position.AveragePrice) >= activeBeDist)
                    {{
                        double bePx = Instrument.MasterInstrument.RoundToTickSize(Position.AveragePrice);
                        if (double.IsNaN(activeSl) || bePx > activeSl) {{ activeSl = bePx; beArmed = true; }}
                    }}
                    if (!double.IsNaN(activeTrailDist))
                    {{
                        double cand = Instrument.MasterInstrument.RoundToTickSize(bestFavorable - activeTrailDist);
                        if (double.IsNaN(activeSl) || cand > activeSl) activeSl = cand;
                    }}
                }}
                else if (activeSide == MarketPosition.Short)
                {{
                    if (Low[0] < bestFavorable) bestFavorable = Low[0];
                    if (!beArmed && !double.IsNaN(activeBeDist) && (Position.AveragePrice - bestFavorable) >= activeBeDist)
                    {{
                        double bePx = Instrument.MasterInstrument.RoundToTickSize(Position.AveragePrice);
                        if (double.IsNaN(activeSl) || bePx < activeSl) {{ activeSl = bePx; beArmed = true; }}
                    }}
                    if (!double.IsNaN(activeTrailDist))
                    {{
                        double cand = Instrument.MasterInstrument.RoundToTickSize(bestFavorable + activeTrailDist);
                        if (double.IsNaN(activeSl) || cand < activeSl) activeSl = cand;
                    }}
                }}
{eod_check_block}{max_bars_block}
                if (activeSide == MarketPosition.Long && ({exit_long_cond}))
                {{
                    ExitLong("SigExit", "LongEntry");
                    return;
                }}
                if (activeSide == MarketPosition.Short && ({exit_short_cond}))
                {{
                    ExitShort("SigExit", "ShortEntry");
                    return;
                }}

                SubmitActiveExits();
                return;
            }}

            bestFavorable = double.NaN;
            int nextBarTime = (BarsPeriod.BarsPeriodType == BarsPeriodType.Minute)
                ? ToTime(Time[0].AddMinutes(BarsPeriod.Value))
                : t;
            bool inTime = {in_time_expr};
            bool inWindow = inTime && {eod_entry_guard} && IsAllowedDay(Time[0]);

            if (Position.MarketPosition == MarketPosition.Flat && inWindow)
            {{
                bool longSig = {long_cond};
                bool shortSig = {short_cond};
                if (longSig && !shortSig)
                {{
{chr(10).join(capture_atr_lines)}
                    EnterLong(1, "LongEntry");
                }}
                else if (shortSig && !longSig)
                {{
{chr(10).join(capture_atr_lines)}
                    EnterShort(1, "ShortEntry");
                }}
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

        [NinjaScriptProperty]
        [Display(Name = "AllowedDaysMask", Order = 5, GroupName = "Session")]
        public int AllowedDaysMask {{ get; set; }}
        #endregion
    }}
}}
"""
        return cs
