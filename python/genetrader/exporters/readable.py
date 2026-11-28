from __future__ import annotations

import json
from typing import Any

import yaml

from genetrader.exporters.base import BaseExporter, register_exporter


def format_series_ref(ref: dict[str, Any]) -> str:
    ind = ref["indicator"]
    params = ref.get("params") or []
    shift = int(ref.get("shift") or 0)
    if params:
        p_str = ", ".join(str(int(p)) if float(p).is_integer() else f"{p:g}" for p in params)
        base = f"{ind}({p_str})"
    else:
        base = ind
    return f"{base}[{shift}]" if shift > 0 else base


def format_operand(op: dict[str, Any]) -> str:
    if "Series" in op:
        return format_series_ref(op["Series"])
    if "Const" in op:
        val = op["Const"]
        return str(int(val)) if float(val).is_integer() else f"{val:g}"
    return str(op)


def expr_to_pseudocode(expr: dict[str, Any] | None, indent: int = 0) -> str:
    if expr is None:
        return "(ninguna)"
    pad = "  " * indent
    if "And" in expr:
        a, b = expr["And"]
        return f"(\n{pad}  {expr_to_pseudocode(a, indent + 1)}\n{pad}  AND {expr_to_pseudocode(b, indent + 1)}\n{pad})"
    if "Or" in expr:
        a, b = expr["Or"]
        return f"(\n{pad}  {expr_to_pseudocode(a, indent + 1)}\n{pad}  OR {expr_to_pseudocode(b, indent + 1)}\n{pad})"
    if "Not" in expr:
        return f"NOT ({expr_to_pseudocode(expr['Not'], indent)})"
    if "Cmp" in expr:
        c = expr["Cmp"]
        op = ">" if c["op"] == "Gt" else "<"
        return f"{format_series_ref(c['left'])} {op} {format_operand(c['right'])}"
    if "Cross" in expr:
        c = expr["Cross"]
        verb = "CrossAbove" if c["dir"] == "Above" else "CrossBelow"
        return f"{verb}({format_series_ref(c['left'])}, {format_operand(c['right'])})"
    if "Rising" in expr:
        r = expr["Rising"]
        return f"Rising({format_series_ref(r['series'])}, {r['bars']} bars)"
    if "Falling" in expr:
        f_node = expr["Falling"]
        return f"Falling({format_series_ref(f_node['series'])}, {f_node['bars']} bars)"
    return str(expr)


def format_stop_spec(spec: Any) -> str:
    if spec == "None" or spec is None:
        return "Desactivado"
    if isinstance(spec, dict):
        if "Ticks" in spec:
            return f"{spec['Ticks']} ticks"
        if "AtrMultiple" in spec:
            am = spec["AtrMultiple"]
            return f"{am['mult']}x ATR({am['period']})"
        if "RrMultiple" in spec:
            return f"{spec['RrMultiple']}x Riesgo (R:R)"
    return str(spec)


def _fmt_hhmm(minutes: int) -> str:
    h, m = divmod(int(minutes), 60)
    return f"{h:02d}:{m:02d}"


@register_exporter("json")
class JsonExporter(BaseExporter):
    file_extension = ".json"

    def export(self, genome: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
        payload = {"genome": genome}
        if metadata:
            payload["metadata"] = metadata
        return json.dumps(payload, indent=2)


@register_exporter("yaml")
class YamlExporter(BaseExporter):
    file_extension = ".yaml"

    def export(self, genome: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
        payload = {"genome": genome}
        if metadata:
            payload["metadata"] = metadata
        return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


@register_exporter("readable")
class ReadableMarkdownExporter(BaseExporter):
    file_extension = ".md"

    def export(self, genome: dict[str, Any], metadata: dict[str, Any] | None = None) -> str:
        risk = genome.get("risk", {})
        sess = genome.get("session", {})
        lines = [
            f"# Estrategia GeneTrader ({genome.get('direction', 'LongShort')})",
            "",
            f"- **Schema:** `{genome.get('schema_version', '1.0')}`",
            f"- **Dirección:** `{genome.get('direction', 'LongShort')}`",
            f"- **Ventana de entrada:** `{_fmt_hhmm(sess.get('entry_start_min', 0))}` - `{_fmt_hhmm(sess.get('entry_end_min', 1439))}`",
            f"- **Cierre intradía (EOD flat):** `{_fmt_hhmm(sess['eod_flat_min']) if sess.get('eod_flat_min') is not None else 'Desactivado'}`",
            "",
            "## Reglas de Entrada / Salida",
            "",
            "### Entry Long",
            "```text",
            expr_to_pseudocode(genome.get("entry_long")),
            "```",
            "",
            "### Entry Short",
            "```text",
            expr_to_pseudocode(genome.get("entry_short")),
            "```",
        ]
        if genome.get("exit_long") is not None:
            lines += ["", "### Exit Long", "```text", expr_to_pseudocode(genome.get("exit_long")), "```"]
        if genome.get("exit_short") is not None:
            lines += ["", "### Exit Short", "```text", expr_to_pseudocode(genome.get("exit_short")), "```"]

        lines += [
            "",
            "## Gestión de Riesgo",
            "",
            f"- **Stop Loss:** {format_stop_spec(risk.get('stop_loss'))}",
            f"- **Take Profit:** {format_stop_spec(risk.get('take_profit'))}",
            f"- **Trailing Stop:** {format_stop_spec(risk.get('trailing_stop'))}",
            f"- **Breakeven Trigger:** {format_stop_spec(risk.get('breakeven_trigger'))}",
            f"- **Max Bars in Trade:** `{risk.get('max_bars_in_trade')}`",
        ]

        if metadata and "metrics" in metadata:
            m = metadata["metrics"]
            lines += [
                "",
                "## Métricas",
                "",
                "| Métrica | Valor |",
                "|---|---:|",
                f"| Net Profit ($) | {m.get('net_profit', 0):.2f} |",
                f"| Sharpe | {m.get('sharpe', 0):.3f} |",
                f"| Calmar | {m.get('calmar', 0):.3f} |",
                f"| Profit Factor | {m.get('profit_factor', 0):.3f} |",
                f"| Max Drawdown (%) | {m.get('max_drawdown_pct', 0):.2f}% |",
                f"| Total Trades | {m.get('total_trades', 0)} |",
                f"| Win Rate | {m.get('win_rate', 0) * 100:.1f}% |",
            ]
        return "\n".join(lines) + "\n"
