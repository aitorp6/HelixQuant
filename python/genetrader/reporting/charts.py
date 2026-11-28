from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from genetrader.reporting.stats import compute_directional_equity_series


def build_evolution_chart(history: list[dict[str, Any]]) -> go.Figure:
    gens = [h["generation"] for h in history]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=gens, y=[h["best_fitness"] for h in history], name="Best Fitness", mode="lines+markers", line=dict(width=2.5, color="#1f77b4")),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=gens, y=[h["avg_fitness"] for h in history], name="Avg Fitness", mode="lines", line=dict(dash="dash", color="#ff7f0e")),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=gens, y=[h["median_fitness"] for h in history], name="Median Fitness", mode="lines", line=dict(dash="dot", color="#2ca02c")),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=gens, y=[h["avg_nodes"] for h in history], name="Avg AST Nodes", mode="lines", line=dict(color="#9467bd", width=1.5)),
        secondary_y=True,
    )
    fb_points = [(h["generation"], h["best_fitness"], h.get("fresh_blood_injected", 0)) for h in history if h.get("fresh_blood_injected", 0) > 0]
    if fb_points:
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in fb_points],
                y=[p[1] for p in fb_points],
                name="Fresh Blood",
                mode="markers",
                marker=dict(symbol="diamond", size=10, color="#d62728"),
                text=[f"Fresh Blood: +{p[2]} individuos" for p in fb_points],
                hoverinfo="text+x",
            ),
            secondary_y=False,
        )
    fig.update_layout(title="Convergencia Evolutiva", template="plotly_white", height=380, legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(title_text="Generación")
    fig.update_yaxes(title_text="Fitness", secondary_y=False)
    fig.update_yaxes(title_text="Nodos Promedio", secondary_y=True)
    return fig


def build_islands_chart(history: list[dict[str, Any]]) -> go.Figure | None:
    if not history or not any(h.get("island_stats") for h in history):
        return None
    gens = [h["generation"] for h in history]
    island_names = [ist["name"] for ist in (history[0].get("island_stats") or [])]
    if not island_names:
        return None

    fig = go.Figure()
    for idx, name in enumerate(island_names):
        fits = []
        for h in history:
            stats = h.get("island_stats") or []
            fits.append(stats[idx]["best_fitness"] if idx < len(stats) else None)
        fig.add_trace(
            go.Scatter(x=gens, y=fits, name=f"Isla: {name}", mode="lines+markers", line=dict(width=2))
        )
    fig.update_layout(
        title="Evolución por Isla (Mejor Fitness Local)",
        xaxis_title="Generación",
        yaxis_title="Fitness Local",
        template="plotly_white",
        height=360,
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def build_pareto_chart(pareto: list[dict[str, Any]], objective_names: list[str] | None = None) -> go.Figure | None:
    if len(pareto) < 2:
        return None
    calmar = [p["metrics"]["calmar"] for p in pareto]
    dd = [p["metrics"]["max_drawdown_pct"] for p in pareto]
    nodes = [sum(1 for _ in str(p["genome"])) if False else p["metrics"].get("total_trades", 0) for p in pareto]
    sharpe = [p["metrics"]["sharpe"] for p in pareto]
    hover = [
        f"Rank #{i+1}<br>Net: ${p['metrics']['net_profit']:.0f}<br>Sharpe: {p['metrics']['sharpe']:.2f}<br>Calmar: {p['metrics']['calmar']:.2f}<br>MaxDD: {p['metrics']['max_drawdown_pct']:.2f}%<br>Trades: {p['metrics']['total_trades']}"
        for i, p in enumerate(pareto)
    ]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=dd,
                y=calmar,
                mode="markers",
                marker=dict(size=12, color=sharpe, colorscale="Viridis", showscale=True, colorbar=dict(title="Sharpe")),
                text=hover,
                hoverinfo="text",
                name="Frente de Pareto",
            )
        ]
    )
    fig.update_layout(
        title="Frente de Pareto / Candidatos (Calmar vs Max Drawdown %)",
        xaxis_title="Max Drawdown (%)",
        yaxis_title="Calmar Ratio",
        template="plotly_white",
        height=380,
    )
    return fig


def build_equity_drawdown_chart(segments: list[tuple[str, list[dict[str, Any]], str]]) -> go.Figure:
    """segments: list of (label, equity_curve_points, color)."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.7, 0.3])
    for label, pts, color in segments:
        if not pts:
            continue
        xs = [datetime.fromtimestamp(p["timestamp"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M") for p in pts]
        eq = np.array([p["equity"] for p in pts], dtype=np.float64)
        peak = np.maximum.accumulate(eq)
        dd_pct = np.where(peak > 1e-12, -(peak - eq) / peak * 100.0, 0.0)
        fig.add_trace(go.Scatter(x=xs, y=eq, name=f"Equity ({label})", mode="lines", line=dict(color=color, width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=xs, y=dd_pct, name=f"DD% ({label})", mode="lines", fill="tozeroy", line=dict(color=color, width=1)), row=2, col=1)

    fig.update_layout(title="Curva de Equity y Drawdown (%)", template="plotly_white", height=520, legend=dict(orientation="h", y=1.08))
    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    return fig


def build_monthly_heatmap(trades: list[dict[str, Any]]) -> go.Figure | None:
    if not trades:
        return None
    df = pd.DataFrame(
        [
            {
                "dt": datetime.fromtimestamp(t["exit_time"], tz=timezone.utc),
                "pnl": float(t["net_pnl"]),
            }
            for t in trades
        ]
    )
    df["year"] = df["dt"].dt.year
    df["month"] = df["dt"].dt.month
    piv = df.pivot_table(index="year", columns="month", values="pnl", aggfunc="sum", fill_value=0.0)
    months = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    piv = piv.reindex(columns=range(1, 13), fill_value=0.0)

    fig = go.Figure(
        data=go.Heatmap(
            z=piv.values,
            x=months,
            y=[str(y) for y in piv.index],
            colorscale="RdYlGn",
            zmid=0.0,
            text=[[f"${v:,.0f}" for v in row] for row in piv.values],
            texttemplate="%{text}",
            hovertemplate="Año %{y} - %{x}: $%{z:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(title="Heatmap Mensual de PnL Neto ($)", template="plotly_white", height=360)
    return fig


def build_trade_diagnostics_chart(trades: list[dict[str, Any]]) -> go.Figure | None:
    if not trades:
        return None
    pnls = [t["net_pnl"] for t in trades]
    maes = [t.get("mae_usd", 0.0) for t in trades]
    mfes = [t.get("mfe_usd", 0.0) for t in trades]
    hours = [datetime.fromtimestamp(t["entry_time"], tz=timezone.utc).hour for t in trades]

    df_h = pd.DataFrame({"hour": hours, "pnl": pnls}).groupby("hour", as_index=False)["pnl"].sum()

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Distribución PnL ($)", "MAE vs MFE ($)", "PnL Neto por Hora (UTC)"),
    )
    fig.add_trace(go.Histogram(x=pnls, nbinsx=30, name="PnL", marker_color="#1f77b4"), row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=maes,
            y=mfes,
            mode="markers",
            name="Trades",
            marker=dict(color=pnls, colorscale="RdYlGn", cmid=0, size=7, opacity=0.75),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            x=df_h["hour"],
            y=df_h["pnl"],
            name="PnL/Hora",
            marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in df_h["pnl"]],
        ),
        row=1,
        col=3,
    )
    fig.update_layout(title="Diagnóstico de Operaciones", template="plotly_white", height=360, showlegend=False)
    fig.update_xaxes(title_text="PnL ($)", row=1, col=1)
    fig.update_xaxes(title_text="MAE ($)", row=1, col=2)
    fig.update_yaxes(title_text="MFE ($)", row=1, col=2)
    fig.update_xaxes(title_text="Hora Entrada", row=1, col=3)
    return fig


def build_monte_carlo_chart(mc: dict[str, Any]) -> go.Figure:
    steps = mc["percentile_steps"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.65, 0.35], subplot_titles=("Abanico de Simulación Monte Carlo", "Distribución Max Drawdown (%)"))
    fig.add_trace(go.Scatter(x=steps, y=mc["p95_curve"], name="P95", line=dict(color="rgba(44,160,44,0.3)", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=mc["p5_curve"], name="P5", fill="tonexty", fillcolor="rgba(44,160,44,0.12)", line=dict(color="rgba(44,160,44,0.3)", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=mc["p75_curve"], name="P75", line=dict(color="rgba(31,119,180,0.4)", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=mc["p25_curve"], name="P25", fill="tonexty", fillcolor="rgba(31,119,180,0.18)", line=dict(color="rgba(31,119,180,0.4)", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=mc["p50_curve"], name="Mediana (P50)", line=dict(color="#1f77b4", width=2.5)), row=1, col=1)

    fig.add_trace(go.Histogram(x=mc["max_dd_pcts"], nbinsx=30, name="Max DD%", marker_color="#d62728"), row=1, col=2)
    fig.update_layout(
        title=f"Monte Carlo ({mc['simulations']} sims | Prob Positiva: {mc['prob_positive']*100:.1f}% | Prob Ruina: {mc['prob_ruin']*100:.1f}%)",
        template="plotly_white",
        height=390,
    )
    fig.update_xaxes(title_text="Nº Trade", row=1, col=1)
    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_xaxes(title_text="Max Drawdown (%)", row=1, col=2)
    return fig


def build_sensitivity_chart(sens: dict[str, Any]) -> go.Figure | None:
    pts = sens.get("points") or []
    if not pts:
        return None
    labels = [p["label"] for p in pts]
    sharpes = [p["sharpe"] for p in pts]
    profits = [p["net_profit"] for p in pts]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Sharpe bajo Perturbación", "Net Profit ($) bajo Perturbación"))
    fig.add_trace(
        go.Bar(x=labels, y=sharpes, marker_color=["#2ca02c" if s > 0 else "#d62728" for s in sharpes], name="Sharpe"),
        row=1,
        col=1,
    )
    fig.add_hline(y=sens.get("base_sharpe", 0.0), line_dash="dash", line_color="#1f77b4", row=1, col=1)
    fig.add_trace(
        go.Bar(x=labels, y=profits, marker_color=["#2ca02c" if v > 0 else "#d62728" for v in profits], name="Net Profit"),
        row=1,
        col=2,
    )
    fig.add_hline(y=sens.get("base_net_profit", 0.0), line_dash="dash", line_color="#1f77b4", row=1, col=2)
    fig.update_layout(
        title=f"Análisis de Sensibilidad Paramétrica (Rentables: {sens['profitable_ratio']*100:.0f}%)",
        template="plotly_white",
        height=380,
        showlegend=False,
    )
    return fig


def build_long_short_equity_chart(trades: list[dict[str, Any]]) -> go.Figure | None:
    if not trades:
        return None
    series = compute_directional_equity_series(trades)
    if not series["Total"][0]:
        return None

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.65, 0.35],
    )
    palette = [
        ("Total", "#1f77b4", 2.5, "solid"),
        ("Long", "#2ca02c", 2.0, "solid"),
        ("Short", "#d62728", 2.0, "solid"),
    ]
    for label, color, width, dash in palette:
        xs, pnls, dds = series[label]
        if not xs:
            continue
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=pnls,
                name=f"PnL {label}",
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=dds,
                name=f"DD$ {label}",
                mode="lines",
                fill="tozeroy" if label == "Total" else None,
                line=dict(color=color, width=1.3),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        title="Curva de PnL Acumulado y Drawdown por Dirección (Total vs Long vs Short)",
        template="plotly_white",
        height=500,
        legend=dict(orientation="h", y=1.09),
    )
    fig.update_yaxes(title_text="PnL Acumulado ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown ($)", row=2, col=1)
    return fig


def build_exit_and_calendar_chart(trades: list[dict[str, Any]]) -> go.Figure | None:
    if not trades:
        return None
    day_names = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
    df = pd.DataFrame(
        [
            {
                "pnl": float(t.get("net_pnl", 0.0)),
                "side": t.get("side", "Long"),
                "reason": str(t.get("exit_reason", "Unknown")),
                "dt": datetime.fromtimestamp(int(t.get("exit_time", 0)), tz=timezone.utc),
            }
            for t in trades
        ]
    )
    df["dow"] = df["dt"].dt.day_of_week
    df["year"] = df["dt"].dt.year.astype(str)

    exit_grp = (
        df.groupby("reason", as_index=False)
        .agg(pnl=("pnl", "sum"), cnt=("pnl", "count"))
        .sort_values("pnl", ascending=False)
    )

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "PnL Neto por Motivo de Salida ($)",
            "PnL por Día de la Semana (Long vs Short)",
            "PnL Anual (Long vs Short)",
        ),
    )

    fig.add_trace(
        go.Bar(
            x=exit_grp["reason"],
            y=exit_grp["pnl"],
            text=[f"n={c}" for c in exit_grp["cnt"]],
            textposition="auto",
            marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in exit_grp["pnl"]],
            name="Motivo Salida",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    for side, color in [("Long", "#2ca02c"), ("Short", "#d62728")]:
        sub = df[df["side"] == side]
        if sub.empty:
            continue
        dow_grp = sub.groupby("dow")["pnl"].sum().reindex(range(7), fill_value=0.0)
        fig.add_trace(
            go.Bar(
                x=day_names,
                y=dow_grp.values,
                name=side,
                marker_color=color,
                legendgroup=side,
            ),
            row=1,
            col=2,
        )
        yr_grp = sub.groupby("year")["pnl"].sum().sort_index()
        fig.add_trace(
            go.Bar(
                x=list(yr_grp.index),
                y=yr_grp.values,
                name=side,
                marker_color=color,
                legendgroup=side,
                showlegend=False,
            ),
            row=1,
            col=3,
        )

    fig.update_layout(
        title=dict(
            text="Desglose por Motivo de Salida, Día de la Semana y Año",
            x=0.01,
            xanchor="left",
            y=0.96,
            yanchor="top",
        ),
        template="plotly_white",
        height=430,
        margin=dict(t=120, b=65),
        barmode="group",
        legend=dict(orientation="h", x=1.0, xanchor="right", y=1.15, yanchor="bottom"),
    )
    return fig


def build_edge_and_holding_chart(trades: list[dict[str, Any]]) -> go.Figure | None:
    if not trades:
        return None
    ordered = sorted(trades, key=lambda t: (int(t.get("exit_time", 0)), int(t.get("exit_bar", 0))))
    pnls = np.array([float(t.get("net_pnl", 0.0)) for t in ordered], dtype=np.float64)
    bars = [int(t.get("bars_held", 1)) for t in ordered]
    sides = [t.get("side", "Long") for t in ordered]

    n = len(pnls)
    win = min(20, max(2, n // 4)) if n >= 3 else 1
    roll_exp = pd.Series(pnls).rolling(window=win, min_periods=1).mean().to_numpy()

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            f"Rolling Expectancy ({win} trades)",
            "Duración (Barras) vs PnL ($)",
            "Distribución PnL (Long vs Short)",
        ),
    )

    trade_nums = list(range(1, n + 1))
    fig.add_trace(
        go.Scatter(
            x=trade_nums,
            y=roll_exp,
            mode="lines",
            name="Rolling Expectancy",
            line=dict(color="#1f77b4", width=2),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#64748b", row=1, col=1)

    for side, color in [("Long", "#2ca02c"), ("Short", "#d62728")]:
        idx = [i for i, s in enumerate(sides) if s == side]
        if not idx:
            continue
        fig.add_trace(
            go.Scatter(
                x=[bars[i] for i in idx],
                y=[float(pnls[i]) for i in idx],
                mode="markers",
                name=side,
                marker=dict(color=color, size=7, opacity=0.65),
                legendgroup=side,
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Histogram(
                x=[float(pnls[i]) for i in idx],
                nbinsx=25,
                name=side,
                marker_color=color,
                opacity=0.55,
                legendgroup=side,
                showlegend=False,
            ),
            row=1,
            col=3,
        )

    fig.update_layout(
        title=dict(
            text="Estabilidad del Edge, Duración de Trades y Distribución Direccional",
            x=0.01,
            xanchor="left",
            y=0.96,
            yanchor="top",
        ),
        template="plotly_white",
        height=430,
        margin=dict(t=120, b=65),
        barmode="overlay",
        legend=dict(orientation="h", x=1.0, xanchor="right", y=1.15, yanchor="bottom"),
    )
    fig.update_xaxes(title_text="Nº Trade", row=1, col=1)
    fig.update_yaxes(title_text="Expectancy ($)", row=1, col=1)
    fig.update_xaxes(title_text="Barras en Trade", row=1, col=2)
    fig.update_yaxes(title_text="PnL ($)", row=1, col=2)
    fig.update_xaxes(title_text="PnL ($)", row=1, col=3)
    return fig


def build_top_strategies_comparison_chart(top_strategies: list[dict[str, Any]]) -> go.Figure | None:
    if len(top_strategies) < 2:
        return None
    fig = go.Figure()
    added = 0
    for item in top_strategies:
        rank = item.get("rank", added + 1)
        island = item.get("island_name")
        label = f"#{rank}" + (f" ({island})" if island else "")
        segs = item.get("equity_segments") or []
        chosen = None
        for seg_name, pts, _color in segs:
            if "Test" in seg_name and pts:
                chosen = (seg_name, pts)
                break
        if chosen is None and segs:
            for seg_name, pts, _color in reversed(segs):
                if pts:
                    chosen = (seg_name, pts)
                    break
        if chosen is None:
            continue
        _seg_name, pts = chosen
        xs = [datetime.fromtimestamp(p["timestamp"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M") for p in pts]
        base = float(pts[0]["equity"])
        ys = [float(p["equity"]) - base for p in pts]
        fig.add_trace(
            go.Scatter(x=xs, y=ys, name=label, mode="lines", line=dict(width=2.2 if rank == 1 else 1.6))
        )
        added += 1

    if added < 2:
        return None
    fig.update_layout(
        title="Comparativa de PnL Out-of-Sample — Top Estrategias ($)",
        xaxis_title="Fecha (UTC)",
        yaxis_title="PnL Neto desde Inicio OOS ($)",
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", y=1.10),
    )
    return fig
