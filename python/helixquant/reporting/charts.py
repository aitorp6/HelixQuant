from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from helixquant.reporting.stats import (
    compute_directional_equity_series,
    compute_gene_importance,
)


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
                text=[f"Fresh Blood: +{p[2]} individuals" for p in fb_points],
                hoverinfo="text+x",
            ),
            secondary_y=False,
        )
    fig.update_layout(title="Evolutionary Convergence", template="plotly_white", height=380, legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(title_text="Generation")
    fig.update_yaxes(title_text="Fitness", secondary_y=False)
    fig.update_yaxes(title_text="Avg Nodes", secondary_y=True)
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
            go.Scatter(x=gens, y=fits, name=f"Island: {name}", mode="lines+markers", line=dict(width=2))
        )
    fig.update_layout(
        title="Island Evolution (Best Local Fitness)",
        xaxis_title="Generation",
        yaxis_title="Local Fitness",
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
                name="Pareto Front",
            )
        ]
    )
    fig.update_layout(
        title="Pareto Front / Candidates (Calmar vs Max Drawdown %)",
        xaxis_title="Max Drawdown (%)",
        yaxis_title="Calmar Ratio",
        template="plotly_white",
        height=380,
    )
    return fig


def build_equity_drawdown_chart(
    segments: list[tuple[str, list[dict[str, Any]], str]],
    bh_curve: list[dict[str, Any]] | None = None,
) -> go.Figure:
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

    if bh_curve:
        bxs = [datetime.fromtimestamp(p["timestamp"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M") for p in bh_curve]
        beq = np.array([p["equity"] for p in bh_curve], dtype=np.float64)
        bpeak = np.maximum.accumulate(beq)
        bdd = np.where(bpeak > 1e-12, -(bpeak - beq) / bpeak * 100.0, 0.0)
        fig.add_trace(go.Scatter(x=bxs, y=beq, name="Buy & Hold", mode="lines", line=dict(color="#64748b", width=1.6, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=bxs, y=bdd, name="DD% (Buy & Hold)", mode="lines", line=dict(color="#64748b", width=1, dash="dash")), row=2, col=1)

    fig.update_layout(title="Equity Curve & Drawdown (%)", template="plotly_white", height=520, legend=dict(orientation="h", y=1.08))
    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    return fig


def build_random_entry_chart(benchmarks: dict[str, Any] | None) -> go.Figure | None:
    re_data = (benchmarks or {}).get("random_entry")
    if not re_data:
        return None
    specs = [
        ("per_sim_sharpe", "sharpe", "Sharpe Ratio", "#2ca02c"),
        ("per_sim_net_profit", "net_profit", "Net Profit ($)", "#1f77b4"),
        ("per_sim_profit_factor", "profit_factor", "Profit Factor", "#9467bd"),
    ]
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[
            f"{title} (Beat {(re_data.get(key) or {}).get('percentile', 0.0):.0f}%)"
            for _, key, title, _ in specs
        ],
        horizontal_spacing=0.08,
    )
    for idx, (arr_key, sum_key, title, color) in enumerate(specs):
        col = idx + 1
        vals = re_data.get(arr_key) or []
        summary = re_data.get(sum_key) or {}
        real_val = float(summary.get("real", 0.0))
        if vals:
            fig.add_trace(
                go.Histogram(x=vals, nbinsx=25, marker_color=color, opacity=0.75, name=f"Random {title}", showlegend=False),
                row=1,
                col=col,
            )
            fig.add_vline(
                x=real_val,
                line_dash="dash",
                line_color="#d62728",
                line_width=2.5,
                row=1,
                col=col,
            )
    sims = int(re_data.get("simulations", 0))
    tl = int(re_data.get("target_long_trades", 0))
    ts = int(re_data.get("target_short_trades", 0))
    fig.update_layout(
        title=f"Random Entry Benchmark ({sims} sims, same Risk & Session, target {tl}L/{ts}S; red = Real Strategy)",
        template="plotly_white",
        height=380,
        margin=dict(t=80, b=50),
        showlegend=False,
    )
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
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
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
            hovertemplate="Year %{y} - %{x}: $%{z:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(title="Monthly Net PnL Heatmap ($)", template="plotly_white", height=360)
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
        subplot_titles=("PnL Distribution ($)", "MAE vs MFE ($)", "Net PnL by Hour (UTC)"),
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
            name="PnL/Hour",
            marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in df_h["pnl"]],
        ),
        row=1,
        col=3,
    )
    fig.update_layout(title="Trade Diagnostics", template="plotly_white", height=360, showlegend=False)
    fig.update_xaxes(title_text="PnL ($)", row=1, col=1)
    fig.update_xaxes(title_text="MAE ($)", row=1, col=2)
    fig.update_yaxes(title_text="MFE ($)", row=1, col=2)
    fig.update_xaxes(title_text="Entry Hour", row=1, col=3)
    return fig


def build_monte_carlo_chart(mc: dict[str, Any]) -> go.Figure:
    steps = mc["percentile_steps"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.65, 0.35], subplot_titles=("Monte Carlo Simulation Fan", "Max Drawdown (%) Distribution"))
    fig.add_trace(go.Scatter(x=steps, y=mc["p95_curve"], name="P95", line=dict(color="rgba(44,160,44,0.3)", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=mc["p5_curve"], name="P5", fill="tonexty", fillcolor="rgba(44,160,44,0.12)", line=dict(color="rgba(44,160,44,0.3)", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=mc["p75_curve"], name="P75", line=dict(color="rgba(31,119,180,0.4)", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=mc["p25_curve"], name="P25", fill="tonexty", fillcolor="rgba(31,119,180,0.18)", line=dict(color="rgba(31,119,180,0.4)", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=mc["p50_curve"], name="Median (P50)", line=dict(color="#1f77b4", width=2.5)), row=1, col=1)

    fig.add_trace(go.Histogram(x=mc["max_dd_pcts"], nbinsx=30, name="Max DD%", marker_color="#d62728"), row=1, col=2)
    fig.update_layout(
        title=f"Monte Carlo ({mc['simulations']} sims | Prob Positive: {mc['prob_positive']*100:.1f}% | Prob Ruin: {mc['prob_ruin']*100:.1f}%)",
        template="plotly_white",
        height=390,
    )
    fig.update_xaxes(title_text="Trade #", row=1, col=1)
    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_xaxes(title_text="Max Drawdown (%)", row=1, col=2)
    return fig


def build_sensitivity_chart(sens: dict[str, Any]) -> go.Figure | None:
    pts = sens.get("points") or []
    if not pts:
        return None
    labels = [p["label"] for p in pts]
    metric_specs = [
        ("net_profit", "base_net_profit", "Net Profit ($)", lambda v: "#2ca02c" if v > 0 else "#d62728"),
        ("sharpe", "base_sharpe", "Sharpe Ratio", lambda v: "#2ca02c" if v > 0 else "#d62728"),
        ("profit_factor", "base_profit_factor", "Profit Factor", lambda v: "#2ca02c" if v >= 1.0 else "#d62728"),
        ("max_drawdown_pct", "base_max_drawdown_pct", "Max Drawdown (%)", lambda _v: "#ff7f0e"),
        ("calmar", "base_calmar", "Calmar Ratio", lambda v: "#2ca02c" if v > 0 else "#d62728"),
        ("total_trades", "base_total_trades", "Total Trades", lambda _v: "#7f7f7f"),
    ]
    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=[f"{title} Under Perturbation" for _, _, title, _ in metric_specs],
        horizontal_spacing=0.08,
        vertical_spacing=0.22,
    )
    for idx, (key, base_key, title, color_fn) in enumerate(metric_specs):
        row = idx // 3 + 1
        col = idx % 3 + 1
        vals = [float(p.get(key, 0.0)) for p in pts]
        colors = [color_fn(v) for v in vals]
        fig.add_trace(
            go.Bar(x=labels, y=vals, marker_color=colors, name=title),
            row=row,
            col=col,
        )
        if base_key in sens:
            fig.add_hline(
                y=float(sens.get(base_key, 0.0)),
                line_dash="dash",
                line_color="#1f77b4",
                row=row,
                col=col,
            )
    fig.update_xaxes(tickangle=-30)
    fig.update_layout(
        title=f"Parameter Sensitivity Analysis (Profitable: {sens['profitable_ratio']*100:.0f}%)",
        template="plotly_white",
        height=680,
        margin=dict(t=80, b=70),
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
        title="Cumulative PnL & Drawdown by Direction (Total vs Long vs Short)",
        template="plotly_white",
        height=500,
        legend=dict(orientation="h", y=1.09),
    )
    fig.update_yaxes(title_text="Cumulative PnL ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown ($)", row=2, col=1)
    return fig


def build_exit_and_calendar_chart(trades: list[dict[str, Any]]) -> go.Figure | None:
    if not trades:
        return None
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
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
            "Net PnL by Exit Reason ($)",
            "PnL by Day of Week (Long vs Short)",
            "Annual PnL (Long vs Short)",
        ),
    )

    fig.add_trace(
        go.Bar(
            x=exit_grp["reason"],
            y=exit_grp["pnl"],
            text=[f"n={c}" for c in exit_grp["cnt"]],
            textposition="auto",
            marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in exit_grp["pnl"]],
            name="Exit Reason",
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
            text="Breakdown by Exit Reason, Day of Week, and Year",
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
            "Duration (Bars) vs PnL ($)",
            "PnL Distribution (Long vs Short)",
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
            text="Edge Stability, Trade Duration, and Directional Distribution",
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
    fig.update_xaxes(title_text="Trade #", row=1, col=1)
    fig.update_yaxes(title_text="Expectancy ($)", row=1, col=1)
    fig.update_xaxes(title_text="Bars in Trade", row=1, col=2)
    fig.update_yaxes(title_text="PnL ($)", row=1, col=2)
    fig.update_xaxes(title_text="PnL ($)", row=1, col=3)
    return fig


def build_top_strategies_comparison_chart(
    top_strategies: list[dict[str, Any]],
    show_oos: bool = False,
) -> go.Figure | None:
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
        if show_oos:
            for seg_name, pts, _color in segs:
                if "Test" in seg_name and pts:
                    chosen = (seg_name, pts)
                    break
        else:
            for seg_name, pts, _color in segs:
                if "Train" in seg_name and pts:
                    chosen = (seg_name, pts)
                    break
        if chosen is None and segs:
            for seg_name, pts, _color in segs:
                if (not show_oos and "Test" in seg_name) or not pts:
                    continue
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
    chart_title = (
        "Out-of-Sample (Test) PnL Comparison — Top Strategies ($)"
        if show_oos
        else "In-Sample (Train) PnL Comparison — Top Strategies ($)"
    )
    fig.update_layout(
        title=chart_title,
        xaxis_title="Date (UTC)",
        yaxis_title="Net PnL Since OOS Start ($)",
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", y=1.10),
    )
    return fig


def build_gene_importance_chart(hall_of_fame: list[dict[str, Any]]) -> go.Figure | None:
    imp = compute_gene_importance(hall_of_fame)
    if imp["total_strategies"] == 0 or not imp["indicators"]:
        return None

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            f"Top Indicators in HoF (n={imp['total_strategies']})",
            "AST Operators Share (%)",
            "Risk & Stop Genes (% of HoF)",
        ),
        horizontal_spacing=0.14,
    )

    top_inds = list(reversed(imp["indicators"][:12]))
    fig.add_trace(
        go.Bar(
            y=[r["name"] for r in top_inds],
            x=[r["strategy_pct"] for r in top_inds],
            orientation="h",
            name="Indicators",
            marker_color="#1f77b4",
            text=[f"{r['strategy_pct']:.0f}%" for r in top_inds],
            textposition="auto",
            customdata=[
                [r["strategy_count"], r["total_occurrences"], r["avg_fitness"]]
                for r in top_inds
            ],
            hovertemplate=(
                "<b>%{y}</b><br>HoF Presence: %{x:.1f}% (%{customdata[0]} strats)"
                "<br>Total AST Nodes: %{customdata[1]}"
                "<br>Avg Fitness: %{customdata[2]:.3f}<extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    ops = list(reversed(imp["operators"][:10]))
    if ops:
        fig.add_trace(
            go.Bar(
                y=[r["name"] for r in ops],
                x=[r["pct"] for r in ops],
                orientation="h",
                name="Operators",
                marker_color="#ff7f0e",
                text=[f"{r['pct']:.0f}%" for r in ops],
                textposition="auto",
                customdata=[r["count"] for r in ops],
                hovertemplate="<b>%{y}</b><br>Share: %{x:.1f}% (%{customdata} uses)<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    rgenes = list(reversed(imp["risk_genes"][:10]))
    if rgenes:
        fig.add_trace(
            go.Bar(
                y=[r["name"] for r in rgenes],
                x=[r["pct"] for r in rgenes],
                orientation="h",
                name="Risk Genes",
                marker_color="#2ca02c",
                text=[f"{r['pct']:.0f}%" for r in rgenes],
                textposition="auto",
                customdata=[r["count"] for r in rgenes],
                hovertemplate="<b>%{y}</b><br>HoF Presence: %{x:.1f}% (%{customdata} strats)<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=3,
        )

    fig.update_layout(
        title=dict(text="Indicator & Gene Importance Across Hall of Fame", x=0.01, y=0.96),
        template="plotly_white",
        height=440,
        margin=dict(t=95, b=50, l=90, r=30),
    )
    fig.update_xaxes(title_text="% of HoF", range=[0, 105], row=1, col=1)
    fig.update_xaxes(title_text="% of AST Ops", range=[0, 105], row=1, col=2)
    fig.update_xaxes(title_text="% of HoF", range=[0, 105], row=1, col=3)
    return fig


def build_synthetic_validation_chart(synth_val: dict[str, Any]) -> go.Figure | None:
    periods = (synth_val or {}).get("periods") or {}
    if not periods:
        return None

    metric_specs = [
        ("per_curve_net_profit", "net_profit", "Net Profit ($)", "#1f77b4"),
        ("per_curve_sharpe", "sharpe", "Sharpe Ratio", "#2ca02c"),
        ("per_curve_profit_factor", "profit_factor", "Profit Factor", "#9467bd"),
        ("per_curve_max_drawdown_pct", "max_drawdown_pct", "Max Drawdown (%)", "#ff7f0e"),
        ("per_curve_calmar", "calmar", "Calmar Ratio", "#17becf"),
        ("per_curve_total_trades", "total_trades", "Total Trades", "#7f7f7f"),
    ]
    active_specs = [
        spec
        for spec in metric_specs
        if any((entry.get("synthetic") or {}).get(spec[0]) for entry in periods.values())
    ]
    if not active_specs:
        return None

    ncols = 3 if len(active_specs) >= 3 else len(active_specs)
    nrows = (len(active_specs) + ncols - 1) // ncols
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=[f"{spec[2]}: Real vs. Synthetic" for spec in active_specs],
        horizontal_spacing=0.08,
        vertical_spacing=0.14 if nrows > 1 else 0.1,
    )

    for idx, (curve_key, real_key, _title, color) in enumerate(active_specs):
        row = idx // ncols + 1
        col = idx % ncols + 1
        real_x, real_y = [], []
        for label, entry in periods.items():
            syn = entry.get("synthetic") or {}
            real = entry.get("real") or {}
            vals = syn.get(curve_key) or []
            if vals:
                fig.add_trace(
                    go.Box(
                        y=vals,
                        name=label,
                        marker_color=color,
                        boxmean=True,
                        showlegend=False,
                    ),
                    row=row,
                    col=col,
                )
                real_x.append(label)
                real_y.append(float(real.get(real_key, 0.0)))
        if real_x:
            fig.add_trace(
                go.Scatter(
                    x=real_x,
                    y=real_y,
                    mode="markers",
                    name="Real Strategy",
                    marker=dict(symbol="diamond", size=11, color="#d62728", line=dict(width=1.5, color="#111")),
                    showlegend=(idx == 0),
                ),
                row=row,
                col=col,
            )

    period_tag = " / ".join(periods.keys())
    fig.update_layout(
        title=dict(text=f"Multi-Period Synthetic Validation ({period_tag})", x=0.01, y=0.98 if nrows > 1 else 0.96),
        template="plotly_white",
        height=700 if nrows > 1 else 420,
        margin=dict(t=110, b=50),
        legend=dict(orientation="h", x=1.0, xanchor="right", y=1.08 if nrows > 1 else 1.13, yanchor="bottom"),
    )
    return fig


def build_synthetic_bank_comparison_chart(compare_data: dict[str, Any]) -> go.Figure | None:
    curves = compare_data.get("curves") or []
    if not curves:
        return None
    meta = compare_data.get("meta") or {}
    ts_full = [
        datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        for t in (compare_data.get("timestamps") or [])
    ]
    ts_zoom = [
        datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        for t in (compare_data.get("zoom_timestamps") or [])
    ]
    palette = ["#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]

    fig = make_subplots(
        rows=4,
        cols=2,
        specs=[
            [{"colspan": 2}, None],
            [{"colspan": 2}, None],
            [{}, {}],
            [{}, {}],
        ],
        subplot_titles=(
            "Full Series Close Price: Original vs. Synthetic Curves",
            f"Zoomed-In Last {len(ts_zoom)} Bars Close Price",
            "Volume vs. Time (Full Series)",
            f"Volume vs. Time (Last {len(ts_zoom)} Bars)",
            "Log-Returns Autocorrelation ACF(1..20)",
            "Squared Returns (Volatility Clustering) ACF²(1..20)",
        ),
        vertical_spacing=0.08,
        horizontal_spacing=0.08,
    )

    # Real traces
    fig.add_trace(
        go.Scatter(
            x=ts_full,
            y=compare_data.get("real_close") or [],
            name="Original",
            legendgroup="Original",
            line=dict(color="#1f77b4", width=2.0),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts_zoom,
            y=compare_data.get("real_zoom_close") or [],
            name="Original",
            legendgroup="Original",
            line=dict(color="#1f77b4", width=2.0),
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts_full,
            y=compare_data.get("real_volume") or [],
            name="Original",
            legendgroup="Original",
            line=dict(color="#1f77b4", width=1.4),
            showlegend=False,
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts_zoom,
            y=compare_data.get("real_zoom_volume") or [],
            name="Original",
            legendgroup="Original",
            line=dict(color="#1f77b4", width=1.6),
            showlegend=False,
        ),
        row=3,
        col=2,
    )
    real_acf = compare_data.get("real_acf") or []
    real_acf2 = compare_data.get("real_acf_sq") or []
    lags = list(range(1, len(real_acf) + 1))
    fig.add_trace(
        go.Bar(x=lags, y=real_acf, name="Original", legendgroup="Original", marker_color="#1f77b4", showlegend=False),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=lags, y=real_acf2, name="Original", legendgroup="Original", marker_color="#1f77b4", showlegend=False),
        row=4,
        col=2,
    )

    # Synthetic curve traces
    for i, c in enumerate(curves):
        col_hex = palette[i % len(palette)]
        cidx = c.get("curve_index", i + 1)
        cname = f"Synthetic #{cidx}"
        fig.add_trace(
            go.Scatter(
                x=ts_full,
                y=c.get("close") or [],
                name=cname,
                legendgroup=cname,
                line=dict(color=col_hex, width=1.4),
                opacity=0.85,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=ts_zoom,
                y=c.get("zoom_close") or [],
                name=cname,
                legendgroup=cname,
                line=dict(color=col_hex, width=1.5),
                opacity=0.85,
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=ts_full,
                y=c.get("volume") or [],
                name=cname,
                legendgroup=cname,
                line=dict(color=col_hex, width=1.2),
                opacity=0.75,
                showlegend=False,
            ),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=ts_zoom,
                y=c.get("zoom_volume") or [],
                name=cname,
                legendgroup=cname,
                line=dict(color=col_hex, width=1.3),
                opacity=0.8,
                showlegend=False,
            ),
            row=3,
            col=2,
        )
        fig.add_trace(
            go.Bar(
                x=lags,
                y=c.get("acf") or [],
                name=cname,
                legendgroup=cname,
                marker_color=col_hex,
                showlegend=False,
            ),
            row=4,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=lags,
                y=c.get("acf_sq") or [],
                name=cname,
                legendgroup=cname,
                marker_color=col_hex,
                showlegend=False,
            ),
            row=4,
            col=2,
        )

    fig.update_layout(
        title=dict(
            text=(
                f"Synthetic Bank Comparison — {meta.get('symbol', '')} "
                f"(mode={meta.get('swap_mode', '')}, keep={meta.get('keep', '')}, tick={meta.get('tick_size', '')})"
            ),
            x=0.01,
            y=0.99,
        ),
        template="plotly_white",
        height=1250,
        margin=dict(t=110, b=50),
        barmode="group",
        legend=dict(orientation="h", x=1.0, xanchor="right", y=1.03, yanchor="bottom"),
    )
    return fig
