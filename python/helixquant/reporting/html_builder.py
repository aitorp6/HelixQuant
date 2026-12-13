from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio

from helixquant.exporters.readable import expr_to_pseudocode, format_stop_spec
from helixquant.reporting.charts import (
    build_edge_and_holding_chart,
    build_equity_drawdown_chart,
    build_evolution_chart,
    build_exit_and_calendar_chart,
    build_gene_importance_chart,
    build_islands_chart,
    build_long_short_equity_chart,
    build_monte_carlo_chart,
    build_monthly_heatmap,
    build_pareto_chart,
    build_random_entry_chart,
    build_sensitivity_chart,
    build_synthetic_bank_comparison_chart,
    build_synthetic_validation_chart,
    build_top_strategies_comparison_chart,
    build_trade_diagnostics_chart,
)
from helixquant.reporting.stats import compute_direction_stats, extract_extreme_trades


def _metric_cards_html(metrics: dict[str, Any], title: str) -> str:
    avg_win = float(metrics.get("avg_win", 0.0))
    avg_loss = float(metrics.get("avg_loss", 0.0))
    payoff = (avg_win / avg_loss) if avg_loss > 1e-12 else (99.0 if avg_win > 0 else 0.0)
    items = [
        ("Net Profit", f"${metrics.get('net_profit', 0):,.2f}"),
        ("Sharpe", f"{metrics.get('sharpe', 0):.3f}"),
        ("Sortino", f"{metrics.get('sortino', 0):.3f}"),
        ("Calmar", f"{metrics.get('calmar', 0):.3f}"),
        ("Profit Factor", f"{metrics.get('profit_factor', 0):.2f}"),
        ("Max DD %", f"{metrics.get('max_drawdown_pct', 0):.2f}%"),
        ("Trades", f"{metrics.get('total_trades', 0)}"),
        ("Win Rate", f"{metrics.get('win_rate', 0)*100:.1f}%"),
        ("Expectancy", f"${metrics.get('expectancy', 0):,.2f}"),
        ("Payoff Ratio", f"{payoff:.2f}"),
        ("SQN", f"{metrics.get('sqn', 0):.2f}"),
        ("Equity R²", f"{metrics.get('equity_r2', 0):.3f}"),
        ("Ulcer Index", f"{metrics.get('ulcer_index', 0):.2f}"),
        ("Martin Ratio", f"{metrics.get('martin_ratio', 0):.2f}"),
        ("Recovery Factor", f"{metrics.get('recovery_factor', 0):.2f}"),
        ("K-Ratio", f"{metrics.get('k_ratio', 0):.2f}"),
        ("Omega Ratio", f"{metrics.get('omega_ratio', 0):.2f}"),
        ("Tail Ratio", f"{metrics.get('tail_ratio', 0):.2f}"),
        ("Lake Ratio", f"{metrics.get('lake_ratio', 0):.3f}"),
        ("Max DD Days", f"{metrics.get('max_dd_duration_days', 0)}"),
        ("Monthly Win %", f"{metrics.get('monthly_win_rate', 0)*100:.1f}%"),
        ("Dir Balance", f"{metrics.get('directional_balance', 0):.2f}"),
        ("Avg Bars", f"{metrics.get('avg_bars_in_trade', 0):.1f}"),
        ("Longs (N | $)", f"{metrics.get('long_trades', 0)} | ${metrics.get('long_net_profit', 0):,.0f}"),
        ("Shorts (N | $)", f"{metrics.get('short_trades', 0)} | ${metrics.get('short_net_profit', 0):,.0f}"),
    ]
    cards = "".join(
        f'<div class="card"><div class="label">{k}</div><div class="val">{v}</div></div>'
        for k, v in items
    )
    return f"<h3>{html.escape(title)}</h3><div class='cards'>{cards}</div>"


def _direction_table_html(trades: list[dict[str, Any]], initial_capital: float) -> str:
    if not trades:
        return ""
    stats = compute_direction_stats(trades, initial_capital=initial_capital)
    rows_spec = [
        ("Trades", "total_trades", "int"),
        ("Winners / Losers", "_wl", "wl"),
        ("Win Rate (%)", "win_rate", "pct"),
        ("Net Profit ($)", "net_profit", "usd"),
        ("Gross Profit ($)", "gross_profit", "usd"),
        ("Gross Loss ($)", "gross_loss", "usd"),
        ("Commissions ($)", "total_commission", "usd"),
        ("Profit Factor", "profit_factor", "f2"),
        ("Expectancy ($/trade)", "expectancy", "usd"),
        ("Avg Win ($)", "avg_win", "usd"),
        ("Avg Loss ($)", "avg_loss", "usd"),
        ("Payoff Ratio", "payoff_ratio", "f2"),
        ("Largest Win ($)", "largest_win", "usd"),
        ("Largest Loss ($)", "largest_loss", "usd"),
        ("Max Consec. Wins", "max_consec_wins", "int"),
        ("Max Consec. Losses", "max_consec_losses", "int"),
        ("Max Drawdown ($)", "max_dd_usd", "usd"),
        ("Max Drawdown (%)", "max_dd_pct", "pct"),
        ("Recovery Factor", "recovery_factor", "f2"),
        ("Avg Duration (bars)", "avg_bars_held", "f1"),
        ("Avg MAE ($)", "avg_mae_usd", "usd"),
        ("Avg MFE ($)", "avg_mfe_usd", "usd"),
        ("MFE Efficiency (%)", "mfe_efficiency", "pct"),
    ]

    def _fmt(d: dict[str, Any], key: str, kind: str) -> str:
        if kind == "wl":
            return f"{d['winning_trades']} / {d['losing_trades']}"
        v = d.get(key, 0)
        if kind == "int":
            return f"{int(v)}"
        if kind == "usd":
            return f"${float(v):,.2f}"
        if kind == "pct":
            return f"{float(v):.2f}%"
        if kind == "f1":
            return f"{float(v):.1f}"
        return f"{float(v):.2f}"

    body = []
    for label, key, kind in rows_spec:
        body.append(
            f"<tr><td>{html.escape(label)}</td>"
            f"<td class='num'>{_fmt(stats['All'], key, kind)}</td>"
            f"<td class='num long'>{_fmt(stats['Long'], key, kind)}</td>"
            f"<td class='num short'>{_fmt(stats['Short'], key, kind)}</td></tr>"
        )

    return f"""
    <div class="panel">
      <h2>Directional Statistics: Total vs. Long vs. Short</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>Metric</th><th class="num">Total (All)</th><th class="num long">Long</th><th class="num short">Short</th></tr>
          </thead>
          <tbody>{"".join(body)}</tbody>
        </table>
      </div>
    </div>
    """


def _hof_table_html(candidates: list[dict[str, Any]] | None) -> str:
    if not candidates:
        return ""
    rows = []
    for idx, c in enumerate(candidates[:10], start=1):
        m = c.get("metrics", {})
        isl = c.get("island_name") or "-"
        rows.append(
            f"<tr>"
            f"<td>#{idx}</td>"
            f"<td><code>{html.escape(str(isl))}</code></td>"
            f"<td class='num'>{c.get('fitness', 0):.3f}</td>"
            f"<td class='num'>${m.get('net_profit', 0):,.2f}</td>"
            f"<td class='num'>{m.get('sharpe', 0):.2f}</td>"
            f"<td class='num'>{m.get('calmar', 0):.2f}</td>"
            f"<td class='num'>{m.get('profit_factor', 0):.2f}</td>"
            f"<td class='num'>{m.get('max_drawdown_pct', 0):.2f}%</td>"
            f"<td class='num'>{m.get('win_rate', 0)*100:.1f}%</td>"
            f"<td class='num'>{m.get('total_trades', 0)} ({m.get('long_trades', 0)}L/{m.get('short_trades', 0)}S)</td>"
            f"</tr>"
        )
    return f"""
    <div class="panel">
      <h2>Top Candidates (Hall of Fame / Pareto)</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>Rank</th><th>Island</th><th class="num">Fitness</th><th class="num">Net Profit</th><th class="num">Sharpe</th><th class="num">Calmar</th><th class="num">PF</th><th class="num">Max DD%</th><th class="num">Win Rate</th><th class="num">Trades (L/S)</th></tr>
          </thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
    </div>
    """


def _top_strategies_table_html(
    top_strategies: list[dict[str, Any]],
    show_oos: bool = False,
    synthetic_ranking_metric: str | None = None,
) -> str:
    has_synth = any(s.get("synthetic_validation") or s.get("synthetic_summary") for s in top_strategies)
    resolved_metric = next(
        (
            str((s.get("synthetic_summary") or {}).get("metric"))
            for s in top_strategies
            if (s.get("synthetic_summary") or {}).get("metric")
        ),
        synthetic_ranking_metric or "sharpe",
    )
    rows = []
    for s in top_strategies:
        rank = s["rank"]
        isl = s.get("island_name") or "-"
        tr = s.get("train_metrics") or {}
        va = s.get("val_metrics") or {}
        te = s.get("test_metrics") or {}
        focus = te if show_oos else tr
        val_cell = f"${va.get('net_profit', 0):,.2f}" if va else "-"

        synth_cols = ""
        if has_synth and not show_oos:
            ss = s.get("synthetic_summary") or {}
            sv = s.get("synthetic_validation") or {}
            periods = sv.get("periods") or {}
            p = periods.get("IS (Train)") or periods.get("OOS (Val)") or {}
            sd = p.get("synthetic") or {}
            rd = p.get("real") or {}
            metric_key = str(ss.get("metric") or resolved_metric)
            if ss:
                s_mean = float(ss.get("mean", 0.0))
                z = float(ss.get("zscore", 0.0))
                pct_pos = float(ss.get("profitable_pct", 0.0))
                mean_str = (
                    f"${s_mean:,.0f}"
                    if metric_key == "net_profit"
                    else (f"{s_mean:.0f}" if metric_key == "total_trades" else f"{s_mean:.2f}")
                )
                synth_cols = (
                    f"<td class='num'>{mean_str}</td>"
                    f"<td class='num'>{z:+.2f}</td>"
                    f"<td class='num'>{pct_pos:.0f}%</td>"
                )
            elif sd:
                m_stats = sd.get(metric_key) or sd.get("sharpe") or {}
                s_mean = float(m_stats.get("mean", 0.0))
                s_std = float(m_stats.get("std", 0.0))
                r_val = float(rd.get(metric_key, rd.get("sharpe", 0.0)))
                z = (r_val - s_mean) / s_std if s_std > 1e-9 else 0.0
                pct_pos = float(sd.get("profitable_pct", 0.0))
                mean_str = (
                    f"${s_mean:,.0f}"
                    if metric_key == "net_profit"
                    else (f"{s_mean:.0f}" if metric_key == "total_trades" else f"{s_mean:.2f}")
                )
                synth_cols = (
                    f"<td class='num'>{mean_str}</td>"
                    f"<td class='num'>{z:+.2f}</td>"
                    f"<td class='num'>{pct_pos:.0f}%</td>"
                )
            else:
                synth_cols = "<td class='num'>-</td><td class='num'>-</td><td class='num'>-</td>"

        if show_oos:
            extra_cols = f"<td class='num'>${tr.get('net_profit', 0):,.2f}</td><td class='num'>{val_cell}</td>"
        else:
            extra_cols = ""

        rows.append(
            f"<tr>"
            f"<td><b>#{rank}</b></td>"
            f"<td><code>{html.escape(str(isl))}</code></td>"
            f"<td class='num'>{s.get('fitness', 0):.3f}</td>"
            f"{extra_cols}"
            f"<td class='num'><b>${focus.get('net_profit', 0):,.2f}</b></td>"
            f"<td class='num'>{focus.get('sharpe', 0):.2f}</td>"
            f"<td class='num'>{focus.get('calmar', 0):.2f}</td>"
            f"<td class='num'>{focus.get('profit_factor', 0):.2f}</td>"
            f"<td class='num'>{focus.get('max_drawdown_pct', 0):.2f}%</td>"
            f"<td class='num'>{focus.get('win_rate', 0)*100:.1f}%</td>"
            f"<td class='num'>{focus.get('total_trades', 0)} ({focus.get('long_trades', 0)}L/{focus.get('short_trades', 0)}S)</td>"
            f"{synth_cols}"
            f"<td><button class='open-btn' onclick=\"openTab('tab-strat-{rank}')\">Open #{rank}</button></td>"
            f"</tr>"
        )

    if show_oos:
        group_row = ""
        headers = (
            "<th>Rank</th><th>Island</th><th class='num'>Train Fit</th>"
            "<th class='num'>Train Net</th><th class='num'>Val Net</th>"
            "<th class='num'>Test Net (OOS)</th><th class='num'>Test Sharpe</th>"
            "<th class='num'>Test Calmar</th><th class='num'>Test PF</th>"
            "<th class='num'>Test DD%</th><th class='num'>Test WR</th>"
            "<th class='num'>Test Trades (L/S)</th><th>Details</th>"
        )
    else:
        synth_group = (
            f"<th colspan='3' class='num' style='border-left:1px solid #cbd5e1;'>"
            f"Synthetic (IS (Train) &middot; {html.escape(resolved_metric)})</th>"
            if has_synth
            else ""
        )
        group_row = (
            "<tr>"
            "<th colspan='2'></th>"
            "<th colspan='8' class='num' style='border-left:1px solid #cbd5e1;'>In-Sample (Train)</th>"
            f"{synth_group}"
            "<th></th>"
            "</tr>"
        )
        synth_hdrs = (
            "<th class='num'>Mean</th><th class='num'>Z-Score</th><th class='num'>Prof %</th>"
            if has_synth
            else ""
        )
        headers = (
            "<th>Rank</th><th>Island</th><th class='num'>Train Fit</th>"
            "<th class='num'>Train Net</th><th class='num'>Train Sharpe</th>"
            "<th class='num'>Train Calmar</th><th class='num'>Train PF</th>"
            "<th class='num'>Train DD%</th><th class='num'>Train WR</th>"
            f"<th class='num'>Train Trades (L/S)</th>{synth_hdrs}<th>Details</th>"
        )

    return f"""
    <div class="panel">
      <h2>Top {len(top_strategies)} Saved Strategies Comparison</h2>
      <div class="table-wrap">
        <table>
          <thead>
            {group_row}
            <tr>{headers}</tr>
          </thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
    </div>
    """


def _extreme_trades_html(trades: list[dict[str, Any]]) -> str:
    if not trades:
        return ""
    winners, losers = extract_extreme_trades(trades, top_n=8)
    if not winners and not losers:
        return ""

    def _rows(subset: list[dict[str, Any]]) -> str:
        out = []
        for t in subset:
            side = str(t.get("side", "Long"))
            badge = "badge-long" if side == "Long" else "badge-short"
            exit_ts = int(t.get("exit_time", 0))
            dt_str = datetime.fromtimestamp(exit_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if exit_ts else "-"
            out.append(
                f"<tr>"
                f"<td>{dt_str}</td>"
                f"<td><span class='badge {badge}'>{html.escape(side)}</span></td>"
                f"<td class='num'>{float(t.get('entry_price', 0)):.2f} → {float(t.get('exit_price', 0)):.2f}</td>"
                f"<td class='num'>{int(t.get('bars_held', 0))}</td>"
                f"<td>{html.escape(str(t.get('exit_reason', '-')))}</td>"
                f"<td class='num'>${float(t.get('mae_usd', 0)):,.0f} / ${float(t.get('mfe_usd', 0)):,.0f}</td>"
                f"<td class='num'><b>${float(t.get('net_pnl', 0)):,.2f}</b></td>"
                f"</tr>"
            )
        return "".join(out)

    return f"""
    <div class="panel">
      <h2>Best &amp; Worst Trades</h2>
      <div class="two-col">
        <div>
          <h3>Top Winners</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Exit (UTC)</th><th>Side</th><th class="num">Price</th><th class="num">Bars</th><th>Reason</th><th class="num">MAE / MFE</th><th class="num">Net PnL</th></tr></thead>
              <tbody>{_rows(winners) or "<tr><td colspan='7'>No winning trades</td></tr>"}</tbody>
            </table>
          </div>
        </div>
        <div>
          <h3>Top Losers</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Exit (UTC)</th><th>Side</th><th class="num">Price</th><th class="num">Bars</th><th>Reason</th><th class="num">MAE / MFE</th><th class="num">Net PnL</th></tr></thead>
              <tbody>{_rows(losers) or "<tr><td colspan='7'>No losing trades</td></tr>"}</tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
    """


def _render_figs_html(
    figs: list[go.Figure],
    include_plotlyjs: bool | str,
    plotly_state: dict[str, bool],
) -> str:
    divs = []
    for fig in figs:
        inc = include_plotlyjs if not plotly_state["emitted"] else False
        plotly_state["emitted"] = True
        divs.append(f'<div class="panel">{pio.to_html(fig, full_html=False, include_plotlyjs=inc)}</div>')
    return "".join(divs)


def _synthetic_validation_table_html(synth_val: dict[str, Any] | None) -> str:
    periods = (synth_val or {}).get("periods") or {}
    if not periods:
        return ""
    rows_html = []
    for label, entry in periods.items():
        real = entry.get("real") or {}
        syn = entry.get("synthetic") or {}
        sn = syn.get("net_profit") or {}
        ss = syn.get("sharpe") or {}
        spf = syn.get("profit_factor") or {}
        sdd = syn.get("max_drawdown_pct") or {}
        scal = syn.get("calmar") or {}
        strd = syn.get("total_trades") or {}
        rows_html.append(
            "<tr>"
            f"<td><b>{html.escape(label)}</b></td>"
            f"<td class='num'>${float(real.get('net_profit', 0.0)):,.2f}</td>"
            f"<td class='num'>${float(sn.get('mean', 0.0)):,.2f}</td>"
            f"<td class='num'>${float(sn.get('p25', 0.0)):,.0f} .. ${float(sn.get('p75', 0.0)):,.0f}</td>"
            f"<td class='num'>{float(real.get('sharpe', 0.0)):.2f}</td>"
            f"<td class='num'>{float(ss.get('mean', 0.0)):.2f}</td>"
            f"<td class='num'>{float(real.get('profit_factor', 0.0)):.2f}</td>"
            f"<td class='num'>{float(spf.get('mean', 0.0)):.2f}</td>"
            f"<td class='num'>{float(real.get('max_drawdown_pct', 0.0)):.2f}%</td>"
            f"<td class='num'>{float(sdd.get('mean', 0.0)):.2f}%</td>"
            f"<td class='num'>{float(real.get('calmar', 0.0)):.2f}</td>"
            f"<td class='num'>{float(scal.get('mean', 0.0)):.2f}</td>"
            f"<td class='num'>{int(real.get('total_trades', 0))}</td>"
            f"<td class='num'>{float(strd.get('mean', 0.0)):.0f}</td>"
            f"<td class='num'>{float(syn.get('profitable_pct', 0.0)):.1f}%</td>"
            "</tr>"
        )
    return (
        "<div class='panel'>"
        "<h3>Synthetic Curves Multi-Period Summary (Real vs. Synthetic Bank)</h3>"
        "<div class='table-wrap'><table><thead><tr>"
        "<th>Period</th><th class='num'>Real Net $</th><th class='num'>Synth Net $</th><th class='num'>Synth P25..P75 $</th>"
        "<th class='num'>Real Sharpe</th><th class='num'>Synth Sharpe</th>"
        "<th class='num'>Real PF</th><th class='num'>Synth PF</th>"
        "<th class='num'>Real DD%</th><th class='num'>Synth DD%</th>"
        "<th class='num'>Real Calmar</th><th class='num'>Synth Calmar</th>"
        "<th class='num'>Real Trades</th><th class='num'>Synth Trades</th>"
        "<th class='num'>Synth Prof %</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div></div>"
    )


def _status_badge(val: float, good_thr: float, warn_thr: float) -> tuple[str, str]:
    if val >= good_thr:
        return "badge-pass", "#16a34a"
    if val >= warn_thr:
        return "badge-warn", "#d97706"
    return "badge-fail", "#dc2626"


def _benchmarks_summary_html(
    benchmarks: dict[str, Any] | None,
    strat_metrics: dict[str, Any] | None = None,
) -> str:
    if not benchmarks:
        return ""
    dsr = benchmarks.get("dsr")
    bh = benchmarks.get("buy_and_hold")
    re_data = benchmarks.get("random_entry")
    if not (dsr or bh or re_data):
        return ""

    sm = strat_metrics or {}
    cards_html: list[str] = []

    if dsr:
        dsr_pct = float(dsr.get("dsr_pct", 0.0))
        psr_pct = float(dsr.get("psr_pct", 0.0))
        cls, color = _status_badge(dsr_pct, 95.0, 50.0)
        tag = "STRONG" if dsr_pct >= 95.0 else ("MODERATE" if dsr_pct >= 50.0 else "WEAK")
        psr_bh = dsr.get("psr_vs_bh_pct")
        bh_line = f" | PSR vs B&amp;H: <b>{float(psr_bh):.1f}%</b>" if psr_bh is not None else ""
        cards_html.append(
            f'<div class="bench-card" style="border-left:4px solid {color};">'
            f'<div class="bench-head"><span class="label">Deflated Sharpe (DSR)</span>'
            f'<span class="badge {cls}">{tag}</span></div>'
            f'<div class="bench-val" style="color:{color};">{dsr_pct:.1f}%</div>'
            f'<div class="bench-bar-bg"><div class="bench-bar-fill" style="width:{min(100.0, max(0.0, dsr_pct)):.1f}%;background:{color};"></div></div>'
            f'<div class="bench-sub">PSR (&gt;0): <b>{psr_pct:.1f}%</b>{bh_line}<br>'
            f'Trials: <b>{int(dsr.get("total_evaluations", 1)):,}</b> | SR0 (Ann.): <b>{float(dsr.get("sr_zero_threshold_annualized", 0.0)):.2f}</b></div>'
            f'</div>'
        )

    if re_data:
        re_sr = re_data.get("sharpe") or {}
        re_np = re_data.get("net_profit") or {}
        re_pf = re_data.get("profit_factor") or {}
        pct_sr = float(re_sr.get("percentile", 0.0))
        cls, color = _status_badge(pct_sr, 90.0, 60.0)
        tag = "EDGE" if pct_sr >= 90.0 else ("BORDERLINE" if pct_sr >= 60.0 else "NO EDGE")
        cards_html.append(
            f'<div class="bench-card" style="border-left:4px solid {color};">'
            f'<div class="bench-head"><span class="label">vs Random Entry ({int(re_data.get("simulations", 0))} sims)</span>'
            f'<span class="badge {cls}">{tag}</span></div>'
            f'<div class="bench-val" style="color:{color};">Beat {pct_sr:.0f}% <span style="font-size:13px;font-weight:500;">(Sharpe)</span></div>'
            f'<div class="bench-bar-bg"><div class="bench-bar-fill" style="width:{min(100.0, max(0.0, pct_sr)):.1f}%;background:{color};"></div></div>'
            f'<div class="bench-sub">Net $: <b>Beat {float(re_np.get("percentile", 0.0)):.0f}%</b> (p={float(re_np.get("p_value", 1.0)):.3f})<br>'
            f'PF: <b>Beat {float(re_pf.get("percentile", 0.0)):.0f}%</b> (p={float(re_sr.get("p_value", 1.0)):.3f})</div>'
            f'</div>'
        )

    if bh:
        bhm = bh.get("metrics") or {}
        s_sr = float(sm.get("sharpe", 0.0))
        b_sr = float(bhm.get("sharpe", 0.0))
        exp_pct = float(bh.get("strategy_exposure_pct", 0.0))
        beats_bh = s_sr >= b_sr
        cls, color = ("badge-pass", "#16a34a") if beats_bh else ("badge-warn", "#d97706")
        tag = "BEATS SHARPE" if beats_bh else "LAGS B&H"
        cards_html.append(
            f'<div class="bench-card" style="border-left:4px solid {color};">'
            f'<div class="bench-head"><span class="label">vs Buy &amp; Hold</span>'
            f'<span class="badge {cls}">{tag}</span></div>'
            f'<div class="bench-val" style="color:{color};">{s_sr:.2f} <span style="font-size:13px;font-weight:500;color:#64748b;">vs {b_sr:.2f} Sharpe</span></div>'
            f'<div class="bench-bar-bg" title="Time in market vs Buy & Hold (100%)"><div class="bench-bar-fill" style="width:{min(100.0, max(0.0, exp_pct)):.1f}%;background:#1e40af;"></div></div>'
            f'<div class="bench-sub">Exposure in market: <b>{exp_pct:.1f}%</b> (vs 100%)<br>'
            f'B&amp;H Net: <b>${float(bhm.get("net_profit", 0.0)):,.0f}</b> | B&amp;H DD: <b>{float(bhm.get("max_drawdown_pct", 0.0)):.1f}%</b></div>'
            f'</div>'
        )

    comp_rows: list[str] = []
    if sm:
        exp_str = f"{float(bh.get('strategy_exposure_pct', 0.0)):.1f}%" if bh else "-"
        comp_rows.append(
            f"<tr><td><b>Your Strategy</b></td>"
            f"<td class='num'><b>${float(sm.get('net_profit', 0.0)):,.2f}</b></td>"
            f"<td class='num'><b>{float(sm.get('sharpe', 0.0)):.2f}</b></td>"
            f"<td class='num'><b>{float(sm.get('calmar', 0.0)):.2f}</b></td>"
            f"<td class='num'><b>{float(sm.get('max_drawdown_pct', 0.0)):.2f}%</b></td>"
            f"<td class='num'><b>{float(sm.get('profit_factor', 0.0)):.2f}</b></td>"
            f"<td class='num'><b>{exp_str}</b></td></tr>"
        )
    if bh:
        bhm = bh.get("metrics") or {}
        comp_rows.append(
            f"<tr><td>Buy &amp; Hold</td>"
            f"<td class='num'>${float(bhm.get('net_profit', 0.0)):,.2f}</td>"
            f"<td class='num'>{float(bhm.get('sharpe', 0.0)):.2f}</td>"
            f"<td class='num'>{float(bhm.get('calmar', 0.0)):.2f}</td>"
            f"<td class='num'>{float(bhm.get('max_drawdown_pct', 0.0)):.2f}%</td>"
            f"<td class='num'>{float(bhm.get('profit_factor', 0.0)):.2f}</td>"
            f"<td class='num'>100.0%</td></tr>"
        )
    if re_data:
        re_sr = re_data.get("sharpe") or {}
        re_np = re_data.get("net_profit") or {}
        re_pf = re_data.get("profit_factor") or {}
        comp_rows.append(
            f"<tr><td>Random Entry (Median P50)</td>"
            f"<td class='num'>${float(re_np.get('p50', 0.0)):,.2f}</td>"
            f"<td class='num'>{float(re_sr.get('p50', 0.0)):.2f}</td>"
            f"<td class='num'>-</td>"
            f"<td class='num'>-</td>"
            f"<td class='num'>{float(re_pf.get('p50', 0.0)):.2f}</td>"
            f"<td class='num'>~Same</td></tr>"
        )

    table_html = (
        f"<div class='table-wrap' style='margin-top:14px;'><table><thead><tr>"
        f"<th>Benchmark</th><th class='num'>Net Profit</th><th class='num'>Sharpe</th>"
        f"<th class='num'>Calmar</th><th class='num'>Max DD%</th><th class='num'>Profit Factor</th><th class='num'>Exposure</th>"
        f"</tr></thead><tbody>{''.join(comp_rows)}</tbody></table></div>"
        if comp_rows
        else ""
    )

    return (
        f'<div class="panel">'
        f'<h3>Benchmarks &amp; Anti-Overfitting (DSR / Buy &amp; Hold / Random Entry)</h3>'
        f'<div class="bench-grid">{"".join(cards_html)}</div>'
        f'{table_html}'
        f'</div>'
    )


def _render_split_analysis_html(
    splits_metrics: list[tuple[str, dict[str, Any] | None]],
    initial_capital: float,
    equity_segments: list[tuple[str, list[dict[str, Any]], str]] | None,
    trades: list[dict[str, Any]] | None,
    monte_carlo: dict[str, Any] | None,
    sensitivity: dict[str, Any] | None,
    synthetic_validation: dict[str, Any] | None,
    include_plotlyjs: bool | str,
    plotly_state: dict[str, bool],
    benchmarks: dict[str, Any] | None = None,
) -> str:
    metrics_blocks = [
        _metric_cards_html(m, label)
        for label, m in splits_metrics
        if m
    ]
    metrics_panel = f'<div class="panel">{"".join(metrics_blocks)}</div>' if metrics_blocks else ""
    primary_metrics = next((m for _, m in splits_metrics if m), None)
    bench_panel = _benchmarks_summary_html(benchmarks, strat_metrics=primary_metrics)
    dir_table_html = _direction_table_html(trades or [], initial_capital=initial_capital)

    figs: list[go.Figure] = []
    if equity_segments:
        bh_curve = ((benchmarks or {}).get("buy_and_hold") or {}).get("equity_curve")
        figs.append(build_equity_drawdown_chart(equity_segments, bh_curve=bh_curve))
    if trades:
        for maybe in (
            build_long_short_equity_chart(trades),
            build_monthly_heatmap(trades),
            build_exit_and_calendar_chart(trades),
            build_trade_diagnostics_chart(trades),
            build_edge_and_holding_chart(trades),
        ):
            if maybe is not None:
                figs.append(maybe)
    if monte_carlo:
        figs.append(build_monte_carlo_chart(monte_carlo))
    if sensitivity:
        sf = build_sensitivity_chart(sensitivity)
        if sf is not None:
            figs.append(sf)
    if benchmarks:
        rf = build_random_entry_chart(benchmarks)
        if rf is not None:
            figs.append(rf)
    if synthetic_validation:
        svf = build_synthetic_validation_chart(synthetic_validation)
        if svf is not None:
            figs.append(svf)

    charts_html = _render_figs_html(figs, include_plotlyjs, plotly_state)
    synth_table_html = _synthetic_validation_table_html(synthetic_validation)
    extreme_html = _extreme_trades_html(trades or [])
    return metrics_panel + dir_table_html + bench_panel + synth_table_html + charts_html + extreme_html


def _render_cross_validation_section_html(
    cv_data: dict[str, Any],
    initial_capital: float,
    include_plotlyjs: bool | str,
    plotly_state: dict[str, bool],
) -> str:
    verdict = str(cv_data.get("verdict", "NO_DATA"))
    v_color = "#10b981" if verdict == "PASS" else ("#f59e0b" if verdict == "MIXED" else "#ef4444")
    prof_n = int(cv_data.get("profitable_targets", 0))
    eval_n = int(cv_data.get("targets_evaluated", 0))
    avg_sr = float(cv_data.get("avg_sharpe", 0.0))
    avg_ret = cv_data.get("avg_sharpe_retention")
    ret_str = f"{float(avg_ret)*100.0:.0f}%" if avg_ret is not None else "-"
    align_lbl = "Aligned timestamps" if cv_data.get("align_dates") else "Full target CSVs"

    kpi_html = f"""
    <div class="panel">
      <h2>Cross-Market / Cross-Timeframe Validation ({html.escape(align_lbl)})</h2>
      <div class="kpi-grid">
        <div class="kpi"><div class="label">Verdict</div><div class="value" style="color:{v_color};">{html.escape(verdict)}</div></div>
        <div class="kpi"><div class="label">Profitable Targets</div><div class="value">{prof_n} / {eval_n}</div></div>
        <div class="kpi"><div class="label">Avg Target Sharpe</div><div class="value">{avg_sr:.2f}</div></div>
        <div class="kpi"><div class="label">Avg Sharpe Retention</div><div class="value">{ret_str}</div></div>
      </div>
    </div>
    """

    base = cv_data.get("baseline") or {}
    targets = cv_data.get("targets") or []
    cap = float(cv_data.get("initial_capital") or initial_capital or 25000.0)

    fig = go.Figure()
    palette = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899", "#14b8a6", "#ef4444"]
    series_list = [(f"{base.get('name', 'Baseline')} (Base)", base.get("equity_curve") or [], 3.0)] + [
        (f"{t.get('name', 'Target')}", t.get("equity_curve") or [], 2.0)
        for t in targets
        if t.get("status") == "ok" and t.get("equity_curve")
    ]
    for idx_s, (sname, eq_pts, lw) in enumerate(series_list):
        if not eq_pts:
            continue
        xs = [datetime.fromtimestamp(int(p["timestamp"]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M") for p in eq_pts]
        ys = [(float(p["equity"]) / cap - 1.0) * 100.0 for p in eq_pts]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=sname,
                line=dict(color=palette[idx_s % len(palette)], width=lw),
            )
        )
    fig.update_layout(
        title="Normalized Return (%) Across Markets & Timeframes",
        yaxis_title="Return (%)",
        height=380,
        margin=dict(t=65, b=45, l=55, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        template="plotly_white",
    )
    chart_html = _render_figs_html([fig], include_plotlyjs, plotly_state) if len(fig.data) > 0 else ""

    rows_html: list[str] = []
    bm = base.get("metrics") or {}
    if bm:
        rows_html.append(
            f"<tr style='background:#f8fafc;'>"
            f"<td><b>{html.escape(str(base.get('name', 'Baseline')))}</b></td>"
            f"<td><code>{html.escape(str(base.get('instrument', '-')))}</code></td>"
            f"<td class='num'>-</td>"
            f"<td class='num'><b>${float(bm.get('net_profit', 0.0)):,.0f}</b></td>"
            f"<td class='num'><b>{float(bm.get('sharpe', 0.0)):.2f}</b></td>"
            f"<td class='num'><b>{float(bm.get('profit_factor', 0.0)):.2f}</b></td>"
            f"<td class='num'><b>{float(bm.get('calmar', 0.0)):.2f}</b></td>"
            f"<td class='num'><b>{float(bm.get('max_drawdown_pct', 0.0)):.1f}%</b></td>"
            f"<td class='num'><b>{float(bm.get('win_rate', 0.0))*100.0:.1f}%</b></td>"
            f"<td class='num'><b>{int(bm.get('total_trades', 0))}</b></td>"
            f"<td class='num'>100%</td>"
            f"</tr>"
        )

    for t in targets:
        if t.get("status") != "ok" or not t.get("metrics"):
            rows_html.append(
                f"<tr><td>{html.escape(str(t.get('name', '-')))}</td>"
                f"<td><code>{html.escape(str(t.get('instrument', '-')))}</code></td>"
                f"<td class='num'>{int(t.get('bars', 0)):,}</td>"
                f"<td colspan='8' class='muted'>Insufficient overlapping bars ({html.escape(str(t.get('status')))})</td></tr>"
            )
            continue
        tm = t["metrics"]
        s_ret = t.get("sharpe_retention")
        ret_cell = f"{float(s_ret)*100.0:.0f}%" if s_ret is not None else "-"
        rows_html.append(
            f"<tr>"
            f"<td>{html.escape(str(t.get('name', '-')))}</td>"
            f"<td><code>{html.escape(str(t.get('instrument', '-')))}</code></td>"
            f"<td class='num'>{int(t.get('bars', 0)):,}</td>"
            f"<td class='num'>${float(tm.get('net_profit', 0.0)):,.0f}</td>"
            f"<td class='num'>{float(tm.get('sharpe', 0.0)):.2f}</td>"
            f"<td class='num'>{float(tm.get('profit_factor', 0.0)):.2f}</td>"
            f"<td class='num'>{float(tm.get('calmar', 0.0)):.2f}</td>"
            f"<td class='num'>{float(tm.get('max_drawdown_pct', 0.0)):.1f}%</td>"
            f"<td class='num'>{float(tm.get('win_rate', 0.0))*100.0:.1f}%</td>"
            f"<td class='num'>{int(tm.get('total_trades', 0))}</td>"
            f"<td class='num'><b>{ret_cell}</b></td>"
            f"</tr>"
        )

    table_html = f"""
    <div class="panel">
      <h2>Market &amp; Timeframe Comparison</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Target</th><th>Instrument</th><th class="num">Bars</th>
              <th class="num">Net Profit</th><th class="num">Sharpe</th>
              <th class="num">PF</th><th class="num">Calmar</th>
              <th class="num">Max DD%</th><th class="num">Win Rate</th>
              <th class="num">Trades</th><th class="num">Sharpe Ret.</th>
            </tr>
          </thead>
          <tbody>{"".join(rows_html)}</tbody>
        </table>
      </div>
    </div>
    """
    return kpi_html + chart_html + table_html


def build_cross_validation_html(
    cv_data: dict[str, Any],
    genome: dict[str, Any],
    title: str = "HelixQuant Cross-Market / Cross-Timeframe Validation",
    include_plotlyjs: bool | str = True,
) -> str:
    plotly_state = {"emitted": False}
    risk = genome.get("risk", {})
    body = (
        f"<div class='panel'><h2>Strategy Rules ({html.escape(str(genome.get('direction', '')))})</h2>"
        f"<p><b>Entry Long:</b></p><pre>{html.escape(expr_to_pseudocode(genome.get('entry_long')))}</pre>"
        f"<p><b>Entry Short:</b></p><pre>{html.escape(expr_to_pseudocode(genome.get('entry_short')))}</pre>"
        f"<p><b>SL:</b> {html.escape(format_stop_spec(risk.get('stop_loss')))} | "
        f"<b>TP:</b> {html.escape(format_stop_spec(risk.get('take_profit')))}</p></div>"
        + _render_cross_validation_section_html(
            cv_data=cv_data,
            initial_capital=float(cv_data.get("initial_capital", 25000.0)),
            include_plotlyjs=include_plotlyjs,
            plotly_state=plotly_state,
        )
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#f8fafc; color:#0f172a; }}
    .wrap {{ max-width:1280px; margin:0 auto; padding:24px; }}
    .panel {{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:18px; margin-bottom:16px; }}
    .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; }}
    .kpi {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; }}
    .kpi .label {{ font-size:11px; text-transform:uppercase; color:#64748b; font-weight:600; }}
    .kpi .value {{ font-size:20px; font-weight:700; margin-top:4px; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th, td {{ padding:8px 10px; border-bottom:1px solid #e2e8f0; text-align:left; }}
    .num {{ text-align:right; }}
    pre {{ background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px; overflow:auto; font-size:12px; }}
  </style>
</head>
<body><div class="wrap"><h1>{html.escape(title)}</h1>{body}</div></body>
</html>"""


def _render_walk_forward_section_html(
    wf_data: dict[str, Any],
    initial_capital: float,
    include_plotlyjs: bool | str,
    plotly_state: list[bool],
) -> str:
    wfe = float(wf_data.get("wfe", 0.0))
    folds = wf_data.get("folds") or []
    comb = wf_data.get("combined_oos_metrics") or {}
    pos_folds = int(
        wf_data.get(
            "positive_oos_folds",
            sum(1 for f in folds if float((f.get("oos_metrics") or {}).get("net_profit", 0.0)) > 0.0),
        )
    )
    n_splits = int(wf_data.get("n_splits", len(folds)))
    mode_lbl = "Anchored" if wf_data.get("anchored") else "Rolling"
    wfe_color = "#10b981" if wfe >= 0.50 else ("#f59e0b" if wfe >= 0.25 else "#ef4444")

    kpi_html = f"""
    <div class="panel">
      <h2>Walk-Forward Summary ({mode_lbl}, {n_splits} Folds)</h2>
      <div class="kpi-grid">
        <div class="kpi"><div class="label">WFE (Efficiency)</div><div class="value" style="color:{wfe_color};">{wfe:.2f}</div></div>
        <div class="kpi"><div class="label">Positive OOS Folds</div><div class="value">{pos_folds} / {n_splits}</div></div>
        <div class="kpi"><div class="label">Stitched OOS Net</div><div class="value">${float(comb.get('net_profit', 0.0)):,.2f}</div></div>
        <div class="kpi"><div class="label">OOS Sharpe</div><div class="value">{float(comb.get('sharpe', 0.0)):.2f}</div></div>
        <div class="kpi"><div class="label">OOS Profit Factor</div><div class="value">{float(comb.get('profit_factor', 0.0)):.2f}</div></div>
        <div class="kpi"><div class="label">OOS Max DD%</div><div class="value">{float(comb.get('max_drawdown_pct', 0.0)):.2f}%</div></div>
        <div class="kpi"><div class="label">OOS Win Rate</div><div class="value">{float(comb.get('win_rate', 0.0))*100.0:.1f}%</div></div>
        <div class="kpi"><div class="label">OOS Trades</div><div class="value">{int(comb.get('total_trades', 0))}</div></div>
      </div>
    </div>
    """

    wf_figs: list[go.Figure] = []
    eq_pts = wf_data.get("combined_oos_equity") or []
    if eq_pts:
        wf_figs.append(build_equity_drawdown_chart([("Walk-Forward OOS", eq_pts, "#0f766e")]))

    if folds:
        fold_labels = [f"Fold {f.get('fold_index', int(f.get('fold', i)) + 1)}" for i, f in enumerate(folds)]
        is_sharpes = [float((f.get("is_metrics") or {}).get("sharpe", 0.0)) for f in folds]
        oos_sharpes = [float((f.get("oos_metrics") or {}).get("sharpe", 0.0)) for f in folds]
        fig_folds = go.Figure(
            data=[
                go.Bar(name="IS Sharpe", x=fold_labels, y=is_sharpes, marker_color="#2563eb"),
                go.Bar(name="OOS Sharpe", x=fold_labels, y=oos_sharpes, marker_color="#10b981"),
            ]
        )
        fig_folds.update_layout(
            title="Walk-Forward Fold Comparison (IS vs. OOS Sharpe)",
            barmode="group",
            yaxis_title="Sharpe",
            height=340,
            margin=dict(t=60, b=45, l=50, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            template="plotly_white",
        )
        wf_figs.append(fig_folds)
    charts_html = _render_figs_html(wf_figs, include_plotlyjs, plotly_state) if wf_figs else ""

    rows_html = []
    for i, f in enumerate(folds):
        ism = f.get("is_metrics") or {}
        oosm = f.get("oos_metrics") or {}
        is_bars = int(f.get("is_end", f.get("train_end", 0))) - int(f.get("is_start", f.get("train_start", 0)))
        oos_bars = int(f.get("oos_end", f.get("test_end", 0))) - int(f.get("oos_start", f.get("test_start", 0)))
        f_num = f.get("fold_index", int(f.get("fold", i)) + 1)
        fwfe = float(f.get("wfe", 0.0))
        if fwfe == 0.0:
            is_n = float(ism.get("net_profit", 0.0))
            oos_n = float(oosm.get("net_profit", 0.0))
            if abs(is_n) > 1e-9 and is_bars > 0 and oos_bars > 0:
                fwfe = (oos_n / oos_bars) / (is_n / is_bars)
        rows_html.append(
            f"<tr>"
            f"<td>Fold {f_num}</td>"
            f"<td class='num'>{is_bars:,} / {oos_bars:,}</td>"
            f"<td class='num'>${float(ism.get('net_profit', 0.0)):,.0f}</td>"
            f"<td class='num'>${float(oosm.get('net_profit', 0.0)):,.0f}</td>"
            f"<td class='num'>{float(ism.get('sharpe', 0.0)):.2f}</td>"
            f"<td class='num'>{float(oosm.get('sharpe', 0.0)):.2f}</td>"
            f"<td class='num'>{float(oosm.get('profit_factor', 0.0)):.2f}</td>"
            f"<td class='num'>{float(oosm.get('max_drawdown_pct', 0.0)):.1f}%</td>"
            f"<td class='num'>{int(oosm.get('total_trades', 0))}</td>"
            f"<td class='num'><b>{fwfe:.2f}</b></td>"
            f"</tr>"
        )

    table_html = f"""
    <div class="panel">
      <h2>Walk-Forward Folds (IS vs. OOS)</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Fold</th><th class="num">Bars (IS / OOS)</th>
              <th class="num">IS Net</th><th class="num">OOS Net</th>
              <th class="num">IS Sharpe</th><th class="num">OOS Sharpe</th>
              <th class="num">OOS PF</th><th class="num">OOS DD%</th>
              <th class="num">OOS Trades</th><th class="num">Fold WFE</th>
            </tr>
          </thead>
          <tbody>{"".join(rows_html)}</tbody>
        </table>
      </div>
    </div>
    """
    return kpi_html + charts_html + table_html


def _render_strategy_section_html(
    genome: dict[str, Any],
    splits_metrics: list[tuple[str, dict[str, Any] | None]],
    initial_capital: float,
    equity_segments: list[tuple[str, list[dict[str, Any]], str]] | None,
    trades: list[dict[str, Any]] | None,
    monte_carlo: dict[str, Any] | None,
    sensitivity: dict[str, Any] | None,
    include_plotlyjs: bool | str,
    plotly_state: dict[str, bool],
    title_prefix: str = "Selected Strategy",
    island_name: str | None = None,
    synthetic_validation: dict[str, Any] | None = None,
    split_bundles: dict[str, Any] | None = None,
    show_oos: bool = False,
    strat_uid: str = "main",
    benchmarks: dict[str, Any] | None = None,
    walk_forward: dict[str, Any] | None = None,
    cross_validation: dict[str, Any] | None = None,
) -> str:
    risk = genome.get("risk", {})
    sess = genome.get("session", {})
    island_badge = f" | Source Island: <code>{html.escape(str(island_name))}</code>" if island_name else ""
    rules_html = f"""
    <div class="panel">
      <h2>{html.escape(title_prefix)} ({html.escape(str(genome.get('direction', '')))}{island_badge})</h2>
      <p><b>Entry Long:</b></p>
      <pre>{html.escape(expr_to_pseudocode(genome.get('entry_long')))}</pre>
      <p><b>Entry Short:</b></p>
      <pre>{html.escape(expr_to_pseudocode(genome.get('entry_short')))}</pre>
      <p><b>Stop Loss:</b> {html.escape(format_stop_spec(risk.get('stop_loss')))} |
         <b>Take Profit:</b> {html.escape(format_stop_spec(risk.get('take_profit')))} |
         <b>Trailing:</b> {html.escape(format_stop_spec(risk.get('trailing_stop')))} |
         <b>Breakeven:</b> {html.escape(format_stop_spec(risk.get('breakeven_trigger')))}</p>
      <p><b>Session Window (min of day):</b> {sess.get('entry_start_min', 0)} - {sess.get('entry_end_min', 1439)} |
         <b>EOD flat:</b> {sess.get('eod_flat_min')}</p>
    </div>
    """

    if split_bundles:
        ordered_keys = [("train", "In-Sample (Train)")]
        if split_bundles.get("val"):
            ordered_keys.append(("val", "Validation (OOS)"))
        if show_oos and split_bundles.get("test"):
            ordered_keys.append(("test", "Test (Holdout)"))

        sub_btns: list[str] = []
        sub_panels: list[str] = []
        for idx_sub, (skey, slabel) in enumerate(ordered_keys):
            bundle = split_bundles.get(skey)
            if not bundle:
                continue
            sub_id = f"subtab-{strat_uid}-{skey}"
            active_cls = " active" if idx_sub == 0 else ""
            sub_btns.append(
                f'<button class="subtab-btn{active_cls}" data-subtab="{sub_id}" '
                f'onclick="openSubTab(\'subgrp-{strat_uid}\', \'{sub_id}\')">{html.escape(slabel)}</button>'
            )
            sub_body = _render_split_analysis_html(
                splits_metrics=[(slabel, bundle.get("metrics"))],
                initial_capital=initial_capital,
                equity_segments=bundle.get("equity_segments"),
                trades=bundle.get("trades"),
                monte_carlo=bundle.get("monte_carlo"),
                sensitivity=bundle.get("sensitivity"),
                synthetic_validation=bundle.get("synthetic_validation"),
                include_plotlyjs=include_plotlyjs,
                plotly_state=plotly_state,
                benchmarks=bundle.get("benchmarks"),
            )
            sub_panels.append(f'<div id="{sub_id}" class="subtab-panel{active_cls}">{sub_body}</div>')

        if walk_forward:
            wf_sub_id = f"subtab-{strat_uid}-wf"
            sub_btns.append(
                f'<button class="subtab-btn" data-subtab="{wf_sub_id}" '
                f'onclick="openSubTab(\'subgrp-{strat_uid}\', \'{wf_sub_id}\')">Walk-Forward</button>'
            )
            wf_body = _render_walk_forward_section_html(
                wf_data=walk_forward,
                initial_capital=initial_capital,
                include_plotlyjs=include_plotlyjs,
                plotly_state=plotly_state,
            )
            sub_panels.append(f'<div id="{wf_sub_id}" class="subtab-panel">{wf_body}</div>')

        if cross_validation:
            cv_sub_id = f"subtab-{strat_uid}-cv"
            sub_btns.append(
                f'<button class="subtab-btn" data-subtab="{cv_sub_id}" '
                f'onclick="openSubTab(\'subgrp-{strat_uid}\', \'{cv_sub_id}\')">Cross-Market</button>'
            )
            cv_body = _render_cross_validation_section_html(
                cv_data=cross_validation,
                initial_capital=initial_capital,
                include_plotlyjs=include_plotlyjs,
                plotly_state=plotly_state,
            )
            sub_panels.append(f'<div id="{cv_sub_id}" class="subtab-panel">{cv_body}</div>')

        return (
            rules_html
            + f'<div id="subgrp-{strat_uid}" class="subtabs-wrap">'
            + f'<div class="subtabs-bar">{"".join(sub_btns)}</div>'
            + "".join(sub_panels)
            + "</div>"
        )

    legacy_body = _render_split_analysis_html(
        splits_metrics=splits_metrics,
        initial_capital=initial_capital,
        equity_segments=equity_segments,
        trades=trades,
        monte_carlo=monte_carlo,
        sensitivity=sensitivity,
        synthetic_validation=synthetic_validation,
        include_plotlyjs=include_plotlyjs,
        plotly_state=plotly_state,
        benchmarks=benchmarks,
    )
    return rules_html + legacy_body


def _filter_synthetic_for_report(
    synth_val: dict[str, Any] | None,
    show_oos: bool,
) -> dict[str, Any] | None:
    if synth_val is None or show_oos:
        return synth_val
    periods = synth_val.get("periods") or {}
    filtered = {k: v for k, v in periods.items() if k != "Test"}
    if not filtered:
        return None
    return {**synth_val, "periods": filtered}


def _filter_segments_for_report(
    equity_segments: list[tuple[str, list[dict[str, Any]], str]] | None,
    show_oos: bool,
) -> list[tuple[str, list[dict[str, Any]], str]] | None:
    if not equity_segments or show_oos:
        return equity_segments
    return [seg for seg in equity_segments if "Test" not in seg[0]]


def build_html_report(
    summary: dict[str, Any],
    best_genome: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
    pareto: list[dict[str, Any]] | None = None,
    equity_segments: list[tuple[str, list[dict[str, Any]], str]] | None = None,
    trades: list[dict[str, Any]] | None = None,
    monte_carlo: dict[str, Any] | None = None,
    sensitivity: dict[str, Any] | None = None,
    include_plotlyjs: bool | str = True,
    hall_of_fame: list[dict[str, Any]] | None = None,
    top_strategies: list[dict[str, Any]] | None = None,
    show_oos: bool | None = None,
    config_html: str | None = None,
) -> str:
    resolved_show_oos = bool(summary.get("show_oos", False)) if show_oos is None else bool(show_oos)
    plotly_state = {"emitted": False}
    initial_capital = float(summary.get("initial_capital", 25_000.0))

    global_figs: list[go.Figure] = []
    if history:
        global_figs.append(build_evolution_chart(history))
        isl_fig = build_islands_chart(history)
        if isl_fig is not None:
            global_figs.append(isl_fig)
    if pareto:
        pf = build_pareto_chart(pareto)
        if pf is not None:
            global_figs.append(pf)
    if hall_of_fame:
        gi_fig = build_gene_importance_chart(hall_of_fame)
        if gi_fig is not None:
            global_figs.append(gi_fig)

    if top_strategies:
        comp_fig = build_top_strategies_comparison_chart(top_strategies, show_oos=resolved_show_oos)
        if comp_fig is not None:
            global_figs.append(comp_fig)

        overview_html = (
            _top_strategies_table_html(
                top_strategies,
                show_oos=resolved_show_oos,
                synthetic_ranking_metric=summary.get("synthetic_ranking_metric"),
            )
            + _render_figs_html(global_figs, include_plotlyjs, plotly_state)
            + _hof_table_html(hall_of_fame or pareto)
        )

        tab_buttons = [
            '<button class="tab-btn active" data-tab="tab-overview" onclick="openTab(\'tab-overview\')">Global Summary</button>'
        ]
        tab_panels = [f'<div id="tab-overview" class="tab-panel active">{overview_html}</div>']

        for s in top_strategies:
            rank = s["rank"]
            isl = s.get("island_name")
            tab_id = f"tab-strat-{rank}"
            btn_label = f"#{rank}" + (f" ({html.escape(str(isl))})" if isl else "")
            tab_buttons.append(
                f'<button class="tab-btn" data-tab="{tab_id}" onclick="openTab(\'{tab_id}\')">{btn_label}</button>'
            )
            splits_list: list[tuple[str, dict[str, Any] | None]] = [
                ("In-Sample (Train)", s.get("train_metrics")),
                ("Validation (Val)", s.get("val_metrics")),
            ]
            if resolved_show_oos:
                splits_list.append(("Out-of-Sample (Test)", s.get("test_metrics")))
            strat_trades = s.get("trades") if resolved_show_oos else s.get("research_trades", s.get("trades"))
            strat_body = _render_strategy_section_html(
                genome=s["genome"],
                splits_metrics=splits_list,
                initial_capital=initial_capital,
                equity_segments=_filter_segments_for_report(s.get("equity_segments"), resolved_show_oos),
                trades=strat_trades,
                monte_carlo=s.get("monte_carlo"),
                sensitivity=s.get("sensitivity"),
                include_plotlyjs=include_plotlyjs,
                plotly_state=plotly_state,
                title_prefix=f"Strategy #{rank}",
                island_name=isl,
                synthetic_validation=_filter_synthetic_for_report(s.get("synthetic_validation"), resolved_show_oos),
                split_bundles=s.get("split_bundles"),
                show_oos=resolved_show_oos,
                strat_uid=f"s{rank}",
                benchmarks=s.get("benchmarks"),
                walk_forward=s.get("walk_forward"),
                cross_validation=s.get("cross_validation"),
            )
            tab_panels.append(f'<div id="{tab_id}" class="tab-panel">{strat_body}</div>')

        if config_html:
            tab_buttons.append(
                '<button class="tab-btn" data-tab="tab-config" onclick="openTab(\'tab-config\')">Config (YAML)</button>'
            )
            tab_panels.append(f'<div id="tab-config" class="tab-panel">{config_html}</div>')

        body_content = f"""
        <div class="tabs-bar">{"".join(tab_buttons)}</div>
        {"".join(tab_panels)}
        """
        tabs_script = """
        <script>
        function openTab(tabId) {
          document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
          document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
          const panel = document.getElementById(tabId);
          if (panel) {
            panel.classList.add('active');
            if (window.Plotly) {
              panel.querySelectorAll('.plotly-graph-div').forEach(gd => Plotly.Plots.resize(gd));
            }
          }
          const btn = document.querySelector('.tab-btn[data-tab="' + tabId + '"]');
          if (btn) btn.classList.add('active');
          window.scrollTo({ top: 0, behavior: 'smooth' });
        }
        function openSubTab(groupId, subTabId) {
          const grp = document.getElementById(groupId);
          if (!grp) return;
          grp.querySelectorAll('.subtab-panel').forEach(p => p.classList.remove('active'));
          grp.querySelectorAll('.subtab-btn').forEach(b => b.classList.remove('active'));
          const sp = document.getElementById(subTabId);
          if (sp) {
            sp.classList.add('active');
            if (window.Plotly) {
              sp.querySelectorAll('.plotly-graph-div').forEach(gd => Plotly.Plots.resize(gd));
            }
          }
          const sb = grp.querySelector('.subtab-btn[data-subtab="' + subTabId + '"]');
          if (sb) sb.classList.add('active');
        }
        </script>
        """
    else:
        global_html = _render_figs_html(global_figs, include_plotlyjs, plotly_state)
        wf_global = summary.get("walk_forward_result")
        if wf_global:
            global_html = (
                _render_walk_forward_section_html(
                    wf_data=wf_global,
                    initial_capital=initial_capital,
                    include_plotlyjs=include_plotlyjs,
                    plotly_state=plotly_state,
                )
                + global_html
            )
            fold_cards = []
            for idx_f, fold in enumerate(wf_global.get("folds") or []):
                fg = fold.get("best_genome") or {}
                if not fg:
                    continue
                f_idx = fold.get("fold_index", idx_f + 1)
                f_risk = fg.get("risk") or {}
                ism = fold.get("is_metrics") or {}
                oosm = fold.get("oos_metrics") or {}
                fold_cards.append(
                    f"<div class='panel'>"
                    f"<h3>Fold {f_idx} — IS Sharpe {float(ism.get('sharpe', 0.0)):.2f} | OOS Sharpe {float(oosm.get('sharpe', 0.0)):.2f} | OOS Net ${float(oosm.get('net_profit', 0.0)):,.0f}</h3>"
                    f"<p><b>Entry Long:</b></p><pre>{html.escape(expr_to_pseudocode(fg.get('entry_long')))}</pre>"
                    f"<p><b>Entry Short:</b></p><pre>{html.escape(expr_to_pseudocode(fg.get('entry_short')))}</pre>"
                    f"<p><b>SL:</b> {html.escape(format_stop_spec(f_risk.get('stop_loss')))} | "
                    f"<b>TP:</b> {html.escape(format_stop_spec(f_risk.get('take_profit')))}</p>"
                    f"</div>"
                )
            if fold_cards:
                global_html += "<div class='panel'><h2>Evolved Rules Per Fold</h2></div>" + "".join(fold_cards)
        single_splits: list[tuple[str, dict[str, Any] | None]] = [
            ("In-Sample (Train)", summary.get("train_metrics")),
            ("Validation (Val)", summary.get("val_metrics")),
        ]
        if resolved_show_oos:
            single_splits.append(("Out-of-Sample (Test)", summary.get("test_metrics")))
        single_splits.append(("Walk-Forward Aggregated OOS", summary.get("wf_oos_metrics")))
        strat_html = _render_strategy_section_html(
            genome=best_genome,
            splits_metrics=single_splits,
            initial_capital=initial_capital,
            equity_segments=_filter_segments_for_report(equity_segments, resolved_show_oos),
            trades=trades,
            monte_carlo=monte_carlo,
            sensitivity=sensitivity,
            include_plotlyjs=include_plotlyjs,
            plotly_state=plotly_state,
            title_prefix="Best Selected Strategy",
            island_name=summary.get("best_island"),
        )
        main_body = (
            (global_html + strat_html if wf_global else strat_html + global_html)
            + _hof_table_html(hall_of_fame or pareto)
        )
        if config_html:
            body_content = f"""
            <div class="tabs-bar">
              <button class="tab-btn active" data-tab="tab-main" onclick="openTab('tab-main')">Summary &amp; Strategy</button>
              <button class="tab-btn" data-tab="tab-config" onclick="openTab('tab-config')">Config (YAML)</button>
            </div>
            <div id="tab-main" class="tab-panel active">{main_body}</div>
            <div id="tab-config" class="tab-panel">{config_html}</div>
            """
            tabs_script = """
            <script>
            function openTab(tabId) {
              document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
              document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
              const panel = document.getElementById(tabId);
              if (panel) {
                panel.classList.add('active');
                if (window.Plotly) {
                  panel.querySelectorAll('.plotly-graph-div').forEach(gd => Plotly.Plots.resize(gd));
                }
              }
              const btn = document.querySelector('.tab-btn[data-tab="' + tabId + '"]');
              if (btn) btn.classList.add('active');
              window.scrollTo({ top: 0, behavior: 'smooth' });
            }
            </script>
            """
        else:
            body_content = main_body
            tabs_script = ""

    if resolved_show_oos:
        lockbox_banner = (
            '<div class="banner banner-oos">🔓 <b>Out-of-Sample (Test) Revealed:</b> '
            'Test metrics, equity curves, and trades are visible in this report.</div>'
        )
    elif summary.get("test_enabled", True) is False:
        lockbox_banner = (
            '<div class="banner banner-lockbox">🔒 <b>Test (Out-of-Sample) Disabled:</b> '
            'The Test split was not evaluated or touched during this run.</div>'
        )
    else:
        lockbox_banner = (
            '<div class="banner banner-lockbox">🔒 <b>OOS Lockbox Mode:</b> '
            'Test (Out-of-Sample) metrics, equity, and trades are hidden to prevent selection bias. '
            'Use <code>helixquant report &lt;run_dir&gt; --reveal-oos</code> only after finalizing your selection.</div>'
        )
    if summary.get("synthetic_fallback_used"):
        n_seeds = len(summary.get("seeds_tried") or []) or 1
        lockbox_banner += (
            f'<div class="banner banner-oos">⚠️ <b>Strict Synthetic Filter Fallback:</b> '
            f'0 candidates passed all synthetic center gates across {n_seeds} seed(s); '
            f'showing the best fallback candidate.</div>'
        )

    title = html.escape(str(summary.get("experiment_name", "HelixQuant Report")))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title} - HelixQuant</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #f5f7fa; color: #1f2937; }}
  h1 {{ margin-top: 0; margin-bottom: 14px; }}
  h2 {{ margin-top: 0; font-size: 18px; }}
  .tabs-bar {{ position: sticky; top: 0; z-index: 50; display: flex; flex-wrap: wrap; gap: 8px; background: #f5f7fa; padding: 10px 0 14px 0; border-bottom: 2px solid #e2e8f0; margin-bottom: 18px; }}
  .tab-btn {{ border: 1px solid #cbd5e1; background: #fff; color: #334155; padding: 8px 14px; border-radius: 8px; font-weight: 600; font-size: 13px; cursor: pointer; transition: all 0.15s; }}
  .tab-btn:hover {{ background: #e2e8f0; }}
  .tab-btn.active {{ background: #1e40af; color: #fff; border-color: #1e40af; }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .subtabs-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .subtab-btn {{ border: 1px solid #cbd5e1; background: #f8fafc; color: #334155; padding: 7px 14px; border-radius: 7px; font-weight: 600; font-size: 13px; cursor: pointer; transition: all 0.15s; }}
  .subtab-btn:hover {{ background: #e2e8f0; }}
  .subtab-btn.active {{ background: #0f766e; color: #fff; border-color: #0f766e; }}
  .subtab-panel {{ display: none; }}
  .subtab-panel.active {{ display: block; }}
  .open-btn {{ border: 1px solid #1e40af; background: #eff6ff; color: #1e40af; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 12px; cursor: pointer; }}
  .open-btn:hover {{ background: #1e40af; color: #fff; }}
  .panel {{ background: #fff; border-radius: 10px; padding: 18px; margin-bottom: 20px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-bottom: 16px; }}
  .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; }}
  .card .label {{ font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: 0.02em; }}
  .card .val {{ font-size: 17px; font-weight: 700; margin-top: 4px; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 13px; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f8fafc; color: #475569; font-weight: 600; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .long {{ color: #15803d; }}
  .short {{ color: #b91c1c; }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
  .badge-long {{ background: #dcfce7; color: #166534; }}
  .badge-short {{ background: #fee2e2; color: #991b1b; }}
  .badge-pass {{ background: #dcfce7; color: #166534; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; }}
  .bench-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
  .bench-card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }}
  .bench-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .bench-head .label {{ font-size: 11px; color: #64748b; text-transform: uppercase; font-weight: 600; }}
  .bench-val {{ font-size: 20px; font-weight: 700; margin: 6px 0; }}
  .bench-bar-bg {{ width: 100%; height: 7px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin-bottom: 8px; }}
  .bench-bar-fill {{ height: 100%; border-radius: 999px; }}
  .bench-sub {{ font-size: 12px; color: #475569; line-height: 1.45; }}
  .banner {{ padding: 10px 14px; border-radius: 8px; margin-bottom: 16px; font-size: 13px; border: 1px solid transparent; }}
  .banner-lockbox {{ background: #eff6ff; border-color: #bfdbfe; color: #1e3a8a; }}
  .banner-oos {{ background: #fef3c7; border-color: #fde68a; color: #92400e; }}
</style>
</head>
<body>
  <h1>{title}</h1>
  {lockbox_banner}
  {body_content}
  {tabs_script}
</body>
</html>
"""


def build_synthetic_comparison_html(
    compare_data: dict[str, Any],
    include_plotlyjs: bool | str = True,
) -> str:
    meta = compare_data.get("meta") or {}
    curves = compare_data.get("curves") or []
    fig = build_synthetic_bank_comparison_chart(compare_data)
    chart_html = (
        f'<div class="panel">{fig.to_html(full_html=False, include_plotlyjs=include_plotlyjs)}</div>'
        if fig is not None
        else ""
    )

    rows = [
        "<tr>"
        "<td><b>Original</b></td>"
        "<td class='num'>-</td>"
        "<td class='num'>0.00000</td>"
        "<td class='num'>0.00000</td>"
        "<td class='num'>0.00000</td>"
        f"<td class='num'>{float(compare_data.get('real_close_start', 0.0)):,.2f} &rarr; {float(compare_data.get('real_close_end', 0.0)):,.2f}</td>"
        f"<td class='num'>{float(compare_data.get('real_volume_mean', 0.0)):,.1f}</td>"
        "</tr>"
    ]
    for c in curves:
        rows.append(
            "<tr>"
            f"<td><b>Synthetic #{int(c.get('curve_index', 0))}</b></td>"
            f"<td class='num'>{int(c.get('attempts', 1))}</td>"
            f"<td class='num'>{float(c.get('ks_d', 0.0)):.5f}</td>"
            f"<td class='num'>{float(c.get('acf_max_diff', 0.0)):.5f}</td>"
            f"<td class='num'>{float(c.get('acf_sq_max_diff', 0.0)):.5f}</td>"
            f"<td class='num'>{float(c.get('close_start', 0.0)):,.2f} &rarr; {float(c.get('close_end', 0.0)):,.2f}</td>"
            f"<td class='num'>{float(c.get('volume_mean', 0.0)):,.1f}</td>"
            "</tr>"
        )

    sym = html.escape(str(meta.get("symbol", "Synthetic Bank")))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{sym} Synthetic Comparison - HelixQuant</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #f5f7fa; color: #1f2937; }}
  h1 {{ margin-top: 0; margin-bottom: 12px; }}
  .panel {{ background: #fff; border-radius: 10px; padding: 18px; margin-bottom: 20px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f8fafc; color: #475569; font-weight: 600; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
  <h1>Synthetic Curves Comparison — {sym}</h1>
  <div class="panel">
    <p><b>Bars:</b> {int(meta.get('rows', 0)):,} | <b>Bank Curves:</b> {int(meta.get('count', 0))} |
       <b>Mode:</b> <code>{html.escape(str(meta.get('swap_mode', '')))}</code> |
       <b>Keep:</b> {meta.get('keep', '')} | <b>Tick:</b> {meta.get('tick_size', '')} |
       <b>Downsample step:</b> {int(compare_data.get('downsample_step', 1))}</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Series</th><th class="num">Attempts</th><th class="num">KS D</th>
            <th class="num">ACF Max Diff</th><th class="num">ACF² Max Diff</th>
            <th class="num">Close Start &rarr; End</th><th class="num">Mean Volume</th>
          </tr>
        </thead>
        <tbody>{"".join(rows)}</tbody>
      </table>
    </div>
  </div>
  {chart_html}
</body>
</html>
"""
