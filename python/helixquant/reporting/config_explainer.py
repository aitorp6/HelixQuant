from __future__ import annotations

import html
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio
import yaml

from helixquant import engine
from helixquant.config import RunConfig

DOMAIN_COLORS: dict[str, str] = {
    "Price": "#0ea5e9",
    "Oscillator100": "#8b5cf6",
    "OscillatorCentered": "#f59e0b",
    "Volatility": "#ec4899",
    "Volume": "#10b981",
    "Pattern": "#14b8a6",
}

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _fmt_hhmm(minutes: int | None) -> str:
    if minutes is None:
        return "None (overnight allowed)"
    h, m = divmod(int(minutes), 60)
    return f"{h:02d}:{m:02d}"


def _fmt_ts(ts: int | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _collect_diagnostics(
    cfg: RunConfig, domain_map: dict[str, str]
) -> list[tuple[str, str, str]]:
    """Return list of (level, title, message) diagnostic alerts."""
    alerts: list[tuple[str, str, str]] = []

    if cfg.grammar.direction == "LongShortSymmetric" and cfg.islands.enabled:
        for isl in cfg.islands.islands:
            inds = (isl.grammar or {}).get("enabled_indicators") or cfg.grammar.enabled_indicators
            if inds:
                non_dir = {"Volatility", "Volume"}
                has_dir = any(
                    domain_map.get(name, "") not in non_dir and name != "ADX"
                    for name in inds
                )
                if not has_dir:
                    alerts.append(
                        (
                            "warn",
                            f"Island '{isl.name}' has only non-directional indicators",
                            "Under LongShortSymmetric, Volatility/Volume/ADX-only trees produce identical Long and Short signals until cross-island migration occurs.",
                        )
                    )

    if (
        cfg.in_sample.strict_discard
        and cfg.in_sample.filters.min_equity_r2 is not None
        and cfg.in_sample.filters.min_equity_r2 >= 0.93
        and cfg.in_sample.filters.synthetic.enabled
        and cfg.in_sample.filters.synthetic.max_zscore <= 0.75
    ):
        alerts.append(
            (
                "warn",
                "Very tight combined IS filters",
                f"Combining strict_discard=true, min_equity_r2={cfg.in_sample.filters.min_equity_r2:.2f}, and IS synthetic max_zscore={cfg.in_sample.filters.synthetic.max_zscore:.2f} can trigger many seed retries.",
            )
        )

    if cfg.validation.enabled and not cfg.validation.filters.enabled:
        alerts.append(
            (
                "info",
                "Classic Validation filters are disabled",
                "validation.filters.enabled is false; classic thresholds (min_trades, max_drawdown_pct, min_profit_factor) are not enforced on Validation (synthetic filters may still apply if enabled).",
            )
        )

    if cfg.test.enabled and cfg.test.show_in_report:
        alerts.append(
            (
                "warn",
                "OOS Holdout is unlocked in report",
                "test.show_in_report is true; avoid iterating on config parameters after viewing Test results to prevent selection bias.",
            )
        )

    if cfg.walk_forward.enabled:
        alerts.append(
            (
                "info",
                "Walk-Forward enabled in YAML",
                "Remember to run `helixquant walk-forward <config.yaml>` to execute Walk-Forward folds (`helixquant run` runs single-split Train/Val/Test).",
            )
        )

    if not alerts:
        alerts.append(
            (
                "ok",
                "No configuration bottlenecks detected",
                "Splits, session rules, grammar bounds, and island setup look balanced.",
            )
        )
    return alerts


def _build_session_svg(cfg: RunConfig) -> str:
    w, h = 760, 110
    pad_l, pad_r = 24, 24
    bar_w = w - pad_l - pad_r
    bar_y, bar_h = 34, 24

    def x_of(minute: int) -> float:
        return pad_l + (max(0, min(1440, minute)) / 1440.0) * bar_w

    windows = cfg.grammar.entry_windows or [
        (cfg.grammar.entry_start_min, cfg.grammar.entry_end_min)
    ]
    rects: list[str] = []
    for s_min, e_min in windows:
        if s_min <= e_min:
            x1, x2 = x_of(s_min), x_of(e_min)
            rects.append(
                f'<rect x="{x1:.1f}" y="{bar_y}" width="{max(2.0, x2 - x1):.1f}" height="{bar_h}" rx="4" fill="#10b981" fill-opacity="0.85"/>'
            )
        else:
            x1, x_end = x_of(s_min), x_of(1440)
            x_start, x2 = x_of(0), x_of(e_min)
            rects.append(
                f'<rect x="{x1:.1f}" y="{bar_y}" width="{max(2.0, x_end - x1):.1f}" height="{bar_h}" rx="3" fill="#10b981" fill-opacity="0.85"/>'
            )
            rects.append(
                f'<rect x="{x_start:.1f}" y="{bar_y}" width="{max(2.0, x2 - x_start):.1f}" height="{bar_h}" rx="3" fill="#10b981" fill-opacity="0.85"/>'
            )

    eod_svg = ""
    if cfg.grammar.eod_flat_min is not None:
        xe = x_of(cfg.grammar.eod_flat_min)
        eod_svg = (
            f'<line x1="{xe:.1f}" y1="{bar_y - 6}" x2="{xe:.1f}" y2="{bar_y + bar_h + 6}" stroke="#ef4444" stroke-width="2.5"/>'
            f'<text x="{xe:.1f}" y="{bar_y - 10}" text-anchor="middle" font-size="11" font-weight="600" fill="#ef4444">EOD Flat {_fmt_hhmm(cfg.grammar.eod_flat_min)}</text>'
        )

    ticks = []
    for hr in range(0, 25, 3):
        xt = x_of(hr * 60)
        ticks.append(
            f'<line x1="{xt:.1f}" y1="{bar_y + bar_h}" x2="{xt:.1f}" y2="{bar_y + bar_h + 5}" stroke="#94a3b8" stroke-width="1"/>'
            f'<text x="{xt:.1f}" y="{bar_y + bar_h + 18}" text-anchor="middle" font-size="10" fill="#475569">{hr:02d}:00</text>'
        )

    return f"""
    <svg viewBox="0 0 {w} {h}" width="100%" style="max-width:780px;display:block;">
      <rect x="{pad_l}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="4" fill="#e2e8f0"/>
      {''.join(rects)}
      {eod_svg}
      {''.join(ticks)}
    </svg>
    """


def _build_island_topology_svg(cfg: RunConfig) -> str:
    islands = cfg.islands.islands
    n = len(islands)
    if not cfg.islands.enabled or n == 0:
        return "<p class='muted'>Single panmictic population (islands disabled).</p>"

    w, h = 440, 280
    cx, cy, r = w / 2.0, h / 2.0, 92.0
    coords: list[tuple[float, float]] = []
    for i in range(n):
        ang = -math.pi / 2.0 + (2.0 * math.pi * i) / n
        coords.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))

    edges: list[str] = []
    topo = cfg.islands.topology
    if topo == "ring" and n > 1:
        for i in range(n):
            x1, y1 = coords[i]
            x2, y2 = coords[(i + 1) % n]
            edges.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#94a3b8" stroke-width="2" stroke-dasharray="4 3"/>'
            )
    elif topo == "all_to_all":
        for i in range(n):
            for j in range(i + 1, n):
                x1, y1 = coords[i]
                x2, y2 = coords[j]
                edges.append(
                    f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4 3"/>'
                )
    elif topo == "star" and n > 1:
        x0, y0 = coords[0]
        for i in range(1, n):
            xi, yi = coords[i]
            edges.append(
                f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{xi:.1f}" y2="{yi:.1f}" stroke="#94a3b8" stroke-width="2"/>'
            )

    nodes: list[str] = []
    for i, isl in enumerate(islands):
        x, y = coords[i]
        pop = isl.population_size or cfg.evolution.population_size
        mult = isl.initial_population_multiplier or cfg.evolution.initial_population_multiplier
        g0 = int(round(pop * mult))
        fill = "#2563eb" if (topo == "star" and i == 0) else "#0f172a"
        nodes.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="34" fill="{fill}" stroke="#38bdf8" stroke-width="2"/>'
            f'<text x="{x:.1f}" y="{y - 4:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#f8fafc">{html.escape(isl.name[:13])}</text>'
            f'<text x="{x:.1f}" y="{y + 12:.1f}" text-anchor="middle" font-size="10" fill="#93c5fd">pop {pop} (G0:{g0})</text>'
        )

    return f"""
    <svg viewBox="0 0 {w} {h}" width="100%" style="max-width:440px;display:block;margin:0 auto;">
      {''.join(edges)}
      {''.join(nodes)}
      <text x="{cx:.1f}" y="{h - 8:.1f}" text-anchor="middle" font-size="11" fill="#475569">
        Topology: {html.escape(topo)} | Mode: {html.escape(cfg.islands.migration_mode)} | Every {cfg.islands.migration_interval} gens ({cfg.islands.migration_count} inds)
      </text>
    </svg>
    """


def _build_fitness_chart_html(cfg: RunConfig, include_js: bool | str) -> str:
    if cfg.in_sample.fitness.mode == "scalar":
        weights = cfg.in_sample.fitness.scalar_weights
        labels = [w.metric for w in weights]
        vals = [w.weight * 100.0 for w in weights]
        fig = go.Figure(
            go.Bar(
                x=vals,
                y=labels,
                orientation="h",
                marker_color="#2563eb",
                text=[f"{v:.0f}%" for v in vals],
                textposition="auto",
            )
        )
        fig.update_layout(
            title="Scalar Fitness Weights (%)",
            xaxis_title="Weight (%)",
            yaxis=dict(autorange="reversed"),
            height=max(220, 46 * len(labels) + 90),
            margin=dict(l=120, r=24, t=48, b=40),
            template="plotly_white",
        )
        return pio.to_html(fig, full_html=False, include_plotlyjs=include_js)

    objs = cfg.in_sample.fitness.nsga2_objectives
    rows = "".join(
        f"<tr><td><code>{html.escape(o.metric)}</code></td><td>{html.escape(o.direction)}</td></tr>"
        for o in objs
    )
    return f"<table><thead><tr><th>NSGA-II Objective</th><th>Direction</th></tr></thead><tbody>{rows}</tbody></table>"


def _build_domain_chart_html(
    cfg: RunConfig, domain_map: dict[str, str], all_ind_names: list[str]
) -> str:
    domains = list(DOMAIN_COLORS.keys())
    if cfg.islands.enabled and cfg.islands.islands:
        groups = [
            (isl.name, (isl.grammar or {}).get("enabled_indicators") or cfg.grammar.enabled_indicators or all_ind_names)
            for isl in cfg.islands.islands
        ]
    else:
        groups = [("Global", cfg.grammar.enabled_indicators or all_ind_names)]

    fig = go.Figure()
    for dom in domains:
        counts = [sum(1 for name in inds if domain_map.get(name) == dom) for _, inds in groups]
        if any(counts):
            fig.add_trace(
                go.Bar(
                    name=dom,
                    x=[g[0] for g in groups],
                    y=counts,
                    marker_color=DOMAIN_COLORS[dom],
                )
            )
    fig.update_layout(
        title="Active Series by Semantic Domain",
        barmode="stack",
        yaxis_title="Series Count",
        height=300,
        margin=dict(l=50, r=20, t=55, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        template="plotly_white",
    )
    return pio.to_html(fig, full_html=False, include_plotlyjs=False)


def build_config_explanation_fragment(
    cfg: RunConfig,
    config_path: Path | None = None,
    csv_info: dict[str, Any] | None = None,
    indicators_meta: list[dict[str, Any]] | None = None,
    *,
    include_plotlyjs: bool | str = False,
) -> str:
    """Build an embeddable HTML fragment explaining a HelixQuant RunConfig."""
    inst = cfg.resolve_instrument()
    if indicators_meta is None:
        indicators_meta = engine.list_indicators()
    domain_map = {m["name"]: m["domain"] for m in indicators_meta}
    all_ind_names = [m["name"] for m in indicators_meta]

    if csv_info is None and Path(cfg.data.csv_path).is_file():
        try:
            csv_info = engine.inspect_csv(cfg.data.csv_path, cfg.data.symbol)
        except Exception:
            csv_info = None

    tick_usd = inst.tick_size * inst.point_value
    rt_comm = inst.commission_per_side * 2.0 * cfg.backtest.contracts
    sl_lo, sl_hi = cfg.grammar.sl_ticks_range
    tp_lo, tp_hi = cfg.grammar.tp_ticks_range

    # Split bars
    total_rows = int(csv_info["rows"]) if csv_info else 0
    is_pct = cfg.in_sample.pct
    val_pct = cfg.effective_val_pct
    test_pct = max(0.0, 1.0 - is_pct - val_pct) if cfg.test.enabled else 0.0
    unused_pct = max(0.0, 1.0 - is_pct - val_pct - test_pct)
    is_bars = int(round(total_rows * is_pct))
    val_bars = int(round(total_rows * val_pct))
    test_bars = max(0, total_rows - is_bars - val_bars) if cfg.test.enabled else 0

    # Population / evaluation estimate
    if cfg.islands.enabled and cfg.islands.islands:
        pop_total = sum(i.population_size or cfg.evolution.population_size for i in cfg.islands.islands)
        gen0_total = sum(
            int(round((i.population_size or cfg.evolution.population_size) * (i.initial_population_multiplier or cfg.evolution.initial_population_multiplier)))
            for i in cfg.islands.islands
        )
    else:
        pop_total = cfg.evolution.population_size
        gen0_total = int(round(pop_total * cfg.evolution.initial_population_multiplier))
    est_evals = gen0_total + max(0, cfg.evolution.generations - 1) * pop_total

    # Days badges
    day_badges = "".join(
        f'<span class="badge {"badge-on" if (cfg.grammar.allowed_days_mask & (1 << idx)) else "badge-off"}">{d}</span>'
        for idx, d in enumerate(DAY_NAMES)
    )

    # Diagnostics
    alerts = _collect_diagnostics(cfg, domain_map)
    alert_html = "".join(
        f'<div class="alert alert-{lvl}"><strong>{html.escape(title)}</strong><p>{html.escape(msg)}</p></div>'
        for lvl, title, msg in alerts
    )

    # Island cards
    island_cards_html = ""
    if cfg.islands.enabled and cfg.islands.islands:
        cards = []
        for isl in cfg.islands.islands:
            inds = (isl.grammar or {}).get("enabled_indicators") or cfg.grammar.enabled_indicators or all_ind_names
            chips = "".join(
                f'<span class="chip" style="border-color:{DOMAIN_COLORS.get(domain_map.get(name, ""), "#64748b")};">'
                f'<span class="dot" style="background:{DOMAIN_COLORS.get(domain_map.get(name, ""), "#64748b")};"></span>'
                f'{html.escape(name)}</span>'
                for name in inds
            )
            pop = isl.population_size or cfg.evolution.population_size
            mult = isl.initial_population_multiplier or cfg.evolution.initial_population_multiplier
            mut = isl.mutation_prob if isl.mutation_prob is not None else cfg.evolution.mutation_prob
            cards.append(
                f"""
                <div class="subcard">
                  <div class="subcard-head">
                    <strong>{html.escape(isl.name)}</strong>
                    <span class="muted">pop {pop} | G0 {int(round(pop * mult))} | mut {mut:.2f}</span>
                  </div>
                  <div class="chip-wrap">{chips}</div>
                </div>
                """
            )
        island_cards_html = f'<div class="grid-2">{"".join(cards)}</div>'
    else:
        inds = cfg.grammar.enabled_indicators or all_ind_names
        chips = "".join(
            f'<span class="chip" style="border-color:{DOMAIN_COLORS.get(domain_map.get(name, ""), "#64748b")};">'
            f'<span class="dot" style="background:{DOMAIN_COLORS.get(domain_map.get(name, ""), "#64748b")};"></span>'
            f'{html.escape(name)}</span>'
            for name in inds
        )
        island_cards_html = f'<div class="subcard"><div class="chip-wrap">{chips}</div></div>'

    fitness_chart = _build_fitness_chart_html(cfg, include_plotlyjs)
    domain_chart = _build_domain_chart_html(cfg, domain_map, all_ind_names)
    session_svg = _build_session_svg(cfg)
    topo_svg = _build_island_topology_svg(cfg)
    raw_yaml = yaml.safe_dump(cfg.model_dump(), sort_keys=False)

    synth_is = cfg.in_sample.filters.synthetic
    synth_val = cfg.validation.filters.synthetic

    dataset_html = (
        f"""
        <div class="kpi-grid">
          <div class="kpi"><div class="kpi-lbl">Bars</div><div class="kpi-val">{total_rows:,}</div></div>
          <div class="kpi"><div class="kpi-lbl">Timeframe</div><div class="kpi-val">{csv_info['timeframe_minutes']}m</div></div>
          <div class="kpi"><div class="kpi-lbl">Trading Days</div><div class="kpi-val">{csv_info['trading_days']:,}</div></div>
          <div class="kpi"><div class="kpi-lbl">Range</div><div class="kpi-val" style="font-size:13px;">{_fmt_ts(csv_info['first_timestamp'])}<br>→ {_fmt_ts(csv_info['last_timestamp'])}</div></div>
        </div>
        """
        if csv_info
        else f"<p class='muted'>CSV not inspected on disk: <code>{html.escape(cfg.data.csv_path)}</code></p>"
    )

    return f"""
  <style>
    .cfg-explainer {{ --bg:#f8fafc; --card:#ffffff; --text:#0f172a; --muted:#475569; --border:#e2e8f0; --accent:#2563eb; color:var(--text); line-height:1.5; }}
    .cfg-explainer * {{ box-sizing:border-box; }}
    .cfg-explainer .hero {{ background:linear-gradient(135deg,#0b1120,#1e293b); color:#f8fafc; padding:24px 28px; border-radius:14px; margin-bottom:20px; }}
    .cfg-explainer .hero h1 {{ margin:0 0 6px; font-size:22px; color:#f8fafc; }}
    .cfg-explainer .hero p {{ margin:0; color:#cbd5e1; font-size:14px; }}
    .cfg-explainer .hero code {{ background:rgba(255,255,255,0.12); color:#f8fafc; }}
    .cfg-explainer .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px; margin-bottom:18px; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
    .cfg-explainer .card h2 {{ margin:0 0 14px; font-size:17px; border-bottom:1px solid var(--border); padding-bottom:8px; }}
    .cfg-explainer .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:16px; }}
    .cfg-explainer .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:12px; }}
    .cfg-explainer .kpi {{ background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
    .cfg-explainer .kpi-lbl {{ font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); font-weight:600; }}
    .cfg-explainer .kpi-val {{ font-size:18px; font-weight:700; margin-top:4px; }}
    .cfg-explainer .split-bar {{ display:flex; height:28px; border-radius:8px; overflow:hidden; border:1px solid var(--border); margin:10px 0; font-size:12px; font-weight:600; color:#fff; }}
    .cfg-explainer .split-seg {{ display:flex; align-items:center; justify-content:center; white-space:nowrap; padding:0 8px; }}
    .cfg-explainer .badge {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:12px; font-weight:600; margin-right:6px; }}
    .cfg-explainer .badge-on {{ background:#dcfce7; color:#166534; border:1px solid #86efac; }}
    .cfg-explainer .badge-off {{ background:#f1f5f9; color:#94a3b8; border:1px solid #e2e8f0; }}
    .cfg-explainer .subcard {{ border:1px solid var(--border); border-radius:10px; padding:14px; background:#fcfdff; }}
    .cfg-explainer .subcard-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }}
    .cfg-explainer .chip-wrap {{ display:flex; flex-wrap:wrap; gap:6px; }}
    .cfg-explainer .chip {{ display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:999px; border:1px solid #cbd5e1; background:#fff; font-size:12px; font-weight:500; }}
    .cfg-explainer .dot {{ width:8px; height:8px; border-radius:50%; display:inline-block; }}
    .cfg-explainer table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    .cfg-explainer th, .cfg-explainer td {{ text-align:left; padding:7px 10px; border-bottom:1px solid var(--border); }}
    .cfg-explainer th {{ background:#f8fafc; color:var(--muted); font-weight:600; }}
    .cfg-explainer .muted {{ color:var(--muted); font-size:13px; }}
    .cfg-explainer .alert {{ border-radius:10px; padding:12px 14px; margin-bottom:10px; border-left:4px solid; }}
    .cfg-explainer .alert p {{ margin:4px 0 0; font-size:13px; }}
    .cfg-explainer .alert-warn {{ background:#fffbeb; border-color:#f59e0b; color:#92400e; }}
    .cfg-explainer .alert-info {{ background:#eff6ff; border-color:#3b82f6; color:#1e40af; }}
    .cfg-explainer .alert-ok {{ background:#f0fdf4; border-color:#10b981; color:#166534; }}
    .cfg-explainer pre {{ background:#0f172a; color:#e2e8f0; padding:14px; border-radius:10px; overflow:auto; font-size:12px; }}
    .cfg-explainer code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:12px; }}
  </style>
  <div class="cfg-explainer">
    <div class="hero">
      <h1>HelixQuant Configuration Visual Guide — {html.escape(cfg.experiment_name)}</h1>
      <p>Source: <code>{html.escape(str(config_path) if config_path else "inline RunConfig")}</code> | Output dir: <code>{html.escape(cfg.output_dir)}</code></p>
    </div>

    <div class="card">
      <h2>1. Instrument, Capital &amp; Execution Economics</h2>
      <div class="kpi-grid">
        <div class="kpi"><div class="kpi-lbl">Instrument</div><div class="kpi-val">{html.escape(inst.symbol)}</div></div>
        <div class="kpi"><div class="kpi-lbl">Tick / Point Value</div><div class="kpi-val">{inst.tick_size:g} pt / ${inst.point_value:g}</div></div>
        <div class="kpi"><div class="kpi-lbl">$ per Tick</div><div class="kpi-val">${tick_usd:.2f}</div></div>
        <div class="kpi"><div class="kpi-lbl">Round-Trip Comm</div><div class="kpi-val">${rt_comm:.2f} ({cfg.backtest.contracts} ct)</div></div>
        <div class="kpi"><div class="kpi-lbl">Slippage</div><div class="kpi-val">{inst.slippage_ticks} tick (${inst.slippage_ticks * tick_usd:.2f}/side)</div></div>
        <div class="kpi"><div class="kpi-lbl">Initial Capital</div><div class="kpi-val">${cfg.backtest.initial_capital:,.0f}</div></div>
        <div class="kpi"><div class="kpi-lbl">Direction</div><div class="kpi-val" style="font-size:15px;">{html.escape(cfg.grammar.direction)}</div></div>
        <div class="kpi"><div class="kpi-lbl">Est. Evaluations</div><div class="kpi-val">~{est_evals:,} / seed</div></div>
      </div>
    </div>

    <div class="card">
      <h2>2. Dataset &amp; Chronological Splits</h2>
      {dataset_html}
      <div class="split-bar">
        <div class="split-seg" style="width:{is_pct*100:.1f}%;background:#2563eb;">Train (IS) {is_pct*100:.0f}% ({is_bars:,})</div>
        {f'<div class="split-seg" style="width:{val_pct*100:.1f}%;background:#f59e0b;">Val {val_pct*100:.0f}% ({val_bars:,})</div>' if val_pct > 0 else ''}
        {f'<div class="split-seg" style="width:{test_pct*100:.1f}%;background:#10b981;">Test (OOS) {test_pct*100:.0f}% ({test_bars:,})</div>' if test_pct > 0 else ''}
        {f'<div class="split-seg" style="width:{unused_pct*100:.1f}%;background:#94a3b8;">Holdout Locked {unused_pct*100:.0f}%</div>' if unused_pct > 0.001 else ''}
      </div>
      <p class="muted">Date filter: <b>{html.escape(cfg.data.start_date or 'start')} → {html.escape(cfg.data.end_date or 'end')}</b> | Warmup bars: <b>{cfg.backtest.warmup_bars}</b> | Top-N saved: <b>{cfg.top_n_strategies}</b> (dedup rules: <b>{cfg.top_n_dedup_rules}</b>, max corr: <b>{cfg.top_n_max_correlation}</b>) | Retry until Top-N: <b>{cfg.retry_until_top_n}</b> (max retries: {cfg.max_seed_retries if cfg.max_seed_retries is not None else 'unlimited'})</p>
    </div>

    <div class="card">
      <h2>3. Trading Session &amp; Grammar / Risk Bounds</h2>
      <div class="grid-2">
        <div>
          <p class="muted" style="margin-top:0;"><strong>24h Entry &amp; EOD Schedule</strong></p>
          {session_svg}
          <div style="margin-top:8px;">Allowed days: {day_badges}</div>
        </div>
        <div>
          <table>
            <tbody>
              <tr><th>STGP Tree Limits</th><td>max_depth={cfg.grammar.max_depth}, max_nodes={cfg.grammar.max_nodes}, max_shift={cfg.grammar.max_shift}, exit_rules={cfg.grammar.allow_exit_rules}</td></tr>
              <tr><th>Stop Loss Range</th><td>{sl_lo}..{sl_hi} ticks ({sl_lo*inst.tick_size:g}..{sl_hi*inst.tick_size:g} pts | <b>${sl_lo*tick_usd:,.2f}..${sl_hi*tick_usd:,.2f}</b>)</td></tr>
              <tr><th>Take Profit Range</th><td>{tp_lo}..{tp_hi} ticks ({tp_lo*inst.tick_size:g}..{tp_hi*inst.tick_size:g} pts | <b>${tp_lo*tick_usd:,.2f}..${tp_hi*tick_usd:,.2f}</b>)</td></tr>
              <tr><th>Stops &amp; Exits</th><td>Tick stops={cfg.grammar.allow_tick_stops}, ATR stops={cfg.grammar.allow_atr_stops}, Breakeven={cfg.grammar.allow_breakeven}, Trailing={cfg.grammar.allow_trailing}, MaxBars={cfg.grammar.max_bars_range or 'None'}, PureTimeExit={cfg.grammar.allow_pure_time_exit}</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>4. Evolution, Islands &amp; Indicator Domains</h2>
      <div class="grid-2">
        <div>{topo_svg}</div>
        <div>{domain_chart}</div>
      </div>
      <p class="muted" style="margin:12px 0;">
        Generations: <b>{cfg.evolution.generations}</b> | Population: <b>{pop_total}</b> (Gen-0: <b>{gen0_total}</b>) |
        Elite: <b>{cfg.evolution.elite_count}</b> | HoF: <b>{cfg.evolution.hall_of_fame_size}</b> |
        Fresh Blood: <b>{cfg.evolution.fresh_blood_ratio*100:.0f}%</b> every <b>{cfg.evolution.fresh_blood_interval}</b> gens |
        Stagnation: <b>{cfg.evolution.stagnation_replace_ratio*100:.0f}%</b> after <b>{cfg.evolution.stagnation_generations}</b> flat gens |
        Live CLI: <code>{', '.join(cfg.evolution.live_metrics)}</code>
      </p>
      {island_cards_html}
    </div>

    <div class="card">
      <h2>5. Fitness, Filters &amp; Anti-Overfitting Suite</h2>
      <div class="grid-2">
        <div>{fitness_chart}</div>
        <div>
          <table>
            <tbody>
              <tr><th>IS Filters (strict={cfg.in_sample.strict_discard})</th><td>min_trades={cfg.in_sample.filters.min_trades}, max_dd={cfg.in_sample.filters.max_drawdown_pct}%, min_pf={cfg.in_sample.filters.min_profit_factor}, min_r2={cfg.in_sample.filters.min_equity_r2}, max_outlier={cfg.in_sample.filters.max_outlier_dependency_pct}, trades/yr=[{cfg.in_sample.filters.min_trades_per_year}, {cfg.in_sample.filters.max_trades_per_year}]</td></tr>
              <tr><th>IS Synthetic (.hqsynth)</th><td>enabled={synth_is.enabled}, mode={synth_is.ranking_mode}, metric={synth_is.ranking_metric}, max_z={synth_is.max_zscore}, min_trades={synth_is.min_trades}, min_pf_q={synth_is.min_pf_quantile}</td></tr>
              <tr><th>Val Filters (enabled={cfg.validation.filters.enabled})</th><td>min_trades={cfg.validation.filters.min_trades}, max_dd={cfg.validation.filters.max_drawdown_pct}%, min_pf={cfg.validation.filters.min_profit_factor} | synth={synth_val.enabled} (max_z={synth_val.max_zscore}, q={synth_val.min_pf_quantile})</td></tr>
              <tr><th>Monte Carlo</th><td>enabled={cfg.monte_carlo.enabled} ({cfg.monte_carlo.simulations} sims, ruin_dd={cfg.monte_carlo.ruin_dd_pct}%, skip={cfg.monte_carlo.trade_skip_prob})</td></tr>
              <tr><th>Sensitivity &amp; Benchmarks</th><td>sensitivity={cfg.sensitivity.enabled} ({cfg.sensitivity.perturbation_pcts}) | benchmarks={cfg.benchmarks.enabled} (DSR={cfg.benchmarks.include_dsr}, B&amp;H={cfg.benchmarks.include_buy_and_hold}, RandEntry={cfg.benchmarks.include_random_entry}×{cfg.benchmarks.random_entry_simulations})</td></tr>
              <tr><th>Cross-Market / TF</th><td>enabled={cfg.cross_validation.enabled} (align_dates={cfg.cross_validation.align_dates}, targets={len(cfg.cross_validation.targets)})</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>6. Automated Configuration Diagnostics</h2>
      {alert_html}
    </div>

    <div class="card">
      <details>
        <summary style="cursor:pointer;font-weight:600;">Resolved YAML Snapshot</summary>
        <pre>{html.escape(raw_yaml)}</pre>
      </details>
    </div>
  </div>
"""


def build_config_explanation_html(
    cfg: RunConfig,
    config_path: Path | None = None,
    csv_info: dict[str, Any] | None = None,
    indicators_meta: list[dict[str, Any]] | None = None,
) -> str:
    """Build a self-contained visual HTML explainer for a HelixQuant RunConfig."""
    fragment = build_config_explanation_fragment(
        cfg,
        config_path=config_path,
        csv_info=csv_info,
        indicators_meta=indicators_meta,
        include_plotlyjs=cfg.plotly_include_js,
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>HelixQuant Config Explainer — {html.escape(cfg.experiment_name)}</title>
  <style>
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#f8fafc; }}
    .wrap {{ max-width:1280px; margin:0 auto; padding:24px; }}
  </style>
</head>
<body>
  <div class="wrap">
    {fragment}
  </div>
</body>
</html>
"""
