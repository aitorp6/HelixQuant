from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _summarize_subset(trades: list[dict[str, Any]], initial_capital: float) -> dict[str, Any]:
    ordered = sorted(trades, key=lambda t: (int(t.get("exit_time", 0)), int(t.get("exit_bar", 0))))
    n = len(ordered)
    if n == 0:
        return {
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate": 0.0,
            "net_profit": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "total_commission": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "payoff_ratio": 0.0,
            "largest_win": 0.0,
            "largest_loss": 0.0,
            "max_consec_wins": 0,
            "max_consec_losses": 0,
            "max_dd_usd": 0.0,
            "max_dd_pct": 0.0,
            "recovery_factor": 0.0,
            "avg_bars_held": 0.0,
            "avg_mae_usd": 0.0,
            "avg_mfe_usd": 0.0,
            "mfe_efficiency": 0.0,
        }

    wins = 0
    losses = 0
    gross_profit = 0.0
    gross_loss = 0.0
    total_comm = 0.0
    largest_win = 0.0
    largest_loss = 0.0
    cur_cw = 0
    cur_cl = 0
    max_cw = 0
    max_cl = 0
    sum_bars = 0
    sum_mae = 0.0
    sum_mfe = 0.0

    eq = initial_capital
    peak = initial_capital
    max_dd_usd = 0.0
    max_dd_pct = 0.0

    for t in ordered:
        pnl = float(t.get("net_pnl", 0.0))
        comm = float(t.get("commission", 0.0))
        bars = int(t.get("bars_held", 1))
        mae = float(t.get("mae_usd", 0.0))
        mfe = float(t.get("mfe_usd", 0.0))

        total_comm += comm
        sum_bars += bars
        sum_mae += mae
        sum_mfe += mfe

        if pnl > 0.0:
            wins += 1
            gross_profit += pnl
            if pnl > largest_win:
                largest_win = pnl
            cur_cw += 1
            cur_cl = 0
            if cur_cw > max_cw:
                max_cw = cur_cw
        else:
            losses += 1
            gross_loss += abs(pnl)
            if pnl < largest_loss:
                largest_loss = pnl
            cur_cl += 1
            cur_cw = 0
            if cur_cl > max_cl:
                max_cl = cur_cl

        eq += pnl
        if eq > peak:
            peak = eq
        dd_usd = max(0.0, peak - eq)
        dd_pct = (dd_usd / peak * 100.0) if peak > 1e-12 else 0.0
        if dd_usd > max_dd_usd:
            max_dd_usd = dd_usd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    net_profit = gross_profit - gross_loss
    win_rate = (wins / n) * 100.0
    avg_win = (gross_profit / wins) if wins > 0 else 0.0
    avg_loss = (gross_loss / losses) if losses > 0 else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 1e-12 else (99.0 if avg_win > 0 else 0.0)
    pf = min(99.0, gross_profit / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_profit > 0 else 0.0)
    expectancy = net_profit / n
    recovery = (net_profit / max_dd_usd) if max_dd_usd > 1e-12 else (10.0 if net_profit > 0 else 0.0)
    avg_mfe = sum_mfe / n
    mfe_eff = (expectancy / avg_mfe * 100.0) if avg_mfe > 1e-12 else 0.0

    return {
        "total_trades": n,
        "winning_trades": wins,
        "losing_trades": losses,
        "win_rate": win_rate,
        "net_profit": net_profit,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "total_commission": total_comm,
        "profit_factor": pf,
        "expectancy": expectancy,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff_ratio": payoff,
        "largest_win": largest_win,
        "largest_loss": largest_loss,
        "max_consec_wins": max_cw,
        "max_consec_losses": max_cl,
        "max_dd_usd": max_dd_usd,
        "max_dd_pct": max_dd_pct,
        "recovery_factor": recovery,
        "avg_bars_held": sum_bars / n,
        "avg_mae_usd": sum_mae / n,
        "avg_mfe_usd": avg_mfe,
        "mfe_efficiency": mfe_eff,
    }


def compute_direction_stats(
    trades: list[dict[str, Any]],
    initial_capital: float = 25_000.0,
) -> dict[str, dict[str, Any]]:
    longs = [t for t in trades if t.get("side", "Long") == "Long"]
    shorts = [t for t in trades if t.get("side", "Long") == "Short"]
    return {
        "All": _summarize_subset(trades, initial_capital),
        "Long": _summarize_subset(longs, initial_capital),
        "Short": _summarize_subset(shorts, initial_capital),
    }


def compute_directional_equity_series(
    trades: list[dict[str, Any]],
) -> dict[str, tuple[list[str], list[float], list[float]]]:
    ordered = sorted(trades, key=lambda t: (int(t.get("exit_time", 0)), int(t.get("exit_bar", 0))))

    def _build(subset: list[dict[str, Any]]) -> tuple[list[str], list[float], list[float]]:
        if not subset:
            return [], [], []
        xs: list[str] = []
        pnls: list[float] = []
        dds: list[float] = []
        cum = 0.0
        peak = 0.0
        for t in subset:
            ts = int(t.get("exit_time", 0))
            xs.append(datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"))
            cum += float(t.get("net_pnl", 0.0))
            if cum > peak:
                peak = cum
            pnls.append(cum)
            dds.append(-(peak - cum))
        return xs, pnls, dds

    longs = [t for t in ordered if t.get("side", "Long") == "Long"]
    shorts = [t for t in ordered if t.get("side", "Long") == "Short"]
    return {
        "Total": _build(ordered),
        "Long": _build(longs),
        "Short": _build(shorts),
    }


def extract_extreme_trades(
    trades: list[dict[str, Any]],
    top_n: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not trades:
        return [], []
    by_pnl = sorted(trades, key=lambda t: float(t.get("net_pnl", 0.0)), reverse=True)
    winners = [t for t in by_pnl if float(t.get("net_pnl", 0.0)) > 0][:top_n]
    losers = [t for t in reversed(by_pnl) if float(t.get("net_pnl", 0.0)) < 0][:top_n]
    return winners, losers


def _walk_bool_expr(
    expr: dict[str, Any] | None,
    ind_counts: dict[str, int],
    op_counts: dict[str, int],
) -> None:
    if not isinstance(expr, dict):
        return
    if "And" in expr:
        op_counts["And"] = op_counts.get("And", 0) + 1
        a, b = expr["And"]
        _walk_bool_expr(a, ind_counts, op_counts)
        _walk_bool_expr(b, ind_counts, op_counts)
    elif "Or" in expr:
        op_counts["Or"] = op_counts.get("Or", 0) + 1
        a, b = expr["Or"]
        _walk_bool_expr(a, ind_counts, op_counts)
        _walk_bool_expr(b, ind_counts, op_counts)
    elif "Not" in expr:
        op_counts["Not"] = op_counts.get("Not", 0) + 1
        _walk_bool_expr(expr["Not"], ind_counts, op_counts)
    elif "Cmp" in expr:
        c = expr["Cmp"]
        op = str(c.get("op", "Cmp"))
        op_counts[op] = op_counts.get(op, 0) + 1
        left = c.get("left") or {}
        if "indicator" in left:
            name = str(left["indicator"])
            ind_counts[name] = ind_counts.get(name, 0) + 1
        right = c.get("right") or {}
        if isinstance(right, dict) and "Series" in right:
            rname = str(right["Series"].get("indicator", ""))
            if rname:
                ind_counts[rname] = ind_counts.get(rname, 0) + 1
    elif "Cross" in expr:
        c = expr["Cross"]
        direction = str(c.get("dir", "Cross"))
        op_name = f"Cross{direction}"
        op_counts[op_name] = op_counts.get(op_name, 0) + 1
        left = c.get("left") or {}
        if "indicator" in left:
            name = str(left["indicator"])
            ind_counts[name] = ind_counts.get(name, 0) + 1
        right = c.get("right") or {}
        if isinstance(right, dict) and "Series" in right:
            rname = str(right["Series"].get("indicator", ""))
            if rname:
                ind_counts[rname] = ind_counts.get(rname, 0) + 1
    elif "Rising" in expr:
        op_counts["Rising"] = op_counts.get("Rising", 0) + 1
        s = expr["Rising"].get("series") or {}
        if "indicator" in s:
            name = str(s["indicator"])
            ind_counts[name] = ind_counts.get(name, 0) + 1
    elif "Falling" in expr:
        op_counts["Falling"] = op_counts.get("Falling", 0) + 1
        s = expr["Falling"].get("series") or {}
        if "indicator" in s:
            name = str(s["indicator"])
            ind_counts[name] = ind_counts.get(name, 0) + 1


def _stop_kind(spec: Any) -> str:
    if spec == "None" or spec is None:
        return "None"
    if isinstance(spec, dict) and spec:
        return str(next(iter(spec.keys())))
    return str(spec)


def compute_gene_importance(hall_of_fame: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate indicator, AST operator, and risk-gene frequencies across Hall of Fame."""
    total = len(hall_of_fame)
    if total == 0:
        return {
            "total_strategies": 0,
            "indicators": [],
            "operators": [],
            "risk_genes": [],
        }

    ind_strat_count: dict[str, int] = {}
    ind_occ_count: dict[str, int] = {}
    ind_fit_sum: dict[str, float] = {}
    op_total: dict[str, int] = {}
    risk_counts: dict[str, int] = {}

    for entry in hall_of_fame:
        genome = entry.get("genome", entry)
        fit = float(entry.get("fitness", 0.0))
        local_inds: dict[str, int] = {}
        local_ops: dict[str, int] = {}

        keys = ("entry_long", "exit_long")
        if genome.get("direction") != "LongShortSymmetric":
            keys = ("entry_long", "entry_short", "exit_long", "exit_short")
        for k in keys:
            _walk_bool_expr(genome.get(k), local_inds, local_ops)

        for ind, cnt in local_inds.items():
            ind_strat_count[ind] = ind_strat_count.get(ind, 0) + 1
            ind_occ_count[ind] = ind_occ_count.get(ind, 0) + cnt
            ind_fit_sum[ind] = ind_fit_sum.get(ind, 0.0) + fit

        for op, cnt in local_ops.items():
            op_total[op] = op_total.get(op, 0) + cnt

        risk = genome.get("risk") or {}
        sl_kind = _stop_kind(risk.get("stop_loss"))
        tp_kind = _stop_kind(risk.get("take_profit"))
        if sl_kind != "None":
            k = f"SL:{sl_kind}"
            risk_counts[k] = risk_counts.get(k, 0) + 1
        if tp_kind != "None":
            k = f"TP:{tp_kind}"
            risk_counts[k] = risk_counts.get(k, 0) + 1
        if _stop_kind(risk.get("breakeven_trigger")) != "None":
            risk_counts["Breakeven"] = risk_counts.get("Breakeven", 0) + 1
        if _stop_kind(risk.get("trailing_stop")) != "None":
            risk_counts["Trailing"] = risk_counts.get("Trailing", 0) + 1
        if risk.get("max_bars_in_trade") is not None:
            risk_counts["MaxBars"] = risk_counts.get("MaxBars", 0) + 1

    indicators = sorted(
        [
            {
                "name": name,
                "strategy_count": sc,
                "strategy_pct": (sc / total) * 100.0,
                "total_occurrences": ind_occ_count[name],
                "avg_fitness": ind_fit_sum[name] / sc,
            }
            for name, sc in ind_strat_count.items()
        ],
        key=lambda r: (r["strategy_count"], r["avg_fitness"]),
        reverse=True,
    )

    op_sum = sum(op_total.values()) or 1
    operators = sorted(
        [
            {"name": op, "count": cnt, "pct": (cnt / op_sum) * 100.0}
            for op, cnt in op_total.items()
        ],
        key=lambda r: r["count"],
        reverse=True,
    )

    risk_genes = sorted(
        [
            {"name": rk, "count": cnt, "pct": (cnt / total) * 100.0}
            for rk, cnt in risk_counts.items()
        ],
        key=lambda r: r["count"],
        reverse=True,
    )

    return {
        "total_strategies": total,
        "indicators": indicators,
        "operators": operators,
        "risk_genes": risk_genes,
    }
