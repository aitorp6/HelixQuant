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
