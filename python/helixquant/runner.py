from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from helixquant import engine
from helixquant.config import RunConfig, generate_random_seed, parse_date_bound_ts
from helixquant.exporters import export_strategy, sanitize_strategy_identifier
from helixquant.reporting import build_html_report
from helixquant.reporting.config_explainer import build_config_explanation_fragment
from helixquant.reporting.stats import compute_direction_stats


def _make_run_dir(cfg: RunConfig) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (Path(cfg.output_dir) / f"{ts}_{cfg.experiment_name}").resolve()
    _ensure_run_dir(run_dir, cfg)
    return run_dir


def _ensure_run_dir(run_dir: Path, cfg: RunConfig) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "exports").mkdir(exist_ok=True)
    cfg_file = run_dir / "config.yaml"
    if not cfg_file.exists():
        cfg_file.write_text(
            yaml.safe_dump(cfg.model_dump(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def compute_rule_hash(genome: dict[str, Any]) -> str:
    """Hash only the AST rules, direction, and session, ignoring SL/TP/risk parameters."""
    payload = {
        "direction": genome.get("direction"),
        "entry_long": genome.get("entry_long"),
        "entry_short": genome.get("entry_short"),
        "exit_long": genome.get("exit_long"),
        "exit_short": genome.get("exit_short"),
        "session": genome.get("session"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def daily_pnl_correlation(
    eq_a: list[dict[str, Any]],
    eq_b: list[dict[str, Any]],
    initial_capital: float,
) -> float:
    """Compute Pearson correlation of daily PnL between two equity curves."""
    n = min(len(eq_a), len(eq_b))
    if n < 2:
        return 0.0
    series_a = np.array([initial_capital] + [float(p["equity"]) for p in eq_a[:n]], dtype=np.float64)
    series_b = np.array([initial_capital] + [float(p["equity"]) for p in eq_b[:n]], dtype=np.float64)
    pnl_a = np.diff(series_a)
    pnl_b = np.diff(series_b)
    std_a = float(np.std(pnl_a))
    std_b = float(np.std(pnl_b))
    if std_a < 1e-12 and std_b < 1e-12:
        return 1.0
    if std_a < 1e-12 or std_b < 1e-12:
        return 0.0
    corr = float(np.corrcoef(pnl_a, pnl_b)[0, 1])
    if not np.isfinite(corr):
        return 0.0
    return corr


def select_diverse_top_candidates(
    scored_candidates: list[tuple[float, dict[str, Any], dict[str, Any] | None]],
    top_n: int,
    initial_capital: float,
    dedup_rules: bool = True,
    max_correlation: float | None = 0.85,
) -> list[tuple[float, dict[str, Any], dict[str, Any] | None]]:
    """Select up to `top_n` candidates, prioritizing unique rule_hash and low daily PnL correlation."""
    target = min(top_n, len(scored_candidates))
    if target <= 0:
        return []

    selected: list[tuple[float, dict[str, Any], dict[str, Any] | None]] = []
    selected_indices: set[int] = set()
    seen_rule_hashes: set[str] = set()

    # Pass 1: unique rule_hash + daily PnL correlation < max_correlation
    for idx, item in enumerate(scored_candidates):
        _score, cand, bt = item
        rhash = compute_rule_hash(cand["genome"])
        if dedup_rules and rhash in seen_rule_hashes:
            continue
        if max_correlation is not None and bt is not None and bt.get("equity_curve"):
            eq_cand = bt["equity_curve"]
            too_correlated = any(
                s_bt is not None
                and s_bt.get("equity_curve")
                and daily_pnl_correlation(eq_cand, s_bt["equity_curve"], initial_capital)
                >= max_correlation
                for _, _, s_bt in selected
            )
            if too_correlated:
                continue
        selected.append(item)
        selected_indices.add(idx)
        seen_rule_hashes.add(rhash)
        if len(selected) >= target:
            return selected

    # Pass 2: backfill with remaining unique rule_hash candidates if needed
    if dedup_rules:
        for idx, item in enumerate(scored_candidates):
            if idx in selected_indices:
                continue
            rhash = compute_rule_hash(item[1]["genome"])
            if rhash in seen_rule_hashes:
                continue
            selected.append(item)
            selected_indices.add(idx)
            seen_rule_hashes.add(rhash)
            if len(selected) >= target:
                return selected

    # Pass 3: backfill remaining candidates to honor top_n_strategies
    for idx, item in enumerate(scored_candidates):
        if idx in selected_indices:
            continue
        selected.append(item)
        if len(selected) >= target:
            break
    return selected


def score_synthetic_candidate(
    real_metrics: dict[str, Any],
    synth_res: dict[str, Any],
    *,
    mode: str = "zscore",
    metric: str = "sharpe",
    max_zscore: float = 1.0,
    min_trades: int = 5,
    min_pf_quantile: str | None = None,
    min_pf_value: float = 1.0,
) -> tuple[int, float]:
    """Score a Hall of Fame candidate by how well real performance sits in the center of its synthetic bell curve.

    Returns `(tier, score)` (higher is better):
    - Tier 2: meets quality gate (`trades >= min_trades`, positive synthetic mean, optional PF quantile gate) AND center criterion.
    - Tier 1: meets quality gate but outside center gate (ordered by closeness to center `-|z|`).
    - Tier 0: fails quality gate (insufficient trades, non-positive synthetic mean, or PF quantile <= threshold).
    """
    trades = int(real_metrics.get("total_trades", 0))
    real_val = float(real_metrics.get(metric, 0.0))
    summary = synth_res.get(metric) or {}
    mean = float(summary.get("mean", 0.0))
    std = float(summary.get("std", 0.0))
    p25 = float(summary.get("p25", 0.0))
    p75 = float(summary.get("p75", 0.0))

    pos_threshold = 1.0 if metric == "profit_factor" else 0.0
    if trades < min_trades or mean <= pos_threshold:
        return (0, mean - 1000.0)

    if min_pf_quantile is not None:
        pf_summary = synth_res.get("profit_factor") or {}
        pf_q_val = float(pf_summary.get(min_pf_quantile, 0.0))
        if pf_q_val <= min_pf_value:
            return (0, mean - 1000.0)

    if std > 1e-12:
        abs_z = abs(real_val - mean) / std
    else:
        abs_z = 0.0 if abs(real_val - mean) <= 1e-12 else 99.0

    if mode == "zscore":
        return (2, mean) if abs_z <= max_zscore else (1, -abs_z)
    if mode == "iqr":
        return (2, mean) if (p25 <= real_val <= p75) else (1, -abs_z)
    if mode == "gaussian":
        return (2, mean * math.exp(-0.5 * abs_z * abs_z))
    # "blend"
    return (2, 0.5 * real_val + 0.5 * mean)


def _passes_real_val_filters(metrics: dict[str, Any], flt: Any) -> bool:
    if not flt.enabled:
        return True
    if int(metrics.get("total_trades", 0)) < flt.min_trades:
        return False
    checks = (
        ("min_profit_factor", "profit_factor", "min"),
        ("min_net_profit", "net_profit", "min"),
        ("min_sharpe", "sharpe", "min"),
        ("min_calmar", "calmar", "min"),
        ("max_drawdown_pct", "max_drawdown_pct", "max"),
        ("min_equity_r2", "equity_r2", "min"),
        ("min_k_ratio", "k_ratio", "min"),
        ("max_outlier_dependency_pct", "outlier_dependency_pct", "max"),
        ("min_trades_per_year", "trades_per_year", "min"),
        ("max_trades_per_year", "trades_per_year", "max"),
        ("max_dd_duration_days", "max_dd_duration_days", "max"),
        ("max_ulcer_index", "ulcer_index", "max"),
        ("max_lake_ratio", "lake_ratio", "max"),
        ("min_sqn", "sqn", "min"),
        ("min_directional_balance", "directional_balance", "min"),
    )
    for attr, metric_key, op in checks:
        bound = getattr(flt, attr, None)
        if bound is None:
            continue
        val = float(metrics.get(metric_key, 0.0))
        if op == "min" and val < float(bound):
            return False
        if op == "max" and val > float(bound):
            return False
    return True


def _rank_hof_candidates(
    cfg: RunConfig,
    hof: list[dict[str, Any]],
    bt_record_cfg: dict[str, Any],
    train_s: int,
    train_e: int,
    val_range: tuple[int, int] | None,
    synth_bank_path: str | None,
) -> tuple[list[tuple[int, float, float, dict[str, Any], dict[str, Any] | None]], int, bool]:
    is_synth = cfg.in_sample.filters.synthetic
    val_flt = cfg.validation.filters
    val_synth = val_flt.synthetic

    use_val_filters = val_range is not None and val_flt.enabled
    use_val_synth = bool(use_val_filters and val_synth.enabled and synth_bank_path)
    use_is_synth = bool(is_synth.enabled and synth_bank_path)

    hof_val_synth_results: list[dict[str, Any]] | None = None
    hof_is_synth_results: list[dict[str, Any]] | None = None
    if hof and (use_val_synth or use_is_synth):
        fast_eval_bt = {**bt_record_cfg, "record_trades": False, "record_equity": False}
        genomes = [c["genome"] for c in hof]
        if use_val_synth and val_range is not None:
            hof_val_synth_results = engine.evaluate_batch_on_synthetic_bank(
                synth_bank_path, genomes, fast_eval_bt, val_range[0], val_range[1]
            )
        if use_is_synth:
            hof_is_synth_results = engine.evaluate_batch_on_synthetic_bank(
                synth_bank_path, genomes, fast_eval_bt, train_s, train_e
            )

    ranked_rows: list[tuple[int, float, float, dict[str, Any], dict[str, Any] | None]] = []
    required_tier = 3 if (use_val_filters and use_is_synth) else 2
    using_filters = use_val_filters or use_is_synth

    if val_range is not None and hof:
        vs, ve = val_range
        for idx_c, cand in enumerate(hof):
            v_res = engine.run_backtest(
                cfg.data.csv_path, cand["genome"], bt_record_cfg, vs, ve, cfg.data.symbol
            )
            fit_val = float(cand.get("fitness", 0.0))

            if use_val_filters:
                real_ok = _passes_real_val_filters(v_res["metrics"], val_flt)
                if hof_val_synth_results is not None:
                    val_tier, val_sc = score_synthetic_candidate(
                        v_res["metrics"],
                        hof_val_synth_results[idx_c],
                        mode=val_synth.ranking_mode,
                        metric=val_synth.ranking_metric,
                        max_zscore=val_synth.max_zscore,
                        min_trades=max(val_flt.min_trades, val_synth.min_trades),
                        min_pf_quantile=val_synth.min_pf_quantile,
                        min_pf_value=val_synth.min_pf,
                    )
                    if not real_ok:
                        val_tier = 0
                        val_sc = min(val_sc, -1000.0)
                else:
                    val_tier = 2 if real_ok else 0
                    val_sc = float(v_res["metrics"].get("sharpe", 0.0)) if real_ok else -999.0

                if hof_is_synth_results is not None:
                    is_tier, is_sc = score_synthetic_candidate(
                        cand.get("metrics") or {},
                        hof_is_synth_results[idx_c],
                        mode=is_synth.ranking_mode,
                        metric=is_synth.ranking_metric,
                        max_zscore=is_synth.max_zscore,
                        min_trades=is_synth.min_trades,
                        min_pf_quantile=is_synth.min_pf_quantile,
                        min_pf_value=is_synth.min_pf,
                    )
                    if val_tier == 2 and is_tier == 2:
                        tier, sc = 3, val_sc
                    elif val_tier == 2:
                        tier, sc = 2, val_sc
                    elif val_tier == 1 and is_tier >= 1:
                        tier, sc = 1, val_sc
                    else:
                        tier, sc = 0, min(val_sc, is_sc)
                else:
                    tier, sc = val_tier, val_sc
            elif hof_is_synth_results is not None:
                tier, sc = score_synthetic_candidate(
                    cand.get("metrics") or {},
                    hof_is_synth_results[idx_c],
                    mode=is_synth.ranking_mode,
                    metric=is_synth.ranking_metric,
                    max_zscore=is_synth.max_zscore,
                    min_trades=is_synth.min_trades,
                    min_pf_quantile=is_synth.min_pf_quantile,
                    min_pf_value=is_synth.min_pf,
                )
            else:
                tier, sc = 2, fit_val

            ranked_rows.append((tier, sc, fit_val, cand, v_res))
        ranked_rows.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
    else:
        for idx_c, cand in enumerate(hof):
            corr_bt = None
            if cfg.top_n_max_correlation is not None and len(hof) > 1:
                corr_bt = engine.run_backtest(
                    cfg.data.csv_path,
                    cand["genome"],
                    {**bt_record_cfg, "record_trades": False, "record_equity": True},
                    train_s,
                    train_e,
                    cfg.data.symbol,
                )
            fit_val = float(cand.get("fitness", 0.0))
            if hof_is_synth_results is not None:
                tier, sc = score_synthetic_candidate(
                    cand.get("metrics") or {},
                    hof_is_synth_results[idx_c],
                    mode=is_synth.ranking_mode,
                    metric=is_synth.ranking_metric,
                    max_zscore=is_synth.max_zscore,
                    min_trades=is_synth.min_trades,
                    min_pf_quantile=is_synth.min_pf_quantile,
                    min_pf_value=is_synth.min_pf,
                )
            else:
                tier, sc = 2, fit_val
            ranked_rows.append((tier, sc, fit_val, cand, corr_bt))
        if hof_is_synth_results is not None:
            ranked_rows.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)

    return ranked_rows, required_tier, using_filters


def _find_csv_ts_range(csv_path: str, first_ts: int, last_ts: int) -> tuple[int, int]:
    """Return [start_idx, end_idx) in csv_path whose timestamps fall within [first_ts, last_ts]."""
    df = pd.read_csv(csv_path, usecols=["Time"])
    ts = pd.to_datetime(df["Time"], format="mixed", utc=True).dt.as_unit("s").astype("int64")
    arr = ts.to_numpy()
    start_idx = int(np.searchsorted(arr, first_ts, side="left"))
    end_idx = int(np.searchsorted(arr, last_ts, side="right"))
    return start_idx, end_idx


def resolve_csv_date_bounds(
    csv_path: str,
    start_date: str | None = None,
    end_date: str | None = None,
    *,
    min_bars: int = 20,
) -> tuple[int, int, int]:
    """Return (start_idx, end_idx, total_csv_bars) for optional start_date/end_date bounds."""
    df = pd.read_csv(csv_path, usecols=["Time"])
    total_bars = int(len(df))
    if start_date is None and end_date is None:
        return 0, total_bars, total_bars

    ts = pd.to_datetime(df["Time"], format="mixed", utc=True).dt.as_unit("s").astype("int64")
    arr = ts.to_numpy()
    start_idx = 0
    end_idx = total_bars
    if start_date is not None:
        start_ts = parse_date_bound_ts(start_date, is_end=False)
        start_idx = int(np.searchsorted(arr, start_ts, side="left"))
    if end_date is not None:
        end_ts = parse_date_bound_ts(end_date, is_end=True)
        end_idx = int(np.searchsorted(arr, end_ts, side="right"))

    selected = end_idx - start_idx
    if selected < min_bars:
        raise ValueError(
            f"Date range [{start_date or '-inf'} .. {end_date or '+inf'}] matched only "
            f"{max(0, selected)} bars in {csv_path}; at least {min_bars} bars are required."
        )
    return start_idx, end_idx, total_bars


def evaluate_cross_validation(
    *,
    genome: dict[str, Any],
    baseline_label: str,
    baseline_metrics: dict[str, Any],
    baseline_equity: list[dict[str, Any]],
    baseline_instrument: dict[str, Any],
    targets: list[dict[str, Any]],
    initial_capital: float,
    contracts: int,
    warmup_bars: int,
    date_window: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Evaluate a fixed genome across multiple target markets/timeframes."""
    base_sharpe = float(baseline_metrics.get("sharpe", 0.0))
    base_pf = float(baseline_metrics.get("profit_factor", 0.0))
    target_results: list[dict[str, Any]] = []

    for tgt in targets:
        t_name = str(tgt.get("name") or tgt["instrument"]["symbol"])
        t_inst = tgt["instrument"]
        t_csv = str(tgt["csv_path"])
        t_sym = tgt.get("symbol")

        s_idx, e_idx = 0, None
        if date_window is not None:
            s_idx, e_idx = _find_csv_ts_range(t_csv, date_window[0], date_window[1])
            if e_idx - s_idx <= warmup_bars + 10:
                target_results.append(
                    {
                        "name": t_name,
                        "instrument": t_inst.get("symbol"),
                        "csv_path": t_csv,
                        "status": "insufficient_overlap",
                        "bars": max(0, e_idx - s_idx),
                        "metrics": None,
                        "equity_curve": [],
                        "sharpe_retention": None,
                        "pf_retention": None,
                    }
                )
                continue

        t_bt_cfg = {
            "instrument": t_inst,
            "initial_capital": float(initial_capital),
            "contracts": int(contracts),
            "warmup_bars": int(warmup_bars),
            "record_trades": False,
            "record_equity": True,
        }
        res = engine.run_backtest(t_csv, genome, t_bt_cfg, s_idx, e_idx, t_sym)
        m = res["metrics"]
        eq = res.get("equity_curve") or []
        s_ret = (float(m.get("sharpe", 0.0)) / base_sharpe) if abs(base_sharpe) > 1e-6 else None
        pf_ret = (float(m.get("profit_factor", 0.0)) / base_pf) if abs(base_pf) > 1e-6 else None
        bars_count = (int(e_idx) - int(s_idx)) if e_idx is not None else len(eq)
        target_results.append(
            {
                "name": t_name,
                "instrument": t_inst.get("symbol"),
                "csv_path": t_csv,
                "status": "ok",
                "bars": bars_count,
                "metrics": m,
                "equity_curve": eq,
                "sharpe_retention": s_ret,
                "pf_retention": pf_ret,
            }
        )

    evaluated = [r for r in target_results if r["status"] == "ok" and r["metrics"] is not None]
    profitable = [
        r
        for r in evaluated
        if float(r["metrics"].get("net_profit", 0.0)) > 0.0
        and float(r["metrics"].get("profit_factor", 0.0)) > 1.0
    ]
    rets = [r["sharpe_retention"] for r in evaluated if r["sharpe_retention"] is not None]
    avg_sharpe = (
        sum(float(r["metrics"].get("sharpe", 0.0)) for r in evaluated) / len(evaluated)
        if evaluated
        else 0.0
    )
    avg_ret = (sum(rets) / len(rets)) if rets else None
    if not evaluated:
        verdict = "NO_DATA"
    elif len(profitable) * 2 >= len(evaluated) and len(profitable) >= 1:
        verdict = "PASS"
    elif len(profitable) >= 1:
        verdict = "MIXED"
    else:
        verdict = "FAIL"

    return {
        "baseline": {
            "name": baseline_label,
            "instrument": baseline_instrument.get("symbol"),
            "metrics": baseline_metrics,
            "equity_curve": baseline_equity,
        },
        "initial_capital": float(initial_capital),
        "align_dates": date_window is not None,
        "targets_evaluated": len(evaluated),
        "profitable_targets": len(profitable),
        "avg_sharpe": avg_sharpe,
        "avg_sharpe_retention": avg_ret,
        "verdict": verdict,
        "targets": target_results,
    }


def _evaluate_strategy_walk_forward(
    cfg: RunConfig,
    genome: dict[str, Any],
    bt_cfg: dict[str, Any],
    max_end_idx: int,
    min_start_idx: int = 0,
) -> dict[str, Any] | None:
    """Evaluate a fixed evolved strategy across rolling/anchored Walk-Forward folds."""
    base_start = max(0, int(min_start_idx))
    n = max(0, int(max_end_idx) - base_start)
    k = max(1, int(cfg.walk_forward.n_splits))
    if cfg.walk_forward.in_sample_bars and cfg.walk_forward.out_of_sample_bars:
        train_bars = int(cfg.walk_forward.in_sample_bars)
        test_bars = int(cfg.walk_forward.out_of_sample_bars)
    else:
        tr = float(cfg.walk_forward.train_ratio)
        denom = tr / (1.0 - tr) + float(k)
        test_bars = max(50, int(math.floor(n / denom)))
        train_bars = n - k * test_bars

    if train_bars < 100 or test_bars < 20 or (train_bars + test_bars) > n:
        return None

    initial_cap = float(cfg.backtest.initial_capital)
    folds: list[dict[str, Any]] = []
    combined_oos_equity: list[dict[str, Any]] = []
    combined_oos_trades: list[dict[str, Any]] = []
    cum_oos_net = 0.0
    sum_is_ann = 0.0
    sum_oos_ann = 0.0

    for fold_idx in range(k):
        oos_start_rel = train_bars + fold_idx * test_bars
        if oos_start_rel >= n:
            break
        oos_end_rel = min(n, oos_start_rel + test_bars)
        if oos_end_rel - oos_start_rel < 10:
            break
        is_start_rel = 0 if cfg.walk_forward.anchored else fold_idx * test_bars
        is_end_rel = oos_start_rel
        is_start = base_start + is_start_rel
        is_end = base_start + is_end_rel
        oos_start = base_start + oos_start_rel
        oos_end = base_start + oos_end_rel

        is_bt = engine.run_backtest(
            cfg.data.csv_path, genome, bt_cfg, is_start, is_end, cfg.data.symbol
        )
        oos_bt = engine.run_backtest(
            cfg.data.csv_path, genome, bt_cfg, oos_start, oos_end, cfg.data.symbol
        )
        is_m = is_bt["metrics"]
        oos_m = oos_bt["metrics"]

        is_years = max(float(is_m.get("trading_days", 1)) / 252.0, 1e-6)
        oos_years = max(float(oos_m.get("trading_days", 1)) / 252.0, 1e-6)
        is_ann = (float(is_m.get("net_profit", 0.0)) / initial_cap) / is_years
        oos_ann = (float(oos_m.get("net_profit", 0.0)) / initial_cap) / oos_years
        sum_is_ann += is_ann
        sum_oos_ann += oos_ann
        fold_wfe = (oos_ann / is_ann) if is_ann > 1e-9 else 0.0

        folds.append(
            {
                "fold_index": fold_idx + 1,
                "is_start": is_start,
                "is_end": is_end,
                "oos_start": oos_start,
                "oos_end": oos_end,
                "is_metrics": is_m,
                "oos_metrics": oos_m,
                "wfe": fold_wfe,
            }
        )
        for pt in oos_bt.get("equity_curve") or []:
            combined_oos_equity.append(
                {**pt, "equity": float(pt["equity"]) + cum_oos_net}
            )
        cum_oos_net += float(oos_m.get("net_profit", 0.0))
        combined_oos_trades.extend(oos_bt.get("trades") or [])

    if not folds:
        return None

    wfe = (sum_oos_ann / sum_is_ann) if sum_is_ann > 1e-9 else 0.0
    pos_folds = sum(1 for f in folds if float(f["oos_metrics"].get("net_profit", 0.0)) > 0.0)
    avg_oos_sharpe = sum(float(f["oos_metrics"].get("sharpe", 0.0)) for f in folds) / len(folds)
    avg_oos_pf = sum(float(f["oos_metrics"].get("profit_factor", 0.0)) for f in folds) / len(folds)
    max_oos_dd = max(float(f["oos_metrics"].get("max_drawdown_pct", 0.0)) for f in folds)
    total_oos_trades = sum(int(f["oos_metrics"].get("total_trades", 0)) for f in folds)
    total_oos_wins = sum(int(f["oos_metrics"].get("winning_trades", 0)) for f in folds)

    return {
        "n_splits": len(folds),
        "anchored": bool(cfg.walk_forward.anchored),
        "train_ratio": float(cfg.walk_forward.train_ratio),
        "wfe": wfe,
        "positive_oos_folds": pos_folds,
        "combined_oos_metrics": {
            "net_profit": cum_oos_net,
            "sharpe": avg_oos_sharpe,
            "profit_factor": avg_oos_pf,
            "max_drawdown_pct": max_oos_dd,
            "total_trades": total_oos_trades,
            "win_rate": (total_oos_wins / total_oos_trades) if total_oos_trades > 0 else 0.0,
        },
        "folds": folds,
        "combined_oos_equity": combined_oos_equity,
        "combined_oos_trades": combined_oos_trades,
    }


def run_experiment(
    cfg: RunConfig,
    on_generation: Callable[[dict[str, Any]], None] | None = None,
    on_retry: Callable[[int, int | None, int, int, int], None] | None = None,
) -> Path:
    cfg = cfg.resolve_seeds()
    run_dir = _make_run_dir(cfg)

    inst = cfg.resolve_instrument()
    if cfg.data.start_date or cfg.data.end_date:
        range_s, range_e, total_csv_bars = resolve_csv_date_bounds(
            cfg.data.csv_path,
            cfg.data.start_date,
            cfg.data.end_date,
            min_bars=max(50, cfg.backtest.warmup_bars + 20),
        )
        range_bars = range_e - range_s
        train_len = max(1, int(round(range_bars * float(cfg.in_sample.pct))))
        train_s = range_s
        train_e = min(range_e, range_s + train_len)
        val_pct = float(cfg.effective_val_pct)
        if val_pct > 0.0:
            val_len = max(1, int(round(range_bars * val_pct)))
            val_s = train_e
            val_e = min(range_e, val_s + val_len)
            val_range = (val_s, val_e) if val_e > val_s else None
            test_s = val_e
        else:
            val_range = None
            test_s = train_e
        test_e = range_e
        splits = {
            "total_bars": range_bars,
            "total_csv_bars": total_csv_bars,
            "range": (range_s, range_e),
            "train": (train_s, train_e),
            "val": val_range,
            "test": (test_s, test_e),
        }
    else:
        range_s = 0
        splits = engine.split_dataset_indices(
            cfg.data.csv_path, cfg.in_sample.pct, cfg.effective_val_pct, cfg.data.symbol
        )
        train_s, train_e = splits["train"]
        val_range = splits.get("val")
        test_s, test_e = splits["test"]

    bt_record_cfg = {
        "instrument": inst.model_dump(),
        "initial_capital": cfg.backtest.initial_capital,
        "contracts": cfg.backtest.contracts,
        "warmup_bars": cfg.backtest.warmup_bars,
        "record_trades": True,
        "record_equity": True,
    }

    synth_bank_path = cfg.data.synthetic_bank_path
    has_filters = bool(
        (val_range is not None and cfg.validation.filters.enabled)
        or cfg.in_sample.filters.synthetic.enabled
    )
    effective_strict_discard = bool(
        cfg.in_sample.strict_discard
        or (val_range is not None and cfg.validation.strict_discard)
    )
    can_retry = bool(
        cfg.retry_until_top_n
        and has_filters
        and (cfg.max_seed_retries is None or cfg.max_seed_retries > 0)
    )
    max_attempts = (
        (1 + cfg.max_seed_retries)
        if (can_retry and cfg.max_seed_retries is not None)
        else (None if can_retry else 1)
    )

    passing_pool: list[tuple[int, float, float, dict[str, Any], dict[str, Any] | None]] = []
    best_fallback: tuple[int, float, float, dict[str, Any], dict[str, Any] | None] | None = None
    seeds_tried: list[int] = []
    total_evaluations = 0
    history: list[dict[str, Any]] = []
    hof: list[dict[str, Any]] = []
    pareto: list[dict[str, Any]] = []
    last_ranked_rows: list[tuple[int, float, float, dict[str, Any], dict[str, Any] | None]] = []
    required_tier = 2
    using_synth = False
    top_candidates: list[tuple[float, dict[str, Any], dict[str, Any] | None]] = []

    attempt = 0
    while max_attempts is None or attempt < max_attempts:
        if attempt == 0:
            attempt_cfg = cfg
            attempt_seed = int(cfg.evolution.seed or 1)
        else:
            attempt_seed = generate_random_seed()
            attempt_cfg = cfg.model_copy(deep=True)
            attempt_cfg.evolution.seed = attempt_seed
            if on_retry is not None:
                on_retry(attempt, cfg.max_seed_retries, len(top_candidates), cfg.top_n_strategies, attempt_seed)

        seeds_tried.append(attempt_seed)
        evo_res = engine.run_evolution(
            attempt_cfg.data.csv_path,
            attempt_cfg.to_rust_evolution_dict(),
            start_idx=train_s,
            end_idx=train_e,
            symbol=attempt_cfg.data.symbol,
            on_generation=on_generation,
        )
        total_evaluations += int(evo_res["total_evaluations"])
        history = evo_res["history"]
        hof = evo_res["hall_of_fame"]
        pareto = evo_res["pareto_front"]

        ranked_rows, required_tier, using_synth = _rank_hof_candidates(
            attempt_cfg,
            hof,
            bt_record_cfg,
            train_s,
            train_e,
            val_range,
            synth_bank_path,
        )
        last_ranked_rows = ranked_rows
        if ranked_rows:
            cand_top = ranked_rows[0]
            if best_fallback is None or (cand_top[0], cand_top[1], cand_top[2]) > (
                best_fallback[0],
                best_fallback[1],
                best_fallback[2],
            ):
                best_fallback = cand_top

        if using_synth:
            passing_pool.extend(r for r in ranked_rows if r[0] >= required_tier)
            passing_sorted = sorted(passing_pool, key=lambda r: (r[0], r[1], r[2]), reverse=True)
            top_candidates = select_diverse_top_candidates(
                [(r[1], r[3], r[4]) for r in passing_sorted],
                top_n=cfg.top_n_strategies,
                initial_capital=cfg.backtest.initial_capital,
                dedup_rules=cfg.top_n_dedup_rules,
                max_correlation=cfg.top_n_max_correlation,
            )
            if not can_retry or len(top_candidates) >= cfg.top_n_strategies:
                break
        else:
            break
        attempt += 1

    _ensure_run_dir(run_dir, cfg)
    _save_json(run_dir / "hall_of_fame.json", hof)
    _save_json(run_dir / "pareto_front.json", pareto)

    if history:
        flat_rows = []
        for row in history:
            flat = {k: v for k, v in row.items() if k not in ("island_stats", "best_metrics")}
            for ist in row.get("island_stats") or []:
                flat[f"island_{ist['name']}_fit"] = ist["best_fitness"]
            flat_rows.append(flat)
        with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)

    synthetic_fallback_used = False
    if using_synth and effective_strict_discard:
        if not top_candidates and best_fallback is not None:
            top_candidates = [(best_fallback[1], best_fallback[3], best_fallback[4])]
            synthetic_fallback_used = True
    elif not top_candidates:
        top_candidates = select_diverse_top_candidates(
            [(r[1], r[3], r[4]) for r in last_ranked_rows],
            top_n=cfg.top_n_strategies,
            initial_capital=cfg.backtest.initial_capital,
            dedup_rules=cfg.top_n_dedup_rules,
            max_correlation=cfg.top_n_max_correlation,
        )

    def _build_eq_segments(
        train_bt: dict[str, Any],
        val_bt: dict[str, Any] | None,
        test_bt: dict[str, Any] | None,
    ) -> list[tuple[str, list[dict[str, Any]], str]]:
        segs: list[tuple[str, list[dict[str, Any]], str]] = [
            ("Train (IS)", train_bt["equity_curve"], "#1f77b4")
        ]
        last_eq = (
            train_bt["equity_curve"][-1]["equity"]
            if train_bt["equity_curve"]
            else cfg.backtest.initial_capital
        )
        if val_bt and val_bt["equity_curve"]:
            offset = last_eq - cfg.backtest.initial_capital
            rebased = [{**p, "equity": p["equity"] + offset} for p in val_bt["equity_curve"]]
            segs.append(("Validation", rebased, "#ff7f0e"))
            last_eq = rebased[-1]["equity"]
        if test_bt and test_bt["equity_curve"]:
            offset = last_eq - cfg.backtest.initial_capital
            rebased = [{**p, "equity": p["equity"] + offset} for p in test_bt["equity_curve"]]
            segs.append(("Test (OOS)", rebased, "#2ca02c"))
        return segs

    top_strategies: list[dict[str, Any]] = []
    strategies_summary: list[dict[str, Any]] = []
    show_oos = bool(cfg.test.enabled and cfg.test.show_in_report)

    for rank_idx, (_score, entry, cand_bt) in enumerate(top_candidates, start=1):
        val_bt = cand_bt if val_range is not None else None
        genome = entry["genome"]
        train_bt = engine.run_backtest(
            cfg.data.csv_path, genome, bt_record_cfg, train_s, train_e, cfg.data.symbol
        )
        test_bt = (
            engine.run_backtest(
                cfg.data.csv_path, genome, bt_record_cfg, test_s, test_e, cfg.data.symbol
            )
            if cfg.test.enabled
            else None
        )

        eq_segments = _build_eq_segments(train_bt, val_bt, test_bt)
        research_trades = train_bt["trades"] + (val_bt["trades"] if val_bt else [])
        all_trades = research_trades + (test_bt["trades"] if test_bt is not None else [])
        dir_stats = compute_direction_stats(
            all_trades if show_oos else research_trades,
            initial_capital=cfg.backtest.initial_capital,
        )

        strat_dir = run_dir / "strategies" / f"rank_{rank_idx:02d}"
        strat_exports = strat_dir / "exports"
        strat_exports.mkdir(parents=True, exist_ok=True)
        _save_json(strat_dir / "genome.json", genome)

        synth_val_res = None
        periods_map: dict[str, Any] = {}
        if synth_bank_path is not None:
            fast_bt = {**bt_record_cfg, "record_trades": False, "record_equity": False}
            periods_map["IS (Train)"] = {
                "real": train_bt["metrics"],
                "synthetic": engine.evaluate_on_synthetic_bank(
                    synth_bank_path, genome, fast_bt, train_s, train_e
                ),
            }
            if val_range is not None and val_bt is not None:
                periods_map["OOS (Val)"] = {
                    "real": val_bt["metrics"],
                    "synthetic": engine.evaluate_on_synthetic_bank(
                        synth_bank_path, genome, fast_bt, val_range[0], val_range[1]
                    ),
                }
            if test_bt is not None:
                periods_map["Test"] = {
                    "real": test_bt["metrics"],
                    "synthetic": engine.evaluate_on_synthetic_bank(
                        synth_bank_path, genome, fast_bt, test_s, test_e
                    ),
                }
            synth_val_res = {
                "bank_path": synth_bank_path,
                "periods": periods_map,
            }
            _save_json(strat_dir / "synthetic_validation.json", synth_val_res)

        def _build_split_bundle(
            bt_res: dict[str, Any],
            s_idx: int,
            e_idx: int,
            seg_label: str,
            seg_color: str,
            synth_entry: dict[str, Any] | None,
        ) -> dict[str, Any]:
            trades_split = bt_res["trades"]
            mc_split = (
                engine.run_monte_carlo(
                    trades_split,
                    cfg.backtest.initial_capital,
                    inst.model_dump(),
                    cfg.monte_carlo.model_dump(),
                )
                if (cfg.monte_carlo.enabled and trades_split)
                else None
            )
            sens_split = (
                engine.run_sensitivity(
                    cfg.data.csv_path,
                    genome,
                    bt_record_cfg,
                    cfg.sensitivity.model_dump(),
                    s_idx,
                    e_idx,
                    cfg.data.symbol,
                )
                if cfg.sensitivity.enabled
                else None
            )
            bench_split = None
            if cfg.benchmarks.enabled:
                bench_cfg_dict = cfg.benchmarks.model_dump()
                bench_cfg_dict["total_evaluations"] = total_evaluations if seg_label == "IS (Train)" else 1
                bench_split = engine.run_benchmarks(
                    cfg.data.csv_path,
                    genome,
                    bt_record_cfg,
                    bench_cfg_dict,
                    s_idx,
                    e_idx,
                    cfg.data.symbol,
                )
            return {
                "metrics": bt_res["metrics"],
                "equity_segments": [(seg_label, bt_res["equity_curve"], seg_color)],
                "trades": trades_split,
                "monte_carlo": mc_split,
                "sensitivity": sens_split,
                "benchmarks": bench_split,
                "synthetic_validation": (
                    {"bank_path": synth_bank_path, "periods": {seg_label: synth_entry}}
                    if synth_entry is not None
                    else None
                ),
            }

        split_bundles: dict[str, Any] = {
            "train": _build_split_bundle(
                train_bt, train_s, train_e, "IS (Train)", "#1f77b4", periods_map.get("IS (Train)")
            )
        }
        if val_range is not None and val_bt is not None:
            split_bundles["val"] = _build_split_bundle(
                val_bt, val_range[0], val_range[1], "OOS (Val)", "#ff7f0e", periods_map.get("OOS (Val)")
            )
        if test_bt is not None:
            split_bundles["test"] = _build_split_bundle(
                test_bt, test_s, test_e, "Test", "#2ca02c", periods_map.get("Test")
            )

        primary_bundle = split_bundles["train"]
        mc_res = primary_bundle["monte_carlo"]
        sens_res = primary_bundle["sensitivity"]
        bench_res = primary_bundle["benchmarks"]

        _save_json(
            strat_dir / "metrics.json",
            {
                "rank": rank_idx,
                "island_name": entry.get("island_name"),
                "fitness": entry.get("fitness", 0.0),
                "train_metrics": train_bt["metrics"],
                "val_metrics": val_bt["metrics"] if val_bt else None,
                "test_metrics": test_bt["metrics"] if test_bt is not None else None,
                "direction_stats": dir_stats,
            },
        )
        if mc_res is not None:
            _save_json(strat_dir / "monte_carlo.json", mc_res)
        if sens_res is not None:
            _save_json(strat_dir / "sensitivity.json", sens_res)
        if bench_res is not None:
            _save_json(strat_dir / "benchmarks.json", bench_res)

        rank_strategy_name = sanitize_strategy_identifier(f"{run_dir.name}_rank_{rank_idx:02d}")
        rank_export_meta = {
            "strategy_name": rank_strategy_name,
            "instrument": inst.model_dump(),
            "contracts": cfg.backtest.contracts,
            "initial_capital": cfg.backtest.initial_capital,
            "warmup_bars": cfg.backtest.warmup_bars,
            "metrics": (
                test_bt["metrics"]
                if (show_oos and test_bt is not None)
                else (val_bt["metrics"] if val_bt else train_bt["metrics"])
            ),
        }
        for fmt in cfg.export_formats:
            content, ext = export_strategy(fmt, genome, rank_export_meta)
            (strat_exports / f"{rank_strategy_name}{ext}").write_text(
                content, encoding="utf-8"
            )

        synth_summary = None
        if synth_val_res is not None:
            periods = synth_val_res.get("periods", {})
            target_period = periods.get("IS (Train)") or periods.get("OOS (Val)")
            if target_period:
                s_data = target_period.get("synthetic") or {}
                r_data = target_period.get("real") or {}
                metric_key = (
                    cfg.in_sample.filters.synthetic.ranking_metric
                    if cfg.in_sample.filters.synthetic.enabled
                    else cfg.validation.filters.synthetic.ranking_metric
                )
                metric_stats = s_data.get(metric_key) or {}
                mean_val = float(metric_stats.get("mean", 0.0))
                std_val = float(metric_stats.get("std", 0.0))
                real_val = float(r_data.get(metric_key, 0.0))
                zscore = (real_val - mean_val) / std_val if std_val > 1e-9 else 0.0
                synth_summary = {
                    "period": "IS (Train)",
                    "metric": metric_key,
                    "mean": mean_val,
                    "std": std_val,
                    "real": real_val,
                    "zscore": zscore,
                    "profitable_pct": float(s_data.get("profitable_pct", 0.0)),
                }

        wf_strat_res = None
        if cfg.walk_forward.enabled:
            wf_max_end = test_e if show_oos else test_s
            wf_strat_res = _evaluate_strategy_walk_forward(
                cfg, genome, bt_record_cfg, wf_max_end, min_start_idx=range_s
            )
            if wf_strat_res is not None:
                _save_json(strat_dir / "walk_forward.json", wf_strat_res)

        cv_strat_res = None
        if cfg.cross_validation.enabled and cfg.cross_validation.targets:
            base_eq = list(train_bt.get("equity_curve") or [])
            base_m = train_bt["metrics"]
            base_lbl = "Train (IS)"
            if val_bt is not None:
                offset = float(train_bt["metrics"].get("net_profit", 0.0))
                base_eq = base_eq + [{**p, "equity": float(p["equity"]) + offset} for p in (val_bt.get("equity_curve") or [])]
                base_m = val_bt["metrics"]
                base_lbl = "Validation (OOS)"
            if show_oos and test_bt is not None:
                offset = float(train_bt["metrics"].get("net_profit", 0.0)) + (
                    float(val_bt["metrics"].get("net_profit", 0.0)) if val_bt is not None else 0.0
                )
                base_eq = base_eq + [{**p, "equity": float(p["equity"]) + offset} for p in (test_bt.get("equity_curve") or [])]
                base_m = test_bt["metrics"]
                base_lbl = "Test (OOS)"
            date_win = (
                (int(base_eq[0]["timestamp"]), int(base_eq[-1]["timestamp"]))
                if (cfg.cross_validation.align_dates and base_eq)
                else None
            )
            cv_targets = [
                {
                    "name": tgt.name or tgt.resolve_instrument().symbol,
                    "instrument": tgt.resolve_instrument().model_dump(),
                    "csv_path": tgt.csv_path,
                    "symbol": tgt.symbol,
                }
                for tgt in cfg.cross_validation.targets
            ]
            cv_strat_res = evaluate_cross_validation(
                genome=genome,
                baseline_label=f"{inst.symbol} ({base_lbl})",
                baseline_metrics=base_m,
                baseline_equity=base_eq,
                baseline_instrument=inst.model_dump(),
                targets=cv_targets,
                initial_capital=cfg.backtest.initial_capital,
                contracts=cfg.backtest.contracts,
                warmup_bars=cfg.backtest.warmup_bars,
                date_window=date_win,
            )
            _save_json(strat_dir / "cross_validation.json", cv_strat_res)

        top_strategies.append(
            {
                "rank": rank_idx,
                "island_name": entry.get("island_name"),
                "fitness": entry.get("fitness", 0.0),
                "genome": genome,
                "train_metrics": train_bt["metrics"],
                "val_metrics": val_bt["metrics"] if val_bt else None,
                "test_metrics": test_bt["metrics"] if test_bt is not None else None,
                "direction_stats": dir_stats,
                "equity_segments": eq_segments,
                "trades": all_trades,
                "research_trades": research_trades,
                "monte_carlo": mc_res,
                "sensitivity": sens_res,
                "benchmarks": bench_res,
                "synthetic_validation": synth_val_res,
                "synthetic_summary": synth_summary,
                "split_bundles": split_bundles,
                "walk_forward": wf_strat_res,
                "cross_validation": cv_strat_res,
            }
        )
        train_bench = (split_bundles.get("train") or {}).get("benchmarks") or {}
        train_dsr = train_bench.get("dsr") or {}
        train_mc = (split_bundles.get("train") or {}).get("monte_carlo") or mc_res or {}
        robustness_summary = {
            "psr_pct": train_dsr.get("psr_pct"),
            "dsr_pct": train_dsr.get("dsr_pct"),
            "mc_p50_net": (
                float(train_mc["final_equity_p50"]) - cfg.backtest.initial_capital
                if "final_equity_p50" in train_mc
                else None
            ),
            "mc_prob_ruin_pct": (
                float(train_mc["prob_ruin"]) * 100.0
                if "prob_ruin" in train_mc
                else None
            ),
        }
        strategies_summary.append(
            {
                "rank": rank_idx,
                "island_name": entry.get("island_name"),
                "fitness": entry.get("fitness", 0.0),
                "node_count": entry.get("node_count"),
                "train_metrics": train_bt["metrics"],
                "val_metrics": val_bt["metrics"] if val_bt else None,
                "test_metrics": test_bt["metrics"] if test_bt is not None else None,
                "synthetic_summary": synth_summary,
                "robustness": robustness_summary,
            }
        )

    _save_json(run_dir / "strategies_summary.json", strategies_summary)

    # Keep root-level artifacts for Rank #1 (backward compatibility with CLI/scripts)
    primary = top_strategies[0]
    best_genome = primary["genome"]
    _save_json(run_dir / "best_genome.json", best_genome)
    if primary["monte_carlo"] is not None:
        _save_json(run_dir / "monte_carlo.json", primary["monte_carlo"])
    if primary["sensitivity"] is not None:
        _save_json(run_dir / "sensitivity.json", primary["sensitivity"])

    summary = {
        "experiment_name": cfg.experiment_name,
        "initial_capital": cfg.backtest.initial_capital,
        "evolution_seed": cfg.evolution.seed,
        "monte_carlo_seed": cfg.monte_carlo.seed,
        "instrument": inst.model_dump(),
        "splits": splits,
        "total_evaluations": total_evaluations,
        "seeds_tried": seeds_tried,
        "synthetic_fallback_used": synthetic_fallback_used,
        "top_n_strategies": len(top_strategies),
        "best_island": primary.get("island_name"),
        "test_enabled": cfg.test.enabled,
        "show_oos": show_oos,
        "synthetic_ranking_metric": (
            cfg.in_sample.filters.synthetic.ranking_metric
            if cfg.in_sample.filters.synthetic.enabled
            else (
                cfg.validation.filters.synthetic.ranking_metric
                if cfg.validation.filters.synthetic.enabled
                else None
            )
        ),
        "train_metrics": primary["train_metrics"],
        "val_metrics": primary["val_metrics"],
        "test_metrics": primary["test_metrics"],
    }
    _save_json(run_dir / "summary.json", summary)

    config_html = build_config_explanation_fragment(
        cfg,
        config_path=run_dir / "config.yaml",
        include_plotlyjs=False,
    )
    html_str = build_html_report(
        summary=summary,
        best_genome=best_genome,
        history=history,
        pareto=pareto,
        equity_segments=primary["equity_segments"],
        trades=primary["trades"],
        monte_carlo=primary["monte_carlo"],
        sensitivity=primary["sensitivity"],
        include_plotlyjs=cfg.plotly_include_js,
        hall_of_fame=hof,
        top_strategies=top_strategies,
        show_oos=show_oos,
        config_html=config_html,
    )
    _ensure_run_dir(run_dir, cfg)
    (run_dir / "report.html").write_text(html_str, encoding="utf-8")

    # Export Rank #1 strategy in root exports/
    best_strategy_name = sanitize_strategy_identifier(run_dir.name)
    export_meta = {
        "strategy_name": best_strategy_name,
        "instrument": inst.model_dump(),
        "contracts": cfg.backtest.contracts,
        "initial_capital": cfg.backtest.initial_capital,
        "warmup_bars": cfg.backtest.warmup_bars,
        "metrics": (
            primary["test_metrics"]
            if (show_oos and primary["test_metrics"] is not None)
            else (primary["val_metrics"] or primary["train_metrics"])
        ),
    }
    exports_dir = run_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    for fmt in cfg.export_formats:
        content, ext = export_strategy(fmt, best_genome, export_meta)
        (exports_dir / f"{best_strategy_name}{ext}").write_text(content, encoding="utf-8")

    _save_json(
        run_dir / "report_payload.json",
        {
            "summary": summary,
            "best_genome": best_genome,
            "history": history,
            "pareto": pareto,
            "hall_of_fame": hof,
            "top_strategies": top_strategies,
            "equity_segments": primary["equity_segments"],
            "trades": primary["trades"],
            "monte_carlo": primary["monte_carlo"],
            "sensitivity": primary["sensitivity"],
            "config_html": config_html,
        },
    )
    return run_dir


def _quantile_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0, "min": 0.0, "max": 0.0}
    s = sorted(values)
    n = len(s)

    def _pct(q: float) -> float:
        if n == 1:
            return float(s[0])
        pos = q * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        return float(s[lo] + frac * (s[hi] - s[lo]))

    return {
        "mean": float(sum(s) / n),
        "median": _pct(0.50),
        "p25": _pct(0.25),
        "p75": _pct(0.75),
        "min": float(s[0]),
        "max": float(s[-1]),
    }


def aggregate_methodology_runs(run_dirs: list[Path]) -> dict[str, Any]:
    """Aggregate blind Rank-#1 OOS outcomes across multiple independent runs.

    Intentionally omits per-run / per-strategy identifiers so users can validate
    whether their selection methodology generalizes without cherry-picking.
    """
    rank1_sharpes: list[float] = []
    rank1_pfs: list[float] = []
    rank1_nets: list[float] = []
    rank1_dds: list[float] = []
    rank1_trades: list[float] = []
    sharpe_retentions: list[float] = []
    peer_sharpes: list[float] = []
    positive_runs = 0
    valid_runs = 0

    for rdir in run_dirs:
        sum_path = rdir / "summary.json"
        if not sum_path.exists():
            continue
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        te = summary.get("test_metrics") or {}
        if not te:
            continue
        valid_runs += 1
        net = float(te.get("net_profit", 0.0))
        sharpe = float(te.get("sharpe", 0.0))
        if net > 0.0:
            positive_runs += 1
        rank1_nets.append(net)
        rank1_sharpes.append(sharpe)
        rank1_pfs.append(float(te.get("profit_factor", 0.0)))
        rank1_dds.append(float(te.get("max_drawdown_pct", 0.0)))
        rank1_trades.append(float(te.get("total_trades", 0)))

        va = summary.get("val_metrics") or {}
        val_sharpe = float(va.get("sharpe", 0.0))
        if va and abs(val_sharpe) > 1e-6:
            sharpe_retentions.append(sharpe / val_sharpe)

        ss_path = rdir / "strategies_summary.json"
        if ss_path.exists():
            for row in json.loads(ss_path.read_text(encoding="utf-8")):
                if int(row.get("rank", 0)) > 1:
                    pte = row.get("test_metrics") or {}
                    if pte:
                        peer_sharpes.append(float(pte.get("sharpe", 0.0)))

    return {
        "runs_evaluated": valid_runs,
        "positive_oos_runs": positive_runs,
        "positive_oos_rate": (positive_runs / valid_runs) if valid_runs else 0.0,
        "oos_net_profit": _quantile_stats(rank1_nets),
        "oos_sharpe": _quantile_stats(rank1_sharpes),
        "oos_profit_factor": _quantile_stats(rank1_pfs),
        "oos_max_drawdown_pct": _quantile_stats(rank1_dds),
        "oos_total_trades": _quantile_stats(rank1_trades),
        "val_to_oos_sharpe_retention": _quantile_stats(sharpe_retentions) if sharpe_retentions else None,
        "lower_ranks_oos_sharpe": _quantile_stats(peer_sharpes) if peer_sharpes else None,
    }


def run_walk_forward_experiment(
    cfg: RunConfig,
    on_fold: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    cfg = cfg.resolve_seeds()
    run_dir = _make_run_dir(cfg)
    inst = cfg.resolve_instrument()
    wf_dict = {
        "n_splits": cfg.walk_forward.n_splits,
        "train_ratio": cfg.walk_forward.train_ratio,
        "in_sample_bars": cfg.walk_forward.in_sample_bars,
        "out_of_sample_bars": cfg.walk_forward.out_of_sample_bars,
        "anchored": cfg.walk_forward.anchored,
        "evolution": cfg.to_rust_evolution_dict(),
    }
    wf_start_idx = 0
    wf_end_idx = None
    if cfg.data.start_date or cfg.data.end_date:
        wf_start_idx, wf_end_idx, _ = resolve_csv_date_bounds(
            cfg.data.csv_path,
            cfg.data.start_date,
            cfg.data.end_date,
            min_bars=max(120, cfg.backtest.warmup_bars + 20),
        )
    wf_res = engine.run_walk_forward(
        cfg.data.csv_path,
        wf_dict,
        start_idx=wf_start_idx,
        end_idx=wf_end_idx,
        symbol=cfg.data.symbol,
        on_fold=on_fold,
    )
    _ensure_run_dir(run_dir, cfg)
    _save_json(run_dir / "walk_forward.json", wf_res)

    last_genome = wf_res["folds"][-1]["best_genome"] if wf_res["folds"] else {}
    _save_json(run_dir / "best_genome.json", last_genome)

    mc_res = None
    if cfg.monte_carlo.enabled and wf_res["combined_oos_trades"]:
        mc_res = engine.run_monte_carlo(
            wf_res["combined_oos_trades"],
            cfg.backtest.initial_capital,
            inst.model_dump(),
            cfg.monte_carlo.model_dump(),
        )
        _save_json(run_dir / "monte_carlo.json", mc_res)

    summary = {
        "experiment_name": f"{cfg.experiment_name}_walk_forward",
        "initial_capital": cfg.backtest.initial_capital,
        "evolution_seed": cfg.evolution.seed,
        "monte_carlo_seed": cfg.monte_carlo.seed,
        "instrument": inst.model_dump(),
        "wfe": wf_res["wfe"],
        "wf_oos_metrics": wf_res["combined_oos_metrics"],
        "walk_forward_result": {
            **wf_res,
            "anchored": bool(cfg.walk_forward.anchored),
            "n_splits": len(wf_res.get("folds") or []),
        },
    }
    _save_json(run_dir / "summary.json", summary)

    exports_dir = run_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    wf_strat_name = sanitize_strategy_identifier(run_dir.name)
    for fmt in cfg.export_formats:
        code, ext = export_strategy(
            fmt,
            last_genome,
            {
                "strategy_name": wf_strat_name,
                "metrics": wf_res["combined_oos_metrics"],
                "initial_capital": cfg.backtest.initial_capital,
                "contracts": cfg.backtest.contracts,
                "instrument": inst.model_dump(),
            },
        )
        (exports_dir / f"{wf_strat_name}.{ext}").write_text(code, encoding="utf-8")

    config_html = build_config_explanation_fragment(
        cfg,
        config_path=run_dir / "config.yaml",
        include_plotlyjs=False,
    )
    eq_segments = [("Walk-Forward OOS", wf_res["combined_oos_equity"], "#2ca02c")]
    payload = {
        "summary": summary,
        "best_genome": last_genome,
        "equity_segments": eq_segments,
        "trades": wf_res["combined_oos_trades"],
        "monte_carlo": mc_res,
        "include_plotlyjs": cfg.plotly_include_js,
        "config_html": config_html,
    }
    _save_json(run_dir / "report_payload.json", payload)

    html_str = build_html_report(
        summary=summary,
        best_genome=last_genome,
        equity_segments=eq_segments,
        trades=wf_res["combined_oos_trades"],
        monte_carlo=mc_res,
        include_plotlyjs=cfg.plotly_include_js,
        config_html=config_html,
    )
    _ensure_run_dir(run_dir, cfg)
    (run_dir / "report.html").write_text(html_str, encoding="utf-8")
    return run_dir
