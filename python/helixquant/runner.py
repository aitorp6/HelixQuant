from __future__ import annotations

import csv
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from helixquant import engine
from helixquant.config import RunConfig
from helixquant.exporters import export_strategy
from helixquant.reporting import build_html_report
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


def run_experiment(
    cfg: RunConfig,
    on_generation: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    cfg = cfg.resolve_seeds()
    run_dir = _make_run_dir(cfg)

    inst = cfg.resolve_instrument()
    splits = engine.split_dataset_indices(
        cfg.data.csv_path, cfg.data.train_pct, cfg.data.val_pct, cfg.data.symbol
    )
    train_s, train_e = splits["train"]
    val_range = splits.get("val")
    test_s, test_e = splits["test"]

    evo_dict = cfg.to_rust_evolution_dict()
    evo_res = engine.run_evolution(
        cfg.data.csv_path,
        evo_dict,
        start_idx=train_s,
        end_idx=train_e,
        symbol=cfg.data.symbol,
        on_generation=on_generation,
    )

    history = evo_res["history"]
    hof = evo_res["hall_of_fame"]
    pareto = evo_res["pareto_front"]
    _ensure_run_dir(run_dir, cfg)
    _save_json(run_dir / "hall_of_fame.json", hof)
    _save_json(run_dir / "pareto_front.json", pareto)

    if history:
        flat_rows = []
        for row in history:
            flat = {k: v for k, v in row.items() if k != "island_stats"}
            for ist in row.get("island_stats") or []:
                flat[f"island_{ist['name']}_fit"] = ist["best_fitness"]
            flat_rows.append(flat)
        with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)

    # Rank Hall of Fame candidates (by Validation Sharpe when val split exists, else Train fitness)
    bt_record_cfg = {
        "instrument": inst.model_dump(),
        "initial_capital": cfg.backtest.initial_capital,
        "contracts": cfg.backtest.contracts,
        "warmup_bars": cfg.backtest.warmup_bars,
        "record_trades": True,
        "record_equity": True,
    }

    scored_candidates: list[tuple[float, dict[str, Any], dict[str, Any] | None]] = []
    if val_range is not None and hof:
        vs, ve = val_range
        for cand in hof:
            v_res = engine.run_backtest(
                cfg.data.csv_path, cand["genome"], bt_record_cfg, vs, ve, cfg.data.symbol
            )
            val_score = v_res["metrics"]["sharpe"] if v_res["metrics"]["total_trades"] >= 5 else -999.0
            scored_candidates.append((val_score, cand, v_res))
        scored_candidates.sort(key=lambda item: (item[0], item[1].get("fitness", 0.0)), reverse=True)
    else:
        for cand in hof:
            scored_candidates.append((cand.get("fitness", 0.0), cand, None))

    top_count = min(cfg.top_n_strategies, len(scored_candidates))
    top_candidates = scored_candidates[:top_count]

    def _build_eq_segments(
        train_bt: dict[str, Any],
        val_bt: dict[str, Any] | None,
        test_bt: dict[str, Any],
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
        if test_bt["equity_curve"]:
            offset = last_eq - cfg.backtest.initial_capital
            rebased = [{**p, "equity": p["equity"] + offset} for p in test_bt["equity_curve"]]
            segs.append(("Test (OOS)", rebased, "#2ca02c"))
        return segs

    top_strategies: list[dict[str, Any]] = []
    strategies_summary: list[dict[str, Any]] = []

    for rank_idx, (_score, entry, val_bt) in enumerate(top_candidates, start=1):
        genome = entry["genome"]
        train_bt = engine.run_backtest(
            cfg.data.csv_path, genome, bt_record_cfg, train_s, train_e, cfg.data.symbol
        )
        test_bt = engine.run_backtest(
            cfg.data.csv_path, genome, bt_record_cfg, test_s, test_e, cfg.data.symbol
        )

        mc_trades = test_bt["trades"] if len(test_bt["trades"]) >= 10 else train_bt["trades"]
        mc_res = None
        if cfg.monte_carlo.enabled and mc_trades:
            mc_res = engine.run_monte_carlo(
                mc_trades,
                cfg.backtest.initial_capital,
                inst.model_dump(),
                cfg.monte_carlo.model_dump(),
            )

        sens_res = None
        if cfg.sensitivity.enabled:
            sens_res = engine.run_sensitivity(
                cfg.data.csv_path,
                genome,
                bt_record_cfg,
                cfg.sensitivity.model_dump(),
                test_s,
                test_e,
                cfg.data.symbol,
            )

        eq_segments = _build_eq_segments(train_bt, val_bt, test_bt)
        all_trades = train_bt["trades"] + (val_bt["trades"] if val_bt else []) + test_bt["trades"]
        dir_stats = compute_direction_stats(all_trades, initial_capital=cfg.backtest.initial_capital)

        strat_dir = run_dir / "strategies" / f"rank_{rank_idx:02d}"
        strat_exports = strat_dir / "exports"
        strat_exports.mkdir(parents=True, exist_ok=True)
        _save_json(strat_dir / "genome.json", genome)
        _save_json(
            strat_dir / "metrics.json",
            {
                "rank": rank_idx,
                "island_name": entry.get("island_name"),
                "fitness": entry.get("fitness", 0.0),
                "train_metrics": train_bt["metrics"],
                "val_metrics": val_bt["metrics"] if val_bt else None,
                "test_metrics": test_bt["metrics"],
                "direction_stats": dir_stats,
            },
        )
        if mc_res is not None:
            _save_json(strat_dir / "monte_carlo.json", mc_res)
        if sens_res is not None:
            _save_json(strat_dir / "sensitivity.json", sens_res)

        rank_export_meta = {
            "strategy_name": f"GT_{cfg.experiment_name}_R{rank_idx:02d}",
            "instrument": inst.model_dump(),
            "contracts": cfg.backtest.contracts,
            "initial_capital": cfg.backtest.initial_capital,
            "warmup_bars": cfg.backtest.warmup_bars,
            "metrics": test_bt["metrics"],
        }
        for fmt in cfg.export_formats:
            content, ext = export_strategy(fmt, genome, rank_export_meta)
            (strat_exports / f"strategy_rank_{rank_idx:02d}{ext}").write_text(
                content, encoding="utf-8"
            )

        top_strategies.append(
            {
                "rank": rank_idx,
                "island_name": entry.get("island_name"),
                "fitness": entry.get("fitness", 0.0),
                "genome": genome,
                "train_metrics": train_bt["metrics"],
                "val_metrics": val_bt["metrics"] if val_bt else None,
                "test_metrics": test_bt["metrics"],
                "direction_stats": dir_stats,
                "equity_segments": eq_segments,
                "trades": all_trades,
                "monte_carlo": mc_res,
                "sensitivity": sens_res,
            }
        )
        strategies_summary.append(
            {
                "rank": rank_idx,
                "island_name": entry.get("island_name"),
                "fitness": entry.get("fitness", 0.0),
                "train_metrics": train_bt["metrics"],
                "val_metrics": val_bt["metrics"] if val_bt else None,
                "test_metrics": test_bt["metrics"],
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
        "total_evaluations": evo_res["total_evaluations"],
        "top_n_strategies": len(top_strategies),
        "best_island": primary.get("island_name"),
        "train_metrics": primary["train_metrics"],
        "val_metrics": primary["val_metrics"],
        "test_metrics": primary["test_metrics"],
    }
    _save_json(run_dir / "summary.json", summary)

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
    )
    _ensure_run_dir(run_dir, cfg)
    (run_dir / "report.html").write_text(html_str, encoding="utf-8")

    # Export Rank #1 strategy in root exports/
    export_meta = {
        "strategy_name": f"GT_{cfg.experiment_name}",
        "instrument": inst.model_dump(),
        "contracts": cfg.backtest.contracts,
        "initial_capital": cfg.backtest.initial_capital,
        "warmup_bars": cfg.backtest.warmup_bars,
        "metrics": primary["test_metrics"],
    }
    exports_dir = run_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    for fmt in cfg.export_formats:
        content, ext = export_strategy(fmt, best_genome, export_meta)
        (exports_dir / f"best_strategy{ext}").write_text(content, encoding="utf-8")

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
        },
    )
    return run_dir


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
    wf_res = engine.run_walk_forward(
        cfg.data.csv_path, wf_dict, symbol=cfg.data.symbol, on_fold=on_fold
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
        "evolution_seed": cfg.evolution.seed,
        "monte_carlo_seed": cfg.monte_carlo.seed,
        "instrument": inst.model_dump(),
        "wfe": wf_res["wfe"],
        "wf_oos_metrics": wf_res["combined_oos_metrics"],
    }
    _save_json(run_dir / "summary.json", summary)

    eq_segments = [("Walk-Forward OOS", wf_res["combined_oos_equity"], "#2ca02c")]
    html_str = build_html_report(
        summary=summary,
        best_genome=last_genome,
        equity_segments=eq_segments,
        trades=wf_res["combined_oos_trades"],
        monte_carlo=mc_res,
        include_plotlyjs=cfg.plotly_include_js,
    )
    _ensure_run_dir(run_dir, cfg)
    (run_dir / "report.html").write_text(html_str, encoding="utf-8")
    return run_dir
