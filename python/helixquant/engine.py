from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from helixquant import _engine


def list_indicators() -> list[dict[str, Any]]:
    return json.loads(_engine.list_indicators())


def inspect_csv(csv_path: str, symbol: str | None = None) -> dict[str, Any]:
    return json.loads(_engine.inspect_csv(str(csv_path), symbol))


def split_dataset_indices(
    csv_path: str,
    train_pct: float,
    val_pct: float = 0.0,
    symbol: str | None = None,
) -> dict[str, Any]:
    return json.loads(_engine.split_dataset_indices(str(csv_path), train_pct, val_pct, symbol))


def run_backtest(
    csv_path: str,
    genome: dict[str, Any],
    backtest_cfg: dict[str, Any],
    start_idx: int | None = None,
    end_idx: int | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    raw = _engine.run_backtest(
        str(csv_path),
        json.dumps(genome),
        json.dumps(backtest_cfg),
        start_idx,
        end_idx,
        symbol,
    )
    return json.loads(raw)


def run_evolution(
    csv_path: str,
    evolution_cfg: dict[str, Any],
    start_idx: int | None = None,
    end_idx: int | None = None,
    symbol: str | None = None,
    on_generation: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    cb = None
    if on_generation is not None:
        def _cb(payload: str) -> None:
            on_generation(json.loads(payload))
        cb = _cb

    raw = _engine.run_evolution(
        str(csv_path),
        json.dumps(evolution_cfg),
        start_idx,
        end_idx,
        symbol,
        cb,
    )
    return json.loads(raw)


def run_walk_forward(
    csv_path: str,
    wf_cfg: dict[str, Any],
    start_idx: int | None = None,
    end_idx: int | None = None,
    symbol: str | None = None,
    on_fold: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    cb = None
    if on_fold is not None:
        def _cb(payload: str) -> None:
            on_fold(json.loads(payload))
        cb = _cb

    raw = _engine.run_walk_forward(
        str(csv_path),
        json.dumps(wf_cfg),
        start_idx,
        end_idx,
        symbol,
        cb,
    )
    return json.loads(raw)


def run_monte_carlo(
    trades: list[dict[str, Any]],
    initial_capital: float,
    instrument: dict[str, Any],
    mc_cfg: dict[str, Any],
) -> dict[str, Any]:
    raw = _engine.run_monte_carlo(
        json.dumps(trades),
        float(initial_capital),
        json.dumps(instrument),
        json.dumps(mc_cfg),
    )
    return json.loads(raw)


def run_sensitivity(
    csv_path: str,
    genome: dict[str, Any],
    backtest_cfg: dict[str, Any],
    sens_cfg: dict[str, Any],
    start_idx: int | None = None,
    end_idx: int | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    raw = _engine.run_sensitivity(
        str(csv_path),
        json.dumps(genome),
        json.dumps(backtest_cfg),
        json.dumps(sens_cfg),
        start_idx,
        end_idx,
        symbol,
    )
    return json.loads(raw)


def run_benchmarks(
    csv_path: str,
    genome: dict[str, Any],
    backtest_cfg: dict[str, Any],
    bench_cfg: dict[str, Any],
    start_idx: int | None = None,
    end_idx: int | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    raw = _engine.run_benchmarks(
        str(csv_path),
        json.dumps(genome),
        json.dumps(backtest_cfg),
        json.dumps(bench_cfg),
        start_idx,
        end_idx,
        symbol,
    )
    return json.loads(raw)


def generate_synthetic_bank(
    csv_path: str,
    output_path: str,
    count: int,
    synth_cfg: dict[str, Any],
    seed_base: int = 42,
    symbol: str | None = None,
    export_csv_dir: str | None = None,
    on_curve: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    cb = (lambda payload: on_curve(json.loads(payload))) if on_curve is not None else None
    raw = _engine.generate_synthetic_bank(
        str(csv_path),
        str(output_path),
        int(count),
        json.dumps(synth_cfg),
        int(seed_base),
        symbol,
        str(export_csv_dir) if export_csv_dir is not None else None,
        cb,
    )
    return json.loads(raw)


def inspect_synthetic_bank(bank_path: str) -> dict[str, Any]:
    return json.loads(_engine.inspect_synthetic_bank(str(bank_path)))


def compare_synthetic_bank(
    bank_path: str,
    csv_path: str,
    curve_indices: list[int] | None = None,
    max_overview_points: int = 5000,
    zoom_bars: int = 300,
    symbol: str | None = None,
) -> dict[str, Any]:
    raw = _engine.compare_synthetic_bank(
        str(bank_path),
        str(csv_path),
        [int(i) for i in (curve_indices or [1, 2, 3])],
        int(max_overview_points),
        int(zoom_bars),
        symbol,
    )
    return json.loads(raw)


def evaluate_on_synthetic_bank(
    bank_path: str,
    genome: dict[str, Any],
    backtest_cfg: dict[str, Any],
    start_idx: int | None = None,
    end_idx: int | None = None,
) -> dict[str, Any]:
    raw = _engine.evaluate_on_synthetic_bank(
        str(bank_path),
        json.dumps(genome),
        json.dumps(backtest_cfg),
        start_idx,
        end_idx,
    )
    return json.loads(raw)


def evaluate_batch_on_synthetic_bank(
    bank_path: str,
    genomes: list[dict[str, Any]],
    backtest_cfg: dict[str, Any],
    start_idx: int | None = None,
    end_idx: int | None = None,
) -> list[dict[str, Any]]:
    raw = _engine.evaluate_batch_on_synthetic_bank(
        str(bank_path),
        json.dumps(genomes),
        json.dumps(backtest_cfg),
        start_idx,
        end_idx,
    )
    return json.loads(raw)
