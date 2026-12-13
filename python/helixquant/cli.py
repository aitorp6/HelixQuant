from __future__ import annotations

import json
import time
from pathlib import Path

from pydantic import ValidationError
import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table

from helixquant import engine
from helixquant.config import (
    RunConfig,
    load_instrument_presets,
    load_run_config,
    parse_seed_value,
    validate_run_config_environment,
)
from helixquant.exporters import (
    derive_strategy_name_from_path,
    export_strategy,
    list_exporters,
    sanitize_strategy_identifier,
)
from helixquant.reporting import build_html_report, build_synthetic_comparison_html
from helixquant.runner import (
    aggregate_methodology_runs,
    run_experiment,
    run_walk_forward_experiment,
)

app = typer.Typer(
    help=(
        "HelixQuant: Genetic Strategy Generator (Rust + Python).\n\n"
        "Quick examples:\n"
        "  helixquant validate configs/mnq_60m_quick.yaml\n"
        "  helixquant run configs/mnq_60m_quick.yaml --seed random\n"
        "  helixquant runs --sort sharpe\n"
        "  helixquant show runs/<run_dir> --rank 1"
    ),
    no_args_is_help=True,
)
console = Console()


def _format_minutes_hhmm(minutes: int | None) -> str:
    if minutes is None:
        return "null"
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _load_and_validate_or_exit(config: Path, *, check_csv: bool = True) -> tuple[RunConfig, dict]:
    try:
        cfg = load_run_config(config)
        meta = validate_run_config_environment(cfg, check_csv=check_csv)
        return cfg, meta
    except ValidationError as exc:
        lines = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
            lines.append(f"• [bold]{loc}[/bold]: {err.get('msg')}")
        console.print(
            Panel(
                "\n".join(lines),
                title=f"[red]Validation error in {config}[/red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1) from None
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        console.print(
            Panel(
                str(exc),
                title=f"[red]Configuration error ({config})[/red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1) from None


def _apply_seed_override(cfg: RunConfig, seed: str | None) -> RunConfig:
    if seed is not None:
        try:
            parsed = parse_seed_value(seed)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--seed") from exc
        cfg = cfg.model_copy(
            update={"evolution": cfg.evolution.model_copy(update={"seed": parsed})}
        )
    return cfg.resolve_seeds()


@app.command()
def indicators() -> None:
    """List registered indicators available in the Rust engine."""
    inds = engine.list_indicators()
    table = Table(title=f"Registered Indicators ({len(inds)})")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Domain", style="magenta")
    table.add_column("Parameters")
    table.add_column("Warmup")
    for ind in inds:
        table.add_row(
            ind["name"],
            ind["domain"],
            ", ".join(ind["param_names"]) or "-",
            str(ind["min_warmup_hint"]),
        )
    console.print(table)


@app.command()
def inspect(
    csv_path: Path = typer.Argument(..., help="Path to OHLCV CSV file"),
    symbol: str | None = typer.Option(None, help="Override inferred symbol"),
) -> None:
    """Inspect a price CSV file using the Rust parser."""
    info = engine.inspect_csv(str(csv_path), symbol)
    console.print_json(data=info)


@app.command()
def validate(
    config: Path = typer.Argument(..., help="Path to YAML configuration file"),
    skip_csv: bool = typer.Option(
        False,
        "--skip-csv",
        help="Skip full CSV reading/parsing (validate schema and indicators only).",
    ),
) -> None:
    """Validate YAML keys, ranges, indicators, islands, and dataset upfront."""
    cfg, meta = _load_and_validate_or_exit(config, check_csv=not skip_csv)
    csv_info = meta.get("csv_info")
    bars_str = f"{csv_info['rows']:,} bars" if csv_info else "skipped (--skip-csv)"
    session_str = (
        f"{_format_minutes_hhmm(cfg.grammar.entry_start_min)}–"
        f"{_format_minutes_hhmm(cfg.grammar.entry_end_min)} "
        f"(flat: {_format_minutes_hhmm(cfg.grammar.eod_flat_min)})"
    )
    console.print(
        Panel(
            f"[green]Configuration valid[/green]\n"
            f"Experiment: [bold]{cfg.experiment_name}[/bold] | Instrument: [cyan]{meta['instrument']}[/cyan]\n"
            f"Dataset: {cfg.data.csv_path} ({bars_str})\n"
            f"Direction: {cfg.grammar.direction} | Session: {session_str} | Islands: {meta['islands']}",
            title="Validation OK",
            border_style="green",
        )
    )


@app.command()
def explain(
    config: Path = typer.Argument(..., help="Path to YAML configuration file"),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output HTML path (defaults to <config_stem>_explained.html alongside config).",
    ),
    skip_csv: bool = typer.Option(
        False,
        "--skip-csv",
        help="Skip CSV inspection (generate HTML from YAML schema only).",
    ),
) -> None:
    """Generate a visual, self-contained HTML explainer for a YAML configuration."""
    from helixquant.reporting.config_explainer import build_config_explanation_html

    cfg, meta = _load_and_validate_or_exit(config, check_csv=not skip_csv)
    out_path = output or config.with_name(f"{config.stem}_explained.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_str = build_config_explanation_html(
        cfg,
        config_path=config,
        csv_info=meta.get("csv_info"),
    )
    out_path.write_text(html_str, encoding="utf-8")
    console.print(f"[green]Config explanation generated:[/green] {out_path}")


@app.command()
def runs(
    runs_dir: Path = typer.Option(Path("runs"), "--dir", "-d", help="Base experiments directory"),
    limit: int = typer.Option(20, "--limit", "-n", help="Maximum experiments to display"),
    sort: str = typer.Option(
        "date",
        "--sort",
        "-s",
        help="Sort by: date, sharpe, net_profit, calmar, pf",
    ),
) -> None:
    """List saved experiments and their headline OOS metrics."""
    if not runs_dir.exists():
        console.print(f"[yellow]Directory {runs_dir} does not exist.[/yellow]")
        return

    rows: list[dict] = []
    for entry in runs_dir.iterdir():
        summary_file = entry / "summary.json"
        if not entry.is_dir() or not summary_file.is_file():
            continue
        try:
            s = json.loads(summary_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        oos = s.get("test_metrics") or s.get("wf_oos_metrics") or {}
        rows.append(
            {
                "folder": entry.name,
                "name": s.get("experiment_name", entry.name),
                "instrument": (s.get("instrument") or {}).get("symbol", "-"),
                "top_n": s.get("top_n_strategies", 1),
                "net_profit": float(oos.get("net_profit", 0.0)),
                "sharpe": float(oos.get("sharpe", 0.0)),
                "calmar": float(oos.get("calmar", 0.0)),
                "pf": float(oos.get("profit_factor", 0.0)),
                "dd": float(oos.get("max_drawdown_pct", 0.0)),
                "trades": int(oos.get("total_trades", 0)),
                "seed": s.get("evolution_seed", "-"),
            }
        )

    if not rows:
        console.print(f"[yellow]No completed experiments found in {runs_dir}.[/yellow]")
        return

    sort_key = sort.strip().lower()
    key_map = {
        "date": lambda r: r["folder"],
        "sharpe": lambda r: r["sharpe"],
        "net_profit": lambda r: r["net_profit"],
        "calmar": lambda r: r["calmar"],
        "pf": lambda r: r["pf"],
    }
    if sort_key not in key_map:
        raise typer.BadParameter(
            f"Invalid value '{sort}'. Use: {', '.join(key_map)}",
            param_hint="--sort",
        )
    rows.sort(key=key_map[sort_key], reverse=True)
    rows = rows[: max(1, limit)]

    table = Table(title=f"Experiments in {runs_dir} (sort: {sort_key})")
    table.add_column("Folder", style="cyan", no_wrap=True)
    table.add_column("Inst.", style="magenta")
    table.add_column("Top", justify="right")
    table.add_column("OOS Net ($)", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("PF", justify="right")
    table.add_column("MaxDD %", justify="right")
    table.add_column("Trades", justify="right")
    table.add_column("Seed", justify="right")

    for r in rows:
        net_color = "green" if r["net_profit"] >= 0 else "red"
        table.add_row(
            r["folder"],
            str(r["instrument"]),
            str(r["top_n"]),
            f"[{net_color}]${r['net_profit']:,.0f}[/{net_color}]",
            f"{r['sharpe']:.2f}",
            f"{r['pf']:.2f}",
            f"{r['dd']:.1f}%",
            str(r["trades"]),
            str(r["seed"]),
        )
    console.print(table)


@app.command()
def show(
    run_dir: Path = typer.Argument(..., help="Experiment directory (e.g. runs/20261128_...)"),
    rank: int = typer.Option(1, "--rank", "-r", min=1, help="Strategy rank to display (1..N)"),
) -> None:
    """Show metrics, seeds, and human-readable rules of a saved strategy."""
    summary_file = run_dir / "summary.json"
    if not summary_file.is_file():
        console.print(f"[red]summary.json not found in {run_dir}[/red]")
        raise typer.Exit(code=1)

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    rank_dir = run_dir / "strategies" / f"rank_{rank:02d}"
    if rank_dir.is_dir() and (rank_dir / "genome.json").is_file():
        genome = json.loads((rank_dir / "genome.json").read_text(encoding="utf-8"))
        metrics_bundle = json.loads((rank_dir / "metrics.json").read_text(encoding="utf-8"))
    elif rank == 1 and (run_dir / "best_genome.json").is_file():
        genome = json.loads((run_dir / "best_genome.json").read_text(encoding="utf-8"))
        metrics_bundle = {
            "train_metrics": summary.get("train_metrics"),
            "val_metrics": summary.get("val_metrics"),
            "test_metrics": summary.get("test_metrics") or summary.get("wf_oos_metrics"),
        }
    else:
        console.print(f"[red]Strategy Rank #{rank} not found in {run_dir}[/red]")
        raise typer.Exit(code=1)

    table = Table(title=f"{summary.get('experiment_name', run_dir.name)} — Rank #{rank}")
    table.add_column("Split", style="cyan")
    table.add_column("Net ($)", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("Calmar", justify="right")
    table.add_column("PF", justify="right")
    table.add_column("MaxDD %", justify="right")
    table.add_column("Trades", justify="right")

    for label, key in [("Train (IS)", "train_metrics"), ("Validation", "val_metrics"), ("Test (OOS)", "test_metrics")]:
        m = metrics_bundle.get(key)
        if not m:
            continue
        table.add_row(
            label,
            f"${m.get('net_profit', 0.0):,.0f}",
            f"{m.get('sharpe', 0.0):.2f}",
            f"{m.get('calmar', 0.0):.2f}",
            f"{m.get('profit_factor', 0.0):.2f}",
            f"{m.get('max_drawdown_pct', 0.0):.1f}%",
            str(m.get("total_trades", 0)),
        )
    console.print(table)
    console.print(
        f"[cyan]Seeds:[/cyan] evolution={summary.get('evolution_seed', '-')} | "
        f"monte_carlo={summary.get('monte_carlo_seed', '-')}"
    )

    readable, _ = export_strategy(
        "readable",
        genome,
        {"strategy_name": f"{summary.get('experiment_name', 'Strategy')}_Rank_{rank}"},
    )
    console.print(Panel(readable, title=f"Rules Rank #{rank}", border_style="blue"))


def _fmt_hhmm(minutes: int) -> str:
    h, m = divmod(int(minutes), 60)
    return f"{h:02d}:{m:02d}"


def _print_run_summary_banner(cfg: RunConfig, mode_label: str) -> None:
    evo = cfg.evolution
    gram = cfg.grammar
    fit = cfg.in_sample.fitness

    inst_label = (
        cfg.instrument
        if isinstance(cfg.instrument, str)
        else getattr(cfg.instrument, "symbol", "CUSTOM")
    )
    gen0_mult = evo.initial_population_multiplier
    gen0_size = round(evo.population_size * gen0_mult)
    pop_str = (
        f"{evo.population_size} (Gen-0: {gen0_size}, {gen0_mult:g}x)"
        if gen0_mult > 1.0
        else f"{evo.population_size}"
    )

    fb_str = (
        f"every {evo.fresh_blood_interval}g ({evo.fresh_blood_ratio:.0%})"
        if evo.fresh_blood_interval > 0
        else "off"
    )
    stag_str = (
        f"{evo.stagnation_generations}g ({evo.stagnation_replace_ratio:.0%})"
        if evo.stagnation_generations > 0
        else "off"
    )

    if cfg.islands.enabled and cfg.islands.islands:
        n_isl = len(cfg.islands.islands)
        default_isl_pop = max(8, evo.population_size // max(1, n_isl))
        isl_parts = []
        for isl in cfg.islands.islands:
            ipop = max(4, isl.population_size if isl.population_size is not None else default_isl_pop)
            imult = (
                isl.initial_population_multiplier
                if isl.initial_population_multiplier is not None
                else gen0_mult
            )
            if imult > 1.0:
                isl_parts.append(f"{isl.name}(pop={ipop}, gen0={round(ipop * imult)})")
            else:
                isl_parts.append(f"{isl.name}(pop={ipop})")
        islands_str = (
            f"{n_isl} ({cfg.islands.topology}, {cfg.islands.migration_mode}, "
            f"{cfg.islands.migration_count} every {cfg.islands.migration_interval}g): "
            + ", ".join(isl_parts)
        )
    else:
        islands_str = "disabled (single population)"

    if fit.mode == "scalar":
        fit_detail = ", ".join(f"{w.metric}:{w.weight:g}" for w in fit.scalar_weights)
    else:
        fit_detail = ", ".join(f"{o.metric}({o.direction[:3]})" for o in fit.nsga2_objectives)

    eod_str = _fmt_hhmm(gram.eod_flat_min) if gram.eod_flat_min is not None else "none"
    if gram.entry_windows:
        win_str = ", ".join(f"{_fmt_hhmm(s)}-{_fmt_hhmm(e)}" for s, e in gram.entry_windows)
    else:
        win_str = f"{_fmt_hhmm(gram.entry_start_min)}-{_fmt_hhmm(gram.entry_end_min)}"
    max_bars_str = f" | max_bars={gram.max_bars_range}" if gram.max_bars_range else ""
    session_str = f"{win_str} (eod_flat={eod_str}{max_bars_str})"

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan", no_wrap=True)
    grid.add_column()
    grid.add_row(
        "Experiment:",
        f"[bold]{cfg.experiment_name}[/bold] ({mode_label}) | {inst_label} x{cfg.backtest.contracts} (${cfg.backtest.initial_capital:,.0f})",
    )
    synth_bank_str = f" | synth={Path(cfg.data.synthetic_bank_path).name}" if cfg.data.synthetic_bank_path else ""
    range_str = (
        f" | [{cfg.data.start_date or '..'} .. {cfg.data.end_date or '..'}]"
        if (cfg.data.start_date or cfg.data.end_date)
        else ""
    )
    grid.add_row("Data:", f"{cfg.data.csv_path}{range_str}{synth_bank_str}")
    is_flt = cfg.in_sample.filters
    val_cfg = cfg.validation
    val_label = (
        f"{val_cfg.pct:.0%} (filters={'on' if val_cfg.filters.enabled else 'off'})"
        if val_cfg.enabled
        else "disabled"
    )
    test_label = (
        "visible"
        if (cfg.test.enabled and cfg.test.show_in_report)
        else ("lockbox" if cfg.test.enabled else "disabled")
    )
    grid.add_row("Splits:", f"IS={cfg.in_sample.pct:.0%} | Val={val_label} | Test={test_label}")
    grid.add_row("Grammar:", f"{gram.direction} | depth={gram.max_depth} | nodes={gram.max_nodes} | shift={gram.max_shift}")
    grid.add_row("Session:", session_str)
    grid.add_row("Evolution:", f"{evo.generations} generations | pop={pop_str} | elites={evo.elite_count} | HoF={evo.hall_of_fame_size}")
    grid.add_row("Operators:", f"cx={evo.crossover_prob:.2f} | mut={evo.mutation_prob:.2f} | tourn={evo.tournament_size} | fresh_blood={fb_str} | stagnation={stag_str}")
    grid.add_row("Islands:", islands_str)
    grid.add_row(
        "Fitness:",
        f"{fit.mode} [{fit_detail}] | min_trades={is_flt.min_trades} | max_dd={is_flt.max_drawdown_pct:g}%",
    )
    retry_cap = str(cfg.max_seed_retries) if cfg.max_seed_retries is not None else "∞"
    retry_str = f"on (max {retry_cap})" if cfg.retry_until_top_n else "off"
    wf_str = f"on ({cfg.walk_forward.n_splits}f)" if cfg.walk_forward.enabled else "off"
    cv_str = f"on ({len(cfg.cross_validation.targets)})" if cfg.cross_validation.enabled else "off"
    mc_str = f"{cfg.monte_carlo.simulations}" if cfg.monte_carlo.enabled else "off"
    grid.add_row(
        "Validation:",
        f"Top-{cfg.top_n_strategies} | retry={retry_str} | WF={wf_str} | Cross={cv_str} | MC={mc_str}",
    )
    if mode_label == "Walk-Forward":
        wf = cfg.walk_forward
        wf_type = "anchored" if wf.anchored else "rolling"
        grid.add_row("Walk-Forward:", f"{wf.n_splits} splits | {wf_type} | train_ratio={wf.train_ratio:.0%}")
    grid.add_row("Seeds:", f"evolution={evo.seed} | monte_carlo={cfg.monte_carlo.seed}")

    console.print(Panel(grid, title=f"[bold]HelixQuant — {mode_label}[/bold]", border_style="cyan", expand=False))


_LIVE_METRIC_LABELS: dict[str, str] = {
    "fitness": "Fit",
    "avg_fitness": "AvgFit",
    "median_fitness": "MedFit",
    "avg_nodes": "Nodes",
    "pareto_front_size": "Pareto",
    "fresh_blood": "FB",
    "trades": "Trades",
    "trade_count": "Trades",
    "total_trades": "Trades",
    "net_profit": "Net",
    "sharpe": "Sharpe",
    "sortino": "Sortino",
    "calmar": "Calmar",
    "profit_factor": "PF",
    "sqn": "SQN",
    "equity_r2": "R2",
    "max_drawdown_pct": "DD",
    "max_drawdown_usd": "DD$",
    "win_rate": "WR",
    "expectancy": "Exp",
    "ulcer_index": "Ulcer",
    "martin_ratio": "Martin",
    "lake_ratio": "Lake",
    "recovery_factor": "Rec",
    "k_ratio": "K",
    "omega_ratio": "Omega",
    "tail_ratio": "Tail",
    "max_dd_duration_days": "DDDays",
    "monthly_win_rate": "MoWR",
    "directional_balance": "DirBal",
    "payoff_ratio": "Payoff",
    "trades_per_year": "Tr/Yr",
    "net_profit_ex_top3": "NetEx3",
    "outlier_dependency_pct": "Outlier",
}


def _format_live_generation_description(
    stats: dict, total_gens: int, live_metrics: list[str]
) -> str:
    gen = int(stats.get("generation", 0)) + 1
    bm = stats.get("best_metrics") or {}
    parts = [f"Gen {gen}/{total_gens}"]
    for key in live_metrics:
        label = _LIVE_METRIC_LABELS.get(key, key)
        if key == "fitness":
            parts.append(f"{label}={float(stats.get('best_fitness', 0.0)):.3f}")
        elif key in ("avg_fitness", "median_fitness"):
            parts.append(f"{label}={float(stats.get(key, 0.0)):.3f}")
        elif key == "avg_nodes":
            parts.append(f"{label}={float(stats.get('avg_nodes', 0.0)):.1f}")
        elif key == "pareto_front_size":
            parts.append(f"{label}={int(stats.get('pareto_front_size', 0))}")
        elif key == "fresh_blood":
            parts.append(f"{label}={int(stats.get('fresh_blood_injected', 0))}")
        elif key in ("trades", "trade_count", "total_trades"):
            val = bm.get("total_trades", stats.get("best_trades", 0))
            parts.append(f"{label}={int(val)}")
        elif key in ("net_profit", "net_profit_ex_top3", "max_drawdown_usd"):
            fallback = stats.get("best_net_profit", 0.0) if key == "net_profit" else 0.0
            parts.append(f"{label}=${float(bm.get(key, fallback)):,.0f}")
        elif key in ("max_drawdown_pct", "outlier_dependency_pct"):
            fallback = stats.get("best_max_dd_pct", 0.0) if key == "max_drawdown_pct" else 0.0
            parts.append(f"{label}={float(bm.get(key, fallback)):.1f}%")
        elif key in ("win_rate", "monthly_win_rate"):
            parts.append(f"{label}={float(bm.get(key, 0.0)) * 100.0:.1f}%")
        elif key == "max_dd_duration_days":
            parts.append(f"{label}={int(bm.get(key, 0))}d")
        elif key == "trades_per_year":
            parts.append(f"{label}={float(bm.get(key, 0.0)):.0f}")
        elif key == "sharpe":
            parts.append(f"{label}={float(bm.get('sharpe', stats.get('best_sharpe', 0.0))):.2f}")
        else:
            parts.append(f"{label}={float(bm.get(key, 0.0)):.2f}")
    return " | ".join(parts)


@app.command()
def run(
    config: Path = typer.Argument(..., help="Path to YAML configuration file"),
    seed: str | None = typer.Option(
        None,
        "--seed",
        help="Override evolution.seed (integer or 'random').",
    ),
) -> None:
    """Run genetic evolution + OOS/Monte Carlo/Sensitivity validation + HTML report."""
    raw_cfg, _ = _load_and_validate_or_exit(config)
    cfg = _apply_seed_override(raw_cfg, seed)
    _print_run_summary_banner(cfg, "Evolution")
    t0 = time.perf_counter()
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        cap_str = str(cfg.max_seed_retries) if cfg.max_seed_retries is not None else "∞"
        seed_task_id = (
            progress.add_task(
                f"[cyan]Seed 1/{cap_str}[/cyan] | Passing: 0/{cfg.top_n_strategies} | Seed: {cfg.evolution.seed}",
                total=cfg.top_n_strategies,
                completed=0,
            )
            if cfg.retry_until_top_n
            else None
        )
        task_id = progress.add_task(f"Evolving {cfg.experiment_name}...", total=cfg.evolution.generations)

        def _on_gen(stats: dict) -> None:
            progress.update(
                task_id,
                completed=stats["generation"] + 1,
                description=_format_live_generation_description(
                    stats, cfg.evolution.generations, cfg.evolution.live_metrics
                ),
            )

        def _on_retry(
            attempt: int,
            max_retries: int | None,
            found: int,
            target: int,
            new_seed: int,
        ) -> None:
            cap_lbl = str(max_retries) if max_retries is not None else "∞"
            if seed_task_id is not None:
                progress.update(
                    seed_task_id,
                    completed=found,
                    total=target,
                    description=f"[yellow]Retry {attempt}/{cap_lbl}[/yellow] | Passing: {found}/{target} | Seed: {new_seed}",
                )
            progress.reset(task_id, total=cfg.evolution.generations)

        run_dir = run_experiment(cfg, on_generation=_on_gen, on_retry=_on_retry)

    elapsed_s = time.perf_counter() - t0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    strat_sum_path = run_dir / "strategies_summary.json"
    strat_rows = (
        json.loads(strat_sum_path.read_text(encoding="utf-8"))
        if strat_sum_path.exists()
        else []
    )
    console.print(f"[green]Experiment completed:[/green] {run_dir} ({elapsed_s:.2f}s)")
    console.print(f"HTML Report: {run_dir / 'report.html'}")
    seeds_tried = summary.get("seeds_tried") or []
    total_evals = int(summary.get("total_evaluations", 0))
    evals_per_sec = total_evals / elapsed_s if elapsed_s > 0 else 0.0
    console.print(
        f"[cyan]Evaluations:[/cyan] {total_evals:,} ({evals_per_sec:,.0f} evals/s) | "
        f"[cyan]Seeds used:[/cyan] {len(seeds_tried) or 1}"
    )
    if summary.get("synthetic_fallback_used"):
        console.print(
            f"[yellow]Warning: 0 candidates passed all strict synthetic filters across "
            f"{len(seeds_tried) or 1} seed(s); showing best fallback candidate.[/yellow]"
        )

    if strat_rows:
        has_synth = any(r.get("synthetic_summary") for r in strat_rows)
        res_table = Table(title=f"Top {len(strat_rows)} Strategies (In-Sample Summary)")
        res_table.add_column("#", justify="right")
        res_table.add_column("Island")
        res_table.add_column("Fit", justify="right")
        res_table.add_column("Net", justify="right")
        res_table.add_column("Sharpe", justify="right")
        res_table.add_column("PF", justify="right")
        res_table.add_column("R2", justify="right")
        res_table.add_column("WR%", justify="right")
        res_table.add_column("DD%", justify="right")
        res_table.add_column("Trades", justify="right")
        res_table.add_column("Nodes", justify="right")
        if has_synth:
            res_table.add_column("Synth Mean", justify="right")
            res_table.add_column("Synth Z", justify="right")
            res_table.add_column("Synth %+", justify="right")
        for r in strat_rows:
            tr = r.get("train_metrics") or {}
            nc = r.get("node_count")
            row_vals = [
                f"#{r.get('rank', '')}",
                str(r.get("island_name") or "-"),
                f"{float(r.get('fitness', 0.0)):.3f}",
                f"${float(tr.get('net_profit', 0.0)):,.0f}",
                f"{float(tr.get('sharpe', 0.0)):.2f}",
                f"{float(tr.get('profit_factor', 0.0)):.2f}",
                f"{float(tr.get('equity_r2', 0.0)):.2f}",
                f"{float(tr.get('win_rate', 0.0)) * 100.0:.1f}%",
                f"{float(tr.get('max_drawdown_pct', 0.0)):.1f}%",
                f"{int(tr.get('total_trades', 0))} ({int(tr.get('long_trades', 0))}L/{int(tr.get('short_trades', 0))}S)",
                str(int(nc)) if nc is not None else "-",
            ]
            if has_synth:
                ss = r.get("synthetic_summary") or {}
                if ss:
                    prof_pct = float(ss.get("profitable_pct", float(ss.get("pct_positive", 0.0)) * 100.0))
                    row_vals.extend(
                        [
                            f"{float(ss.get('mean', 0.0)):.2f}",
                            f"{float(ss.get('zscore', 0.0)):+.2f}",
                            f"{prof_pct:.0f}%",
                        ]
                    )
                else:
                    row_vals.extend(["-", "-", "-"])
            res_table.add_row(*row_vals)
        console.print(res_table)

    if cfg.test.enabled and cfg.test.show_in_report:
        console.print_json(data={"test_metrics": summary.get("test_metrics")})
    elif cfg.test.enabled:
        console.print(
            f"[dim]OOS Lockbox active: Test metrics are hidden to prevent selection bias. "
            f"Run `helixquant report {run_dir} --reveal-oos` after finalizing selection.[/dim]"
        )
    else:
        console.print("[dim]Test (OOS) disabled: Test split was not evaluated.[/dim]")


@app.command("walk-forward")
def walk_forward(
    config: Path = typer.Argument(..., help="Path to YAML configuration file"),
    seed: str | None = typer.Option(
        None,
        "--seed",
        help="Override evolution.seed (integer or 'random').",
    ),
) -> None:
    """Run full Walk-Forward validation."""
    raw_cfg, _ = _load_and_validate_or_exit(config)
    cfg = _apply_seed_override(raw_cfg, seed)
    _print_run_summary_banner(cfg, "Walk-Forward")
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Walk-Forward {cfg.experiment_name}...", total=cfg.walk_forward.n_splits)

        def _on_fold(fold: dict) -> None:
            progress.update(
                task_id,
                completed=fold["fold"] + 1,
                description=f"Fold {fold['fold']+1}/{cfg.walk_forward.n_splits} | OOS Net=${fold['oos_metrics']['net_profit']:.0f}",
            )

        run_dir = run_walk_forward_experiment(cfg, on_fold=_on_fold)

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    console.print(f"[green]Walk-Forward completed:[/green] {run_dir}")
    console.print(f"WFE: {summary.get('wfe', 0):.3f} | Report: {run_dir / 'report.html'}")


@app.command()
def backtest(
    genome_path: Path = typer.Argument(..., help="Path to genome JSON or exported strategy JSON"),
    csv_path: Path = typer.Option(..., "--csv", help="Path to OHLCV CSV file"),
    instrument: str = typer.Option("MES", "--instrument", help="Instrument preset"),
    contracts: int = typer.Option(1, "--contracts"),
    capital: float = typer.Option(25000.0, "--capital"),
) -> None:
    """Run a standalone backtest for a saved strategy."""
    raw = json.loads(genome_path.read_text(encoding="utf-8"))
    genome = raw["genome"] if "genome" in raw else raw
    inst = load_instrument_presets()[instrument.upper()]
    cfg = {
        "instrument": inst.model_dump(),
        "initial_capital": capital,
        "contracts": contracts,
        "warmup_bars": 60,
        "record_trades": True,
        "record_equity": False,
    }
    res = engine.run_backtest(str(csv_path), genome, cfg)
    console.print_json(data=res["metrics"])


@app.command("cross-validate")
def cross_validate(
    genome_path: Path = typer.Argument(..., help="Path to genome JSON or exported strategy JSON"),
    target: list[str] = typer.Option(
        ...,
        "--target",
        "-t",
        help="Target as INSTRUMENT:CSV_PATH or LABEL=INSTRUMENT:CSV_PATH (repeatable).",
    ),
    baseline_csv: Path | None = typer.Option(
        None, "--csv", help="Optional baseline OHLCV CSV path."
    ),
    instrument: str = typer.Option(
        "MNQ", "--instrument", help="Baseline instrument preset."
    ),
    contracts: int = typer.Option(1, "--contracts"),
    capital: float = typer.Option(25000.0, "--capital"),
    warmup_bars: int = typer.Option(60, "--warmup-bars"),
    align_dates: bool = typer.Option(
        True, "--align-dates/--no-align-dates", help="Align target timestamps to baseline CSV range."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Optional HTML output path."
    ),
    json_out: Path | None = typer.Option(
        None, "--json-out", help="Optional JSON output path."
    ),
) -> None:
    """Re-evaluate a saved strategy across correlated markets or timeframes."""
    from helixquant.reporting.html_builder import build_cross_validation_html
    from helixquant.runner import evaluate_cross_validation

    raw = json.loads(genome_path.read_text(encoding="utf-8"))
    genome = raw["genome"] if "genome" in raw else raw
    presets = load_instrument_presets()

    parsed_targets: list[dict] = []
    for item in target:
        label = None
        rest = item
        if "=" in item:
            label, rest = item.split("=", 1)
        if ":" not in rest:
            console.print(f"[red]Invalid --target {item!r}; expected INST:CSV_PATH or LABEL=INST:CSV_PATH[/red]")
            raise typer.Exit(code=1)
        inst_key, csv_str = rest.split(":", 1)
        if inst_key.upper() not in presets:
            console.print(f"[red]Unknown instrument preset {inst_key!r}. Available: {list(presets)}[/red]")
            raise typer.Exit(code=1)
        t_inst = presets[inst_key.upper()]
        parsed_targets.append(
            {
                "name": label or t_inst.symbol,
                "instrument": t_inst.model_dump(),
                "csv_path": csv_str,
                "symbol": t_inst.symbol,
            }
        )

    base_inst = presets[instrument.upper()]
    base_metrics: dict = {}
    base_eq: list[dict] = []
    date_win = None
    if baseline_csv is not None:
        base_bt_cfg = {
            "instrument": base_inst.model_dump(),
            "initial_capital": capital,
            "contracts": contracts,
            "warmup_bars": warmup_bars,
            "record_trades": False,
            "record_equity": True,
        }
        base_res = engine.run_backtest(str(baseline_csv), genome, base_bt_cfg, symbol=base_inst.symbol)
        base_metrics = base_res["metrics"]
        base_eq = base_res.get("equity_curve") or []
        if align_dates and base_eq:
            date_win = (int(base_eq[0]["timestamp"]), int(base_eq[-1]["timestamp"]))

    cv_res = evaluate_cross_validation(
        genome=genome,
        baseline_label=f"{base_inst.symbol} (Baseline)",
        baseline_metrics=base_metrics,
        baseline_equity=base_eq,
        baseline_instrument=base_inst.model_dump(),
        targets=parsed_targets,
        initial_capital=capital,
        contracts=contracts,
        warmup_bars=warmup_bars,
        date_window=date_win,
    )

    tbl = Table(title=f"Cross-Market Validation — Verdict: {cv_res['verdict']} ({cv_res['profitable_targets']}/{cv_res['targets_evaluated']} profitable)")
    tbl.add_column("Target")
    tbl.add_column("Inst")
    tbl.add_column("Bars", justify="right")
    tbl.add_column("Net Profit", justify="right")
    tbl.add_column("Sharpe", justify="right")
    tbl.add_column("PF", justify="right")
    tbl.add_column("Max DD%", justify="right")
    tbl.add_column("Trades", justify="right")
    for row in cv_res["targets"]:
        if row["status"] != "ok" or not row["metrics"]:
            tbl.add_row(row["name"], str(row["instrument"]), str(row["bars"]), "-", "-", "-", "-", row["status"])
            continue
        m = row["metrics"]
        tbl.add_row(
            row["name"],
            str(row["instrument"]),
            f"{row['bars']:,}",
            f"${float(m.get('net_profit', 0.0)):,.0f}",
            f"{float(m.get('sharpe', 0.0)):.2f}",
            f"{float(m.get('profit_factor', 0.0)):.2f}",
            f"{float(m.get('max_drawdown_pct', 0.0)):.1f}%",
            str(int(m.get("total_trades", 0))),
        )
    console.print(tbl)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(cv_res, indent=2), encoding="utf-8")
        console.print(f"[green]JSON saved:[/green] {json_out}")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(build_cross_validation_html(cv_res, genome), encoding="utf-8")
        console.print(f"[green]HTML report saved:[/green] {output}")


@app.command()
def report(
    run_dir: Path = typer.Argument(..., help="Experiment directory"),
    reveal_oos: bool | None = typer.Option(
        None,
        "--reveal-oos/--hide-oos",
        help="Reveal or hide Out-of-Sample (Test) metrics, equity, and trades in report.html.",
    ),
) -> None:
    """Regenerate the HTML report from `report_payload.json`."""
    if run_dir.is_file() or run_dir.suffix.lower() == ".json":
        console.print(
            f"[red]Error:[/red] Pass the experiment directory, not a JSON file.\n"
            f"Try: [cyan]helixquant report {run_dir.parent}[/cyan]"
        )
        raise typer.Exit(code=1)
    payload_path = run_dir / "report_payload.json"
    if not payload_path.is_file():
        console.print(f"[red]Error:[/red] Missing report_payload.json in directory: {run_dir}")
        raise typer.Exit(code=1)
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    if not payload.get("config_html") and (run_dir / "config.yaml").is_file():
        try:
            from helixquant.reporting.config_explainer import build_config_explanation_fragment

            cfg_snap = load_run_config(run_dir / "config.yaml")
            payload["config_html"] = build_config_explanation_fragment(
                cfg_snap,
                config_path=run_dir / "config.yaml",
                include_plotlyjs=False,
            )
        except Exception:
            pass
    if reveal_oos is not None:
        payload["show_oos"] = reveal_oos
    html_str = build_html_report(**payload)
    out = run_dir / "report.html"
    out.write_text(html_str, encoding="utf-8")
    effective_oos = (
        reveal_oos
        if reveal_oos is not None
        else bool((payload.get("summary") or {}).get("show_oos", False))
    )
    mode_label = "[yellow]OOS Revealed[/yellow]" if effective_oos else "[cyan]OOS Lockbox[/cyan]"
    console.print(f"[green]Report regenerated[/green] ({mode_label}): {out}")


@app.command()
def export(
    genome_path: Path = typer.Argument(..., help="Path to genome JSON file"),
    fmt: str = typer.Option("readable", "--format", "-f", help=f"Format: {', '.join(list_exporters())}"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Output file path"),
    strategy_name: str | None = typer.Option(
        None,
        "--name",
        help="Strategy/class name (defaults to parent run/strategy folder name).",
    ),
) -> None:
    """Export a strategy to JSON, YAML, readable Markdown, Python, or NinjaScript NT8."""
    raw = json.loads(genome_path.read_text(encoding="utf-8"))
    genome = raw["genome"] if "genome" in raw else raw
    meta = raw.get("metadata", {})
    resolved_name = (
        sanitize_strategy_identifier(strategy_name)
        if strategy_name
        else derive_strategy_name_from_path(genome_path)
    )
    meta["strategy_name"] = resolved_name
    content, ext = export_strategy(fmt, genome, meta)
    if output is not None:
        output.write_text(content, encoding="utf-8")
        console.print(f"[green]Exported to:[/green] {output}")
    else:
        default_out = genome_path.parent / f"{resolved_name}{ext}"
        default_out.write_text(content, encoding="utf-8")
        console.print(f"[green]Exported ({fmt}) to:[/green] {default_out}")


@app.command("generate-synthetic")
def generate_synthetic(
    csv_path: Path = typer.Argument(..., help="Path to source OHLCV CSV file"),
    output: Path = typer.Option(..., "--output", "-o", help="Output .hqsynth binary bank path"),
    count: int = typer.Option(50, "--count", "-n", help="Number of synthetic curves to generate"),
    keep: float = typer.Option(0.85, "--keep", help="Fraction of original bars kept intact (0.0..1.0)"),
    mode: str = typer.Option(
        "same_time_of_day",
        "--mode",
        help="Bar swap mode: 'any' or 'same_time_of_day'",
    ),
    tick_size: float | None = typer.Option(
        None,
        "--tick-size",
        help="Optional tick size rounding (e.g. 0.25 for MNQ/MES)",
    ),
    seed: int = typer.Option(42, "--seed", help="Base RNG seed for deterministic generation"),
    max_attempts: str = typer.Option(
        "500",
        "--max-attempts",
        help="Max attempts per seed (default 500), or '0' / 'unlimited' to switch seeds until count is reached",
    ),
    symbol: str | None = typer.Option(None, "--symbol", help="Optional symbol override"),
    export_csv: Path | None = typer.Option(
        None,
        "--export-csv",
        help="Optional directory to also dump individual synth_XXX.csv files",
    ),
) -> None:
    """Generate a compact .hqsynth binary bank of statistically validated synthetic OHLCV curves."""
    if mode not in ("any", "same_time_of_day"):
        console.print(f"[red]Invalid --mode '{mode}'. Use 'any' or 'same_time_of_day'.[/red]")
        raise typer.Exit(code=1)
    if count < 1:
        console.print("[red]--count must be >= 1[/red]")
        raise typer.Exit(code=1)

    raw_att = str(max_attempts).strip().lower()
    if raw_att in {"0", "unlimited", "none", "null", "inf"}:
        max_attempts_val = 0
        max_att_label = "unlimited (500/seed)"
    else:
        try:
            max_attempts_val = int(raw_att)
        except ValueError as exc:
            console.print(
                f"[red]Invalid --max-attempts '{max_attempts}'. Use a positive integer, '0', or 'unlimited'.[/red]"
            )
            raise typer.Exit(code=1) from exc
        if max_attempts_val < 0:
            console.print("[red]--max-attempts must be >= 0 or 'unlimited'[/red]")
            raise typer.Exit(code=1)
        max_att_label = str(max_attempts_val)

    synth_cfg = {
        "keep": keep,
        "swap_mode": mode,
        "tick_size": tick_size,
        "max_attempts": max_attempts_val,
    }
    console.print(
        f"[cyan]Generating {count} synthetic curves[/cyan] from {csv_path} "
        f"(mode={mode}, keep={keep}, tick={tick_size}, max_attempts={max_att_label})..."
    )

    def _on_curve(evt: dict[str, Any]) -> None:
        done = int(evt.get("completed", 0))
        total = int(evt.get("total", count))
        idx = int(evt.get("curve_index", done))
        att = int(evt.get("attempts", 0))
        passed = bool(evt.get("passed", False))
        q = evt.get("quality") or {}
        if q:
            q_str = (
                f"KS={q['ks_d']:.4f} (<{q['ks_dmax']:.4f}) | "
                f"ACF={q['acf_ret']:.3f} (>{q['acf_ret_min']:.2f}) | "
                f"ACF2={q['acf_sq']:.3f} (>{q['acf_sq_min']:.2f})"
            )
        else:
            q_str = "no quality metrics"
        if passed:
            status_tag = "[green]OK[/green]"
        elif max_attempts_val == 0:
            status_tag = "[yellow]FAIL (switching seed)[/yellow]"
        else:
            status_tag = "[red]FAIL[/red]"
        console.print(
            f"  [{done:>3}/{total}] Synth #{idx:03d} {status_tag} | att={att} | {q_str}"
        )

    res = engine.generate_synthetic_bank(
        str(csv_path),
        str(output),
        count=count,
        synth_cfg=synth_cfg,
        seed_base=seed,
        symbol=symbol,
        export_csv_dir=str(export_csv) if export_csv is not None else None,
        on_curve=_on_curve,
    )
    meta = res["meta"]
    size_mb = output.stat().st_size / (1024 * 1024) if output.exists() else 0.0
    console.print(
        Panel(
            f"[bold green]Synthetic bank saved:[/bold green] {output} ({size_mb:.2f} MB)\n"
            f"Symbol: {meta['symbol']} ({meta['timeframe_minutes']}m) | Rows: {meta['rows']:,}\n"
            f"Curves: {res['generated']}/{res['requested']} generated (failed: {res['failed']}) | "
            f"Mode: {meta['swap_mode']} | Keep: {meta['keep']} | Tick: {meta['tick_size']}",
            title="HelixQuant Synthetic Bank",
            border_style="green",
        )
    )


@app.command("validate-synthetic")
def validate_synthetic(
    genome_path: Path = typer.Argument(..., help="Path to strategy genome JSON file"),
    bank_path: Path = typer.Option(..., "--bank", "-b", help="Path to .hqsynth synthetic bank file"),
    csv_path: Path | None = typer.Option(
        None,
        "--csv",
        help="Source real OHLCV CSV (defaults to source_csv recorded in the .hqsynth header)",
    ),
    instrument: str = typer.Option("MNQ", "--instrument", "-i", help="Instrument preset name"),
    train_pct: float = typer.Option(0.70, "--train-pct", help="In-Sample (Train) fraction"),
    val_pct: float = typer.Option(0.20, "--val-pct", help="Validation fraction (0.0 to skip)"),
    capital: float = typer.Option(25_000.0, "--capital", help="Initial capital"),
    contracts: int = typer.Option(1, "--contracts", help="Number of contracts"),
    warmup: int = typer.Option(60, "--warmup", help="Warmup bars"),
) -> None:
    """Validate a strategy across IS, Val, and Test periods against a .hqsynth synthetic bank."""
    raw = json.loads(genome_path.read_text(encoding="utf-8"))
    genome = raw["genome"] if "genome" in raw else raw

    meta = engine.inspect_synthetic_bank(str(bank_path))
    real_csv = str(csv_path) if csv_path is not None else meta["source_csv"]

    presets = load_instrument_presets()
    inst = presets[instrument.upper()]
    bt_cfg = {
        "instrument": inst.model_dump(),
        "initial_capital": capital,
        "contracts": contracts,
        "warmup_bars": warmup,
        "record_trades": False,
        "record_equity": False,
    }

    splits = engine.split_dataset_indices(real_csv, train_pct, val_pct)
    periods: list[tuple[str, int, int]] = [
        ("IS (Train)", splits["train"][0], splits["train"][1]),
    ]
    if splits.get("val") is not None:
        periods.append(("OOS (Val)", splits["val"][0], splits["val"][1]))
    periods.append(("Test", splits["test"][0], splits["test"][1]))

    table = Table(
        title=f"Synthetic Validation ({meta['count']} curves, mode={meta['swap_mode']}) — {genome_path.name}"
    )
    table.add_column("Period", style="bold cyan", no_wrap=True)
    table.add_column("Real Net $", justify="right")
    table.add_column("Synth Mean $", justify="right")
    table.add_column("Synth P25..P75 $", justify="right")
    table.add_column("Real Sharpe", justify="right")
    table.add_column("Synth Sharpe (Mean)", justify="right")
    table.add_column("Synth Prof %", justify="right")

    for label, s_idx, e_idx in periods:
        real_bt = engine.run_backtest(real_csv, genome, bt_cfg, s_idx, e_idx)
        synth_res = engine.evaluate_on_synthetic_bank(str(bank_path), genome, bt_cfg, s_idx, e_idx)
        rm = real_bt["metrics"]
        sn = synth_res["net_profit"]
        ss = synth_res["sharpe"]
        table.add_row(
            label,
            f"${rm['net_profit']:,.2f}",
            f"${sn['mean']:,.2f}",
            f"${sn['p25']:,.0f} .. ${sn['p75']:,.0f}",
            f"{rm['sharpe']:.2f}",
            f"{ss['mean']:.2f}",
            f"{synth_res['profitable_pct']:.1f}%",
        )
    console.print(table)


@app.command("compare-synthetic")
def compare_synthetic(
    bank_path: Path = typer.Argument(..., help="Path to .hqsynth binary bank file"),
    curves: str = typer.Option(
        "1,2,3",
        "--curves",
        "-c",
        help="Comma-separated 1-based synthetic curve indices to compare (e.g. '1,2,3').",
    ),
    csv_path: Path | None = typer.Option(
        None,
        "--csv",
        help="Original OHLCV CSV path (defaults to source_csv recorded in the .hqsynth bank).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output HTML dashboard path (defaults to <bank_stem>_compare.html).",
    ),
    zoom_bars: int = typer.Option(
        300,
        "--zoom-bars",
        min=20,
        help="Number of trailing bars to display in the zoomed-in price and volume charts.",
    ),
    max_points: int = typer.Option(
        5000,
        "--max-points",
        min=200,
        help="Max downsampled points for full-series overview charts.",
    ),
) -> None:
    """Compare one or more .hqsynth curves against the original CSV (Close, Volume, KS, ACF, ACF²)."""
    meta = engine.inspect_synthetic_bank(str(bank_path))
    real_csv = str(csv_path) if csv_path is not None else meta.get("source_csv")
    if not real_csv or not Path(real_csv).exists():
        console.print(f"[red]Source CSV not found:[/red] {real_csv}. Pass --csv <path>.")
        raise typer.Exit(code=1)

    parsed_indices: list[int] = []
    for part in curves.split(","):
        p = part.strip()
        if p:
            try:
                parsed_indices.append(int(p))
            except ValueError:
                console.print(f"[red]Invalid curve index:[/red] {p}")
                raise typer.Exit(code=1)
    if not parsed_indices:
        parsed_indices = [1]

    cmp_data = engine.compare_synthetic_bank(
        str(bank_path),
        real_csv,
        curve_indices=parsed_indices,
        max_overview_points=max_points,
        zoom_bars=zoom_bars,
    )

    tbl = Table(
        title=f"Synthetic Bank Diagnostics ({meta.get('symbol', '')} | {meta.get('rows', 0):,} bars | mode={meta.get('swap_mode', '')})"
    )
    tbl.add_column("Series", no_wrap=True)
    tbl.add_column("Attempts", justify="right")
    tbl.add_column("KS D", justify="right")
    tbl.add_column("ACF Max Diff", justify="right")
    tbl.add_column("ACF² Max Diff", justify="right")
    tbl.add_column("Close Start -> End", justify="right")
    tbl.add_column("Mean Volume", justify="right")

    tbl.add_row(
        "Original",
        "-",
        "0.00000",
        "0.00000",
        "0.00000",
        f"{cmp_data['real_close_start']:,.2f} -> {cmp_data['real_close_end']:,.2f}",
        f"{cmp_data['real_volume_mean']:,.1f}",
    )
    for c in cmp_data.get("curves") or []:
        tbl.add_row(
            f"Synthetic #{c['curve_index']}",
            str(c["attempts"]),
            f"{c['ks_d']:.5f}",
            f"{c['acf_max_diff']:.5f}",
            f"{c['acf_sq_max_diff']:.5f}",
            f"{c['close_start']:,.2f} -> {c['close_end']:,.2f}",
            f"{c['volume_mean']:,.1f}",
        )
    console.print(tbl)

    out_path = output if output is not None else bank_path.with_name(f"{bank_path.stem}_compare.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_str = build_synthetic_comparison_html(cmp_data, include_plotlyjs=True)
    out_path.write_text(html_str, encoding="utf-8")
    console.print(f"[green]Synthetic comparison dashboard saved:[/green] {out_path}")


@app.command("verify-methodology")
def verify_methodology(
    run_dirs: list[Path] = typer.Argument(
        None,
        help="Existing run directories to aggregate (omit if using --config --seeds).",
    ),
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Run N independent random-seed experiments from this YAML and aggregate blind Rank-#1 OOS outcomes.",
    ),
    seeds: int = typer.Option(
        5,
        "--seeds",
        "-n",
        min=1,
        help="Number of independent random-seed runs to execute when --config is provided.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Optional JSON path to save aggregated methodology verdict.",
    ),
) -> None:
    """Aggregate blind Rank-#1 OOS outcomes across multiple seeds/runs without per-strategy leakage."""
    target_dirs: list[Path] = list(run_dirs or [])
    if config is not None:
        raw_cfg, _ = _load_and_validate_or_exit(config)
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task_id = progress.add_task(
                f"Running {seeds} blind seeds for {raw_cfg.experiment_name}...",
                total=seeds,
            )
            for idx in range(seeds):
                run_cfg = raw_cfg.model_copy(deep=True)
                run_cfg.evolution.seed = None
                run_cfg.monte_carlo.seed = None
                run_cfg.test.enabled = True
                run_cfg.test.show_in_report = False
                rdir = run_experiment(run_cfg)
                target_dirs.append(rdir)
                progress.update(
                    task_id,
                    completed=idx + 1,
                    description=f"Completed blind seed {idx + 1}/{seeds}",
                )

    if not target_dirs:
        console.print("[red]Provide run directories or --config <yaml> --seeds N.[/red]")
        raise typer.Exit(code=1)

    verdict = aggregate_methodology_runs(target_dirs)
    if verdict["runs_evaluated"] == 0:
        console.print("[red]No valid runs with summary.json/test_metrics found.[/red]")
        raise typer.Exit(code=1)

    tbl = Table(title=f"Methodology OOS Verdict (Blind Rank #1 across {verdict['runs_evaluated']} runs)")
    tbl.add_column("Metric")
    tbl.add_column("Mean", justify="right")
    tbl.add_column("Median", justify="right")
    tbl.add_column("P25 .. P75", justify="right")
    tbl.add_column("Min .. Max", justify="right")

    def _add_row(label: str, stats: dict | None, fmt: str = ".2f", prefix: str = "", suffix: str = "") -> None:
        if not stats:
            return
        tbl.add_row(
            label,
            f"{prefix}{stats['mean']:{fmt}}{suffix}",
            f"{prefix}{stats['median']:{fmt}}{suffix}",
            f"{prefix}{stats['p25']:{fmt}}{suffix} .. {prefix}{stats['p75']:{fmt}}{suffix}",
            f"{prefix}{stats['min']:{fmt}}{suffix} .. {prefix}{stats['max']:{fmt}}{suffix}",
        )

    _add_row("OOS Net Profit", verdict["oos_net_profit"], ",.0f", prefix="$")
    _add_row("OOS Sharpe", verdict["oos_sharpe"], ".2f")
    _add_row("OOS Profit Factor", verdict["oos_profit_factor"], ".2f")
    _add_row("OOS Max DD", verdict["oos_max_drawdown_pct"], ".2f", suffix="%")
    _add_row("OOS Trades", verdict["oos_total_trades"], ".1f")
    if verdict["val_to_oos_sharpe_retention"] is not None:
        _add_row("Val → OOS Sharpe Retention", verdict["val_to_oos_sharpe_retention"], ".2f")
    if verdict["lower_ranks_oos_sharpe"] is not None:
        _add_row("Ranks #2+ OOS Sharpe (Cohort)", verdict["lower_ranks_oos_sharpe"], ".2f")

    console.print(tbl)
    console.print(
        f"[bold]OOS Positive Rate:[/bold] {verdict['positive_oos_runs']}/{verdict['runs_evaluated']} "
        f"({verdict['positive_oos_rate'] * 100:.1f}%)"
    )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
        console.print(f"[green]Saved methodology verdict:[/green] {output}")


if __name__ == "__main__":
    app()
