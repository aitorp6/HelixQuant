from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError
import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table

from genetrader import engine
from genetrader.config import (
    RunConfig,
    load_instrument_presets,
    load_run_config,
    parse_seed_value,
    validate_run_config_environment,
)
from genetrader.exporters import export_strategy, list_exporters
from genetrader.reporting import build_html_report
from genetrader.runner import run_experiment, run_walk_forward_experiment

app = typer.Typer(
    help=(
        "GeneTrader: Generador Genético de Estrategias (Rust + Python).\n\n"
        "Ejemplos rápidos:\n"
        "  genetrader validate configs/mnq_60m_quick.yaml\n"
        "  genetrader run configs/mnq_60m_quick.yaml --seed random\n"
        "  genetrader runs --sort sharpe\n"
        "  genetrader show runs/<run_dir> --rank 1"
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
                title=f"[red]Error de validación en {config}[/red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1) from None
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        console.print(
            Panel(
                str(exc),
                title=f"[red]Error en configuración ({config})[/red]",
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
    """Lista los indicadores registrados disponibles en el motor Rust."""
    inds = engine.list_indicators()
    table = Table(title=f"Indicadores Registrados ({len(inds)})")
    table.add_column("Nombre", style="cyan", no_wrap=True)
    table.add_column("Dominio", style="magenta")
    table.add_column("Parámetros")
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
    csv_path: Path = typer.Argument(..., help="Ruta al archivo CSV OHLCV"),
    symbol: str | None = typer.Option(None, help="Sobreescribir símbolo"),
) -> None:
    """Inspecciona un archivo CSV de precios usando el parser Rust."""
    info = engine.inspect_csv(str(csv_path), symbol)
    console.print_json(data=info)


@app.command()
def validate(
    config: Path = typer.Argument(..., help="Ruta al YAML de configuración"),
    skip_csv: bool = typer.Option(
        False,
        "--skip-csv",
        help="Omitir lectura/parseo completo del CSV (solo valida esquema e indicadores).",
    ),
) -> None:
    """Valida el YAML, claves, rangos, indicadores, islas y dataset antes de ejecutar."""
    cfg, meta = _load_and_validate_or_exit(config, check_csv=not skip_csv)
    csv_info = meta.get("csv_info")
    bars_str = f"{csv_info['bars']:,} barras" if csv_info else "omitido (--skip-csv)"
    session_str = (
        f"{_format_minutes_hhmm(cfg.grammar.entry_start_min)}–"
        f"{_format_minutes_hhmm(cfg.grammar.entry_end_min)} "
        f"(flat: {_format_minutes_hhmm(cfg.grammar.eod_flat_min)})"
    )
    console.print(
        Panel(
            f"[green]Configuración válida[/green]\n"
            f"Experimento: [bold]{cfg.experiment_name}[/bold] | Instrumento: [cyan]{meta['instrument']}[/cyan]\n"
            f"Dataset: {cfg.data.csv_path} ({bars_str})\n"
            f"Dirección: {cfg.grammar.direction} | Sesión: {session_str} | Islas: {meta['islands']}",
            title="Validación OK",
            border_style="green",
        )
    )


@app.command()
def runs(
    runs_dir: Path = typer.Option(Path("runs"), "--dir", "-d", help="Directorio base de experimentos"),
    limit: int = typer.Option(20, "--limit", "-n", help="Máximo de experimentos a mostrar"),
    sort: str = typer.Option(
        "date",
        "--sort",
        "-s",
        help="Ordenar por: date, sharpe, net_profit, calmar, pf",
    ),
) -> None:
    """Lista los experimentos guardados y sus métricas OOS principales."""
    if not runs_dir.exists():
        console.print(f"[yellow]No existe el directorio {runs_dir}.[/yellow]")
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
        console.print(f"[yellow]No hay experimentos completados en {runs_dir}.[/yellow]")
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
            f"Valor inválido '{sort}'. Usa: {', '.join(key_map)}",
            param_hint="--sort",
        )
    rows.sort(key=key_map[sort_key], reverse=True)
    rows = rows[: max(1, limit)]

    table = Table(title=f"Experimentos en {runs_dir} (orden: {sort_key})")
    table.add_column("Carpeta", style="cyan", no_wrap=True)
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
    run_dir: Path = typer.Argument(..., help="Carpeta del experimento (p. ej. runs/20261128_...)"),
    rank: int = typer.Option(1, "--rank", "-r", min=1, help="Ranking de estrategia a mostrar (1..N)"),
) -> None:
    """Muestra métricas, semillas y reglas legibles de una estrategia guardada."""
    summary_file = run_dir / "summary.json"
    if not summary_file.is_file():
        console.print(f"[red]No se encontró summary.json en {run_dir}[/red]")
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
        console.print(f"[red]No se encontró la estrategia Rank #{rank} en {run_dir}[/red]")
        raise typer.Exit(code=1)

    table = Table(title=f"{summary.get('experiment_name', run_dir.name)} — Rank #{rank}")
    table.add_column("Bloque", style="cyan")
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
        f"[cyan]Semillas:[/cyan] evolution={summary.get('evolution_seed', '-')} | "
        f"monte_carlo={summary.get('monte_carlo_seed', '-')}"
    )

    readable, _ = export_strategy(
        "readable",
        genome,
        {"strategy_name": f"{summary.get('experiment_name', 'Strategy')}_Rank_{rank}"},
    )
    console.print(Panel(readable, title=f"Reglas Rank #{rank}", border_style="blue"))


@app.command()
def run(
    config: Path = typer.Argument(..., help="Ruta al YAML de configuración"),
    seed: str | None = typer.Option(
        None,
        "--seed",
        help="Sobreescribe evolution.seed (entero o 'random').",
    ),
) -> None:
    """Ejecuta evolución genética + validación OOS/MonteCarlo/Sensibilidad + reporte HTML."""
    raw_cfg, _ = _load_and_validate_or_exit(config)
    cfg = _apply_seed_override(raw_cfg, seed)
    console.print(
        f"[cyan]Semillas:[/cyan] evolution={cfg.evolution.seed} | monte_carlo={cfg.monte_carlo.seed}"
    )
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Evolucionando {cfg.experiment_name}...", total=cfg.evolution.generations)

        def _on_gen(stats: dict) -> None:
            progress.update(
                task_id,
                completed=stats["generation"] + 1,
                description=f"Gen {stats['generation']+1}/{cfg.evolution.generations} | Fit={stats['best_fitness']:.3f} | Sharpe={stats['best_sharpe']:.2f} | Trades={stats['best_trades']}",
            )

        run_dir = run_experiment(cfg, on_generation=_on_gen)

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    console.print(f"[green]Experimento completado:[/green] {run_dir}")
    console.print(f"Reporte HTML: {run_dir / 'report.html'}")
    console.print_json(data={"test_metrics": summary.get("test_metrics")})


@app.command("walk-forward")
def walk_forward(
    config: Path = typer.Argument(..., help="Ruta al YAML de configuración"),
    seed: str | None = typer.Option(
        None,
        "--seed",
        help="Sobreescribe evolution.seed (entero o 'random').",
    ),
) -> None:
    """Ejecuta validación Walk-Forward completa."""
    raw_cfg, _ = _load_and_validate_or_exit(config)
    cfg = _apply_seed_override(raw_cfg, seed)
    console.print(
        f"[cyan]Semillas:[/cyan] evolution={cfg.evolution.seed} | monte_carlo={cfg.monte_carlo.seed}"
    )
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
    console.print(f"[green]Walk-Forward completado:[/green] {run_dir}")
    console.print(f"WFE: {summary.get('wfe', 0):.3f} | Reporte: {run_dir / 'report.html'}")


@app.command()
def backtest(
    genome_path: Path = typer.Argument(..., help="JSON del genoma o payload exportado"),
    csv_path: Path = typer.Option(..., "--csv", help="CSV de precios"),
    instrument: str = typer.Option("MES", "--instrument", help="Preset de instrumento"),
    contracts: int = typer.Option(1, "--contracts"),
    capital: float = typer.Option(25000.0, "--capital"),
) -> None:
    """Ejecuta un backtest individual de una estrategia guardada."""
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


@app.command()
def report(run_dir: Path = typer.Argument(..., help="Directorio del experimento")) -> None:
    """Regenera el reporte HTML a partir de `report_payload.json`."""
    payload = json.loads((run_dir / "report_payload.json").read_text(encoding="utf-8"))
    html_str = build_html_report(**payload)
    out = run_dir / "report.html"
    out.write_text(html_str, encoding="utf-8")
    console.print(f"[green]Reporte regenerado:[/green] {out}")


@app.command()
def export(
    genome_path: Path = typer.Argument(..., help="Archivo JSON del genoma"),
    fmt: str = typer.Option("readable", "--format", "-f", help=f"Formato: {', '.join(list_exporters())}"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Archivo de salida"),
    strategy_name: str = typer.Option("GeneTraderStrategy", "--name"),
) -> None:
    """Exporta una estrategia a JSON, YAML, Markdown legible, Python o NinjaScript NT8."""
    raw = json.loads(genome_path.read_text(encoding="utf-8"))
    genome = raw["genome"] if "genome" in raw else raw
    meta = raw.get("metadata", {})
    meta["strategy_name"] = strategy_name
    content, ext = export_strategy(fmt, genome, meta)
    if output is not None:
        output.write_text(content, encoding="utf-8")
        console.print(f"[green]Exportado a:[/green] {output}")
    else:
        default_out = genome_path.with_suffix(ext)
        default_out.write_text(content, encoding="utf-8")
        console.print(f"[green]Exportado ({fmt}) a:[/green] {default_out}")


if __name__ == "__main__":
    app()
