from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table

from genetrader import engine
from genetrader.config import RunConfig, load_instrument_presets, load_run_config, parse_seed_value
from genetrader.exporters import export_strategy, list_exporters
from genetrader.reporting import build_html_report
from genetrader.runner import run_experiment, run_walk_forward_experiment

app = typer.Typer(help="GeneTrader: Generador Genético de Estrategias (Rust + Python)")
console = Console()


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
def run(
    config: Path = typer.Argument(..., help="Ruta al YAML de configuración"),
    seed: str | None = typer.Option(
        None,
        "--seed",
        help="Sobreescribe evolution.seed (entero o 'random').",
    ),
) -> None:
    """Ejecuta evolución genética + validación OOS/MonteCarlo/Sensibilidad + reporte HTML."""
    cfg = _apply_seed_override(load_run_config(config), seed)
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
    cfg = _apply_seed_override(load_run_config(config), seed)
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
