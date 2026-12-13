from __future__ import annotations

import json
from pathlib import Path
from typer.testing import CliRunner

from helixquant.cli import app
from helixquant.reporting import build_html_report
from helixquant.reporting.stats import compute_direction_stats

ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def test_cli_indicators_and_inspect():
    res1 = runner.invoke(app, ["indicators"])
    assert res1.exit_code == 0
    assert "EMA" in res1.stdout
    assert "VWAP" in res1.stdout

    res2 = runner.invoke(app, ["inspect", str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv")])
    assert res2.exit_code == 0
    assert "65820" in res2.stdout


def test_html_report_generation(tmp_path: Path):
    summary = {
        "experiment_name": "test_rep",
        "train_metrics": {"net_profit": 1500.0, "sharpe": 1.4, "calmar": 2.1, "profit_factor": 1.6, "max_drawdown_pct": 4.2, "total_trades": 45, "win_rate": 0.55, "sqn": 2.1},
        "test_metrics": {"net_profit": 600.0, "sharpe": 1.1, "calmar": 1.5, "profit_factor": 1.4, "max_drawdown_pct": 3.5, "total_trades": 20, "win_rate": 0.50, "sqn": 1.5},
    }
    genome = {
        "direction": "LongOnly",
        "entry_long": {"Cmp": {"left": {"indicator": "RSI", "params": [14.0], "shift": 0}, "op": "Lt", "right": {"Const": 35.0}}},
        "risk": {"stop_loss": {"Ticks": 16}, "take_profit": {"Ticks": 32}},
        "session": {"entry_start_min": 570, "entry_end_min": 945, "eod_flat_min": 960},
    }
    history = [
        {
            "generation": 0,
            "best_fitness": 0.5,
            "avg_fitness": 0.1,
            "median_fitness": 0.05,
            "avg_nodes": 3.0,
            "island_stats": [
                {"name": "trend", "best_fitness": 0.5},
                {"name": "mean_reversion", "best_fitness": 0.4},
            ],
        },
        {
            "generation": 1,
            "best_fitness": 1.1,
            "avg_fitness": 0.4,
            "median_fitness": 0.3,
            "avg_nodes": 3.2,
            "fresh_blood_injected": 8,
            "island_stats": [
                {"name": "trend", "best_fitness": 1.1},
                {"name": "mean_reversion", "best_fitness": 0.8},
            ],
        },
    ]
    eq = [
        {"bar_idx": 0, "timestamp": 1700000000, "day_index": 0, "equity": 25000.0},
        {"bar_idx": 1, "timestamp": 1700086400, "day_index": 1, "equity": 25400.0},
    ]
    trades = [
        {
            "side": "Long",
            "entry_bar": 1,
            "exit_bar": 3,
            "entry_time": 1700000000,
            "exit_time": 1700086400,
            "entry_price": 4000.0,
            "exit_price": 4010.0,
            "net_pnl": 400.0,
            "commission": 1.24,
            "bars_held": 2,
            "exit_reason": "TakeProfit",
            "mae_usd": 50.0,
            "mfe_usd": 450.0,
        },
        {
            "side": "Short",
            "entry_bar": 5,
            "exit_bar": 8,
            "entry_time": 1700100000,
            "exit_time": 1700186400,
            "entry_price": 4020.0,
            "exit_price": 4025.0,
            "net_pnl": -120.0,
            "commission": 1.24,
            "bars_held": 3,
            "exit_reason": "StopLoss",
            "mae_usd": 140.0,
            "mfe_usd": 30.0,
        },
        {
            "side": "Long",
            "entry_bar": 10,
            "exit_bar": 12,
            "entry_time": 1700200000,
            "exit_time": 1700286400,
            "entry_price": 4015.0,
            "exit_price": 4022.0,
            "net_pnl": 200.0,
            "commission": 1.24,
            "bars_held": 2,
            "exit_reason": "TakeProfit",
            "mae_usd": 40.0,
            "mfe_usd": 240.0,
        },
    ]
    hof = [
        {"island_name": "trend", "fitness": 1.25, "metrics": summary["train_metrics"]},
    ]
    html = build_html_report(
        summary={**summary, "best_island": "trend"},
        best_genome=genome,
        history=history,
        equity_segments=[("Train", eq, "#1f77b4")],
        trades=trades,
        include_plotlyjs=False,
        hall_of_fame=hof,
    )
    out = tmp_path / "report.html"
    out.write_text(html, encoding="utf-8")
    assert out.exists()
    assert "Evolutionary Convergence" in html
    assert "Fresh Blood" in html
    assert "Island Evolution" in html
    assert "Island: trend" in html
    assert "Monthly Net PnL Heatmap" in html
    assert "Total vs. Long vs. Short" in html
    assert "Total vs Long vs Short" in html
    assert "Rolling Expectancy" in html
    assert "Top Winners" in html
    assert "Top Losers" in html
    assert "Top Candidates" in html


def test_direction_stats_calculation():
    trades = [
        {"side": "Long", "exit_time": 100, "net_pnl": 300.0, "commission": 1.24, "bars_held": 3, "mae_usd": 50.0, "mfe_usd": 350.0},
        {"side": "Long", "exit_time": 200, "net_pnl": 100.0, "commission": 1.24, "bars_held": 2, "mae_usd": 20.0, "mfe_usd": 150.0},
        {"side": "Short", "exit_time": 300, "net_pnl": -150.0, "commission": 1.24, "bars_held": 4, "mae_usd": 160.0, "mfe_usd": 10.0},
        {"side": "Short", "exit_time": 400, "net_pnl": 250.0, "commission": 1.24, "bars_held": 5, "mae_usd": 40.0, "mfe_usd": 300.0},
    ]
    stats = compute_direction_stats(trades, initial_capital=25000.0)
    assert stats["All"]["total_trades"] == 4
    assert stats["All"]["net_profit"] == 500.0
    assert stats["All"]["max_consec_wins"] == 2
    assert stats["All"]["max_consec_losses"] == 1
    assert stats["All"]["max_dd_usd"] == 150.0
    assert abs(stats["All"]["recovery_factor"] - (500.0 / 150.0)) < 1e-6
    assert stats["Long"]["total_trades"] == 2
    assert stats["Long"]["win_rate"] == 100.0
    assert stats["Short"]["total_trades"] == 2
    assert stats["Short"]["win_rate"] == 50.0
    assert stats["Short"]["net_profit"] == 100.0

    # Empty direction case should not error
    long_only = compute_direction_stats([trades[0]], initial_capital=25000.0)
    assert long_only["Short"]["total_trades"] == 0
    assert long_only["Short"]["profit_factor"] == 0.0


def test_runner_recreates_run_dir_if_deleted_mid_run(tmp_path: Path):
    import shutil
    from helixquant.config import DataConfig, EvolutionModel, MonteCarloModel, RunConfig, SensitivityModel
    from helixquant.runner import run_experiment

    cfg = RunConfig(
        experiment_name="resilient_run",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv")),
        evolution=EvolutionModel(population_size=10, generations=2, hall_of_fame_size=2),
        monte_carlo=MonteCarloModel(enabled=False),
        sensitivity=SensitivityModel(enabled=False),
        export_formats=["json", "readable"],
        plotly_include_js=False,
    )

    def _delete_runs_mid_evolution(_stats: dict) -> None:
        shutil.rmtree(tmp_path / "runs", ignore_errors=True)

    run_dir = run_experiment(cfg, on_generation=_delete_runs_mid_evolution)
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "hall_of_fame.json").exists()
    assert (run_dir / "history.csv").exists()
    assert (run_dir / "report.html").exists()
    from helixquant.exporters import sanitize_strategy_identifier
    best_name = sanitize_strategy_identifier(run_dir.name)
    assert (run_dir / "exports" / f"{best_name}.json").exists()


def test_top_n_strategies_persisted_and_tabbed_html(tmp_path: Path):
    from helixquant.config import DataConfig, EvolutionModel, MonteCarloModel, RunConfig, SensitivityModel
    from helixquant.runner import run_experiment

    cfg = RunConfig(
        experiment_name="top3_tabs",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv")),
        evolution=EvolutionModel(population_size=12, generations=2, hall_of_fame_size=6),
        monte_carlo=MonteCarloModel(enabled=False),
        sensitivity=SensitivityModel(enabled=False),
        top_n_strategies=3,
        export_formats=["json", "readable", "ninjascript"],
        plotly_include_js=False,
    )
    run_dir = run_experiment(cfg)
    assert (run_dir / "strategies_summary.json").exists()
    from helixquant.exporters import sanitize_strategy_identifier
    for rank in (1, 2, 3):
        sdir = run_dir / "strategies" / f"rank_{rank:02d}"
        rname = sanitize_strategy_identifier(f"{run_dir.name}_rank_{rank:02d}")
        assert (sdir / "genome.json").exists()
        assert (sdir / "metrics.json").exists()
        cs_path = sdir / "exports" / f"{rname}.cs"
        assert cs_path.exists()
        assert f"public class {rname} : Strategy" in cs_path.read_text(encoding="utf-8")
        assert (sdir / "exports" / f"{rname}.md").exists()

    html_text = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Global Summary" in html_text
    assert "openTab" in html_text
    assert "Plotly.Plots.resize" in html_text
    assert "tab-strat-1" in html_text
    assert "tab-strat-2" in html_text
    assert "tab-strat-3" in html_text
    assert "subtab-s1-train" in html_text
    assert "subtab-s1-val" in html_text
    assert "openSubTab" in html_text


def test_random_seed_persisted_in_run_artifacts(tmp_path: Path):
    import json
    import yaml
    from typer.testing import CliRunner
    from helixquant.cli import _apply_seed_override, app
    from helixquant.config import DataConfig, EvolutionModel, MonteCarloModel, RunConfig, SensitivityModel
    from helixquant.runner import run_experiment

    cfg = RunConfig(
        experiment_name="random_seed_run",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv")),
        evolution=EvolutionModel(population_size=10, generations=2, hall_of_fame_size=2, seed="random"),
        monte_carlo=MonteCarloModel(enabled=True, simulations=20, seed=None),
        sensitivity=SensitivityModel(enabled=False),
        top_n_strategies=1,
        export_formats=["json"],
        plotly_include_js=False,
    )
    assert cfg.evolution.seed is None
    assert cfg.monte_carlo.seed is None

    run_dir = run_experiment(cfg)
    saved_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    evo_seed = saved_cfg["evolution"]["seed"]
    mc_seed = saved_cfg["monte_carlo"]["seed"]
    assert isinstance(evo_seed, int) and evo_seed >= 1
    assert isinstance(mc_seed, int) and mc_seed >= 1
    assert summary["evolution_seed"] == evo_seed
    assert summary["monte_carlo_seed"] == mc_seed

    over_random = _apply_seed_override(cfg, "random")
    assert isinstance(over_random.evolution.seed, int) and over_random.evolution.seed >= 1
    over_fixed = _apply_seed_override(cfg, "777")
    assert over_fixed.evolution.seed == 777

    cli_runner = CliRunner()
    res = cli_runner.invoke(app, ["run", str(ROOT / "configs" / "mnq_15m_quick.yaml"), "--seed", "bogus"])
    assert res.exit_code != 0


def test_subplot_legends_do_not_overlap_titles():
    from helixquant.reporting.charts import build_edge_and_holding_chart, build_exit_and_calendar_chart

    trades = [
        {"side": "Long", "exit_time": 1700000000, "exit_bar": 5, "exit_reason": "TakeProfit", "net_pnl": 120.0, "bars_held": 4},
        {"side": "Short", "exit_time": 1700086400, "exit_bar": 12, "exit_reason": "StopLoss", "net_pnl": -60.0, "bars_held": 3},
        {"side": "Long", "exit_time": 1700172800, "exit_bar": 20, "exit_reason": "EndOfDay", "net_pnl": 40.0, "bars_held": 6},
    ]
    for fig in (build_exit_and_calendar_chart(trades), build_edge_and_holding_chart(trades)):
        assert fig is not None
        assert fig.layout.margin.t >= 115
        assert fig.layout.legend.xanchor == "right"
        assert fig.layout.legend.yanchor == "bottom"
        assert fig.layout.legend.y >= 1.14


def test_cli_validate_runs_and_show(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(ROOT)
    from typer.testing import CliRunner
    from helixquant.cli import app
    from helixquant.config import DataConfig, EvolutionModel, MonteCarloModel, RunConfig, SensitivityModel
    from helixquant.runner import run_experiment

    cli_runner = CliRunner()

    res_ok = cli_runner.invoke(
        app,
        ["validate", str(ROOT / "configs" / "mnq_15m_quick.yaml"), "--skip-csv"],
    )
    assert res_ok.exit_code == 0
    assert "Validation OK" in res_ok.stdout

    res_ok_csv = cli_runner.invoke(
        app,
        ["validate", str(ROOT / "configs" / "mnq_15m_quick.yaml")],
    )
    assert res_ok_csv.exit_code == 0, res_ok_csv.stdout
    assert "65,820 bars" in res_ok_csv.stdout

    bad_yaml = tmp_path / "bad_typo.yaml"
    bad_yaml.write_text(
        "experiment_name: bad\n"
        "unknown_top_key: 123\n"
        "data:\n"
        "  csv_path: data/MNQ_15min_2024_2026_sample.csv\n",
        encoding="utf-8",
    )
    res_bad = cli_runner.invoke(app, ["validate", str(bad_yaml), "--skip-csv"])
    assert res_bad.exit_code == 1
    assert "unknown_top_key" in res_bad.stdout
    assert "Traceback" not in res_bad.stdout

    res_run_bad = cli_runner.invoke(app, ["run", str(bad_yaml)])
    assert res_run_bad.exit_code == 1
    assert "Traceback" not in res_run_bad.stdout

    cfg = RunConfig(
        experiment_name="cli_browse",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv")),
        evolution=EvolutionModel(population_size=10, generations=2, hall_of_fame_size=2),
        monte_carlo=MonteCarloModel(enabled=False),
        sensitivity=SensitivityModel(enabled=False),
        top_n_strategies=1,
        export_formats=["json"],
        plotly_include_js=False,
    )
    run_dir = run_experiment(cfg)

    res_runs = cli_runner.invoke(app, ["runs", "--dir", str(tmp_path / "runs"), "--sort", "sharpe"])
    assert res_runs.exit_code == 0
    assert run_dir.name in res_runs.stdout

    res_show = cli_runner.invoke(app, ["show", str(run_dir), "--rank", "1"])
    assert res_show.exit_code == 0
    assert "Rank #1" in res_show.stdout
    assert "Entry Long" in res_show.stdout or "Entry Short" in res_show.stdout


def test_cli_walk_forward_backtest_report_and_export(tmp_path: Path, monkeypatch):
    import json
    from typer.testing import CliRunner
    from helixquant.cli import app
    from helixquant.config import DataConfig, EvolutionModel, MonteCarloModel, RunConfig, SensitivityModel
    from helixquant.runner import run_experiment

    monkeypatch.chdir(ROOT)
    cli_runner = CliRunner()

    # 1. End-to-end `helixquant walk-forward`
    wf_yaml = tmp_path / "wf_quick.yaml"
    wf_yaml.write_text(
        f"experiment_name: cli_wf_test\n"
        f"output_dir: {tmp_path / 'wf_runs'}\n"
        f"instrument: MNQ\n"
        f"data:\n"
        f"  csv_path: data/MNQ_15min_2024_2026_sample.csv\n"
        f"evolution:\n"
        f"  population_size: 6\n"
        f"  generations: 2\n"
        f"  elite_count: 1\n"
        f"  hall_of_fame_size: 2\n"
        f"  seed: 42\n"
        f"walk_forward:\n"
        f"  enabled: true\n"
        f"  n_splits: 2\n"
        f"  train_ratio: 0.70\n"
        f"monte_carlo:\n"
        f"  enabled: true\n"
        f"  simulations: 10\n"
        f"plotly_include_js: false\n",
        encoding="utf-8",
    )
    res_wf = cli_runner.invoke(app, ["walk-forward", str(wf_yaml)])
    assert res_wf.exit_code == 0, res_wf.stdout
    assert "WFE:" in res_wf.stdout
    wf_dirs = list((tmp_path / "wf_runs").iterdir())
    assert len(wf_dirs) == 1
    wf_dir = wf_dirs[0]
    for fname in ("walk_forward.json", "summary.json", "best_genome.json", "report.html"):
        assert (wf_dir / fname).is_file()

    # 2. `helixquant backtest` on saved best_genome.json
    res_bt = cli_runner.invoke(
        app,
        [
            "backtest",
            str(wf_dir / "best_genome.json"),
            "--csv",
            "data/MNQ_15min_2024_2026_sample.csv",
            "--instrument",
            "MNQ",
            "--contracts",
            "2",
        ],
    )
    assert res_bt.exit_code == 0, res_bt.stdout
    bt_json = json.loads(res_bt.stdout)
    assert "total_trades" in bt_json

    # 3. `helixquant export` across all 5 formats
    ext_map = {
        "json": ".json",
        "yaml": ".yaml",
        "readable": ".md",
        "python": ".py",
        "ninjascript": ".cs",
    }
    for fmt, ext in ext_map.items():
        out_path = tmp_path / f"exported_{fmt}{ext}"
        res_exp = cli_runner.invoke(
            app,
            [
                "export",
                str(wf_dir / "best_genome.json"),
                "-f",
                fmt,
                "-o",
                str(out_path),
                "--name",
                "CliTestStrat",
            ],
        )
        assert res_exp.exit_code == 0, res_exp.stdout
        assert out_path.is_file() and out_path.stat().st_size > 0

    # 4. Runner edge cases (`val_pct=0.0`, `top_n_strategies > len(hof)`) + `helixquant report`
    from helixquant.config import InSampleModel, ValidationModel
    cfg_no_val = RunConfig(
        experiment_name="no_val_edge",
        output_dir=str(tmp_path / "edge_runs"),
        instrument="MNQ",
        data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"),
        in_sample=InSampleModel(pct=0.7),
        validation=ValidationModel(enabled=False, pct=0.0),
        evolution=EvolutionModel(population_size=8, generations=2, elite_count=1, hall_of_fame_size=2),
        monte_carlo=MonteCarloModel(enabled=False),
        sensitivity=SensitivityModel(enabled=False),
        top_n_strategies=20,
        export_formats=["json"],
        plotly_include_js=False,
    )
    edge_dir = run_experiment(cfg_no_val)
    summary = json.loads((edge_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["val_metrics"] is None
    assert 1 <= summary["top_n_strategies"] <= 2

    (edge_dir / "report.html").unlink()
    res_rep = cli_runner.invoke(app, ["report", str(edge_dir)])
    assert res_rep.exit_code == 0, res_rep.stdout
    assert (edge_dir / "report.html").is_file()


def test_pre_run_summary_banner():
    from rich.console import Console
    import helixquant.cli as cli_mod
    from helixquant.config import (
        DataConfig,
        EvolutionModel,
        IslandSpecModel,
        IslandsModel,
        RunConfig,
    )

    buf_console = Console(record=True, width=120)
    orig_console = cli_mod.console
    cli_mod.console = buf_console
    try:
        cfg = RunConfig(
            experiment_name="banner_test",
            instrument="MNQ",
            data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"),
            evolution=EvolutionModel(
                population_size=40,
                generations=15,
                initial_population_multiplier=5.0,
                fresh_blood_interval=3,
                stagnation_generations=5,
                seed=777,
            ),
            islands=IslandsModel(
                enabled=True,
                topology="star",
                migration_mode="clone",
                islands=[
                    IslandSpecModel(name="trend", population_size=20, initial_population_multiplier=4.0),
                    IslandSpecModel(name="osc", population_size=20),
                ],
            ),
        )
        cli_mod._print_run_summary_banner(cfg, "Evolution")
        out = buf_console.export_text()
        assert "banner_test" in out
        assert "15 generations" in out
        assert "Gen-0: 200" in out
        assert "trend(pop=20, gen0=80)" in out
        assert "osc(pop=20, gen0=100)" in out
        assert "star, clone" in out
        assert "evolution=777" in out
        assert "Data:" in out
        assert "Splits:" in out
        assert "Session:" in out
        assert "Validation:" in out
    finally:
        cli_mod.console = orig_console


def test_top_n_rule_hash_and_correlation_filtering():
    from helixquant.runner import (
        compute_rule_hash,
        daily_pnl_correlation,
        select_diverse_top_candidates,
    )

    base_genome = {
        "direction": "LongOnly",
        "entry_long": {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "Open", "params": [], "shift": 0}}}},
        "entry_short": None,
        "exit_long": None,
        "exit_short": None,
        "risk": {"stop_loss": {"Ticks": 12}, "take_profit": {"Ticks": 40}},
        "session": {"entry_start_min": 570, "entry_end_min": 945, "eod_flat_min": 960, "allowed_days_mask": 127},
    }
    tp_tweak_genome = {
        **base_genome,
        "risk": {"stop_loss": {"Ticks": 12}, "take_profit": {"Ticks": 41}},
    }
    diff_rule_genome = {
        **base_genome,
        "entry_long": {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Lt", "right": {"Series": {"indicator": "Open", "params": [], "shift": 0}}}},
    }
    assert compute_rule_hash(base_genome) == compute_rule_hash(tp_tweak_genome)
    assert compute_rule_hash(base_genome) != compute_rule_hash(diff_rule_genome)

    eq_1 = [{"equity": 25000.0}, {"equity": 25100.0}, {"equity": 25050.0}, {"equity": 25200.0}, {"equity": 25350.0}]
    eq_corr = [{"equity": 25000.0}, {"equity": 25110.0}, {"equity": 25055.0}, {"equity": 25210.0}, {"equity": 25360.0}]
    eq_div = [{"equity": 25000.0}, {"equity": 24950.0}, {"equity": 25100.0}, {"equity": 25020.0}, {"equity": 25180.0}]

    assert daily_pnl_correlation(eq_1, eq_corr, 25000.0) > 0.99
    assert daily_pnl_correlation(eq_1, eq_div, 25000.0) < 0.50

    cands = [
        (3.0, {"genome": base_genome, "fitness": 3.0}, {"equity_curve": eq_1}),
        (2.9, {"genome": tp_tweak_genome, "fitness": 2.9}, {"equity_curve": eq_1}),
        (2.8, {"genome": diff_rule_genome, "fitness": 2.8}, {"equity_curve": eq_corr}),
        (2.5, {"genome": {**diff_rule_genome, "direction": "ShortOnly"}, "fitness": 2.5}, {"equity_curve": eq_div}),
    ]
    picked = select_diverse_top_candidates(
        cands, top_n=2, initial_capital=25000.0, dedup_rules=True, max_correlation=0.85
    )
    assert len(picked) == 2
    assert picked[0][0] == 3.0
    assert picked[1][0] == 2.5


def test_run_named_export_cli_and_helpers(tmp_path: Path):
    import json
    from typer.testing import CliRunner
    from helixquant.cli import app
    from helixquant.exporters import derive_strategy_name_from_path

    run_folder = tmp_path / "20261130_130000_mnq_short"
    rank_dir = run_folder / "strategies" / "rank_02"
    rank_dir.mkdir(parents=True)
    genome_file = rank_dir / "genome.json"
    genome_file.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "direction": "ShortOnly",
                "entry_long": None,
                "entry_short": {
                    "Cmp": {
                        "left": {"indicator": "Close", "params": [], "shift": 0},
                        "op": "Lt",
                        "right": {"Series": {"indicator": "Open", "params": [], "shift": 0}},
                    }
                },
                "exit_long": None,
                "exit_short": None,
                "risk": {
                    "stop_loss": {"Ticks": 20},
                    "take_profit": {"Ticks": 40},
                    "trailing_stop": "None",
                    "breakeven_trigger": "None",
                    "max_bars_in_trade": None,
                },
                "session": {
                    "entry_start_min": 570,
                    "entry_end_min": 945,
                    "eod_flat_min": 960,
                    "allowed_days_mask": 127,
                },
            }
        ),
        encoding="utf-8",
    )

    expected_name = derive_strategy_name_from_path(genome_file)
    assert expected_name == "Strat_20261130_130000_mnq_short_rank_02"

    res = CliRunner().invoke(app, ["export", str(genome_file), "-f", "ninjascript"])
    assert res.exit_code == 0, res.stdout
    out_cs = rank_dir / f"{expected_name}.cs"
    assert out_cs.is_file()
    assert f"public class {expected_name} : Strategy" in out_cs.read_text(encoding="utf-8")


def test_gene_importance_stats_and_chart():
    from helixquant.reporting.charts import build_gene_importance_chart
    from helixquant.reporting.html_builder import build_html_report
    from helixquant.reporting.stats import compute_gene_importance

    assert compute_gene_importance([])["total_strategies"] == 0
    assert build_gene_importance_chart([]) is None

    hof = [
        {
            "fitness": 2.0,
            "genome": {
                "direction": "LongShortSymmetric",
                "entry_long": {
                    "And": [
                        {"Cmp": {"left": {"indicator": "RSI", "params": [14.0], "shift": 0}, "op": "Lt", "right": {"Const": 30.0}}},
                        {"Cross": {"left": {"indicator": "Close", "params": [], "shift": 0}, "dir": "Above", "right": {"Series": {"indicator": "EMA", "params": [20.0], "shift": 0}}}},
                    ]
                },
                "entry_short": {
                    "And": [
                        {"Cmp": {"left": {"indicator": "RSI", "params": [14.0], "shift": 0}, "op": "Gt", "right": {"Const": 70.0}}},
                        {"Cross": {"left": {"indicator": "Close", "params": [], "shift": 0}, "dir": "Below", "right": {"Series": {"indicator": "EMA", "params": [20.0], "shift": 0}}}},
                    ]
                },
                "exit_long": None,
                "exit_short": None,
                "risk": {
                    "stop_loss": {"Ticks": 20},
                    "take_profit": {"AtrMultiple": {"period": 14, "mult": 3.0}},
                    "breakeven_trigger": {"Ticks": 10},
                    "trailing_stop": "None",
                    "max_bars_in_trade": None,
                },
            },
        },
        {
            "fitness": 1.0,
            "genome": {
                "direction": "ShortOnly",
                "entry_long": None,
                "entry_short": {"Cmp": {"left": {"indicator": "RSI", "params": [14.0], "shift": 0}, "op": "Gt", "right": {"Const": 75.0}}},
                "exit_long": None,
                "exit_short": None,
                "risk": {
                    "stop_loss": {"AtrMultiple": {"period": 14, "mult": 1.5}},
                    "take_profit": {"RrMultiple": 2.0},
                    "breakeven_trigger": "None",
                    "trailing_stop": "None",
                    "max_bars_in_trade": 12,
                },
            },
        },
    ]

    imp = compute_gene_importance(hof)
    assert imp["total_strategies"] == 2
    by_ind = {r["name"]: r for r in imp["indicators"]}
    assert by_ind["RSI"]["strategy_count"] == 2
    # LongShortSymmetric should NOT double-count RSI from entry_short
    assert by_ind["RSI"]["total_occurrences"] == 2
    assert by_ind["RSI"]["avg_fitness"] == 1.5
    assert by_ind["EMA"]["strategy_count"] == 1

    by_risk = {r["name"]: r for r in imp["risk_genes"]}
    assert by_risk["Breakeven"]["count"] == 1
    assert by_risk["MaxBars"]["count"] == 1
    assert by_risk["SL:Ticks"]["count"] == 1
    assert by_risk["TP:AtrMultiple"]["count"] == 1

    fig = build_gene_importance_chart(hof)
    assert fig is not None
    assert len(fig.data) == 3

    html_str = build_html_report(
        summary={"experiment_name": "gi_test", "instrument": "MNQ"},
        best_genome=hof[0]["genome"],
        history=[],
        hall_of_fame=hof,
        include_plotlyjs=False,
    )
    assert "Indicator & Gene Importance Across Hall of Fame" in html_str


def test_synthetic_cli_and_runner_integration(tmp_path: Path):
    from typer.testing import CliRunner
    from helixquant.cli import app
    from helixquant.config import (
        DataConfig,
        EvolutionModel,
        InSampleFiltersModel,
        InSampleModel,
        MonteCarloModel,
        RunConfig,
        SensitivityModel,
        SyntheticFilterModel,
        TestModel,
        ValidationFiltersModel,
        ValidationModel,
    )
    from helixquant.runner import run_experiment

    # Slice first 2000 bars of tracked sample CSV for a fast test
    src_lines = (ROOT / "data" / "MNQ_15min_2024_2026_sample.csv").read_text(encoding="utf-8").splitlines()
    mini_csv = tmp_path / "mini_mnq.csv"
    mini_csv.write_text("\n".join(src_lines[:2001]) + "\n", encoding="utf-8")

    bank_file = tmp_path / "mini_mnq.hqsynth"
    csv_dump = tmp_path / "csv_dump"
    cli_runner = CliRunner()
    res_gen = cli_runner.invoke(
        app,
        [
            "generate-synthetic",
            str(mini_csv),
            "-o",
            str(bank_file),
            "-n",
            "3",
            "--keep",
            "0.85",
            "--mode",
            "same_time_of_day",
            "--tick-size",
            "0.25",
            "--seed",
            "11",
            "--export-csv",
            str(csv_dump),
        ],
    )
    assert res_gen.exit_code == 0, res_gen.stdout
    assert bank_file.is_file()
    assert (csv_dump / "synth_001.csv").is_file()
    assert "Synth #001" in res_gen.stdout
    assert "KS=" in res_gen.stdout
    assert "ACF=" in res_gen.stdout
    assert "ACF2=" in res_gen.stdout

    bank_unlim = tmp_path / "mini_unlim.hqsynth"
    res_unlim = cli_runner.invoke(
        app,
        [
            "generate-synthetic",
            str(mini_csv),
            "-o",
            str(bank_unlim),
            "-n",
            "2",
            "--max-attempts",
            "unlimited",
            "--seed",
            "21",
        ],
    )
    assert res_unlim.exit_code == 0, res_unlim.stdout
    assert "max_attempts=unlimited (500/seed)" in " ".join(res_unlim.stdout.split())
    assert "2/2 generated" in res_unlim.stdout

    cfg = RunConfig(
        experiment_name="synth_run",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(
            csv_path=str(mini_csv),
            synthetic_bank_path=str(bank_file),
        ),
        in_sample=InSampleModel(
            pct=0.6,
            filters=InSampleFiltersModel(
                synthetic=SyntheticFilterModel(enabled=True, max_zscore=1.5),
            ),
        ),
        validation=ValidationModel(
            enabled=True,
            pct=0.2,
            filters=ValidationFiltersModel(
                enabled=True,
                synthetic=SyntheticFilterModel(enabled=True, max_zscore=1.0),
            ),
            strict_discard=True,
        ),
        test=TestModel(enabled=True, show_in_report=False),
        evolution=EvolutionModel(population_size=8, generations=2, elite_count=1, hall_of_fame_size=3),
        monte_carlo=MonteCarloModel(enabled=False),
        sensitivity=SensitivityModel(enabled=False),
        top_n_strategies=1,
        export_formats=["json"],
        plotly_include_js=False,
    )
    run_dir = run_experiment(cfg)
    synth_json = run_dir / "strategies" / "rank_01" / "synthetic_validation.json"
    assert synth_json.is_file()
    sv_data = json.loads(synth_json.read_text(encoding="utf-8"))
    ss_rows = json.loads((run_dir / "strategies_summary.json").read_text(encoding="utf-8"))
    ss_synth = ss_rows[0]["synthetic_summary"]
    assert ss_synth is not None
    is_synth = sv_data["periods"]["IS (Train)"]["synthetic"]
    assert abs(ss_synth["mean"] - is_synth["sharpe"]["mean"]) < 1e-9
    assert abs(ss_synth["profitable_pct"] - is_synth["profitable_pct"]) < 1e-9
    html_text = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Multi-Period Synthetic Validation" in html_text
    assert "Profit Factor: Real vs. Synthetic" in html_text
    assert "Max Drawdown (%): Real vs. Synthetic" in html_text
    assert "Calmar Ratio: Real vs. Synthetic" in html_text
    assert "Total Trades: Real vs. Synthetic" in html_text

    res_val = cli_runner.invoke(
        app,
        [
            "validate-synthetic",
            str(run_dir / "best_genome.json"),
            "--bank",
            str(bank_file),
            "--instrument",
            "MNQ",
        ],
    )
    assert res_val.exit_code == 0, res_val.stdout
    assert "IS (Train)" in res_val.stdout
    assert "Test" in res_val.stdout

    cmp_html = tmp_path / "synth_compare.html"
    res_cmp = cli_runner.invoke(
        app,
        [
            "compare-synthetic",
            str(bank_file),
            "--curves",
            "1,2",
            "--zoom-bars",
            "80",
            "--output",
            str(cmp_html),
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.stdout
    assert "Synthetic #1" in res_cmp.stdout
    assert "Synthetic #2" in res_cmp.stdout
    assert cmp_html.is_file()
    cmp_text = cmp_html.read_text(encoding="utf-8")
    assert "Volume vs. Time" in cmp_text
    assert "Volatility Clustering" in cmp_text


def test_synthetic_ranking_modes_zscore_iqr_gaussian_blend():
    from helixquant.runner import score_synthetic_candidate

    # Strategy A: centered in bell curve (real=1.8, mean=1.7, std=0.4, p25=1.4, p75=2.0) -> z=0.25
    real_a = {"total_trades": 25, "sharpe": 1.8, "profit_factor": 1.6}
    synth_a = {
        "sharpe": {"mean": 1.7, "std": 0.4, "p25": 1.4, "p75": 2.0},
        "profit_factor": {"mean": 1.5, "std": 0.2, "p25": 1.3, "p75": 1.7},
    }
    # Strategy B: lucky outlier in upper tail (real=3.5, mean=1.9, std=0.5, p25=1.6, p75=2.2) -> z=3.2
    real_b = {"total_trades": 25, "sharpe": 3.5, "profit_factor": 0.8}
    synth_b = {
        "sharpe": {"mean": 1.9, "std": 0.5, "p25": 1.6, "p75": 2.2},
        "profit_factor": {"mean": 0.9, "std": 0.1, "p25": 0.8, "p75": 1.0},
    }
    # Strategy C: centered but losing (mean=-0.5)
    real_c = {"total_trades": 25, "sharpe": -0.5}
    synth_c = {"sharpe": {"mean": -0.5, "std": 0.2, "p25": -0.6, "p75": -0.4}}
    # Strategy D: too few trades (< 5)
    real_d = {"total_trades": 3, "sharpe": 2.0}
    synth_d = {"sharpe": {"mean": 2.0, "std": 0.2, "p25": 1.8, "p75": 2.2}}

    # zscore mode: A (Tier 2) beats lucky B (Tier 1), C and D rejected (Tier 0)
    sa_z = score_synthetic_candidate(real_a, synth_a, mode="zscore", metric="sharpe", max_zscore=1.0)
    sb_z = score_synthetic_candidate(real_b, synth_b, mode="zscore", metric="sharpe", max_zscore=1.0)
    sc_z = score_synthetic_candidate(real_c, synth_c, mode="zscore", metric="sharpe", max_zscore=1.0)
    sd_z = score_synthetic_candidate(real_d, synth_d, mode="zscore", metric="sharpe", max_zscore=1.0)
    assert sa_z[0] == 2 and sb_z[0] == 1 and sc_z[0] == 0 and sd_z[0] == 0
    assert sa_z > sb_z > sc_z

    # iqr mode: A (in P25..P75 -> Tier 2) beats B (outside -> Tier 1)
    assert score_synthetic_candidate(real_a, synth_a, mode="iqr", metric="sharpe")[0] == 2
    assert score_synthetic_candidate(real_b, synth_b, mode="iqr", metric="sharpe")[0] == 1

    # gaussian mode: continuous bell weighting ranks centered A above tail outlier B
    sa_g = score_synthetic_candidate(real_a, synth_a, mode="gaussian", metric="sharpe")
    sb_g = score_synthetic_candidate(real_b, synth_b, mode="gaussian", metric="sharpe")
    assert sa_g > sb_g

    # blend mode: 0.5*real + 0.5*mean
    sa_bl = score_synthetic_candidate(real_a, synth_a, mode="blend", metric="sharpe")
    assert abs(sa_bl[1] - 1.75) < 1e-9

    # profit_factor requires mean > 1.0
    assert score_synthetic_candidate(real_a, synth_a, mode="zscore", metric="profit_factor")[0] == 2
    assert score_synthetic_candidate(real_b, synth_b, mode="zscore", metric="profit_factor")[0] == 0

    # min_pf_quantile gate: p25 <= 1.0 rejects even a centered strategy
    synth_weak_q1 = {
        "sharpe": {"mean": 1.5, "std": 0.5, "p25": 1.1, "p75": 1.9},
        "profit_factor": {"mean": 1.2, "median": 1.1, "p25": 0.95, "p10": 0.80},
    }
    assert score_synthetic_candidate(real_a, synth_weak_q1, mode="zscore", metric="sharpe")[0] == 2
    assert (
        score_synthetic_candidate(
            real_a,
            synth_weak_q1,
            mode="zscore",
            metric="sharpe",
            min_pf_quantile="p25",
            min_pf_value=1.0,
        )[0]
        == 0
    )
    assert (
        score_synthetic_candidate(
            real_a,
            synth_weak_q1,
            mode="zscore",
            metric="sharpe",
            min_pf_quantile="median",
            min_pf_value=1.0,
        )[0]
        == 2
    )

    from helixquant.config import ValidationFiltersModel
    from helixquant.runner import _passes_real_val_filters

    vf = ValidationFiltersModel(
        enabled=True,
        min_trades=10,
        min_equity_r2=0.8,
        min_k_ratio=1.0,
        max_dd_duration_days=60,
        max_ulcer_index=4.0,
        max_lake_ratio=0.2,
        min_sqn=1.5,
        min_directional_balance=0.3,
    )
    good_m = {
        "total_trades": 25,
        "equity_r2": 0.9,
        "k_ratio": 2.0,
        "max_dd_duration_days": 30,
        "ulcer_index": 2.0,
        "lake_ratio": 0.05,
        "sqn": 2.1,
        "directional_balance": 0.6,
    }
    assert _passes_real_val_filters(good_m, vf) is True
    assert _passes_real_val_filters({**good_m, "equity_r2": 0.5}, vf) is False
    assert _passes_real_val_filters({**good_m, "k_ratio": 0.5}, vf) is False
    assert _passes_real_val_filters({**good_m, "max_dd_duration_days": 90}, vf) is False
    assert _passes_real_val_filters({**good_m, "ulcer_index": 5.5}, vf) is False
    assert _passes_real_val_filters({**good_m, "lake_ratio": 0.35}, vf) is False
    assert _passes_real_val_filters({**good_m, "sqn": 1.0}, vf) is False
    assert _passes_real_val_filters({**good_m, "directional_balance": 0.1}, vf) is False


def test_oos_lockbox_reveal_and_verify_methodology(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cli_runner = CliRunner()
    cfg_path = tmp_path / "lockbox_exp.yaml"
    runs_dir = tmp_path / "lockbox_runs"
    cfg_path.write_text(
        f"experiment_name: lockbox_test\n"
        f"output_dir: {runs_dir}\n"
        f"instrument: MNQ\n"
        f"data:\n"
        f"  csv_path: data/MNQ_15min_2024_2026_sample.csv\n"
        f"in_sample:\n"
        f"  pct: 0.6\n"
        f"validation:\n"
        f"  enabled: true\n"
        f"  pct: 0.2\n"
        f"test:\n"
        f"  enabled: true\n"
        f"  show_in_report: false\n"
        f"evolution:\n"
        f"  population_size: 10\n"
        f"  generations: 2\n"
        f"  hall_of_fame_size: 4\n"
        f"monte_carlo:\n"
        f"  enabled: true\n"
        f"  simulations: 10\n"
        f"sensitivity:\n"
        f"  enabled: false\n"
        f"top_n_strategies: 2\n"
        f"export_formats: [json]\n"
        f"plotly_include_js: false\n",
        encoding="utf-8",
    )

    # 1. `helixquant run` hides Test (OOS) by default in CLI and report.html
    res_run = cli_runner.invoke(app, ["run", str(cfg_path), "--seed", "123"])
    assert res_run.exit_code == 0, res_run.stdout
    assert "OOS Lockbox active" in res_run.stdout
    assert '"test_metrics"' not in res_run.stdout

    run_dirs = list(runs_dir.iterdir())
    assert len(run_dirs) == 1
    rdir = run_dirs[0]
    html_locked = (rdir / "report.html").read_text(encoding="utf-8")
    assert "OOS Lockbox Mode" in html_locked
    assert "subtab-s1-test" not in html_locked

    # 2. `helixquant report --reveal-oos` reveals Test; `--hide-oos` locks it again
    res_rev = cli_runner.invoke(app, ["report", str(rdir), "--reveal-oos"])
    assert res_rev.exit_code == 0, res_rev.stdout
    html_revealed = (rdir / "report.html").read_text(encoding="utf-8")
    assert "subtab-s1-test" in html_revealed
    assert "Test Net (OOS)" in html_revealed

    res_hide = cli_runner.invoke(app, ["report", str(rdir), "--hide-oos"])
    assert res_hide.exit_code == 0, res_hide.stdout
    html_re_locked = (rdir / "report.html").read_text(encoding="utf-8")
    assert "OOS Lockbox Mode" in html_re_locked
    assert "subtab-s1-test" not in html_re_locked

    # 3. `helixquant verify-methodology --config ... --seeds 2`
    verdict_path = tmp_path / "verdict.json"
    res_vm = cli_runner.invoke(
        app,
        ["verify-methodology", "--config", str(cfg_path), "--seeds", "2", "-o", str(verdict_path)],
    )
    assert res_vm.exit_code == 0, res_vm.stdout
    assert "Methodology OOS Verdict" in res_vm.stdout
    assert "OOS Positive Rate:" in res_vm.stdout
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    assert verdict["runs_evaluated"] == 2
    assert "oos_sharpe" in verdict
    assert "oos_net_profit" in verdict
    assert verdict["lower_ranks_oos_sharpe"] is not None


def test_synthetic_retry_until_top_n_fallback(tmp_path: Path):
    from helixquant import engine as hq_engine
    from helixquant.config import (
        DataConfig,
        EvolutionModel,
        InSampleFiltersModel,
        InSampleModel,
        MonteCarloModel,
        RunConfig,
        SensitivityModel,
        SyntheticFilterModel,
        TestModel,
        ValidationFiltersModel,
        ValidationModel,
    )
    from helixquant.runner import run_experiment

    src = ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"
    mini_csv = tmp_path / "mini.csv"
    with src.open("r", encoding="utf-8") as fin, mini_csv.open("w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i >= 2001:
                break
            fout.write(line)

    bank_file = tmp_path / "mini.hqsynth"
    res_gen = CliRunner().invoke(
        app,
        [
            "generate-synthetic",
            str(mini_csv),
            "-o",
            str(bank_file),
            "-n",
            "3",
            "--keep",
            "0.85",
            "--mode",
            "same_time_of_day",
            "--tick-size",
            "0.25",
            "--seed",
            "99",
        ],
    )
    assert res_gen.exit_code == 0, res_gen.stdout

    retries_seen: list[tuple[int, int]] = []
    cfg = RunConfig(
        experiment_name="retry_fallback",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(
            csv_path=str(mini_csv),
            synthetic_bank_path=str(bank_file),
        ),
        in_sample=InSampleModel(
            pct=0.6,
            filters=InSampleFiltersModel(synthetic=SyntheticFilterModel(enabled=True)),
            strict_discard=True,
        ),
        validation=ValidationModel(
            enabled=True,
            pct=0.2,
            filters=ValidationFiltersModel(
                enabled=True,
                min_trades=99999,
                synthetic=SyntheticFilterModel(enabled=True),
            ),
            strict_discard=True,
        ),
        test=TestModel(enabled=False),
        evolution=EvolutionModel(population_size=8, generations=2, elite_count=1, hall_of_fame_size=3, seed=42),
        monte_carlo=MonteCarloModel(enabled=False),
        sensitivity=SensitivityModel(enabled=False),
        top_n_strategies=3,
        retry_until_top_n=True,
        max_seed_retries=2,
        export_formats=["json"],
        plotly_include_js=False,
    )
    run_dir = run_experiment(
        cfg,
        on_retry=lambda att, max_r, _f, _t, _s: retries_seen.append((att, max_r)),
    )
    assert retries_seen == [(1, 2), (2, 2)]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["seeds_tried"]) == 3
    assert summary["synthetic_fallback_used"] is True
    assert summary["test_enabled"] is False
    assert summary["test_metrics"] is None
    assert summary["top_n_strategies"] == 1
    html_text = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Strict Synthetic Filter Fallback" in html_text
    assert "Test (Out-of-Sample) Disabled" in html_text


def test_unlimited_max_seed_retries_stops_when_top_n_reached(tmp_path, monkeypatch):
    from helixquant.config import (
        BacktestModel,
        DataConfig,
        EvolutionModel,
        InSampleFiltersModel,
        InSampleModel,
        MonteCarloModel,
        RunConfig,
        SensitivityModel,
        SyntheticFilterModel,
        TestModel,
        ValidationFiltersModel,
        ValidationModel,
    )
    from helixquant.runner import run_experiment
    from helixquant import runner as hq_runner

    src = ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"
    csv_path = tmp_path / "mini.csv"
    with src.open("r", encoding="utf-8") as fin, csv_path.open("w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i >= 1501:
                break
            fout.write(line)

    bank_path = tmp_path / "mini.hqsynth"
    res_gen = CliRunner().invoke(
        app,
        ["generate-synthetic", str(csv_path), "-o", str(bank_path), "-n", "3", "--keep", "0.85", "--mode", "same_time_of_day", "--tick-size", "0.25", "--seed", "7"],
    )
    assert res_gen.exit_code == 0, res_gen.stdout

    real_rank = hq_runner._rank_hof_candidates
    calls = {"n": 0}

    def _fake_rank(cfg_arg, hof_arg, bt_cfg, ts, te, vr, sbp):
        calls["n"] += 1
        rows, req_tier, _ = real_rank(cfg_arg, hof_arg, bt_cfg, ts, te, vr, sbp)
        # First attempt yields 0 passing candidates; second attempt returns all as passing tier
        if calls["n"] == 1:
            return [(0, r[1], r[2], r[3], r[4]) for r in rows], 2, True
        return [(2, r[1], r[2], r[3], r[4]) for r in rows], 2, True

    monkeypatch.setattr(hq_runner, "_rank_hof_candidates", _fake_rank)

    retries_seen = []
    cfg = RunConfig(
        experiment_name="unlimited_retries_test",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(csv_path=str(csv_path), synthetic_bank_path=str(bank_path)),
        backtest=BacktestModel(warmup_bars=20),
        in_sample=InSampleModel(
            pct=0.6,
            filters=InSampleFiltersModel(synthetic=SyntheticFilterModel(enabled=True)),
            strict_discard=True,
        ),
        validation=ValidationModel(
            enabled=True,
            pct=0.2,
            filters=ValidationFiltersModel(enabled=False, synthetic=SyntheticFilterModel(enabled=True)),
        ),
        test=TestModel(enabled=False),
        evolution=EvolutionModel(population_size=6, generations=2, elite_count=1, hall_of_fame_size=2, seed=42),
        monte_carlo=MonteCarloModel(enabled=False),
        sensitivity=SensitivityModel(enabled=False),
        top_n_strategies=1,
        retry_until_top_n=True,
        max_seed_retries=None,
        export_formats=["json"],
        plotly_include_js=False,
    )
    run_dir = run_experiment(
        cfg,
        on_retry=lambda att, max_r, _f, _t, _s: retries_seen.append((att, max_r)),
    )
    assert retries_seen == [(1, None)]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["seeds_tried"]) == 2
    assert summary["synthetic_fallback_used"] is False


def test_run_experiment_with_walk_forward_subtab_and_lockbox(tmp_path):
    from helixquant.config import (
        BacktestModel,
        BenchmarksModel,
        DataConfig,
        EvolutionModel,
        InSampleModel,
        MonteCarloModel,
        RunConfig,
        SensitivityModel,
        TestModel,
        ValidationModel,
        WalkForwardModel,
    )
    from helixquant.runner import run_experiment

    src = ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"
    csv_path = tmp_path / "mini_wf.csv"
    with src.open("r", encoding="utf-8") as fin, csv_path.open("w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i >= 2001:
                break
            fout.write(line)

    cfg = RunConfig(
        experiment_name="wf_subtab_test",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(csv_path=str(csv_path)),
        backtest=BacktestModel(warmup_bars=20),
        in_sample=InSampleModel(pct=0.6),
        validation=ValidationModel(enabled=True, pct=0.2),
        test=TestModel(enabled=True, show_in_report=False),
        walk_forward=WalkForwardModel(enabled=True, n_splits=3, train_ratio=0.70, anchored=False),
        evolution=EvolutionModel(population_size=6, generations=2, elite_count=1, hall_of_fame_size=2, seed=42),
        monte_carlo=MonteCarloModel(enabled=False),
        sensitivity=SensitivityModel(enabled=False),
        benchmarks=BenchmarksModel(enabled=False),
        top_n_strategies=1,
        export_formats=["json"],
        plotly_include_js=False,
    )
    run_dir = run_experiment(cfg)
    wf_json_path = run_dir / "strategies" / "rank_01" / "walk_forward.json"
    assert wf_json_path.is_file()
    wf_data = json.loads(wf_json_path.read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    test_start = summary["splits"]["test"][0]
    assert wf_data["n_splits"] == 3
    assert all(f["oos_end"] <= test_start for f in wf_data["folds"])

    html_text = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Walk-Forward</button>" in html_text
    assert "Walk-Forward Summary (Rolling, 3 Folds)" in html_text
    assert "Walk-Forward Folds (IS vs. OOS)" in html_text

    res_rep = CliRunner().invoke(app, ["report", str(run_dir)])
    assert res_rep.exit_code == 0, res_rep.stdout
    assert "Walk-Forward Summary (Rolling, 3 Folds)" in (run_dir / "report.html").read_text(encoding="utf-8")


def test_walk_forward_experiment_artifacts_and_report(tmp_path):
    from helixquant.config import (
        BacktestModel,
        DataConfig,
        EvolutionModel,
        MonteCarloModel,
        RunConfig,
        WalkForwardModel,
    )
    from helixquant.runner import run_walk_forward_experiment

    src = ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"
    csv_path = tmp_path / "mini_wf_cmd.csv"
    with src.open("r", encoding="utf-8") as fin, csv_path.open("w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i >= 2001:
                break
            fout.write(line)

    cfg = RunConfig(
        experiment_name="wf_cmd_test",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(csv_path=str(csv_path)),
        backtest=BacktestModel(warmup_bars=20),
        walk_forward=WalkForwardModel(enabled=True, n_splits=2, train_ratio=0.70, anchored=True),
        evolution=EvolutionModel(population_size=6, generations=2, elite_count=1, hall_of_fame_size=2, seed=42),
        monte_carlo=MonteCarloModel(enabled=False),
        export_formats=["json", "readable"],
        plotly_include_js=False,
    )
    run_dir = run_walk_forward_experiment(cfg)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["initial_capital"] == 25000.0
    assert (run_dir / "report_payload.json").is_file()
    exports = list((run_dir / "exports").glob("*"))
    assert len(exports) == 2

    html_text = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Walk-Forward Summary (Anchored, 2 Folds)" in html_text
    assert "Walk-Forward Folds (IS vs. OOS)" in html_text
    assert "Evolved Rules Per Fold" in html_text
    assert html_text.find("Walk-Forward Summary") < html_text.find("Best Selected Strategy")
    assert "Config (YAML)</button>" in html_text
    assert "HelixQuant Configuration Visual Guide" in html_text

    res_rep = CliRunner().invoke(app, ["report", str(run_dir)])
    assert res_rep.exit_code == 0, res_rep.stdout


def test_run_experiment_with_cross_validation_subtab_and_cli(tmp_path):
    from helixquant.config import (
        BacktestModel,
        BenchmarksModel,
        CrossValidationModel,
        CrossValidationTargetModel,
        DataConfig,
        EvolutionModel,
        InSampleModel,
        MonteCarloModel,
        RunConfig,
        SensitivityModel,
        TestModel,
        ValidationModel,
    )
    from helixquant.runner import run_experiment

    src = ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"
    csv_path = tmp_path / "mini_cv.csv"
    with src.open("r", encoding="utf-8") as fin, csv_path.open("w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i >= 1201:
                break
            fout.write(line)

    cfg = RunConfig(
        experiment_name="cv_subtab_test",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(csv_path=str(csv_path)),
        backtest=BacktestModel(warmup_bars=20),
        in_sample=InSampleModel(pct=0.6),
        validation=ValidationModel(enabled=True, pct=0.2),
        test=TestModel(enabled=True, show_in_report=False),
        evolution=EvolutionModel(population_size=6, generations=2, elite_count=1, hall_of_fame_size=2, seed=42),
        monte_carlo=MonteCarloModel(enabled=False),
        sensitivity=SensitivityModel(enabled=False),
        benchmarks=BenchmarksModel(enabled=False),
        cross_validation=CrossValidationModel(
            enabled=True,
            align_dates=True,
            targets=[
                CrossValidationTargetModel(name="MES 15m", instrument="MES", csv_path=str(csv_path)),
                CrossValidationTargetModel(name="M2K 15m", instrument="M2K", csv_path=str(csv_path)),
            ],
        ),
        top_n_strategies=1,
        export_formats=["json"],
        plotly_include_js=False,
    )
    run_dir = run_experiment(cfg)
    cv_json_path = run_dir / "strategies" / "rank_01" / "cross_validation.json"
    assert cv_json_path.is_file()
    cv_data = json.loads(cv_json_path.read_text(encoding="utf-8"))
    assert cv_data["targets_evaluated"] == 2
    assert cv_data["align_dates"] is True
    assert all(t["bars"] <= 965 for t in cv_data["targets"])  # 80% of 1200 bars (OOS Lockbox respected)

    html_text = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Cross-Market</button>" in html_text
    assert "Market &amp; Timeframe Comparison" in html_text
    assert "Config (YAML)</button>" in html_text
    assert "HelixQuant Configuration Visual Guide" in html_text

    res_rep = CliRunner().invoke(app, ["report", str(run_dir)])
    assert res_rep.exit_code == 0, res_rep.stdout
    assert "Config (YAML)</button>" in (run_dir / "report.html").read_text(encoding="utf-8")

    res_rep_err = CliRunner().invoke(app, ["report", str(run_dir / "report_payload.json")])
    assert res_rep_err.exit_code == 1
    assert "Pass the experiment directory" in res_rep_err.stdout

    # Standalone `helixquant cross-validate` CLI test
    out_html = tmp_path / "cv_cli.html"
    out_json = tmp_path / "cv_cli.json"
    res_cli = CliRunner().invoke(
        app,
        [
            "cross-validate",
            str(run_dir / "best_genome.json"),
            "--target",
            f"MES_15m=MES:{csv_path}",
            "--target",
            f"M2K:{csv_path}",
            "--csv",
            str(csv_path),
            "--instrument",
            "MNQ",
            "--warmup-bars",
            "20",
            "-o",
            str(out_html),
            "--json-out",
            str(out_json),
        ],
    )
    assert res_cli.exit_code == 0, res_cli.stdout
    assert out_html.is_file() and out_json.is_file()
    cli_cv = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_cv["targets_evaluated"] == 2
    assert "Cross-Market / Cross-Timeframe Validation" in out_html.read_text(encoding="utf-8")


def test_sensitivity_six_metrics_and_global_summary_ranking_metric():
    from helixquant.reporting import build_html_report
    from helixquant.reporting.charts import build_sensitivity_chart

    sens = {
        "base_net_profit": 1200.0,
        "base_sharpe": 1.4,
        "base_profit_factor": 1.6,
        "base_max_drawdown_pct": 4.2,
        "base_calmar": 2.1,
        "base_total_trades": 45,
        "profitable_ratio": 1.0,
        "sharpe_stability": 0.95,
        "points": [
            {
                "label": "Indicators -10%",
                "perturbation_pct": -0.1,
                "net_profit": 1000.0,
                "sharpe": 1.2,
                "profit_factor": 1.5,
                "max_drawdown_pct": 5.0,
                "calmar": 1.8,
                "total_trades": 42,
            },
            {
                "label": "Indicators +10%",
                "perturbation_pct": 0.1,
                "net_profit": 1350.0,
                "sharpe": 1.5,
                "profit_factor": 1.7,
                "max_drawdown_pct": 3.8,
                "calmar": 2.3,
                "total_trades": 46,
            },
        ],
    }
    fig = build_sensitivity_chart(sens)
    assert fig is not None
    assert len(fig.data) == 6
    titles = [a.text for a in fig.layout.annotations]
    for expected in [
        "Net Profit ($) Under Perturbation",
        "Sharpe Ratio Under Perturbation",
        "Profit Factor Under Perturbation",
        "Max Drawdown (%) Under Perturbation",
        "Calmar Ratio Under Perturbation",
        "Total Trades Under Perturbation",
    ]:
        assert expected in titles

    genome = {
        "direction": "LongOnly",
        "entry_long": {"kind": "Rising", "series": {"indicator": "SMA", "params": [20.0]}, "bars": 2},
        "risk": {"stop_loss": {"kind": "Ticks", "value": 40}, "take_profit": {"kind": "Ticks", "value": 80}},
    }
    tr = {
        "net_profit": 1200.0,
        "sharpe": 1.4,
        "calmar": 2.1,
        "profit_factor": 1.6,
        "max_drawdown_pct": 4.2,
        "win_rate": 0.55,
        "total_trades": 45,
        "long_trades": 45,
        "short_trades": 0,
    }
    top_strategies = [
        {
            "rank": 1,
            "island_name": "isl_a",
            "fitness": 1.25,
            "genome": genome,
            "train_metrics": tr,
            "val_metrics": None,
            "test_metrics": None,
            "sensitivity": sens,
            "synthetic_summary": {
                "period": "IS (Train)",
                "metric": "calmar",
                "mean": 3.45,
                "std": 0.5,
                "real": 2.1,
                "zscore": -2.70,
                "profitable_pct": 88.0,
            },
            "synthetic_validation": {
                "periods": {
                    "IS (Train)": {
                        "real": {"sharpe": 1.4, "calmar": 2.1},
                        "synthetic": {
                            "sharpe": {"mean": 0.5, "std": 0.2},
                            "calmar": {"mean": 3.45, "std": 0.5},
                            "profitable_pct": 88.0,
                        },
                    }
                }
            },
        }
    ]
    html_str = build_html_report(
        summary={"experiment_name": "test_synth_metric", "synthetic_ranking_metric": "calmar"},
        best_genome=genome,
        top_strategies=top_strategies,
        include_plotlyjs=False,
    )
    assert "Synthetic (IS (Train) &middot; calmar)" in html_str
    assert ">3.45<" in html_str
    assert ">-2.70<" in html_str
    assert ">88%<" in html_str


def test_benchmarks_buy_hold_random_entry_and_dsr():
    from helixquant import engine
    from helixquant.config import BenchmarksModel, DataConfig, RunConfig
    from helixquant.reporting import build_html_report

    rc = RunConfig(
        data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"),
        benchmarks=BenchmarksModel(enabled=True, random_entry_simulations=20, seed="random"),
    ).resolve_seeds()
    assert isinstance(rc.benchmarks.seed, int) and rc.benchmarks.seed > 0

    genome = {
        "direction": "LongOnly",
        "entry_long": {"Cmp": {"left": {"indicator": "Close", "params": [], "shift": 0}, "op": "Gt", "right": {"Series": {"indicator": "SMA", "params": [20.0], "shift": 0}}}},
        "risk": {"stop_loss": {"Ticks": 40}, "take_profit": {"Ticks": 80}},
        "session": {"entry_start_min": 570, "entry_end_min": 945, "eod_flat_min": 960, "allowed_days_mask": 31},
    }
    bt_cfg = {
        "instrument": {"symbol": "MNQ", "tick_size": 0.25, "point_value": 2.0, "commission_per_side": 0.95, "slippage_ticks": 1},
        "initial_capital": 25000.0,
        "contracts": 1,
        "warmup_bars": 60,
        "record_trades": True,
        "record_equity": True,
    }
    csv_path = str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv")
    bt = engine.run_backtest(csv_path, genome, bt_cfg, start_idx=0, end_idx=4000)
    bench = engine.run_benchmarks(
        csv_path,
        genome,
        bt_cfg,
        {"random_entry_simulations": 25, "seed": 42, "total_evaluations": 1000},
        start_idx=0,
        end_idx=4000,
    )
    assert bench["buy_and_hold"] is not None
    assert bench["dsr"] is not None
    assert bench["random_entry"]["simulations"] == 25

    html_str = build_html_report(
        summary={"experiment_name": "bench_html"},
        best_genome=genome,
        top_strategies=[
            {
                "rank": 1,
                "fitness": 0.5,
                "genome": genome,
                "train_metrics": bt["metrics"],
                "split_bundles": {
                    "train": {
                        "metrics": bt["metrics"],
                        "equity_segments": [("IS (Train)", bt["equity_curve"], "#1f77b4")],
                        "trades": bt["trades"],
                        "benchmarks": bench,
                    }
                },
            }
        ],
        include_plotlyjs=False,
    )
    assert "Deflated Sharpe (DSR)" in html_str
    assert "vs Buy &amp; Hold" in html_str
    assert "Random Entry (Median P50)" in html_str
    assert "Random Entry Benchmark" in html_str
    assert html_str.index("Directional Statistics") < html_str.index("Benchmarks &amp; Anti-Overfitting")


def test_benchmarks_runner_end_to_end_and_lockbox(tmp_path: Path):
    from typer.testing import CliRunner
    from helixquant.cli import app
    from helixquant.config import (
        BenchmarksModel,
        DataConfig,
        EvolutionModel,
        InSampleFiltersModel,
        InSampleModel,
        MonteCarloModel,
        RunConfig,
        SensitivityModel,
        SyntheticFilterModel,
        TestModel,
        ValidationModel,
    )
    from helixquant.runner import run_experiment

    src_lines = (ROOT / "data" / "MNQ_15min_2024_2026_sample.csv").read_text(encoding="utf-8").splitlines()
    mini_csv = tmp_path / "mini_mnq.csv"
    mini_csv.write_text("\n".join(src_lines[:2001]) + "\n", encoding="utf-8")

    cfg = RunConfig(
        experiment_name="bench_e2e",
        output_dir=str(tmp_path / "runs"),
        instrument="MNQ",
        data=DataConfig(csv_path=str(mini_csv)),
        in_sample=InSampleModel(pct=0.6),
        validation=ValidationModel(enabled=True, pct=0.2),
        test=TestModel(enabled=True, show_in_report=False),
        evolution=EvolutionModel(population_size=6, generations=2, elite_count=1, hall_of_fame_size=2, seed=42),
        monte_carlo=MonteCarloModel(enabled=False),
        sensitivity=SensitivityModel(enabled=False),
        benchmarks=BenchmarksModel(enabled=True, random_entry_simulations=15, seed=7),
        top_n_strategies=1,
        export_formats=["json"],
        plotly_include_js=False,
    )
    run_dir = run_experiment(cfg)
    bench_json = run_dir / "strategies" / "rank_01" / "benchmarks.json"
    assert bench_json.is_file()

    payload = json.loads((run_dir / "report_payload.json").read_text(encoding="utf-8"))
    bundles = payload["top_strategies"][0]["split_bundles"]
    assert bundles["train"]["benchmarks"]["dsr"]["total_evaluations"] > 1
    assert bundles["val"]["benchmarks"]["dsr"]["total_evaluations"] == 1
    assert bundles["test"]["benchmarks"]["dsr"]["total_evaluations"] == 1

    locked_html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Test (Holdout)" not in locked_html

    cli_runner = CliRunner()
    res = cli_runner.invoke(app, ["report", str(run_dir), "--reveal-oos"])
    assert res.exit_code == 0, res.stdout
    unlocked_html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Test (Holdout)" in unlocked_html
    assert unlocked_html.count("Benchmarks &amp; Anti-Overfitting") >= 3


def test_live_metrics_formatting_and_history_best_metrics():
    from helixquant.cli import _format_live_generation_description

    sample_stats = {
        "generation": 4,
        "best_fitness": 1.2345,
        "avg_fitness": 0.4567,
        "best_sharpe": 2.15,
        "best_net_profit": 4200.0,
        "best_max_dd_pct": 6.4,
        "best_trades": 48,
        "avg_nodes": 7.25,
        "fresh_blood_injected": 3,
        "best_metrics": {
            "sharpe": 2.15,
            "net_profit": 4200.0,
            "profit_factor": 1.85,
            "equity_r2": 0.94,
            "max_drawdown_pct": 6.4,
            "win_rate": 0.55,
            "monthly_win_rate": 0.75,
            "total_trades": 48,
        },
    }

    default_desc = _format_live_generation_description(sample_stats, 20, ["fitness", "sharpe", "trades"])
    assert default_desc == "Gen 5/20 | Fit=1.234 | Sharpe=2.15 | Trades=48"

    custom_desc = _format_live_generation_description(
        sample_stats,
        20,
        ["fitness", "net_profit", "profit_factor", "equity_r2", "max_drawdown_pct", "win_rate", "monthly_win_rate", "avg_nodes", "fresh_blood", "trades"],
    )
    assert custom_desc == "Gen 5/20 | Fit=1.234 | Net=$4,200 | PF=1.85 | R2=0.94 | DD=6.4% | WR=55.0% | MoWR=75.0% | Nodes=7.2 | FB=3 | Trades=48"


def test_cli_explain_generates_visual_config_html(tmp_path):
    runner = CliRunner()
    out_html = tmp_path / "explained.html"
    res = runner.invoke(
        app,
        ["explain", str(ROOT / "configs" / "mnq_15m_islands.yaml"), "-o", str(out_html)],
    )
    assert res.exit_code == 0, res.stdout
    assert out_html.is_file()
    content = out_html.read_text(encoding="utf-8")
    assert "HelixQuant Configuration Visual Guide" in content
    assert "1. Instrument, Capital" in content
    assert "4. Evolution, Islands &amp; Indicator Domains" in content
    assert "6. Automated Configuration Diagnostics" in content
    assert "Active Series by Semantic Domain" in content
    assert "Scalar Fitness Weights" in content or "NSGA-II Objective" in content


def test_dataset_date_range_filtering_run_and_walk_forward(tmp_path):
    import json
    from helixquant.config import (
        BacktestModel,
        DataConfig,
        EvolutionModel,
        InSampleModel,
        RunConfig,
        ValidationModel,
        WalkForwardModel,
    )
    from helixquant.runner import resolve_csv_date_bounds, run_experiment, run_walk_forward_experiment

    csv_path = str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv")
    range_s, range_e, total_csv = resolve_csv_date_bounds(
        csv_path, "2024-06-01", "2025-03-01", min_bars=200
    )
    assert 0 < range_s < range_e < total_csv

    cfg = RunConfig(
        experiment_name="date_filter_test",
        output_dir=str(tmp_path / "runs"),
        data=DataConfig(
            csv_path=csv_path,
            symbol="MNQ",
            start_date="2024-06-01",
            end_date="2025-03-01",
        ),
        backtest=BacktestModel(warmup_bars=30),
        in_sample=InSampleModel(pct=0.6),
        validation=ValidationModel(enabled=True, pct=0.2),
        evolution=EvolutionModel(population_size=8, generations=2, seed=42),
        walk_forward=WalkForwardModel(enabled=True, n_splits=3, train_ratio=0.6),
        top_n_strategies=1,
        retry_until_top_n=False,
    )
    run_dir = run_experiment(cfg)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    splits = summary["splits"]
    assert tuple(splits["range"]) == (range_s, range_e)
    assert splits["total_csv_bars"] == total_csv
    assert splits["total_bars"] == range_e - range_s
    assert splits["train"][0] == range_s
    assert splits["test"][1] == range_e

    wf_strat = json.loads((run_dir / "strategies" / "rank_01" / "walk_forward.json").read_text(encoding="utf-8"))
    assert wf_strat["n_splits"] >= 1
    assert wf_strat["folds"][0]["is_start"] >= range_s
    assert wf_strat["folds"][-1]["oos_end"] <= splits["test"][0]

    wf_dir = run_walk_forward_experiment(cfg)
    wf_full = json.loads((wf_dir / "walk_forward.json").read_text(encoding="utf-8"))
    assert len(wf_full["folds"]) == 3
    assert wf_full["folds"][0]["train_start"] == 0
    assert 0 < wf_full["folds"][-1]["test_end"] <= (range_e - range_s)
