from pathlib import Path
import pytest

from genetrader.config import DataConfig, load_instrument_presets, load_run_config


ROOT = Path(__file__).resolve().parents[2]


def test_load_sample_configs():
    cfg_quick = load_run_config(ROOT / "configs" / "mnq_60m_quick.yaml")
    inst_mnq = cfg_quick.resolve_instrument(ROOT / "configs" / "instruments.yaml")
    assert inst_mnq.symbol == "MNQ"
    assert inst_mnq.tick_size == 0.25
    assert inst_mnq.point_value == 2.0

    cfg_mes = load_run_config(ROOT / "configs" / "mes_15m_default.yaml")
    inst_mes = cfg_mes.resolve_instrument(ROOT / "configs" / "instruments.yaml")
    assert inst_mes.symbol == "MES"
    assert inst_mes.point_value == 5.0
    assert cfg_mes.fitness.mode == "nsga2"


def test_invalid_splits_rejected():
    with pytest.raises(ValueError):
        DataConfig(csv_path="data/MES_PriceData_15min.csv", train_pct=0.8, val_pct=0.25)


def test_symmetric_direction_valid():
    from genetrader.config import GrammarModel
    gm = GrammarModel(direction="LongShortSymmetric")
    assert gm.direction == "LongShortSymmetric"


def test_instrument_presets():
    presets = load_instrument_presets(ROOT / "configs" / "instruments.yaml")
    assert set(["MES", "MNQ", "ES", "NQ"]).issubset(presets.keys())


def test_islands_config_partial_merge():
    cfg = load_run_config(ROOT / "configs" / "mnq_60m_islands.yaml")
    assert cfg.islands.enabled is True
    assert len(cfg.islands.islands) == 3
    rust_dict = cfg.to_rust_evolution_dict(ROOT / "configs" / "instruments.yaml")
    isl_payload = rust_dict["islands"]
    assert isl_payload["topology"] == "ring"
    assert isl_payload["migration_mode"] == "crossover"
    # Partial grammar merge keeps base eod_flat_min while overriding enabled_indicators
    trend_g = isl_payload["islands"][0]["grammar"]
    assert trend_g["eod_flat_min"] == 960
    assert "EMA" in trend_g["enabled_indicators"]
    # Explorer/breakout island without fitness override keeps None (inherits base in Rust)
    assert isl_payload["islands"][2]["fitness"] is None


def test_fresh_blood_and_stagnation_serialization():
    from genetrader.config import RunConfig, DataConfig, EvolutionModel, IslandsModel, IslandSpecModel

    rc = RunConfig(
        data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"),
        evolution=EvolutionModel(
            fresh_blood_interval=5,
            fresh_blood_ratio=0.20,
            stagnation_generations=10,
            stagnation_replace_ratio=0.50,
        ),
        islands=IslandsModel(
            enabled=True,
            islands=[
                IslandSpecModel(name="trend", fresh_blood_interval=3, stagnation_generations=8),
                IslandSpecModel(name="explorer"),
            ],
        ),
    )
    d = rc.to_rust_evolution_dict(ROOT / "configs" / "instruments.yaml")
    assert d["fresh_blood_interval"] == 5
    assert d["fresh_blood_ratio"] == 0.20
    assert d["stagnation_generations"] == 10
    assert d["stagnation_replace_ratio"] == 0.50
    assert d["islands"]["islands"][0]["fresh_blood_interval"] == 3
    assert d["islands"]["islands"][0]["stagnation_generations"] == 8
    assert d["islands"]["islands"][1]["fresh_blood_interval"] is None


def test_top_n_strategies_validation():
    from genetrader.config import RunConfig, DataConfig
    rc_default = RunConfig(data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"))
    assert rc_default.top_n_strategies == 5
    rc_custom = RunConfig(data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"), top_n_strategies=3)
    assert rc_custom.top_n_strategies == 3
    with pytest.raises(ValueError):
        RunConfig(data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"), top_n_strategies=0)


def test_random_seed_parsing_and_resolution():
    from genetrader.config import DataConfig, EvolutionModel, MonteCarloModel, RunConfig

    assert EvolutionModel(seed=None).seed is None
    assert EvolutionModel(seed="random").seed is None
    assert EvolutionModel(seed="RANDOM").seed is None
    assert EvolutionModel(seed="12345").seed == 12345
    assert MonteCarloModel(seed=None).seed is None
    assert MonteCarloModel(seed="random").seed is None

    for bad in (True, -5, "not_a_seed"):
        with pytest.raises(ValueError):
            EvolutionModel(seed=bad)

    rc = RunConfig(
        data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"),
        evolution=EvolutionModel(seed=None),
        monte_carlo=MonteCarloModel(seed="random"),
    )
    r1 = rc.resolve_seeds()
    r2 = rc.resolve_seeds()
    assert rc.evolution.seed is None
    assert rc.monte_carlo.seed is None
    assert isinstance(r1.evolution.seed, int) and 1 <= r1.evolution.seed < 2**53
    assert isinstance(r1.monte_carlo.seed, int) and 1 <= r1.monte_carlo.seed < 2**53
    assert isinstance(r2.evolution.seed, int) and 1 <= r2.evolution.seed < 2**53
    assert r1.evolution.seed != r2.evolution.seed

    rust_dict = rc.to_rust_evolution_dict(ROOT / "configs" / "instruments.yaml")
    assert isinstance(rust_dict["seed"], int)
    assert 1 <= rust_dict["seed"] < 2**53
