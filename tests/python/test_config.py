from pathlib import Path
import pytest

from helixquant.config import DataConfig, load_instrument_presets, load_run_config


ROOT = Path(__file__).resolve().parents[2]


def test_load_sample_configs():
    cfg_quick = load_run_config(ROOT / "configs" / "mnq_15m_quick.yaml")
    inst_mnq = cfg_quick.resolve_instrument(ROOT / "configs" / "instruments.yaml")
    assert inst_mnq.symbol == "MNQ"
    assert inst_mnq.tick_size == 0.25
    assert inst_mnq.point_value == 2.0

    cfg_islands = load_run_config(ROOT / "configs" / "mnq_15m_islands.yaml")
    assert cfg_islands.islands.enabled is True
    assert len(cfg_islands.islands.islands) == 3


def test_invalid_splits_rejected():
    from helixquant.config import InSampleModel, RunConfig, TestModel, ValidationModel

    # 0.75 + 0.25 = 1.0 is valid when test.enabled=False
    rc_ok = RunConfig(
        data=DataConfig(csv_path="data/MES_PriceData_15min.csv"),
        in_sample=InSampleModel(pct=0.75),
        validation=ValidationModel(enabled=True, pct=0.25),
        test=TestModel(enabled=False),
    )
    assert rc_ok.in_sample.pct + rc_ok.effective_val_pct == 1.0

    # 1.0 in IS is valid when validation.enabled=False and test.enabled=False
    rc_full_is = RunConfig(
        data=DataConfig(csv_path="data/MES_PriceData_15min.csv"),
        in_sample=InSampleModel(pct=1.0),
        validation=ValidationModel(enabled=False, pct=0.25),
        test=TestModel(enabled=False),
    )
    assert rc_full_is.in_sample.pct == 1.0
    assert rc_full_is.effective_val_pct == 0.0

    # Rejected when test.enabled=True or sum > 1.0
    with pytest.raises(ValueError):
        RunConfig(
            data=DataConfig(csv_path="data/MES_PriceData_15min.csv"),
            in_sample=InSampleModel(pct=0.75),
            validation=ValidationModel(enabled=True, pct=0.25),
            test=TestModel(enabled=True),
        )
    with pytest.raises(ValueError):
        RunConfig(
            data=DataConfig(csv_path="data/MES_PriceData_15min.csv"),
            in_sample=InSampleModel(pct=0.8),
            validation=ValidationModel(enabled=True, pct=0.25),
        )


def test_symmetric_direction_valid():
    from helixquant.config import GrammarModel
    gm = GrammarModel(direction="LongShortSymmetric")
    assert gm.direction == "LongShortSymmetric"


def test_instrument_presets():
    presets = load_instrument_presets(ROOT / "configs" / "instruments.yaml")
    assert set(["MES", "MNQ", "ES", "NQ", "MBT", "BTC", "BTCUSD", "SPY"]).issubset(presets.keys())


def test_islands_config_partial_merge():
    cfg = load_run_config(ROOT / "configs" / "mnq_15m_islands.yaml")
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
    from helixquant.config import RunConfig, DataConfig, EvolutionModel, IslandsModel, IslandSpecModel

    rc = RunConfig(
        data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"),
        evolution=EvolutionModel(
            fresh_blood_interval=5,
            fresh_blood_ratio=0.20,
            stagnation_generations=10,
            stagnation_replace_ratio=0.50,
            initial_population_multiplier=4.0,
        ),
        islands=IslandsModel(
            enabled=True,
            islands=[
                IslandSpecModel(
                    name="trend",
                    fresh_blood_interval=3,
                    stagnation_generations=8,
                    initial_population_multiplier=6.0,
                ),
                IslandSpecModel(name="explorer"),
            ],
        ),
    )
    d = rc.to_rust_evolution_dict(ROOT / "configs" / "instruments.yaml")
    assert d["fresh_blood_interval"] == 5
    assert d["fresh_blood_ratio"] == 0.20
    assert d["stagnation_generations"] == 10
    assert d["stagnation_replace_ratio"] == 0.50
    assert d["initial_population_multiplier"] == 4.0
    assert d["islands"]["islands"][0]["fresh_blood_interval"] == 3
    assert d["islands"]["islands"][0]["stagnation_generations"] == 8
    assert d["islands"]["islands"][0]["initial_population_multiplier"] == 6.0
    assert d["islands"]["islands"][1]["fresh_blood_interval"] is None
    assert d["islands"]["islands"][1]["initial_population_multiplier"] is None

    with pytest.raises(ValueError, match="initial_population_multiplier"):
        EvolutionModel(initial_population_multiplier=0.5)
    with pytest.raises(ValueError, match="initial_population_multiplier"):
        IslandSpecModel(name="bad", initial_population_multiplier=0.8)


def test_top_n_strategies_validation():
    from helixquant.config import RunConfig, DataConfig
    rc_default = RunConfig(data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"))
    assert rc_default.top_n_strategies == 5
    rc_custom = RunConfig(data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"), top_n_strategies=3)
    assert rc_custom.top_n_strategies == 3
    with pytest.raises(ValueError):
        RunConfig(data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"), top_n_strategies=0)

    rc_corr = RunConfig(
        data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"),
        top_n_dedup_rules=False,
        top_n_max_correlation=0.75,
    )
    assert rc_corr.top_n_dedup_rules is False
    assert rc_corr.top_n_max_correlation == 0.75
    rc_corr_none = RunConfig(
        data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"),
        top_n_max_correlation=None,
    )
    assert rc_corr_none.top_n_max_correlation is None
    with pytest.raises(ValueError):
        RunConfig(data=DataConfig(csv_path="data/MNQ_PriceData_60min.csv"), top_n_max_correlation=1.2)


def test_extended_fitness_metrics_accepted():
    from helixquant.config import FitnessModel, ScalarWeightModel

    new_metrics = [
        "martin_ratio",
        "lake_ratio",
        "recovery_factor",
        "k_ratio",
        "omega_ratio",
        "tail_ratio",
        "max_dd_duration_days",
        "monthly_win_rate",
        "directional_balance",
        "payoff_ratio",
    ]
    fm = FitnessModel(
        scalar_weights=[ScalarWeightModel(metric=m, weight=0.1) for m in new_metrics]
    )
    assert len(fm.scalar_weights) == len(new_metrics)


def test_synthetic_validation_config_options():
    from helixquant.config import (
        InSampleFiltersModel,
        InSampleModel,
        RunConfig,
        SyntheticFilterModel,
        TestModel,
        ValidationFiltersModel,
        ValidationModel,
    )

    sf = SyntheticFilterModel(
        enabled=True,
        ranking_mode="zscore",
        ranking_metric="calmar",
        max_zscore=1.25,
        min_trades=10,
        min_pf_quantile="p25",
        min_pf=1.05,
    )
    assert sf.ranking_mode == "zscore"
    assert sf.ranking_metric == "calmar"
    assert sf.max_zscore == 1.25
    assert sf.min_pf_quantile == "p25"
    assert sf.min_pf == 1.05

    is_flt = InSampleFiltersModel(
        min_trades=30,
        max_drawdown_pct=25.0,
        min_profit_factor=1.0,
        min_equity_r2=0.80,
        min_k_ratio=1.2,
        max_dd_duration_days=90,
        max_ulcer_index=5.0,
        max_lake_ratio=0.15,
        min_sqn=1.5,
        min_directional_balance=0.30,
    )
    assert is_flt.min_profit_factor == 1.0
    assert is_flt.min_equity_r2 == 0.80
    assert is_flt.max_dd_duration_days == 90
    assert InSampleFiltersModel().min_equity_r2 is None
    with pytest.raises(ValueError, match="min_profit_factor"):
        InSampleFiltersModel(min_profit_factor=-0.1)
    with pytest.raises(ValueError, match="min_equity_r2"):
        InSampleFiltersModel(min_equity_r2=1.5)
    with pytest.raises(ValueError, match="min_directional_balance"):
        InSampleFiltersModel(min_directional_balance=-0.1)

    val_cfg = ValidationModel(
        enabled=True,
        pct=0.2,
        filters=ValidationFiltersModel(
            enabled=True,
            min_profit_factor=1.1,
            min_net_profit=0.0,
            min_sharpe=0.5,
            min_calmar=0.5,
            max_drawdown_pct=25.0,
            synthetic=sf,
        ),
        strict_discard=True,
    )
    assert val_cfg.strict_discard is True

    is_cfg = InSampleModel(
        pct=0.6,
        strict_discard=True,
    )
    assert is_cfg.strict_discard is True

    rc_retry = RunConfig(
        data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"),
        retry_until_top_n=True,
        max_seed_retries=25,
    )
    assert rc_retry.retry_until_top_n is True
    assert rc_retry.max_seed_retries == 25

    with pytest.raises(ValueError, match="synthetic_bank_path"):
        RunConfig(
            data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"),
            in_sample=InSampleModel(pct=0.6),
            validation=val_cfg,
            test=TestModel(enabled=False),
        )
    with pytest.raises(ValueError, match="min_pf"):
        SyntheticFilterModel(min_pf=0.0)
    with pytest.raises(ValueError, match="max_zscore"):
        SyntheticFilterModel(max_zscore=0.0)


def test_random_seed_parsing_and_resolution():
    from helixquant.config import DataConfig, EvolutionModel, MonteCarloModel, RunConfig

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


def test_hhmm_session_hours_aliases_and_presets():
    from helixquant.config import DataConfig, GrammarModel, IslandSpecModel, IslandsModel, RunConfig

    gm = GrammarModel(entry_start="09:30", entry_end="15:45", eod_flat="16:00")
    assert gm.entry_start_min == 570
    assert gm.entry_end_min == 945
    assert gm.eod_flat_min == 960

    gm_direct = GrammarModel(entry_start_min="08:15", entry_end_min="15:30", eod_flat_min=None)
    assert gm_direct.entry_start_min == 495
    assert gm_direct.entry_end_min == 930
    assert gm_direct.eod_flat_min is None

    gm_preset = GrammarModel(session_preset="RTH")
    assert gm_preset.entry_start_min == 570
    assert gm_preset.entry_end_min == 945
    assert gm_preset.eod_flat_min == 960

    gm_override = GrammarModel(session_preset="RTH", eod_flat=None)
    assert gm_override.eod_flat_min is None

    for bad_kwargs in (
        {"entry_start": "09:30", "entry_start_min": 570},
        {"entry_start": "25:00"},
        {"entry_end": "09:60"},
        {"eod_flat": "not_a_time"},
        {"session_preset": "UNKNOWN_PRESET"},
    ):
        with pytest.raises(ValueError):
            GrammarModel(**bad_kwargs)

    rc = RunConfig(
        data=DataConfig(csv_path=str(ROOT / "data" / "MNQ_PriceData_60min.csv")),
        grammar=GrammarModel(session_preset="NY_AM"),
        islands=IslandsModel(
            enabled=True,
            islands=[
                IslandSpecModel(name="a", grammar={"entry_start": "10:00", "entry_end": "14:00"}),
                IslandSpecModel(name="b"),
            ],
        ),
    )
    d = rc.to_rust_evolution_dict(ROOT / "configs" / "instruments.yaml")
    assert "session_preset" not in d["grammar"]
    assert d["grammar"]["entry_start_min"] == 570
    assert d["islands"]["islands"][0]["grammar"]["entry_start_min"] == 600
    assert d["islands"]["islands"][0]["grammar"]["entry_end_min"] == 840


def test_strict_yaml_validation_rejects_typos_and_bad_values(tmp_path: Path):
    from pydantic import ValidationError
    from helixquant.config import (
        DataConfig,
        EvolutionModel,
        GrammarModel,
        RunConfig,
        ScalarWeightModel,
        validate_run_config_environment,
    )

    with pytest.raises(ValidationError):
        EvolutionModel(crossover_prop=0.75)  # misspelled key

    with pytest.raises(ValidationError):
        ScalarWeightModel(metric="bogus_metric", weight=1.0)

    with pytest.raises(ValidationError):
        GrammarModel(sl_ticks_range=(100, 10))

    with pytest.raises(ValidationError):
        EvolutionModel(population_size=10, elite_count=10)

    bad_ind_cfg = RunConfig(
        data=DataConfig(csv_path=str(ROOT / "data" / "MNQ_PriceData_60min.csv")),
        grammar=GrammarModel(enabled_indicators=["Close", "NotAnIndicator"]),
    )
    with pytest.raises(ValueError, match="enabled_indicators"):
        validate_run_config_environment(bad_ind_cfg, check_csv=False, instruments_yaml=ROOT / "configs" / "instruments.yaml")

    missing_csv_cfg = RunConfig(
        data=DataConfig(csv_path=str(tmp_path / "does_not_exist.csv")),
    )
    with pytest.raises(FileNotFoundError):
        validate_run_config_environment(missing_csv_cfg, check_csv=True, instruments_yaml=ROOT / "configs" / "instruments.yaml")

    ok_cfg = load_run_config(ROOT / "configs" / "mnq_15m_quick.yaml")
    meta = validate_run_config_environment(ok_cfg, check_csv=False, instruments_yaml=ROOT / "configs" / "instruments.yaml")
    assert meta["instrument"] == "MNQ"


def test_entry_windows_pure_time_exit_and_outlier_frequency_filters():
    from pydantic import ValidationError
    from helixquant.config import GrammarModel, InSampleFiltersModel, InSampleModel, RunConfig

    gm = GrammarModel(
        entry_windows=["09:30-11:30", "14:00-15:30"],
        max_bars_range=(4, 24),
        allow_pure_time_exit=True,
    )
    assert gm.entry_windows == [(570, 690), (840, 930)]
    assert gm.allow_pure_time_exit is True

    rc = RunConfig(
        data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"),
        grammar=gm,
        in_sample=InSampleModel(
            filters=InSampleFiltersModel(
                max_outlier_dependency_pct=40.0,
                min_trades_per_year=30.0,
                max_trades_per_year=500.0,
            )
        ),
    )
    rust_dict = rc.to_rust_evolution_dict(ROOT / "configs" / "instruments.yaml")
    assert rust_dict["grammar"]["entry_windows"] == [(570, 690), (840, 930)]
    assert rust_dict["grammar"]["allow_pure_time_exit"] is True
    assert rust_dict["fitness"]["max_outlier_dependency_pct"] == 40.0
    assert rust_dict["fitness"]["min_trades_per_year"] == 30.0
    assert rust_dict["fitness"]["max_trades_per_year"] == 500.0

    with pytest.raises(ValidationError):
        GrammarModel(entry_windows=["09:30"])  # missing '-'

    with pytest.raises(ValidationError):
        InSampleFiltersModel(min_trades_per_year=200.0, max_trades_per_year=50.0)


def test_evolution_live_metrics_validation():
    from pydantic import ValidationError
    from helixquant.config import EvolutionModel

    ev_default = EvolutionModel()
    assert ev_default.live_metrics == ["fitness", "sharpe", "trades"]

    ev_custom = EvolutionModel(
        live_metrics=[" Fitness ", "NET_PROFIT", "profit_factor", "equity_r2", "max_drawdown_pct", "trades"]
    )
    assert ev_custom.live_metrics == [
        "fitness",
        "net_profit",
        "profit_factor",
        "equity_r2",
        "max_drawdown_pct",
        "trades",
    ]

    with pytest.raises(ValidationError):
        EvolutionModel(live_metrics=["fitness", "nonexistent_metric"])


def test_max_seed_retries_supports_unlimited_and_unbounded_ints():
    from pydantic import ValidationError
    from helixquant.config import DataConfig, RunConfig

    rc_none = RunConfig(data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"), max_seed_retries=None)
    assert rc_none.max_seed_retries is None

    rc_unlim = RunConfig(data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"), max_seed_retries="unlimited")
    assert rc_unlim.max_seed_retries is None

    rc_null_str = RunConfig(data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"), max_seed_retries="null")
    assert rc_null_str.max_seed_retries is None

    rc_big = RunConfig(data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"), max_seed_retries=5000)
    assert rc_big.max_seed_retries == 5000

    with pytest.raises(ValidationError):
        RunConfig(data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"), max_seed_retries=-1)


def test_cross_validation_config_and_env_validation(tmp_path):
    from helixquant.config import (
        CrossValidationModel,
        CrossValidationTargetModel,
        DataConfig,
        RunConfig,
        validate_run_config_environment,
    )

    rc = RunConfig(
        data=DataConfig(csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv")),
        cross_validation=CrossValidationModel(
            enabled=True,
            align_dates=True,
            targets=[
                CrossValidationTargetModel(
                    name="MES 15m",
                    instrument="MES",
                    csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"),
                )
            ],
        ),
    )
    assert rc.cross_validation.targets[0].resolve_instrument(ROOT / "configs" / "instruments.yaml").symbol == "MES"
    meta = validate_run_config_environment(rc, check_csv=True, instruments_yaml=ROOT / "configs" / "instruments.yaml")
    assert meta["instrument"] == "MES"

    rc_bad = RunConfig(
        data=DataConfig(csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv")),
        cross_validation=CrossValidationModel(
            enabled=True,
            targets=[
                CrossValidationTargetModel(instrument="MES", csv_path=str(tmp_path / "missing.csv"))
            ],
        ),
    )
    with pytest.raises(FileNotFoundError):
        validate_run_config_environment(rc_bad, check_csv=True, instruments_yaml=ROOT / "configs" / "instruments.yaml")


def test_data_date_range_validation():
    from pydantic import ValidationError
    from helixquant.config import DataConfig, RunConfig, validate_run_config_environment

    d_ok = DataConfig(
        csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"),
        start_date="2024-06-01",
        end_date="2025-06-30 16:00:00",
    )
    assert d_ok.start_date == "2024-06-01"
    assert d_ok.end_date == "2025-06-30 16:00:00"

    d_blank = DataConfig(csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"), start_date="  ", end_date="")
    assert d_blank.start_date is None
    assert d_blank.end_date is None

    with pytest.raises(ValidationError):
        DataConfig(csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"), start_date="not-a-date")

    with pytest.raises(ValidationError):
        DataConfig(
            csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"),
            start_date="2025-06-01",
            end_date="2024-06-01",
        )

    rc_tiny = RunConfig(
        data=DataConfig(
            csv_path=str(ROOT / "data" / "MNQ_15min_2024_2026_sample.csv"),
            start_date="2030-01-01",
            end_date="2030-01-10",
        )
    )
    with pytest.raises(ValueError, match="matched only 0 bars"):
        validate_run_config_environment(rc_tiny, check_csv=True, instruments_yaml=ROOT / "configs" / "instruments.yaml")


def test_allow_tick_stops_validation_and_serialization():
    from pydantic import ValidationError
    from helixquant.config import DataConfig, GrammarModel, RunConfig

    rc_atr_only = RunConfig(
        data=DataConfig(csv_path="data/MNQ_15min_2024_2026_sample.csv"),
        grammar=GrammarModel(allow_tick_stops=False, allow_atr_stops=True),
    )
    evo = rc_atr_only.to_rust_evolution_dict()
    assert evo["grammar"]["allow_tick_stops"] is False
    assert evo["grammar"]["allow_atr_stops"] is True

    with pytest.raises(ValidationError, match="allow_tick_stops or allow_atr_stops"):
        GrammarModel(allow_tick_stops=False, allow_atr_stops=False)

    g_time = GrammarModel(
        allow_tick_stops=False,
        allow_atr_stops=False,
        allow_pure_time_exit=True,
        max_bars_range=(10, 40),
    )
    assert g_time.allow_tick_stops is False
