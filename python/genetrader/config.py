from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


def generate_random_seed() -> int:
    """Return a positive random seed safe across Python, Rust u64, YAML, and JSON."""
    return secrets.randbelow(2**53 - 1) + 1


def parse_seed_value(v: Any) -> int | None:
    """Parse an integer seed or random-seed sentinel ('random', 'auto', 'none', null)."""
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError("seed must be a non-negative integer, 'random', or null")
    if isinstance(v, int):
        if v < 0 or v >= 2**64:
            raise ValueError("seed must be between 0 and 2**64 - 1")
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"random", "auto", "none", ""}:
            return None
        try:
            n = int(s)
        except ValueError as exc:
            raise ValueError(
                f"Invalid seed value: {v!r}. Use a non-negative integer, 'random', or null."
            ) from exc
        if n < 0 or n >= 2**64:
            raise ValueError(
                f"Invalid seed value: {v!r}. Use a non-negative integer, 'random', or null."
            )
        return n
    raise ValueError(f"Invalid seed value: {v!r}. Use a non-negative integer, 'random', or null.")


class InstrumentConfig(BaseModel):
    symbol: str = "MES"
    tick_size: float = 0.25
    point_value: float = 5.0
    commission_per_side: float = 0.62
    slippage_ticks: int = 1


class DataConfig(BaseModel):
    csv_path: str
    symbol: str | None = None
    train_pct: float = 0.60
    val_pct: float = 0.20
    # test_pct is implicitly 1.0 - train_pct - val_pct

    @model_validator(mode="after")
    def _validate_splits(self) -> "DataConfig":
        if self.train_pct <= 0.0 or self.val_pct < 0.0 or (self.train_pct + self.val_pct) >= 1.0:
            raise ValueError(
                f"Invalid data split percentages: train_pct={self.train_pct}, val_pct={self.val_pct}"
            )
        return self


class GrammarModel(BaseModel):
    max_depth: int = 4
    max_nodes: int = 15
    max_shift: int = 3
    allow_exit_rules: bool = False
    direction: Literal["LongOnly", "ShortOnly", "LongShort", "LongShortSymmetric"] = "LongShort"
    entry_start_min: int = 0
    entry_end_min: int = 1439
    eod_flat_min: int | None = None
    allowed_days_mask: int = 0b0111_1111
    sl_ticks_range: tuple[int, int] = (8, 80)
    tp_ticks_range: tuple[int, int] = (12, 160)
    allow_atr_stops: bool = True
    allow_trailing: bool = True
    allow_breakeven: bool = True
    max_bars_range: tuple[int, int] | None = None
    enabled_indicators: list[str] = Field(default_factory=list)


class ScalarWeightModel(BaseModel):
    metric: str
    weight: float


class NsgaObjectiveModel(BaseModel):
    metric: str
    direction: Literal["maximize", "minimize"] = "maximize"


class FitnessModel(BaseModel):
    mode: Literal["scalar", "nsga2"] = "scalar"
    scalar_weights: list[ScalarWeightModel] = Field(
        default_factory=lambda: [
            ScalarWeightModel(metric="sharpe", weight=0.40),
            ScalarWeightModel(metric="calmar", weight=0.30),
            ScalarWeightModel(metric="profit_factor", weight=0.20),
            ScalarWeightModel(metric="equity_r2", weight=0.10),
        ]
    )
    nsga2_objectives: list[NsgaObjectiveModel] = Field(
        default_factory=lambda: [
            NsgaObjectiveModel(metric="calmar", direction="maximize"),
            NsgaObjectiveModel(metric="max_drawdown_pct", direction="minimize"),
            NsgaObjectiveModel(metric="node_count", direction="minimize"),
        ]
    )
    min_trades: int = 20
    max_drawdown_pct_limit: float = 35.0
    parsimony_coeff: float = 0.005


class BacktestModel(BaseModel):
    initial_capital: float = 25_000.0
    contracts: int = 1
    warmup_bars: int = 60


class EvolutionModel(BaseModel):
    population_size: int = 80
    generations: int = 20
    crossover_prob: float = 0.75
    mutation_prob: float = 0.30
    tournament_size: int = 3
    elite_count: int = 4
    hall_of_fame_size: int = 10
    seed: int | None = 42
    fresh_blood_interval: int = 0
    fresh_blood_ratio: float = 0.15
    stagnation_generations: int = 0
    stagnation_replace_ratio: float = 0.50

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, v: Any) -> int | None:
        return parse_seed_value(v)


class WalkForwardModel(BaseModel):
    enabled: bool = False
    n_splits: int = 5
    train_ratio: float = 0.70
    in_sample_bars: int | None = None
    out_of_sample_bars: int | None = None
    anchored: bool = False


class MonteCarloModel(BaseModel):
    enabled: bool = True
    simulations: int = 1000
    with_replacement: bool = True
    extra_slippage_ticks_max: int = 1
    trade_skip_prob: float = 0.0
    ruin_dd_pct: float = 30.0
    seed: int | None = 42

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, v: Any) -> int | None:
        return parse_seed_value(v)


class SensitivityModel(BaseModel):
    enabled: bool = True
    perturbation_pcts: list[float] = Field(default_factory=lambda: [-0.2, -0.1, 0.1, 0.2])


class IslandSpecModel(BaseModel):
    name: str
    population_size: int | None = None
    crossover_prob: float | None = None
    mutation_prob: float | None = None
    grammar: dict[str, Any] | None = None
    fitness: dict[str, Any] | None = None
    fresh_blood_interval: int | None = None
    fresh_blood_ratio: float | None = None
    stagnation_generations: int | None = None
    stagnation_replace_ratio: float | None = None


class IslandsModel(BaseModel):
    enabled: bool = False
    migration_interval: int = 5
    migration_count: int = 2
    topology: Literal["ring", "all_to_all", "star"] = "ring"
    migration_mode: Literal["crossover", "clone", "hybrid"] = "crossover"
    islands: list[IslandSpecModel] = Field(default_factory=list)


class RunConfig(BaseModel):
    experiment_name: str = "experiment"
    output_dir: str = "runs"
    instrument: str | InstrumentConfig = "MES"
    data: DataConfig
    grammar: GrammarModel = Field(default_factory=GrammarModel)
    fitness: FitnessModel = Field(default_factory=FitnessModel)
    backtest: BacktestModel = Field(default_factory=BacktestModel)
    evolution: EvolutionModel = Field(default_factory=EvolutionModel)
    islands: IslandsModel = Field(default_factory=IslandsModel)
    walk_forward: WalkForwardModel = Field(default_factory=WalkForwardModel)
    monte_carlo: MonteCarloModel = Field(default_factory=MonteCarloModel)
    sensitivity: SensitivityModel = Field(default_factory=SensitivityModel)
    top_n_strategies: int = Field(default=5, ge=1, le=50)
    export_formats: list[str] = Field(
        default_factory=lambda: ["json", "readable", "python", "ninjascript"]
    )
    plotly_include_js: bool | str = True

    def resolve_seeds(self) -> "RunConfig":
        resolved = self.model_copy(deep=True)
        if resolved.evolution.seed is None:
            resolved.evolution.seed = generate_random_seed()
        if resolved.monte_carlo.seed is None:
            resolved.monte_carlo.seed = generate_random_seed()
        return resolved

    def resolve_instrument(self, instruments_yaml: Path | None = None) -> InstrumentConfig:
        if isinstance(self.instrument, InstrumentConfig):
            return self.instrument
        presets = load_instrument_presets(instruments_yaml)
        key = self.instrument.upper()
        if key not in presets:
            raise ValueError(f"Unknown instrument preset '{self.instrument}'. Available: {list(presets)}")
        return presets[key]

    def to_rust_evolution_dict(self, instruments_yaml: Path | None = None) -> dict[str, Any]:
        inst = self.resolve_instrument(instruments_yaml)
        base_grammar = self.grammar.model_dump()
        base_fitness = self.fitness.model_dump()

        islands_payload = None
        if self.islands.enabled and self.islands.islands:
            resolved_islands = []
            for isl in self.islands.islands:
                merged_grammar = None
                if isl.grammar is not None:
                    merged_grammar = GrammarModel(**{**base_grammar, **isl.grammar}).model_dump()
                merged_fitness = None
                if isl.fitness is not None:
                    merged_fitness = FitnessModel(**{**base_fitness, **isl.fitness}).model_dump()
                resolved_islands.append(
                    {
                        "name": isl.name,
                        "population_size": isl.population_size,
                        "crossover_prob": isl.crossover_prob,
                        "mutation_prob": isl.mutation_prob,
                        "grammar": merged_grammar,
                        "fitness": merged_fitness,
                        "fresh_blood_interval": isl.fresh_blood_interval,
                        "fresh_blood_ratio": isl.fresh_blood_ratio,
                        "stagnation_generations": isl.stagnation_generations,
                        "stagnation_replace_ratio": isl.stagnation_replace_ratio,
                    }
                )
            islands_payload = {
                "enabled": True,
                "migration_interval": self.islands.migration_interval,
                "migration_count": self.islands.migration_count,
                "topology": self.islands.topology,
                "migration_mode": self.islands.migration_mode,
                "islands": resolved_islands,
            }

        return {
            "population_size": self.evolution.population_size,
            "generations": self.evolution.generations,
            "crossover_prob": self.evolution.crossover_prob,
            "mutation_prob": self.evolution.mutation_prob,
            "tournament_size": self.evolution.tournament_size,
            "elite_count": self.evolution.elite_count,
            "hall_of_fame_size": self.evolution.hall_of_fame_size,
            "seed": (
                self.evolution.seed
                if self.evolution.seed is not None
                else generate_random_seed()
            ),
            "fresh_blood_interval": self.evolution.fresh_blood_interval,
            "fresh_blood_ratio": self.evolution.fresh_blood_ratio,
            "stagnation_generations": self.evolution.stagnation_generations,
            "stagnation_replace_ratio": self.evolution.stagnation_replace_ratio,
            "grammar": base_grammar,
            "fitness": base_fitness,
            "backtest": {
                "instrument": inst.model_dump(),
                "initial_capital": self.backtest.initial_capital,
                "contracts": self.backtest.contracts,
                "warmup_bars": self.backtest.warmup_bars,
                "record_trades": False,
                "record_equity": False,
            },
            "islands": islands_payload,
        }


def load_instrument_presets(path: Path | None = None) -> dict[str, InstrumentConfig]:
    defaults = {
        "MES": InstrumentConfig(symbol="MES", tick_size=0.25, point_value=5.0, commission_per_side=0.62, slippage_ticks=1),
        "MNQ": InstrumentConfig(symbol="MNQ", tick_size=0.25, point_value=2.0, commission_per_side=0.62, slippage_ticks=1),
        "ES": InstrumentConfig(symbol="ES", tick_size=0.25, point_value=50.0, commission_per_side=2.25, slippage_ticks=1),
        "NQ": InstrumentConfig(symbol="NQ", tick_size=0.25, point_value=20.0, commission_per_side=2.25, slippage_ticks=1),
    }
    target = path or (Path.cwd() / "configs" / "instruments.yaml")
    if target.exists():
        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        for k, v in raw.items():
            defaults[str(k).upper()] = InstrumentConfig(**v)
    return defaults


def load_run_config(path: str | Path) -> RunConfig:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    return RunConfig(**raw)
