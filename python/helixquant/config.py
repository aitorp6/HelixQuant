from __future__ import annotations

import math
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

VALID_FITNESS_METRICS = frozenset(
    {
        "sharpe",
        "sortino",
        "calmar",
        "profit_factor",
        "sqn",
        "net_profit",
        "equity_r2",
        "max_drawdown_pct",
        "max_drawdown_usd",
        "win_rate",
        "expectancy",
        "node_count",
        "trade_count",
        "ulcer_index",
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
    }
)

VALID_EXPORT_FORMATS = frozenset({"json", "yaml", "readable", "python", "ninjascript"})

SESSION_PRESETS: dict[str, dict[str, int | None]] = {
    "RTH": {"entry_start_min": 570, "entry_end_min": 945, "eod_flat_min": 960},
    "ETH": {"entry_start_min": 1080, "entry_end_min": 945, "eod_flat_min": 960},
    "NY_AM": {"entry_start_min": 570, "entry_end_min": 690, "eod_flat_min": 960},
    "LONDON": {"entry_start_min": 180, "entry_end_min": 690, "eod_flat_min": None},
    "FULL_DAY": {"entry_start_min": 0, "entry_end_min": 1439, "eod_flat_min": None},
}


def parse_time_to_minutes(v: Any, *, allow_none: bool = False) -> int | None:
    """Parse an integer minute (0..1439) or 'HH:MM' string into minutes from midnight."""
    if v is None:
        if allow_none:
            return None
        raise ValueError("time value cannot be null")
    if isinstance(v, bool):
        raise ValueError("time value must be an integer (0..1439) or 'HH:MM' string")
    if isinstance(v, int):
        if v < 0 or v > 1439:
            raise ValueError(f"time in minutes must be between 0 and 1439, got {v}")
        return v
    if isinstance(v, str):
        s = v.strip()
        if allow_none and s.lower() in {"", "none", "null"}:
            return None
        if ":" in s:
            parts = s.split(":")
            if len(parts) != 2:
                raise ValueError(f"invalid time string {v!r}; expected 'HH:MM'")
            try:
                hh = int(parts[0])
                mm = int(parts[1])
            except ValueError as exc:
                raise ValueError(f"invalid time string {v!r}; expected 'HH:MM'") from exc
            if hh < 0 or hh > 23 or mm < 0 or mm > 59:
                raise ValueError(f"time {v!r} out of range (expected 00:00..23:59)")
            return hh * 60 + mm
        try:
            n = int(s)
        except ValueError as exc:
            raise ValueError(
                f"invalid time value {v!r}; expected 'HH:MM' or integer minutes (0..1439)"
            ) from exc
        if n < 0 or n > 1439:
            raise ValueError(f"time in minutes must be between 0 and 1439, got {n}")
        return n
    raise ValueError(f"invalid time value {v!r}; expected 'HH:MM' or integer minutes (0..1439)")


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
    model_config = ConfigDict(extra="forbid")

    symbol: str = "MES"
    tick_size: float = 0.25
    point_value: float = 5.0
    commission_per_side: float = 0.62
    slippage_ticks: int = 1


def parse_date_bound_ts(val: str, *, is_end: bool = False) -> int:
    """Parse 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM[:SS]' into UTC epoch seconds."""
    s = str(val).strip()
    if not s:
        raise ValueError("Date bound cannot be empty")
    date_only = len(s) == 10 and s[4] == "-" and s[7] == "-"
    norm = s.replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(norm, fmt).replace(tzinfo=timezone.utc)
            if date_only and is_end:
                dt = dt.replace(hour=23, minute=59, second=59)
            return int(dt.timestamp())
        except ValueError:
            continue
    raise ValueError(
        f"Invalid date {val!r}; expected 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM[:SS]'"
    )


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    csv_path: str
    symbol: str | None = None
    synthetic_bank_path: str | None = None
    start_date: str | None = None
    end_date: str | None = None

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def _clean_date_str(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        return s if s else None

    @model_validator(mode="after")
    def _validate_date_range(self) -> "DataConfig":
        s_ts = parse_date_bound_ts(self.start_date, is_end=False) if self.start_date else None
        e_ts = parse_date_bound_ts(self.end_date, is_end=True) if self.end_date else None
        if s_ts is not None and e_ts is not None and s_ts > e_ts:
            raise ValueError(
                f"data.start_date ({self.start_date}) must be <= data.end_date ({self.end_date})"
            )
        return self


class GrammarModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_depth: int = 4
    max_nodes: int = 15
    max_shift: int = 3
    allow_exit_rules: bool = False
    direction: Literal["LongOnly", "ShortOnly", "LongShort", "LongShortSymmetric"] = "LongShort"
    session_preset: str | None = None
    entry_start_min: int = 0
    entry_end_min: int = 1439
    eod_flat_min: int | None = None
    allowed_days_mask: int = 0b0111_1111
    entry_windows: list[tuple[int, int]] = Field(default_factory=list)
    sl_ticks_range: tuple[int, int] = (8, 80)
    tp_ticks_range: tuple[int, int] = (12, 160)
    allow_tick_stops: bool = True
    allow_atr_stops: bool = True
    allow_trailing: bool = True
    allow_breakeven: bool = True
    max_bars_range: tuple[int, int] | None = None
    allow_pure_time_exit: bool = False
    enabled_indicators: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_session_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        aliases = (
            ("entry_start", "entry_start_min"),
            ("entry_end", "entry_end_min"),
            ("eod_flat", "eod_flat_min"),
        )
        for alias, canonical in aliases:
            if alias in out:
                if canonical in out:
                    raise ValueError(f"Specify either '{alias}' or '{canonical}', not both")
                out[canonical] = out.pop(alias)
        preset = out.get("session_preset")
        if preset is not None:
            key = str(preset).strip().upper()
            if key not in SESSION_PRESETS:
                raise ValueError(
                    f"Unknown session_preset {preset!r}. Available: {sorted(SESSION_PRESETS)}"
                )
            out["session_preset"] = key
            for field, val in SESSION_PRESETS[key].items():
                if field not in out:
                    out[field] = val
        return out

    @field_validator("entry_start_min", "entry_end_min", mode="before")
    @classmethod
    def _validate_entry_time(cls, v: Any) -> int:
        parsed = parse_time_to_minutes(v, allow_none=False)
        assert parsed is not None
        return parsed

    @field_validator("eod_flat_min", mode="before")
    @classmethod
    def _validate_eod_time(cls, v: Any) -> int | None:
        return parse_time_to_minutes(v, allow_none=True)

    @field_validator("entry_windows", mode="before")
    @classmethod
    def _validate_entry_windows(cls, v: Any) -> list[tuple[int, int]]:
        if v is None:
            return []
        if not isinstance(v, list):
            raise ValueError("entry_windows must be a list of 'HH:MM-HH:MM' strings or [start, end] pairs")
        parsed: list[tuple[int, int]] = []
        for item in v:
            if isinstance(item, str):
                if "-" not in item:
                    raise ValueError(f"Invalid entry_windows item {item!r}; expected 'HH:MM-HH:MM'")
                left, right = item.split("-", 1)
                s = parse_time_to_minutes(left.strip(), allow_none=False)
                e = parse_time_to_minutes(right.strip(), allow_none=False)
                assert s is not None and e is not None
                parsed.append((s, e))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                s = parse_time_to_minutes(item[0], allow_none=False)
                e = parse_time_to_minutes(item[1], allow_none=False)
                assert s is not None and e is not None
                parsed.append((s, e))
            else:
                raise ValueError(f"Invalid entry_windows item {item!r}; expected 'HH:MM-HH:MM' or [start, end]")
        return parsed

    @model_validator(mode="after")
    def _validate_bounds(self) -> "GrammarModel":
        if self.max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {self.max_depth}")
        if self.max_nodes < 1:
            raise ValueError(f"max_nodes must be >= 1, got {self.max_nodes}")
        if self.max_shift < 0:
            raise ValueError(f"max_shift must be >= 0, got {self.max_shift}")
        if not (1 <= self.allowed_days_mask <= 127):
            raise ValueError(f"allowed_days_mask must be in 1..127, got {self.allowed_days_mask}")
        if self.sl_ticks_range[0] < 1 or self.sl_ticks_range[0] > self.sl_ticks_range[1]:
            raise ValueError(f"Invalid sl_ticks_range: {self.sl_ticks_range}")
        if self.tp_ticks_range[0] < 1 or self.tp_ticks_range[0] > self.tp_ticks_range[1]:
            raise ValueError(f"Invalid tp_ticks_range: {self.tp_ticks_range}")
        if self.max_bars_range is not None:
            if self.max_bars_range[0] < 1 or self.max_bars_range[0] > self.max_bars_range[1]:
                raise ValueError(f"Invalid max_bars_range: {self.max_bars_range}")
        if (
            not self.allow_tick_stops
            and not self.allow_atr_stops
            and not (self.allow_pure_time_exit and self.max_bars_range is not None)
        ):
            raise ValueError(
                "At least one of allow_tick_stops or allow_atr_stops must be true "
                "(unless allow_pure_time_exit=true with max_bars_range)."
            )
        return self


class ScalarWeightModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: str
    weight: float

    @field_validator("metric")
    @classmethod
    def _validate_metric(cls, v: str) -> str:
        if v not in VALID_FITNESS_METRICS:
            raise ValueError(f"Unknown metric {v!r}. Valid metrics: {sorted(VALID_FITNESS_METRICS)}")
        return v


class NsgaObjectiveModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: str
    direction: Literal["maximize", "minimize"] = "maximize"

    @field_validator("metric")
    @classmethod
    def _validate_metric(cls, v: str) -> str:
        if v not in VALID_FITNESS_METRICS:
            raise ValueError(f"Unknown metric {v!r}. Valid metrics: {sorted(VALID_FITNESS_METRICS)}")
        return v


class FitnessModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
    parsimony_coeff: float = 0.005

    @model_validator(mode="after")
    def _validate_fitness(self) -> "FitnessModel":
        if self.parsimony_coeff < 0:
            raise ValueError(f"parsimony_coeff must be >= 0, got {self.parsimony_coeff}")
        if self.mode == "scalar" and not self.scalar_weights:
            raise ValueError("scalar_weights cannot be empty when mode == 'scalar'")
        if self.mode == "nsga2" and len(self.nsga2_objectives) < 2:
            raise ValueError("nsga2_objectives must contain at least 2 objectives")
        return self


class BacktestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial_capital: float = 25_000.0
    contracts: int = 1
    warmup_bars: int = 60

    @model_validator(mode="after")
    def _validate_backtest(self) -> "BacktestModel":
        if self.initial_capital <= 0:
            raise ValueError(f"initial_capital must be > 0, got {self.initial_capital}")
        if self.contracts < 1:
            raise ValueError(f"contracts must be >= 1, got {self.contracts}")
        if self.warmup_bars < 0:
            raise ValueError(f"warmup_bars must be >= 0, got {self.warmup_bars}")
        return self


VALID_LIVE_METRICS = {
    "fitness",
    "avg_fitness",
    "median_fitness",
    "avg_nodes",
    "pareto_front_size",
    "fresh_blood",
    "trades",
    "trade_count",
    "total_trades",
    "net_profit",
    "sharpe",
    "sortino",
    "calmar",
    "profit_factor",
    "sqn",
    "equity_r2",
    "max_drawdown_pct",
    "max_drawdown_usd",
    "win_rate",
    "expectancy",
    "ulcer_index",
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
    "trades_per_year",
    "net_profit_ex_top3",
    "outlier_dependency_pct",
}


class EvolutionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
    initial_population_multiplier: float = 1.0
    live_metrics: list[str] = Field(default_factory=lambda: ["fitness", "sharpe", "trades"])

    @field_validator("live_metrics", mode="before")
    @classmethod
    def _normalize_live_metrics(cls, v: Any) -> list[str]:
        if v is None:
            return ["fitness", "sharpe", "trades"]
        if not isinstance(v, list):
            raise ValueError("evolution.live_metrics must be a list of metric names")
        return [str(item).strip().lower() for item in v if str(item).strip()]

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, v: Any) -> int | None:
        return parse_seed_value(v)

    @model_validator(mode="after")
    def _validate_evolution(self) -> "EvolutionModel":
        if self.population_size < 4:
            raise ValueError(f"population_size must be >= 4, got {self.population_size}")
        if self.generations < 1:
            raise ValueError(f"generations must be >= 1, got {self.generations}")
        if not (0.0 <= self.crossover_prob <= 1.0):
            raise ValueError(f"crossover_prob must be in [0.0, 1.0], got {self.crossover_prob}")
        if not (0.0 <= self.mutation_prob <= 1.0):
            raise ValueError(f"mutation_prob must be in [0.0, 1.0], got {self.mutation_prob}")
        if self.tournament_size < 2:
            raise ValueError(f"tournament_size must be >= 2, got {self.tournament_size}")
        if self.elite_count < 0 or self.elite_count >= self.population_size:
            raise ValueError(
                f"elite_count ({self.elite_count}) must be in [0, population_size - 1]"
            )
        if self.hall_of_fame_size < 1:
            raise ValueError(f"hall_of_fame_size must be >= 1, got {self.hall_of_fame_size}")
        if self.fresh_blood_interval < 0:
            raise ValueError(f"fresh_blood_interval must be >= 0, got {self.fresh_blood_interval}")
        if not (0.0 <= self.fresh_blood_ratio <= 0.9):
            raise ValueError(f"fresh_blood_ratio must be in [0.0, 0.9], got {self.fresh_blood_ratio}")
        if self.stagnation_generations < 0:
            raise ValueError(f"stagnation_generations must be >= 0, got {self.stagnation_generations}")
        if not (0.0 <= self.stagnation_replace_ratio <= 0.9):
            raise ValueError(
                f"stagnation_replace_ratio must be in [0.0, 0.9], got {self.stagnation_replace_ratio}"
            )
        if not math.isfinite(self.initial_population_multiplier) or self.initial_population_multiplier < 1.0:
            raise ValueError(
                f"initial_population_multiplier must be >= 1.0, got {self.initial_population_multiplier}"
            )
        unknown_live = [m for m in self.live_metrics if m not in VALID_LIVE_METRICS]
        if unknown_live:
            raise ValueError(
                f"Unknown evolution.live_metrics {unknown_live}. Valid: {sorted(VALID_LIVE_METRICS)}"
            )
        return self


class WalkForwardModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    n_splits: int = 5
    train_ratio: float = 0.70
    in_sample_bars: int | None = None
    out_of_sample_bars: int | None = None
    anchored: bool = False

    @model_validator(mode="after")
    def _validate_wf(self) -> "WalkForwardModel":
        if self.n_splits < 1:
            raise ValueError(f"walk_forward.n_splits must be >= 1, got {self.n_splits}")
        if not (0.1 < self.train_ratio < 0.95):
            raise ValueError(f"walk_forward.train_ratio must be in (0.1, 0.95), got {self.train_ratio}")
        if (self.in_sample_bars is None) != (self.out_of_sample_bars is None):
            raise ValueError("in_sample_bars and out_of_sample_bars must both be set or both null")
        if self.in_sample_bars is not None and (self.in_sample_bars < 50 or (self.out_of_sample_bars or 0) < 20):
            raise ValueError("in_sample_bars (>= 50) and out_of_sample_bars (>= 20) are too small")
        return self


class MonteCarloModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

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

    @model_validator(mode="after")
    def _validate_mc(self) -> "MonteCarloModel":
        if self.simulations < 1:
            raise ValueError(f"monte_carlo.simulations must be >= 1, got {self.simulations}")
        if self.extra_slippage_ticks_max < 0:
            raise ValueError("extra_slippage_ticks_max must be >= 0")
        if not (0.0 <= self.trade_skip_prob < 1.0):
            raise ValueError(f"trade_skip_prob must be in [0.0, 1.0), got {self.trade_skip_prob}")
        if self.ruin_dd_pct <= 0:
            raise ValueError(f"ruin_dd_pct must be > 0, got {self.ruin_dd_pct}")
        return self


class SensitivityModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    perturbation_pcts: list[float] = Field(default_factory=lambda: [-0.2, -0.1, 0.1, 0.2])


class BenchmarksModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    random_entry_simulations: int = Field(default=200, ge=10, le=5000)
    include_buy_and_hold: bool = True
    include_random_entry: bool = True
    include_dsr: bool = True
    seed: int | None = 42

    @field_validator("seed", mode="before")
    @classmethod
    def _validate_seed(cls, v: Any) -> int | None:
        return parse_seed_value(v)


class SyntheticFilterModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    ranking_mode: Literal["zscore", "iqr", "gaussian", "blend"] = "zscore"
    ranking_metric: Literal["sharpe", "net_profit", "calmar", "profit_factor"] = "sharpe"
    max_zscore: float = 1.0
    min_trades: int = 5
    min_pf_quantile: Literal["mean", "median", "p25", "p10"] | None = None
    min_pf: float = 1.0

    @model_validator(mode="after")
    def _validate_synth_filter(self) -> "SyntheticFilterModel":
        if self.max_zscore <= 0.0:
            raise ValueError(f"synthetic.max_zscore must be > 0, got {self.max_zscore}")
        if self.min_trades < 0:
            raise ValueError(f"synthetic.min_trades must be >= 0, got {self.min_trades}")
        if self.min_pf <= 0.0:
            raise ValueError(f"synthetic.min_pf must be > 0, got {self.min_pf}")
        return self


def _validate_extra_metric_filters(flt: Any, prefix: str) -> None:
    if flt.min_profit_factor is not None and flt.min_profit_factor < 0:
        raise ValueError(f"{prefix}.min_profit_factor must be >= 0, got {flt.min_profit_factor}")
    if flt.min_equity_r2 is not None and not (0.0 <= flt.min_equity_r2 <= 1.0):
        raise ValueError(f"{prefix}.min_equity_r2 must be in [0, 1], got {flt.min_equity_r2}")
    if flt.max_dd_duration_days is not None and flt.max_dd_duration_days < 0:
        raise ValueError(
            f"{prefix}.max_dd_duration_days must be >= 0, got {flt.max_dd_duration_days}"
        )
    if flt.max_ulcer_index is not None and flt.max_ulcer_index < 0:
        raise ValueError(f"{prefix}.max_ulcer_index must be >= 0, got {flt.max_ulcer_index}")
    if flt.max_lake_ratio is not None and flt.max_lake_ratio < 0:
        raise ValueError(f"{prefix}.max_lake_ratio must be >= 0, got {flt.max_lake_ratio}")
    if flt.min_directional_balance is not None and not (0.0 <= flt.min_directional_balance <= 1.0):
        raise ValueError(
            f"{prefix}.min_directional_balance must be in [0, 1], got {flt.min_directional_balance}"
        )
    if flt.max_outlier_dependency_pct is not None and not (0.0 <= flt.max_outlier_dependency_pct <= 100.0):
        raise ValueError(
            f"{prefix}.max_outlier_dependency_pct must be in [0, 100], got {flt.max_outlier_dependency_pct}"
        )
    if flt.min_trades_per_year is not None and flt.min_trades_per_year < 0:
        raise ValueError(
            f"{prefix}.min_trades_per_year must be >= 0, got {flt.min_trades_per_year}"
        )
    if flt.max_trades_per_year is not None and flt.max_trades_per_year < 0:
        raise ValueError(
            f"{prefix}.max_trades_per_year must be >= 0, got {flt.max_trades_per_year}"
        )
    if (
        flt.min_trades_per_year is not None
        and flt.max_trades_per_year is not None
        and flt.min_trades_per_year > flt.max_trades_per_year
    ):
        raise ValueError(
            f"{prefix}.min_trades_per_year ({flt.min_trades_per_year}) must be <= max_trades_per_year ({flt.max_trades_per_year})"
        )


class InSampleFiltersModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_trades: int = 20
    max_drawdown_pct: float = 35.0
    min_profit_factor: float | None = None
    min_equity_r2: float | None = None
    min_k_ratio: float | None = None
    max_dd_duration_days: int | None = None
    max_ulcer_index: float | None = None
    max_lake_ratio: float | None = None
    min_sqn: float | None = None
    min_directional_balance: float | None = None
    max_outlier_dependency_pct: float | None = None
    min_trades_per_year: float | None = None
    max_trades_per_year: float | None = None
    synthetic: SyntheticFilterModel = Field(
        default_factory=lambda: SyntheticFilterModel(max_zscore=1.5)
    )

    @model_validator(mode="after")
    def _validate_is_filters(self) -> "InSampleFiltersModel":
        if self.min_trades < 0:
            raise ValueError(f"in_sample.filters.min_trades must be >= 0, got {self.min_trades}")
        if self.max_drawdown_pct <= 0:
            raise ValueError(
                f"in_sample.filters.max_drawdown_pct must be > 0, got {self.max_drawdown_pct}"
            )
        _validate_extra_metric_filters(self, "in_sample.filters")
        return self


class InSampleModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pct: float = 0.60
    fitness: FitnessModel = Field(default_factory=FitnessModel)
    filters: InSampleFiltersModel = Field(default_factory=InSampleFiltersModel)
    strict_discard: bool = False

    @model_validator(mode="after")
    def _validate_is(self) -> "InSampleModel":
        if self.pct <= 0.0 or self.pct > 1.0:
            raise ValueError(f"in_sample.pct must be in (0, 1], got {self.pct}")
        return self


class ValidationFiltersModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    min_trades: int = 5
    min_profit_factor: float | None = None
    min_net_profit: float | None = None
    min_sharpe: float | None = None
    min_calmar: float | None = None
    max_drawdown_pct: float | None = None
    min_equity_r2: float | None = None
    min_k_ratio: float | None = None
    max_dd_duration_days: int | None = None
    max_ulcer_index: float | None = None
    max_lake_ratio: float | None = None
    min_sqn: float | None = None
    min_directional_balance: float | None = None
    max_outlier_dependency_pct: float | None = None
    min_trades_per_year: float | None = None
    max_trades_per_year: float | None = None
    synthetic: SyntheticFilterModel = Field(default_factory=SyntheticFilterModel)

    @model_validator(mode="after")
    def _validate_val_filters(self) -> "ValidationFiltersModel":
        if self.min_trades < 0:
            raise ValueError(f"validation.filters.min_trades must be >= 0, got {self.min_trades}")
        if self.max_drawdown_pct is not None and self.max_drawdown_pct <= 0:
            raise ValueError(
                f"validation.filters.max_drawdown_pct must be > 0, got {self.max_drawdown_pct}"
            )
        _validate_extra_metric_filters(self, "validation.filters")
        return self


class ValidationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    pct: float = 0.20
    filters: ValidationFiltersModel = Field(default_factory=ValidationFiltersModel)
    strict_discard: bool = False

    @model_validator(mode="after")
    def _validate_val(self) -> "ValidationModel":
        if self.pct < 0.0 or self.pct >= 1.0:
            raise ValueError(f"validation.pct must be in [0, 1), got {self.pct}")
        return self


class TestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    show_in_report: bool = False


class IslandSpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
    initial_population_multiplier: float | None = None

    @model_validator(mode="after")
    def _validate_island_spec(self) -> "IslandSpecModel":
        if self.initial_population_multiplier is not None and (
            not math.isfinite(self.initial_population_multiplier)
            or self.initial_population_multiplier < 1.0
        ):
            raise ValueError(
                f"island '{self.name}' initial_population_multiplier must be >= 1.0, got {self.initial_population_multiplier}"
            )
        return self


class IslandsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    migration_interval: int = 5
    migration_count: int = 2
    topology: Literal["ring", "all_to_all", "star"] = "ring"
    migration_mode: Literal["crossover", "clone", "hybrid"] = "crossover"
    islands: list[IslandSpecModel] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_islands(self) -> "IslandsModel":
        if self.migration_interval < 1:
            raise ValueError("islands.migration_interval must be >= 1")
        if self.migration_count < 1:
            raise ValueError("islands.migration_count must be >= 1")
        names = [isl.name for isl in self.islands]
        if len(names) != len(set(names)):
            raise ValueError("islands.islands names must be unique")
        if self.enabled and not self.islands:
            raise ValueError("islands.enabled is true but islands.islands is empty")
        return self


def _merge_island_grammar(base_grammar: dict[str, Any], override: dict[str, Any]) -> GrammarModel:
    merged = dict(base_grammar)
    for alias, canonical in (
        ("entry_start", "entry_start_min"),
        ("entry_end", "entry_end_min"),
        ("eod_flat", "eod_flat_min"),
    ):
        if alias in override:
            merged.pop(canonical, None)
    merged.update(override)
    return GrammarModel(**merged)


class CrossValidationTargetModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    instrument: str | InstrumentConfig = "MES"
    csv_path: str
    symbol: str | None = None

    def resolve_instrument(self, instruments_yaml: Path | None = None) -> InstrumentConfig:
        if isinstance(self.instrument, InstrumentConfig):
            return self.instrument
        presets = load_instrument_presets(instruments_yaml)
        key = self.instrument.upper()
        if key not in presets:
            raise ValueError(
                f"Unknown cross_validation target instrument preset '{self.instrument}'. Available: {list(presets)}"
            )
        return presets[key]


class CrossValidationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    align_dates: bool = True
    targets: list[CrossValidationTargetModel] = Field(default_factory=list)


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_name: str = "experiment"
    output_dir: str = "runs"
    instrument: str | InstrumentConfig = "MES"
    data: DataConfig
    grammar: GrammarModel = Field(default_factory=GrammarModel)
    in_sample: InSampleModel = Field(default_factory=InSampleModel)
    validation: ValidationModel = Field(default_factory=ValidationModel)
    test: TestModel = Field(default_factory=TestModel)
    backtest: BacktestModel = Field(default_factory=BacktestModel)
    evolution: EvolutionModel = Field(default_factory=EvolutionModel)
    islands: IslandsModel = Field(default_factory=IslandsModel)
    walk_forward: WalkForwardModel = Field(default_factory=WalkForwardModel)
    monte_carlo: MonteCarloModel = Field(default_factory=MonteCarloModel)
    sensitivity: SensitivityModel = Field(default_factory=SensitivityModel)
    benchmarks: BenchmarksModel = Field(default_factory=BenchmarksModel)
    cross_validation: CrossValidationModel = Field(default_factory=CrossValidationModel)
    top_n_strategies: int = Field(default=5, ge=1, le=50)
    top_n_dedup_rules: bool = True
    top_n_max_correlation: float | None = Field(default=0.85, gt=0.0, le=1.0)
    retry_until_top_n: bool = False
    max_seed_retries: int | None = Field(default=5, ge=0)
    export_formats: list[str] = Field(
        default_factory=lambda: ["json", "readable", "python", "ninjascript"]
    )
    plotly_include_js: bool | str = True

    @field_validator("max_seed_retries", mode="before")
    @classmethod
    def _parse_max_seed_retries(cls, v: Any) -> int | None:
        if v is None:
            return None
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("", "null", "none", "unlimited", "inf", "infinite"):
                return None
        return v

    @property
    def effective_val_pct(self) -> float:
        return self.validation.pct if self.validation.enabled else 0.0

    @property
    def uses_synthetic_bank(self) -> bool:
        return bool(
            self.in_sample.filters.synthetic.enabled
            or (
                self.validation.enabled
                and self.validation.filters.enabled
                and self.validation.filters.synthetic.enabled
            )
        )

    @field_validator("export_formats")
    @classmethod
    def _validate_export_formats(cls, v: list[str]) -> list[str]:
        invalid = [fmt for fmt in v if fmt not in VALID_EXPORT_FORMATS]
        if invalid:
            raise ValueError(
                f"Unknown export_formats {invalid}. Valid formats: {sorted(VALID_EXPORT_FORMATS)}"
            )
        return v

    @model_validator(mode="after")
    def _validate_stages_and_islands(self) -> "RunConfig":
        total = self.in_sample.pct + self.effective_val_pct
        if self.test.enabled:
            if total >= 1.0 - 1e-9:
                raise ValueError(
                    f"Invalid split percentages when test.enabled=true: in_sample.pct={self.in_sample.pct} + val_pct={self.effective_val_pct} must be < 1.0"
                )
        elif total > 1.0 + 1e-9:
            raise ValueError(
                f"Invalid split percentages: in_sample.pct={self.in_sample.pct} + val_pct={self.effective_val_pct} must be <= 1.0"
            )

        if self.uses_synthetic_bank and not self.data.synthetic_bank_path:
            raise ValueError(
                "Synthetic filter is enabled in in_sample or validation, but data.synthetic_bank_path is not set"
            )

        if self.islands.islands:
            base_g = self.grammar.model_dump(exclude={"session_preset"})
            base_f = self.in_sample.fitness.model_dump()
            for isl in self.islands.islands:
                if isl.grammar is not None:
                    _merge_island_grammar(base_g, isl.grammar)
                if isl.fitness is not None:
                    FitnessModel(**{**base_f, **isl.fitness})
        return self

    def resolve_seeds(self) -> "RunConfig":
        resolved = self.model_copy(deep=True)
        if resolved.evolution.seed is None:
            resolved.evolution.seed = generate_random_seed()
        if resolved.monte_carlo.seed is None:
            resolved.monte_carlo.seed = generate_random_seed()
        if resolved.benchmarks.seed is None:
            resolved.benchmarks.seed = generate_random_seed()
        return resolved

    def resolve_instrument(self, instruments_yaml: Path | None = None) -> InstrumentConfig:
        if isinstance(self.instrument, InstrumentConfig):
            return self.instrument
        presets = load_instrument_presets(instruments_yaml)
        key = self.instrument.upper()
        if key not in presets:
            raise ValueError(f"Unknown instrument preset '{self.instrument}'. Available: {list(presets)}")
        return presets[key]

    def _rust_fitness_dict(self, override: dict[str, Any] | None = None) -> dict[str, Any]:
        base = self.in_sample.fitness.model_dump()
        if override:
            base = FitnessModel(**{**base, **override}).model_dump()
        return {
            **base,
            "min_trades": self.in_sample.filters.min_trades,
            "max_drawdown_pct_limit": self.in_sample.filters.max_drawdown_pct,
            "min_profit_factor": self.in_sample.filters.min_profit_factor,
            "min_equity_r2": self.in_sample.filters.min_equity_r2,
            "min_k_ratio": self.in_sample.filters.min_k_ratio,
            "max_dd_duration_days": self.in_sample.filters.max_dd_duration_days,
            "max_ulcer_index": self.in_sample.filters.max_ulcer_index,
            "max_lake_ratio": self.in_sample.filters.max_lake_ratio,
            "min_sqn": self.in_sample.filters.min_sqn,
            "min_directional_balance": self.in_sample.filters.min_directional_balance,
            "max_outlier_dependency_pct": self.in_sample.filters.max_outlier_dependency_pct,
            "min_trades_per_year": self.in_sample.filters.min_trades_per_year,
            "max_trades_per_year": self.in_sample.filters.max_trades_per_year,
        }

    def to_rust_evolution_dict(self, instruments_yaml: Path | None = None) -> dict[str, Any]:
        inst = self.resolve_instrument(instruments_yaml)
        base_grammar = self.grammar.model_dump(exclude={"session_preset"})
        base_fitness = self._rust_fitness_dict()

        islands_payload = None
        if self.islands.enabled and self.islands.islands:
            resolved_islands = []
            for isl in self.islands.islands:
                merged_grammar = None
                if isl.grammar is not None:
                    merged_grammar = _merge_island_grammar(
                        base_grammar, isl.grammar
                    ).model_dump(exclude={"session_preset"})
                merged_fitness = None
                if isl.fitness is not None:
                    merged_fitness = self._rust_fitness_dict(isl.fitness)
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
                        "initial_population_multiplier": isl.initial_population_multiplier,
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
            "initial_population_multiplier": self.evolution.initial_population_multiplier,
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
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {p} must contain a YAML mapping at top level")
    return RunConfig(**raw)


def validate_run_config_environment(
    cfg: RunConfig,
    *,
    check_csv: bool = True,
    instruments_yaml: Path | None = None,
) -> dict[str, Any]:
    """Validate instrument, indicator names, islands, and CSV readability upfront."""
    from helixquant import engine

    inst = cfg.resolve_instrument(instruments_yaml)
    cfg.to_rust_evolution_dict(instruments_yaml)

    available_inds = {ind["name"] for ind in engine.list_indicators()}
    unknown_base = [name for name in cfg.grammar.enabled_indicators if name not in available_inds]
    if unknown_base:
        raise ValueError(
            f"Unknown grammar.enabled_indicators: {unknown_base}. Run `helixquant indicators` to list valid names."
        )
    for isl in cfg.islands.islands:
        if isl.grammar and "enabled_indicators" in isl.grammar:
            bad = [name for name in (isl.grammar["enabled_indicators"] or []) if name not in available_inds]
            if bad:
                raise ValueError(
                    f"Unknown enabled_indicators in island '{isl.name}': {bad}. Run `helixquant indicators` to list valid names."
                )

    csv_info = None
    if check_csv:
        csv_path = Path(cfg.data.csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"data.csv_path not found: {csv_path}")
        csv_info = engine.inspect_csv(str(csv_path), cfg.data.symbol)
        if cfg.data.start_date or cfg.data.end_date:
            from helixquant.runner import resolve_csv_date_bounds

            resolve_csv_date_bounds(
                str(csv_path),
                cfg.data.start_date,
                cfg.data.end_date,
                min_bars=max(50, cfg.backtest.warmup_bars + 20),
            )
        if cfg.data.synthetic_bank_path:
            bank_p = Path(cfg.data.synthetic_bank_path)
            if not bank_p.is_file():
                raise FileNotFoundError(f"data.synthetic_bank_path not found: {bank_p}")
            bank_meta = engine.inspect_synthetic_bank(str(bank_p))
            if csv_info is not None and int(bank_meta.get("rows", -1)) != int(csv_info.get("rows", -2)):
                raise ValueError(
                    f"Row count mismatch: data.csv_path has {csv_info.get('rows')} rows, "
                    f"but data.synthetic_bank_path ({bank_p}) has {bank_meta.get('rows')} rows."
                )

        if cfg.cross_validation.enabled:
            for tgt in cfg.cross_validation.targets:
                tgt.resolve_instrument(instruments_yaml)
                t_path = Path(tgt.csv_path)
                if not t_path.is_file():
                    raise FileNotFoundError(f"cross_validation target csv_path not found: {t_path}")
                engine.inspect_csv(str(t_path), tgt.symbol)

    return {
        "experiment_name": cfg.experiment_name,
        "instrument": inst.symbol,
        "csv_info": csv_info,
        "islands": len(cfg.islands.islands) if cfg.islands.enabled else 0,
    }
