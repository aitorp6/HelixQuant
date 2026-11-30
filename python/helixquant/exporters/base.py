from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

EXPORTER_REGISTRY: dict[str, type["BaseExporter"]] = {}


class BaseExporter(ABC):
    format_name: str = ""
    file_extension: str = ".txt"

    @abstractmethod
    def export(
        self,
        genome: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Render the strategy genome into the target format."""


def register_exporter(name: str):
    def _decorator(cls: type[BaseExporter]) -> type[BaseExporter]:
        cls.format_name = name.lower()
        EXPORTER_REGISTRY[cls.format_name] = cls
        return cls

    return _decorator


def list_exporters() -> list[str]:
    return sorted(EXPORTER_REGISTRY.keys())


def export_strategy(
    fmt: str,
    genome: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> tuple[str, str]:
    key = fmt.lower()
    if key not in EXPORTER_REGISTRY:
        raise ValueError(f"Unknown export format '{fmt}'. Available: {list_exporters()}")
    exporter = EXPORTER_REGISTRY[key]()
    return exporter.export(genome, metadata), exporter.file_extension


def sanitize_strategy_identifier(name: str, fallback: str = "HelixQuantStrategy") -> str:
    """Convert a folder or experiment name into a valid C#/Python class identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        return fallback
    if not cleaned[0].isalpha():
        cleaned = f"Strat_{cleaned}"
    return cleaned


def derive_strategy_name_from_path(genome_path: Path, fallback: str = "HelixQuantStrategy") -> str:
    """Derive strategy name from the parent run/strategy folder (e.g. `<run_name>_rank_01`)."""
    resolved = genome_path.resolve()
    parent = resolved.parent
    if parent.name.startswith("rank_") and parent.parent.name == "strategies" and parent.parent.parent.name:
        return sanitize_strategy_identifier(f"{parent.parent.parent.name}_{parent.name}", fallback=fallback)
    if parent.name and parent.name not in ("/", "."):
        return sanitize_strategy_identifier(parent.name, fallback=fallback)
    return sanitize_strategy_identifier(resolved.stem, fallback=fallback)
