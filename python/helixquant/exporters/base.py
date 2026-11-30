from __future__ import annotations

from abc import ABC, abstractmethod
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
