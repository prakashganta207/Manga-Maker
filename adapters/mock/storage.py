"""Storage in memory. It keeps JSON text, not objects, so tests also prove the tree survives saving."""

from __future__ import annotations

from core.domain import Series
from core.ports import Storage


class MemoryStorage(Storage):
    def __init__(self) -> None:
        self.projects: dict[str, str] = {}
        self.files: dict[tuple[str, str], bytes] = {}

    def save(self, series: Series) -> None:
        self.projects[series.id] = series.model_dump_json()

    def load(self, series_id: str) -> Series | None:
        text = self.projects.get(series_id)
        return Series.model_validate_json(text) if text else None

    def list(self) -> list[str]:
        return list(self.projects)

    def write(self, series_id: str, name: str, data: bytes) -> str:
        self.files[series_id, name] = data
        return name

    def read(self, series_id: str, name: str) -> bytes:
        return self.files[series_id, name]
