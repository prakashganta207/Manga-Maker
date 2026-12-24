"""Storage: the project state (one tree) and the files that belong to it."""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.domain import Series


class Storage(ABC):
    @abstractmethod
    def save(self, series: Series) -> None:
        """Save the whole tree atomically: after a crash the old or the new version exists, never half."""

    @abstractmethod
    def load(self, series_id: str) -> Series | None: ...

    @abstractmethod
    def list(self) -> list[str]: ...

    @abstractmethod
    def write(self, series_id: str, name: str, data: bytes) -> str:
        """Store a file under a relative name such as 'panels/p1_2_final.png'; returns that name."""

    @abstractmethod
    def read(self, series_id: str, name: str) -> bytes: ...

    def locate(self, series_id: str, name: str) -> str:
        """Where a person can open the file."""
        return f"{series_id}/{name}"
