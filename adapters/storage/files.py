"""Projects as plain folders, with a small SQLite index for listing them quickly.

project.json is the truth. The index can be deleted at any time: it is rebuilt from the folders.
"""

from __future__ import annotations

import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path, PurePosixPath

from core.domain import Series
from core.ports import Storage


def replace_with_retry(source: Path, target: Path, tries: int = 10) -> None:
    """os.replace is atomic, but Windows says "Access is denied" while a virus scanner or an editor
    has the target open for a moment. Waiting a little fixes it (learned in version 1)."""
    for attempt in range(tries):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


class FileStorage(Storage):
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._db = self.root / "index.sqlite"
        with closing(self._connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS series (id TEXT PRIMARY KEY, title TEXT, "
                       "stage TEXT, updated REAL)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db, timeout=10)

    def _path(self, series_id: str, name: str) -> Path:
        folder = (self.root / series_id).resolve()
        path = (folder / PurePosixPath(name)).resolve()
        # Names can come from an LLM (character names), so never let one escape the project folder.
        if folder.parent != self.root or not path.is_relative_to(folder):
            raise ValueError(f"Unsafe file name: {series_id}/{name}")
        return path

    def _write_atomic(self, path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(data)
        replace_with_retry(part, path)

    def save(self, series: Series) -> None:
        self._write_atomic(self._path(series.id, "project.json"),
                           series.model_dump_json(indent=1).encode("utf-8"))
        stage = series.done[-1].value if series.done else "new"
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO series VALUES (?, ?, ?, ?)",
                       (series.id, series.title, stage, time.time()))

    def load(self, series_id: str) -> Series | None:
        path = self._path(series_id, "project.json")
        return Series.model_validate_json(path.read_bytes()) if path.exists() else None

    def list(self) -> list[str]:
        with closing(self._connect()) as db:
            known = [row[0] for row in db.execute("SELECT id FROM series ORDER BY updated DESC")]
        on_disk = {p.parent.name for p in self.root.glob("*/project.json")}
        return [i for i in known if i in on_disk] + sorted(on_disk - set(known))

    def write(self, series_id: str, name: str, data: bytes) -> str:
        self._write_atomic(self._path(series_id, name), data)
        return name

    def read(self, series_id: str, name: str) -> bytes:
        return self._path(series_id, name).read_bytes()

    def locate(self, series_id: str, name: str) -> str:
        return str(self._path(series_id, name))
