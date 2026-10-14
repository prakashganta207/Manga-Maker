"""Job status in SQLite, so the job list survives a server restart (Phase 6).

project.json stays the source of truth for a manga's *content* (plans, panels, lettering); this file
only remembers the *queue*: which jobs exist, their status, per-stage progress, errors and result
summaries. SQLite is a single file (output/jobs.sqlite), built into Python, and safe to write from the
worker thread and the API threads at the same time (one connection guarded by a lock).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    story       TEXT NOT NULL,
    options     TEXT NOT NULL DEFAULT '{}',
    status      TEXT NOT NULL,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL,
    stages      TEXT NOT NULL DEFAULT '[]',
    error       TEXT,
    result      TEXT,
    busy        TEXT
)
"""


class JobStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=10)
        self._db.execute("PRAGMA journal_mode=WAL")   # readers never block the worker's writes
        self._db.execute(SCHEMA)
        self._db.commit()

    def save(self, job: dict[str, Any], story: str) -> None:
        """Insert or update one job (`job` = Job.to_dict())."""
        row = (job["id"], story, json.dumps(job.get("options") or {}), job["status"], job["created_at"],
               job["updated_at"], json.dumps(job.get("stages") or []), job.get("error"),
               json.dumps(job["result"]) if job.get("result") is not None else None, job.get("busy"))
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?)", row)
            self._db.commit()

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            self._db.commit()

    def load_all(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT id, story, options, status, created_at, updated_at, stages, error, "
                                    "result, busy FROM jobs ORDER BY created_at").fetchall()
        jobs = []
        for r in rows:
            jobs.append({"id": r[0], "story": r[1], "options": json.loads(r[2] or "{}"), "status": r[3],
                         "created_at": r[4], "updated_at": r[5], "stages": json.loads(r[6] or "[]"),
                         "error": r[7], "result": json.loads(r[8]) if r[8] else None, "busy": r[9]})
        return jobs

    def close(self) -> None:
        with self._lock:
            self._db.close()
