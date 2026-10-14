"""A simple in-process job queue.

One background worker thread runs tasks one at a time (important: the GPU can only
draw one image at a time on 8 GB). A task is "run/resume the agent graph for job X" or
"regenerate a character sheet for job X". Job status lives in memory and, since Phase 6, in
SQLite (job_store.py) so it survives a restart; the real state of each job (the MangaProject) is on
disk, so jobs can be resumed.

Statuses: queued -> running -> done | failed | cancelled | awaiting_approval (paused for the cast).
Cancelling a running job sets a flag; the next progress report raises JobCancelled, which unwinds the
pipeline between two steps (an image already being drawn finishes first).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .agents.graph import STAGES
from .gpu import GPU_LOCK
from .job_store import JobStore

log = logging.getLogger("manga.jobs")

ProgressFn = Callable[[str, float, str], None]
# task(job, progress) -> result dict (must contain "status") or None
Task = Callable[["Job", ProgressFn], dict[str, Any] | None]
MAX_RESTARTS = 1   # a job interrupted by a restart is resumed once; if that dies too, it's marked failed


class JobCancelled(RuntimeError):
    """Raised inside the worker when the user cancelled the running job."""


@dataclass
class StageState:
    name: str
    status: str = "pending"   # pending | running | done | waiting | failed
    progress: float = 0.0
    message: str = ""


@dataclass
class Job:
    id: str
    story: str
    options: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    stages: dict[str, StageState] = field(default_factory=lambda: {s: StageState(s) for s in STAGES})
    error: str | None = None
    result: dict[str, Any] | None = None
    busy: str | None = None   # what the worker is doing right now (e.g. "regenerating Mira")
    cancel_requested: bool = False

    @property
    def progress(self) -> float:
        return round(sum(s.progress for s in self.stages.values()) / len(self.stages), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "status": self.status, "progress": self.progress,
            "created_at": self.created_at, "updated_at": self.updated_at,
            "stages": [vars(s).copy() for s in self.stages.values()],
            "error": self.error, "result": self.result, "options": self.options, "busy": self.busy,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Job":
        job = cls(id=data["id"], story=data["story"], options=data.get("options") or {}, status=data["status"],
                  error=data.get("error"), result=data.get("result"), busy=data.get("busy"))
        job.created_at, job.updated_at = data["created_at"], data["updated_at"]
        for stage in data.get("stages") or []:
            if stage.get("name") in job.stages:
                job.stages[stage["name"]] = StageState(**{k: stage[k] for k in ("name", "status", "progress", "message")
                                                          if k in stage})
        return job


class JobManager:
    def __init__(self, output_dir: Path, runner: Task, max_jobs_kept: int = 200, store: JobStore | None = None):
        self.output_dir = output_dir
        self.runner = runner
        self.max_jobs_kept = max_jobs_kept
        self.store = store
        self._saved_at: dict[str, float] = {}
        self._jobs: dict[str, Job] = {}
        self._queue: queue.Queue[tuple[str, Task | None, str] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, name="manga-worker", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        if self._thread and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout)

    def restore(self) -> int:
        """Load jobs saved in SQLite. Queued/running ones were interrupted by the restart: they are queued
        again (resume from project.json) once; a second interruption marks them failed."""
        if self.store is None:
            return 0
        resumed = 0
        for data in self.store.load_all():
            job = Job.from_dict(data)
            if job.status in ("queued", "running"):
                restarts = int(job.options.get("restarts", 0)) + 1
                job.options["restarts"] = restarts
                if restarts > MAX_RESTARTS:
                    job.status, job.error = "failed", "Interrupted by server restarts; resubmit to try again"
                else:
                    job.status, job.busy = "queued", None
                    self._queue.put((job.id, None, "resume after restart"))
                    resumed += 1
            with self._lock:
                self._jobs[job.id] = job
            self._persist(job, force=True)
        return resumed

    def _persist(self, job: Job, force: bool = False) -> None:
        """Write the job's status to SQLite (progress updates at most once a second)."""
        if self.store is None:
            return
        now = time.monotonic()
        if not force and now - self._saved_at.get(job.id, 0.0) < 1.0:
            return
        self._saved_at[job.id] = now
        try:
            self.store.save(job.to_dict(), job.story)
        except Exception as exc:  # noqa: BLE001 - a status write must never break a job
            log.warning("Could not save job %s: %s", job.id, exc)

    def cancel(self, job_id: str) -> str | None:
        """Cancel a queued or running job. Returns the new status (None = unknown job)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "queued":
                job.status, job.error = "cancelled", "Cancelled before it started"
            elif job.status == "running" or job.busy:
                job.cancel_requested = True
                job.busy = "cancelling..."
            job.updated_at = time.time()
            status = job.status
        self._persist(job, force=True)
        return status

    # ---------------------------------------------------------------- API
    def submit(self, story: str, options: dict[str, Any] | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], story=story, options=options or {})
        with self._lock:
            self._jobs[job.id] = job
            self._trim()
        self._persist(job, force=True)
        self._queue.put((job.id, None, "run"))
        return job

    def enqueue(self, job_id: str, task: Task | None = None, label: str = "resume") -> None:
        """Queue more work for an existing job (resume, or a custom task)."""
        with self._lock:
            job = self._jobs[job_id]
            if task is None:
                job.status, job.error = "queued", None
            job.busy = label if task is not None else None
            job.cancel_requested = False
            job.updated_at = time.time()
        self._persist(job, force=True)
        self._queue.put((job_id, task, label))

    def set_busy(self, job_id: str, message: str) -> None:
        """Live progress text for a running background action (shown by the UI while polling)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job.cancel_requested:
                raise JobCancelled(job_id)
            if job is not None and job.busy is not None:
                job.busy = message[:200]
                job.updated_at = time.time()

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def snapshot(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [{"id": j.id, "status": j.status, "progress": j.progress, "created_at": j.created_at,
                     "title": (j.result or {}).get("title")} for j in jobs]

    def register(self, job: Job) -> None:
        """Add a job object directly (used when reloading jobs from disk)."""
        with self._lock:
            self._jobs[job.id] = job
        self._persist(job, force=True)

    # ---------------------------------------------------------------- internals
    def _trim(self) -> None:
        finished = [j for j in self._jobs.values() if j.status in ("done", "failed")]
        while len(self._jobs) > self.max_jobs_kept and finished:
            oldest = min(finished, key=lambda j: j.created_at)
            finished.remove(oldest)
            self._jobs.pop(oldest.id, None)

    def _update(self, job: Job, stage: str, fraction: float, message: str) -> None:
        if job.cancel_requested:
            raise JobCancelled(job.id)   # unwinds the pipeline at its next progress report
        if stage not in job.stages:
            return
        with self._lock:
            for name in STAGES[: STAGES.index(stage)]:
                earlier = job.stages[name]
                if earlier.status not in ("done",):
                    earlier.status, earlier.progress = "done", 1.0
            state = job.stages[stage]
            state.progress = max(0.0, min(1.0, fraction))
            state.status = "done" if fraction >= 1.0 else "running"
            state.message = message
            job.updated_at = time.time()
        self._persist(job)

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            job_id, task, label = item
            job = self.get(job_id)
            if job is None or job.status == "cancelled":
                continue
            is_run = task is None
            with self._lock:
                if is_run:
                    job.status = "running"
                job.busy = None if is_run else label
                job.updated_at = time.time()
            try:
                with GPU_LOCK:  # waits while a LoRA is training
                    result = (task or self.runner)(job, lambda s, f, m, job=job: self._update(job, s, f, m))
                with self._lock:
                    if result is not None:
                        job.result = result
                    if is_run:
                        status = (result or {}).get("status", "done")
                        job.status = "awaiting_approval" if status == "awaiting_approval" else "done"
                        if job.status == "done":
                            for state in job.stages.values():
                                state.status, state.progress = "done", 1.0
                        else:
                            approval = job.stages["approval"]
                            approval.status, approval.message = "waiting", "Waiting for cast approval"
                    job.busy = None
                    job.updated_at = time.time()
                self._persist(job, force=True)
            except JobCancelled:
                with self._lock:
                    job.busy, job.cancel_requested = None, False
                    job.updated_at = time.time()
                    if is_run:
                        for state in job.stages.values():
                            if state.status == "running":
                                state.status = "failed"
                        job.status, job.error = "cancelled", "Cancelled by you (resume to continue from here)"
                    else:
                        job.error = f"{label} cancelled"
                self._persist(job, force=True)
            except Exception as exc:  # noqa: BLE001 — report any failure to the user
                log.exception("Job %s task %s failed", job.id, label)
                with self._lock:
                    message = f"{type(exc).__name__}: {exc}"
                    job.busy = None
                    job.updated_at = time.time()
                    if is_run:
                        for state in job.stages.values():
                            if state.status == "running":
                                state.status = "failed"
                        job.error = message
                        job.status = "failed"
                    else:
                        job.error = f"{label} failed: {message}"
                self._persist(job, force=True)
