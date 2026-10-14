"""Phase 6 M5: job status in SQLite (survives restarts), cancellation, startup self-check."""

import threading
import time

from fastapi.testclient import TestClient

from app.job_store import JobStore
from app.jobs import Job, JobManager
from app.main import create_app


def wait_for(manager, job_id, statuses, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        job = manager.get(job_id)
        if job and job.status in statuses:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never reached {statuses}: {manager.get(job_id).status}")


def test_store_round_trip(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite")
    job = Job(id="abc", story="A story", options={"auto_approve": True}, status="done", result={"title": "T"})
    job.stages["writer"].status = "done"
    store.save(job.to_dict(), job.story)
    loaded = Job.from_dict(store.load_all()[0])
    assert loaded.status == "done" and loaded.result == {"title": "T"} and loaded.options["auto_approve"]
    assert loaded.stages["writer"].status == "done"


def test_interrupted_jobs_resume_once_after_a_restart(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite")
    for job_id, status in (("q", "queued"), ("r", "running"), ("d", "done")):
        store.save(Job(id=job_id, story="s", status=status).to_dict(), "s")
    ran = []
    manager = JobManager(tmp_path, lambda job, progress: ran.append(job.id) or {"status": "done"}, store=store)
    assert manager.restore() == 2
    manager.start()
    wait_for(manager, "r", {"done"})
    wait_for(manager, "q", {"done"})
    manager.stop()
    assert sorted(ran) == ["q", "r"] and manager.get("d").status == "done"
    # A job that keeps dying on restart is not retried forever.
    store.save(Job(id="x", story="s", status="running", options={"restarts": 1}).to_dict(), "s")
    again = JobManager(tmp_path, lambda job, progress: None, store=store)
    again.restore()
    assert again.get("x").status == "failed"


def test_cancel_a_running_job_between_steps(tmp_path):
    started, release = threading.Event(), threading.Event()

    def slow(job, progress):
        progress("writer", 0.5, "writing")
        started.set()
        release.wait(5)
        progress("director", 0.5, "directing")     # cancellation is noticed here
        raise AssertionError("should have been cancelled")

    manager = JobManager(tmp_path, slow, store=JobStore(tmp_path / "jobs.sqlite"))
    manager.start()
    job = manager.submit("story")
    started.wait(5)
    queued = manager.submit("second story")
    assert manager.cancel(queued.id) == "cancelled"          # never starts
    manager.cancel(job.id)
    release.set()
    wait_for(manager, job.id, {"cancelled"})
    manager.stop()
    saved = {j["id"]: j["status"] for j in manager.store.load_all()}
    assert saved == {job.id: "cancelled", queued.id: "cancelled"}
    assert manager.cancel("nope") is None


def test_api_cancel_and_selfcheck(settings):
    with TestClient(create_app(settings)) as client:
        report = client.get("/api/selfcheck").json()
        names = {i["name"] for i in report["items"]}
        assert {"LLM", "Image model", "GPU", "LoRA training", "Face detector"} <= names
        assert report["status"] in ("ok", "warn", "error")
        assert next(i for i in report["items"] if i["name"] == "LLM")["detail"].startswith("mock")
        assert client.post("/api/jobs/unknown/cancel").status_code == 404
    assert (settings.output_dir / "jobs.sqlite").exists()


def test_resume_only_for_stopped_jobs(settings, story):
    with TestClient(create_app(settings)) as client:
        job = client.post("/api/jobs", json={"story": story, "auto_approve": True}).json()
        manager = client.app.state.manager
        wait_for(manager, job["id"], {"done"}, timeout=60)
        assert client.post(f"/api/jobs/{job['id']}/resume").status_code == 409
        manager.get(job["id"]).status = "cancelled"
        assert client.post(f"/api/jobs/{job['id']}/resume").status_code == 202
        wait_for(manager, job["id"], {"done"}, timeout=60)
