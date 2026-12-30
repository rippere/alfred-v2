"""Every scheduler job declares its own misfire grace, and housekeeping
actually runs when the loop is late.

periodic_save and housekeeping were registered without misfire_grace_time, so
APScheduler's 1-second default applied. Both woke a few seconds late on every
slot and were skipped ("was missed by 0:00:06"), so the main log was never
rotated and state.json was never snapshotted.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED, EVENT_JOB_MISSED
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from alfred.config import AlfredConfig
from alfred.runner import run_daemons


class _SchedulerCaptured(Exception):
    pass


class _StubVectorStore:
    was_recreated = False

    def __init__(self, *args, **kwargs):
        pass


CFG = """\
vault:
  path: {vault}
data_dir: ./data
janitor:
  dedup_enabled: true
  forget_enabled: true
  reap_enabled: true
distiller:
  mode: scheduled
"""


def _capture_scheduler(tmp_path: Path, monkeypatch) -> AsyncIOScheduler:
    """Run run_daemons() up to scheduler.start() and return its scheduler."""
    (tmp_path / "vault").mkdir()
    cfg_path = tmp_path / "config-test.yaml"
    cfg_path.write_text(CFG.format(vault=tmp_path / "vault"))
    captured = {}

    def _fake_start(self, *args, **kwargs):
        captured["scheduler"] = self
        raise _SchedulerCaptured

    with monkeypatch.context() as m:
        m.setattr(AsyncIOScheduler, "start", _fake_start)
        m.setattr("alfred.store.lancedb_store.LanceDBStore", _StubVectorStore)
        with pytest.raises(_SchedulerCaptured):
            asyncio.run(run_daemons(AlfredConfig.load(cfg_path)))
    return captured["scheduler"]


def test_every_job_has_explicit_misfire_grace(tmp_path, monkeypatch):
    jobs = _capture_scheduler(tmp_path, monkeypatch).get_jobs()
    ids = {j.id for j in jobs}
    # The conditional jobs must be in the sample, or the check proves little.
    assert {"housekeeping", "periodic_save", "distiller_catchup",
            "janitor_dedup_tick", "janitor_forget_tick", "janitor_reap_tick"} <= ids
    # A job added without a grace has no such attribute until start() fills in
    # the 1 s default.
    grace = {j.id: getattr(j, "misfire_grace_time", None) for j in jobs}
    missing = sorted(i for i, g in grace.items() if g is None or g < 60)
    assert not missing, f"jobs without an explicit misfire grace: {missing}"
    assert grace["housekeeping"] == 900
    assert grace["periodic_save"] == 300


def test_housekeeping_first_run_is_soon_after_start(tmp_path, monkeypatch):
    """An interval job first fires one interval after start, so a daemon that
    restarts more than hourly would never reach it."""
    before = datetime.now(timezone.utc)
    jobs = {j.id: j for j in _capture_scheduler(tmp_path, monkeypatch).get_jobs()}
    first = getattr(jobs["housekeeping"], "next_run_time", None)
    assert first is not None, "housekeeping waits a full interval after start"
    assert timedelta(minutes=1) < first - before < timedelta(minutes=5)


def test_housekeeping_six_seconds_late_still_runs(tmp_path, monkeypatch):
    scheduler = _capture_scheduler(tmp_path, monkeypatch)
    for job in scheduler.get_jobs():
        if job.id != "housekeeping":
            scheduler.remove_job(job.id)
    data_dir = tmp_path / "data"
    (data_dir / "state.json").write_text(json.dumps({"files": {}}))
    assert not list(data_dir.glob("state.json.backup-*"))

    async def _run_late() -> int:
        done = asyncio.Event()
        codes: list[int] = []

        def _on_event(event) -> None:
            codes.append(event.code)
            done.set()

        scheduler.add_listener(
            _on_event, EVENT_JOB_EXECUTED | EVENT_JOB_MISSED | EVENT_JOB_ERROR
        )
        scheduler.start(paused=True)
        scheduler.modify_job(
            "housekeeping",
            next_run_time=datetime.now(timezone.utc) - timedelta(seconds=6),
        )
        scheduler.resume()
        try:
            await asyncio.wait_for(done.wait(), timeout=10)
        finally:
            scheduler.shutdown(wait=False)
        return codes[0]

    assert asyncio.run(_run_late()) == EVENT_JOB_EXECUTED
    assert len(list(data_dir.glob("state.json.backup-*"))) == 1
