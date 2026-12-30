import inspect
import json
import os
from datetime import datetime, timedelta, timezone

from alfred import runner
from alfred.runner import snapshot_state

T0 = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)


def _backups(d):
    return sorted(p.name for p in d.glob("state.json.backup-*"))


def _age(d):
    for p in d.glob("state.json.backup-*"):
        ts = datetime.strptime(p.name.split("backup-", 1)[1], "%Y%m%d-%H%M%S")
        t = ts.replace(tzinfo=timezone.utc).timestamp()
        os.utime(p, (t, t))


def test_snapshot_cadence(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    body = json.dumps({"files": {"a": 1}})
    (d / "state.json").write_text(body)
    snapshot_state(d, now=T0)
    assert _backups(d) == ["state.json.backup-20261218-120000"]
    assert (d / "state.json.backup-20261218-120000").read_text() == body
    _age(d)
    snapshot_state(d, now=T0 + timedelta(hours=1))
    assert len(_backups(d)) == 1
    snapshot_state(d, now=T0 + timedelta(hours=25))
    assert _backups(d)[-1] == "state.json.backup-20261219-130000"
    assert len(_backups(d)) == 2
    _age(d)
    snapshot_state(d, now=T0 + timedelta(hours=27), min_interval_h=1)
    assert len(_backups(d)) == 3
    names = sorted(p.name for p in d.iterdir())
    assert names == ["state.json"] + _backups(d)


def test_snapshot_skips_bad_or_missing_state(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    snapshot_state(d, now=T0)
    assert _backups(d) == []
    (d / "state.json").write_text("{not json")
    snapshot_state(d, now=T0)
    assert _backups(d) == []


def test_housekeeping_snapshots_before_prune():
    src = inspect.getsource(runner.run_daemons)
    assert "snapshot_state(" in src
    assert src.index("snapshot_state(") < src.index("state_backup_pruned")
