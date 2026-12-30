from __future__ import annotations
import asyncio
from structlog.testing import capture_logs
from alfred.config import AlfredConfig
from alfred.core.models import FileState
from alfred.daemons.janitor import JanitorDaemon
from alfred.store.state import StateStore


class _Store:
    def __init__(self):
        self.delete_calls = []

    def delete_file(self, rel_path, chunk_ids=None):
        self.delete_calls.append((rel_path, list(chunk_ids) if chunk_ids else chunk_ids))


class _RecLog:
    def __init__(self):
        self.events = []

    def _rec(self, event=None, *args, **kwargs):
        self.events.append(event)

    debug = info = warning = warn = error = exception = critical = msg = _rec

    def bind(self, **kwargs):
        return self


def _make(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "inbox").mkdir()
    cfg = AlfredConfig(vault_path=vault, data_dir=tmp_path / "data")
    state = StateStore(tmp_path / "state.json")
    state.load()
    store = _Store()
    daemon = JanitorDaemon(cfg, state, asyncio.Queue(), store=store)
    rec = _RecLog()
    daemon.log = rec
    return daemon, state, store, rec


def _pair(vault, dirname, seed):
    body = "Paragraph " + seed + ": " + " ".join(seed + "-word" + str(i) for i in range(40))
    d = vault / dirname
    d.mkdir(parents=True, exist_ok=True)
    (d / "keeper.md").write_text("---\ntype: note\n---\n" + body + "\nExtra unique keeper line for " + seed + ".\n")
    (d / "dupe.md").write_text("---\ntype: note\n---\n" + body + "\n")
    return body


def _run(daemon, rec):
    with capture_logs() as cap:
        asyncio.run(daemon._dedup_sweep())
    return [e.get("event") for e in cap] + list(rec.events)


def test_default_cap_is_20(tmp_path):
    cfg = AlfredConfig(vault_path=tmp_path, data_dir=tmp_path / "data")
    assert cfg.janitor_dedup_max_merges_per_sweep == 20


def test_dupe_is_archived_not_deleted(tmp_path):
    daemon, state, store, rec = _make(tmp_path)
    vault = daemon.cfg.vault_path
    body = _pair(vault, "notes", "alpha")
    state.state.files["notes/dupe.md"] = FileState(md5="x", chunk_ids=["notes/dupe.md::chunk_00"])
    state.state.files["notes/keeper.md"] = FileState(md5="y", chunk_ids=["notes/keeper.md::chunk_00"])
    _run(daemon, rec)
    assert not (vault / "notes" / "dupe.md").exists()
    assert (vault / "notes" / "keeper.md").exists()
    archived = vault / "_archived" / "dedup" / "notes" / "dupe.md"
    assert archived.is_file()
    assert body in archived.read_text()
    assert store.delete_calls == [("notes/dupe.md", ["notes/dupe.md::chunk_00"])]
    assert "notes/dupe.md" not in state.state.files
    assert "notes/keeper.md" in state.state.files


def test_archive_collision_gets_suffix(tmp_path):
    daemon, state, store, rec = _make(tmp_path)
    vault = daemon.cfg.vault_path
    body = _pair(vault, "notes", "beta")
    adir = vault / "_archived" / "dedup" / "notes"
    adir.mkdir(parents=True)
    (adir / "dupe.md").write_text("previously archived\n")
    _run(daemon, rec)
    assert (adir / "dupe.md").read_text() == "previously archived\n"
    others = [p for p in adir.iterdir() if p.name != "dupe.md"]
    assert len(others) == 1
    assert others[0].name.startswith("dupe")
    assert body in others[0].read_text()
    assert not (vault / "notes" / "dupe.md").exists()
    assert len(store.delete_calls) == 1
    assert store.delete_calls[0][0] == "notes/dupe.md"


def test_merges_capped_per_sweep(tmp_path):
    daemon, state, store, rec = _make(tmp_path)
    daemon.cfg.janitor_dedup_max_merges_per_sweep = 2
    vault = daemon.cfg.vault_path
    for i, name in enumerate(["a", "b", "c", "d"]):
        _pair(vault, name, "s" + str(i) + "x")
    events = _run(daemon, rec)
    remaining = [p for p in vault.rglob("dupe.md") if "_archived" not in p.relative_to(vault).parts]
    archived = list((vault / "_archived" / "dedup").rglob("*.md"))
    assert len(archived) == 2
    assert len(remaining) == 2
    assert len(store.delete_calls) == 2
    assert "janitor.dedup_capped" in events


def test_no_cap_log_under_cap(tmp_path):
    daemon, state, store, rec = _make(tmp_path)
    vault = daemon.cfg.vault_path
    for i, name in enumerate(["a", "b", "c", "d"]):
        _pair(vault, name, "u" + str(i) + "y")
    events = _run(daemon, rec)
    assert len(list((vault / "_archived" / "dedup").rglob("*.md"))) == 4
    assert len(store.delete_calls) == 4
    assert "janitor.dedup_capped" not in events
