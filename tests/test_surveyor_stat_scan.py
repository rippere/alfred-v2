"""The 60 s vault scan re-reads only notes whose stat changed.

It used to read and MD5 every note each tick (~1.7 s on the main vault). These
tests pin what the cache may not change: the same notes, in the same order,
with the same hashes as filtering ``rglob("*.md")`` and reading everything.
"""
from __future__ import annotations

import asyncio
import builtins
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import alfred.daemons.surveyor as surveyor
from alfred.config import AlfredConfig
from alfred.core.failures import peek_failures, reset_failures
from alfred.core.models import FileState
from alfred.core.provenance import is_daemon_generated_raw
from alfred.core.vault import is_sync_conflict
from alfred.store.state import StateStore

CONFLICT = "note.sync-conflict-20260622-101010-ABCDEF1.md"
needs_permissions = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file modes")


@pytest.fixture(autouse=True)
def _clean_failures():
    reset_failures()
    yield
    reset_failures()


@pytest.fixture
def settled(monkeypatch):
    """Treat just-written test files as old enough to cache."""
    monkeypatch.setattr(surveyor, "RACY_WINDOW_NS", -3_600_000_000_000)


@pytest.fixture
def reads(monkeypatch):
    """Names of the files the scan opens."""
    opened: list[str] = []

    def spy(path, *a, **k):
        opened.append(os.path.basename(path))
        return builtins.open(path, *a, **k)

    monkeypatch.setattr(surveyor, "open", spy, raising=False)
    return opened


def _daemon(tmp_path: Path, **cfg) -> surveyor.SurveyorDaemon:
    vault = tmp_path / "vault"
    vault.mkdir(exist_ok=True)
    state = StateStore(tmp_path / "state.json")
    state.load()
    config = AlfredConfig(vault_path=vault, data_dir=tmp_path / "data", **cfg)
    return surveyor.SurveyorDaemon(config, state, asyncio.Queue(), store=NS())


def _write(vault: Path, rel: str, text: str = "body") -> Path:
    path = vault / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def _read_everything(cfg) -> tuple[dict[str, str], list[str]]:
    """The scan this replaced: (current, paths that failed to read)."""
    current, failed = {}, []
    for md_file in cfg.vault_path.rglob("*.md"):
        rel = md_file.relative_to(cfg.vault_path)
        rel_str = str(rel).replace("\\", "/")
        archived = cfg.index_archived_sessions and rel_str.startswith(surveyor.ARCHIVED_SESSIONS)
        if not archived and any(part in cfg.ignore_dirs for part in rel.parts):
            continue
        if is_sync_conflict(md_file):
            continue
        try:
            raw = md_file.read_bytes()
        except OSError:
            failed.append(rel_str)
            continue
        if not is_daemon_generated_raw(raw):
            current[rel_str] = hashlib.md5(raw).hexdigest()
    return current, failed


# ---- same notes, same order, same errors ------------------------------------


@pytest.mark.parametrize("archived_ok", [False, True])
def test_matches_reading_everything_in_content_and_order(tmp_path, settled, monkeypatch, archived_ok):
    d = _daemon(
        tmp_path,
        ignore_dirs=["_archived", ".obsidian", "skip", "skip.md", "inbox/processed"],
        index_archived_sessions=archived_ok,
    )
    vault = d.cfg.vault_path
    for rel in (
        "top.md", ".hidden.md", ".md", "UPPER.MD", "note.txt", CONFLICT, "skip.md", "back\\slash.md",
        "a/1.md", "a/b/2.md", "a/b/c/3.md", "a/z/4.md", "b/5.md", "b/a/6.md", ".dot/7.md",
        "skip/8.md", "a/skip/9.md", "inbox/processed/10.md",
        ".obsidian/11.md", "a/.obsidian/12.md",
        "_archived/13.md", "_archived/dedup/14.md", "_archived/session/15.md",
        "_archived/session/skip/16.md", f"_archived/session/{CONFLICT}", "a/_archived/session/17.md",
        "_archived/session\\18.md", "_archived\\session/19.md",
        "folder.md/inside.md", "target/20.md",
    ):
        _write(vault, rel, f"body of {rel}")
    _write(vault, "a/generated.md", "---\ngenerated_by: llm\n---\n")
    outside = _write(tmp_path, "outside/21.md")
    (vault / "linked-note.md").symlink_to(outside)
    (vault / "linked-dir").symlink_to(outside.parent)
    (vault / "linked-dir.md").symlink_to(outside.parent)
    (vault / "dangling.md").symlink_to(tmp_path / "nowhere")
    (vault / "a/loop").symlink_to(vault)

    failures: list[str] = []
    monkeypatch.setattr(
        surveyor, "record_failure", lambda key, error, path: failures.append(path))
    expected, expected_failures = _read_everything(d.cfg)
    assert {"top.md", ".hidden.md", ".md", "linked-note.md", "folder.md/inside.md"} <= set(expected)
    assert sorted(expected_failures) == ["dangling.md", "folder.md", "linked-dir.md"]
    assert ("_archived/session/skip/16.md" in expected) is archived_ok

    for _scan in ("cold", "cached"):
        failures.clear()
        diff = d._compute_diff()
        assert list(diff["current"].items()) == list(expected.items())
        assert diff["new"] == list(expected)
        assert failures == expected_failures


def test_missing_vault_is_an_empty_scan(tmp_path):
    d = _daemon(tmp_path)
    d.cfg.vault_path.rmdir()
    assert d._compute_diff() == {"new": [], "changed": [], "deleted": [], "current": {}}


@needs_permissions
def test_unlistable_directory_is_skipped(tmp_path):
    d = _daemon(tmp_path)
    _write(d.cfg.vault_path, "ok.md")
    locked = _write(d.cfg.vault_path, "locked/a.md").parent
    locked.chmod(0)
    try:
        assert list(d._compute_diff()["current"]) == ["ok.md"]
    finally:
        locked.chmod(0o755)
    assert peek_failures() == {}


@needs_permissions
def test_unreadable_note_is_recorded_every_scan_until_it_reads(tmp_path, settled):
    d = _daemon(tmp_path)
    note = _write(d.cfg.vault_path, "a.md")
    d._compute_diff()
    before = note.stat().st_ctime_ns
    while note.stat().st_ctime_ns == before:  # until the clock tick has moved on
        note.chmod(0)
    for n in (1, 2):
        assert d._compute_diff()["current"] == {}
        assert peek_failures() == {"surveyor.file_read_failed": n}
    note.chmod(0o644)
    assert d._compute_diff()["current"] == {"a.md": _md5("body")}


# ---- when a note is read again ----------------------------------------------


def test_unchanged_notes_are_read_once(tmp_path, settled, reads):
    d = _daemon(tmp_path)
    _write(d.cfg.vault_path, "a.md")
    _write(d.cfg.vault_path, "gen.md", "---\ngenerated_by: llm\n---\n")
    first = d._compute_diff()
    assert first["current"] == {"a.md": _md5("body")}
    assert sorted(reads) == ["a.md", "gen.md"]
    reads.clear()
    assert d._compute_diff() == first
    assert reads == []


def test_diff_still_compares_cached_hashes_with_state(tmp_path, settled, reads):
    d = _daemon(tmp_path)
    for rel in ("same.md", "stale.md", "new.md"):
        _write(d.cfg.vault_path, rel)
    d._compute_diff()
    reads.clear()
    d.state.state.files.update({
        "same.md": FileState(md5=_md5("body")),
        "stale.md": FileState(md5="old"),
        "gone.md": FileState(md5="old"),
    })
    diff = d._compute_diff()
    assert (diff["new"], diff["changed"], diff["deleted"]) == (["new.md"], ["stale.md"], ["gone.md"])
    assert reads == []


def test_same_size_edit_with_mtime_restored_is_seen(tmp_path, settled, reads):
    d = _daemon(tmp_path)
    note = _write(d.cfg.vault_path, "a.md", "one")
    before = note.stat()
    d._compute_diff()
    # ctime cannot be set, so retry until the clock tick has moved on.
    while note.stat().st_ctime_ns == before.st_ctime_ns:
        note.write_text("two")
        os.utime(note, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = note.stat()
    assert (after.st_mtime_ns, after.st_size, after.st_ino) == (
        before.st_mtime_ns, before.st_size, before.st_ino)
    assert d._compute_diff()["current"] == {"a.md": _md5("two")}


@pytest.mark.parametrize("field", ["st_mtime_ns", "st_ctime_ns", "st_size", "st_ino", "st_dev"])
def test_every_signature_field_counts(field):
    st = dict(st_mtime_ns=1, st_ctime_ns=2, st_size=3, st_ino=4, st_dev=5)
    changed = {**st, field: 99}
    assert surveyor._stat_signature(NS(**st)) != surveyor._stat_signature(NS(**changed))


def test_symlinked_note_follows_its_target(tmp_path, settled):
    d = _daemon(tmp_path)
    target = _write(tmp_path, "outside.md", "one")
    (d.cfg.vault_path / "link.md").symlink_to(target)
    d._compute_diff()
    assert set(d._scan_cache) == {"link.md"}  # keyed on the target's stat
    target.write_text("longer")
    assert d._compute_diff()["current"] == {"link.md": _md5("longer")}


def test_note_that_gains_or_loses_the_llm_marker(tmp_path, settled):
    d = _daemon(tmp_path)
    note = _write(d.cfg.vault_path, "a.md")
    d._compute_diff()
    note.write_text("---\ngenerated_by: llm\n---\n")
    assert d._compute_diff()["current"] == {}
    note.write_text("mine now")
    assert d._compute_diff()["current"] == {"a.md": _md5("mine now")}


@pytest.mark.parametrize("fresh", ["mtime", "ctime"])
def test_recently_changed_note_is_not_cached(tmp_path, monkeypatch, reads, fresh):
    d = _daemon(tmp_path)
    note = _write(d.cfg.vault_path, "a.md")
    st = note.stat()
    now = st.st_ctime_ns
    if fresh == "mtime":
        os.utime(note, ns=(now, now + 60_000_000_000))
        now += 60_000_000_000
    else:
        os.utime(note, ns=(0, 0))
    clock = NS(monotonic=lambda: 0.0, time_ns=lambda: now + 1_000_000_000)
    monkeypatch.setattr(surveyor, "time", clock)
    d._compute_diff()
    d._compute_diff()
    assert reads == ["a.md", "a.md"]
    # Once the timestamps are older than the window, one more read caches it.
    clock.time_ns = lambda: now + 10_000_000_000
    d._compute_diff()
    d._compute_diff()
    assert reads == ["a.md"] * 3


def test_note_changed_during_the_read_is_not_cached(tmp_path, settled, monkeypatch):
    d = _daemon(tmp_path)
    note = _write(d.cfg.vault_path, "a.md", "one")
    opened = []

    def write_then_open(path, *a, **k):
        opened.append(path)
        if len(opened) == 1:
            note.write_text("longer")
        return builtins.open(path, *a, **k)

    monkeypatch.setattr(surveyor, "open", write_then_open, raising=False)
    d._compute_diff()
    assert d._scan_cache == {}
    assert d._compute_diff()["current"] == {"a.md": _md5("longer")}
    assert len(opened) == 2


def test_vanished_and_newly_ignored_notes_leave_the_cache(tmp_path, settled):
    d = _daemon(tmp_path)
    for rel in ("keep.md", "gone.md", "dir/moved.md"):
        _write(d.cfg.vault_path, rel)
    d._compute_diff()
    assert set(d._scan_cache) == {"keep.md", "gone.md", "dir/moved.md"}
    (d.cfg.vault_path / "gone.md").unlink()
    d.cfg.ignore_dirs = ["dir"]
    assert set(d._compute_diff()["current"]) == {"keep.md"}
    assert set(d._scan_cache) == {"keep.md"}


# ---- the periodic full read -------------------------------------------------


def test_full_read_is_forced_after_the_interval(tmp_path, settled, monkeypatch, reads):
    d = _daemon(tmp_path)
    assert d.cfg.full_scan_interval_s == 6 * 3600
    _write(d.cfg.vault_path, "a.md")
    clock = NS(now=1000.0, time_ns=surveyor.time.time_ns)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(surveyor, "time", clock)

    d._compute_diff()
    # A change no stat field shows: only a full read can find it.
    d._scan_cache["a.md"] = (d._scan_cache["a.md"][0], "wrong")
    clock.now += 6 * 3600 - 1
    assert d._compute_diff()["current"] == {"a.md": "wrong"}
    assert reads == ["a.md"]
    clock.now += 1
    assert d._compute_diff()["current"] == {"a.md": _md5("body")}
    assert reads == ["a.md"] * 2
    clock.now += 60
    d._compute_diff()
    assert reads == ["a.md"] * 2


def test_interval_zero_reads_everything_every_scan(tmp_path, settled, reads):
    d = _daemon(tmp_path, full_scan_interval_s=0)
    _write(d.cfg.vault_path, "a.md")
    d._compute_diff()
    d._compute_diff()
    assert reads == ["a.md", "a.md"]


def test_interval_loads_from_yaml(tmp_path):
    conf = tmp_path / "c.yaml"
    conf.write_text(f"vault:\n  path: {tmp_path}\nsurveyor:\n  full_scan_interval_s: 42\n")
    assert AlfredConfig.load(conf).full_scan_interval_s == 42.0
