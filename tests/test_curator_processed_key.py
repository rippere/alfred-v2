"""A file in the inbox root whose path#hash key is already processed must be
archived, not skipped forever.

Two ways to get there, both seen in the main vault: the same bytes are dropped
again after ingestion, or inbox/processed/ (gitignored) is lost while the
inbox file comes back.
"""
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

from structlog.testing import capture_logs

from alfred.config import AlfredConfig
from alfred.daemons.curator import CuratorDaemon
from alfred.store.state import StateStore

BODY = b"---\ntype: note\nname: hello-world\n---\nSome inbox note body.\n"
HASH = hashlib.sha256(BODY).hexdigest()[:16]


def _setup(tmp_path: Path):
    vault = tmp_path / "vault"
    (vault / "inbox" / "processed").mkdir(parents=True)
    state = StateStore(tmp_path / "state.json")
    state.load()
    cfg = AlfredConfig(vault_path=vault, data_dir=tmp_path / "data")
    daemon = CuratorDaemon(cfg, state, asyncio.Queue())
    return daemon, state.state.curator_processed, vault / "inbox"


def _tick(daemon) -> list[dict]:
    with capture_logs() as logs:
        asyncio.run(daemon.tick())
    assert not [e for e in logs if e["event"] in ("curator.tick_error", "curator.ingest_error")]
    return [e for e in logs if e["event"] == "curator.duplicate_archived"]


def _files(d: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in d.glob("*.md")}


def test_same_bytes_redropped_leaves_one_archived_copy(tmp_path):
    daemon, _, inbox = _setup(tmp_path)
    (inbox / "drop.md").write_bytes(BODY)
    assert _tick(daemon) == []          # a normal ingest is not a duplicate
    (inbox / "drop.md").write_bytes(BODY)

    logs = _tick(daemon)

    assert _files(inbox) == {}
    assert _files(inbox / "processed") == {"drop.md": BODY}
    assert [(e["source"], e["action"]) for e in logs] == [("drop.md", "unlinked")]
    assert len(list((inbox.parent / "note").glob("*.md"))) == 1   # not re-ingested


def test_processed_key_without_archived_copy_is_archived(tmp_path):
    daemon, processed, inbox = _setup(tmp_path)
    processed[f"inbox/drop.md#{HASH}"] = "2026-08-07T00:00:00+00:00"
    (inbox / "drop.md").write_bytes(BODY)

    logs = _tick(daemon)

    assert _files(inbox) == {}
    assert _files(inbox / "processed") == {f"drop.{HASH}.md": BODY}
    assert [e["action"] for e in logs] == ["renamed"]
    assert not (inbox.parent / "note").exists()


def test_different_bytes_under_same_name_are_not_overwritten(tmp_path):
    daemon, processed, inbox = _setup(tmp_path)
    processed[f"inbox/drop.md#{HASH}"] = "2026-08-07T00:00:00+00:00"
    (inbox / "drop.md").write_bytes(BODY)
    (inbox / "processed" / "drop.md").write_bytes(b"other content\n")

    logs = _tick(daemon)

    assert _files(inbox) == {}
    assert _files(inbox / "processed") == {
        "drop.md": b"other content\n",
        f"drop.{HASH}.md": BODY,
    }
    assert [e["action"] for e in logs] == ["renamed"]


def test_identical_hash_suffixed_copy_counts_as_archived(tmp_path):
    daemon, processed, inbox = _setup(tmp_path)
    processed[f"inbox/drop.md#{HASH}"] = "2026-08-07T00:00:00+00:00"
    (inbox / "drop.md").write_bytes(BODY)
    (inbox / "processed" / "drop.md").write_bytes(b"other content\n")
    (inbox / "processed" / f"drop.{HASH}.md").write_bytes(BODY)

    assert [e["action"] for e in _tick(daemon)] == ["unlinked"]
    assert _files(inbox) == {}
    assert len(_files(inbox / "processed")) == 2


def test_occupied_hash_suffixed_name_is_never_overwritten(tmp_path):
    """A hand-edited archive copy can hold the suffixed name with other bytes."""
    daemon, processed, inbox = _setup(tmp_path)
    processed[f"inbox/drop.md#{HASH}"] = "2026-08-07T00:00:00+00:00"
    (inbox / "drop.md").write_bytes(BODY)
    (inbox / "processed" / f"drop.{HASH}.md").write_bytes(b"edited later\n")

    _tick(daemon)

    archived = _files(inbox / "processed")
    assert _files(inbox) == {}
    assert archived[f"drop.{HASH}.md"] == b"edited later\n"
    assert BODY in archived.values()
