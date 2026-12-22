"""`alfred fts-backfill`: adds the text column in place, idempotently.

Pinned: a dry run writes nothing; adding the column leaves every vector and
the vector index untouched; a second run writes nothing; catch-all notes get
NULL text; --refill applies a changed threshold; --drop rolls back cleanly.
"""
from __future__ import annotations

import lancedb
import numpy as np
import pyarrow as pa
from typer.testing import CliRunner

from alfred.core.vault import chunk_record, parse_file
from alfred.store.fts_backfill import backfill, drop_keyword_index
from alfred.store.lancedb_store import TEXT_COLUMN, LanceDBStore

DIMS = 4


def _vault(tmp_path):
    v = tmp_path / "vault"
    (v / "notes").mkdir(parents=True)
    (v / "notes" / "env.md").write_text("---\ntype: note\nname: env\n---\nSet ALFRED_DATA_DIR before start.\n")
    (v / "notes" / "plain.md").write_text("---\ntype: note\nname: plain\n---\nNothing special here.\n")
    long_body = "\n\n".join(f"## Part {i}\n" + ("filler words QUEUE_DEPTH_MAX " * 40) for i in range(12))
    (v / "notes" / "big.md").write_text("---\ntype: note\nname: big\n---\n" + long_body)
    return v


def _seed_old_table(uri, vault):
    """Old-schema table holding every chunk the surveyor would have written."""
    db = lancedb.connect(uri)
    ids, vecs = [], []
    for rel in ("notes/env.md", "notes/plain.md", "notes/big.md"):
        for cid, _ in chunk_record(parse_file(vault, rel)):
            ids.append(cid)
            vecs.append(np.random.default_rng(len(ids)).random(DIMS).astype("float32").tolist())
    ids.append("notes/gone.md::chunk_0")                    # note deleted from the vault
    vecs.append([0.5] * DIMS)
    db.create_table("t", pa.table({
        "id": ids,
        "vector": pa.array(vecs, type=pa.list_(pa.float32(), DIMS)),
        "record_type": ["note"] * len(ids),
        "name": ["n"] * len(ids),
        "chunk_index": pa.array([0] * len(ids), type=pa.int32()),
    }))
    return len(ids)


def _vectors(store):
    t = store._tbl.search().select(["id", "vector"]).limit(None).to_arrow()
    return dict(zip(t.column("id").to_pylist(), t.column("vector").to_pylist()))


def test_backfill_dry_run_then_apply_then_idempotent(tmp_path):
    vault = _vault(tmp_path)
    uri = str(tmp_path / "db")
    n = _seed_old_table(uri, vault)
    big_chunks = len(chunk_record(parse_file(vault, "notes/big.md")))
    assert big_chunks > 3
    store = LanceDBStore(uri, collection="t", dims=DIMS)
    before = _vectors(store)
    v0 = store._tbl.version

    dry = backfill(store, vault, max_chunks=3)
    assert not dry.applied and store._tbl.version == v0
    assert TEXT_COLUMN not in store._tbl.schema.names
    assert dry.rows == n and dry.notes == 4
    assert dry.excluded_notes == 1 and dry.excluded_rows == big_chunks
    assert dry.unreadable_notes == 1 and dry.with_text == 2

    rep = backfill(store, vault, max_chunks=3, apply=True)
    assert rep.applied and rep.index_action == "created"
    assert TEXT_COLUMN in store._tbl.schema.names and store.keyword_ready()
    assert _vectors(store) == before                         # vectors untouched
    assert [h.rel_path for h in store.keyword_search("ALFRED_DATA_DIR")] == ["notes/env.md"]
    assert store.keyword_search("QUEUE_DEPTH_MAX") == []      # catch-all left out

    again = backfill(store, vault, max_chunks=3, apply=True)
    assert again.to_write == 0 and again.index_action == "optimized"


def test_backfill_fills_rows_written_without_text(tmp_path):
    vault = _vault(tmp_path)
    uri = str(tmp_path / "db")
    _seed_old_table(uri, vault)
    store = LanceDBStore(uri, collection="t", dims=DIMS)
    backfill(store, vault, max_chunks=100, apply=True)
    # An old-version writer (no text) after the column exists leaves NULL.
    (vault / "notes" / "late.md").write_text("---\ntype: note\n---\nlate HTTP_PROXY note\n")
    store._tbl.merge_insert("id").when_not_matched_insert_all().execute(pa.table({
        "id": [chunk_record(parse_file(vault, "notes/late.md"))[0][0]],
        "vector": pa.array([[0.1] * DIMS], type=pa.list_(pa.float32(), DIMS)),
        "record_type": ["note"], "name": ["late"],
        "chunk_index": pa.array([0], type=pa.int32()),
    }))
    assert store.keyword_search("HTTP_PROXY") == []
    rep = backfill(store, vault, max_chunks=100, apply=True)
    assert rep.to_write == 1 and rep.with_text == 1
    assert [h.rel_path for h in store.keyword_search("HTTP_PROXY")] == ["notes/late.md"]


def test_refill_applies_a_new_threshold(tmp_path):
    vault = _vault(tmp_path)
    uri = str(tmp_path / "db")
    _seed_old_table(uri, vault)
    store = LanceDBStore(uri, collection="t", dims=DIMS)
    backfill(store, vault, max_chunks=3, apply=True)
    assert store.keyword_search("QUEUE_DEPTH_MAX") == []
    backfill(store, vault, max_chunks=100, apply=True, refill=True)
    assert {h.rel_path for h in store.keyword_search("QUEUE_DEPTH_MAX")} == {"notes/big.md"}


def test_drop_rolls_back(tmp_path):
    vault = _vault(tmp_path)
    uri = str(tmp_path / "db")
    _seed_old_table(uri, vault)
    store = LanceDBStore(uri, collection="t", dims=DIMS)
    before = _vectors(store)
    backfill(store, vault, max_chunks=3, apply=True)
    assert drop_keyword_index(store)
    assert TEXT_COLUMN not in store._tbl.schema.names and not store.keyword_ready()
    assert _vectors(store) == before
    assert not drop_keyword_index(store)
    # Writers still work on the rolled-back table.
    store.upsert_many([{"chunk_id": "x.md::chunk_0", "dense": [0.0] * DIMS, "record_type": "note",
                        "name": "x", "chunk_index": 0, "text": "ignored"}])


def test_cli_dry_run_changes_nothing(tmp_path, monkeypatch):
    from alfred import cli

    vault = _vault(tmp_path)
    data = tmp_path / "data"
    uri = str(data / "lancedb")
    data.mkdir()
    _seed_old_table(uri, vault)

    from alfred.config import AlfredConfig
    cfg = AlfredConfig(vault_path=vault, data_dir=data, milvus_collection="t", embed_dims=DIMS)
    monkeypatch.setattr(cli, "_load", lambda path: cfg)
    runner = CliRunner()
    res = runner.invoke(cli.app, ["fts-backfill"])
    assert res.exit_code == 0, res.output
    assert "Dry run" in res.output
    assert TEXT_COLUMN not in lancedb.connect(uri).open_table("t").schema.names
    res = runner.invoke(cli.app, ["fts-backfill", "--apply"])
    assert res.exit_code == 0, res.output
    assert TEXT_COLUMN in lancedb.connect(uri).open_table("t").schema.names
