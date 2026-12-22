"""Gated keyword retrieval: rare-token gate, note-level RRF, store + engine wiring.

The contract pinned here: a query with no rare token is ranked exactly as the
dense-only pipeline ranks it (same store call, no keyword pass), and a table
without the text column or FTS index keeps working and never runs the pass.
"""
from __future__ import annotations

import lancedb
import pyarrow as pa
import pytest

from alfred.config import AlfredConfig
from alfred.query.engine import QueryEngine, QueryOptions
from alfred.query.keyword import fts_query, fuse_by_note, rare_tokens
from alfred.store.lancedb_store import TEXT_COLUMN, LanceDBStore
from alfred.store.types import SearchHit

DIMS = 4


# ── Gate ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("query, expected", [
    ("where is ALFRED_DATA_DIR set", ["ALFRED_DATA_DIR"]),
    ("what does config.yaml say about ports", ["config.yaml"]),
    ("ModuleNotFoundError when starting the daemon", ["ModuleNotFoundError"]),
    ("why did it say 'table already exists'", ["table already exists"]),
    ("errors in src/alfred/query", ["src/alfred/query"]),
    ("flash the esp32 board", ["esp32"]),
    ("what is snake_case_name for", ["snake_case_name"]),
    ("run it with --dry-run first", ["--dry-run"]),
    ("what calls rare_tokens()", ["rare_tokens()"]),
    ("the gpu-fabric-sim study plan", ["gpu-fabric-sim"]),
    ("ENOENT on the mount", ["ENOENT"]),
    ("alfred.query.engine timing", ["alfred.query.engine"]),
    ("check the .env file", [".env"]),
    ("what is in docs/setup.md", ["docs/setup.md"]),
    ("rtx-4090 power draw", ["rtx-4090"]),
])
def test_rare_tokens_open_the_gate(query, expected):
    assert rare_tokens(query) == expected


@pytest.mark.parametrize("query", [
    "what am I working on?",
    "tell me about Alice Moreau and the Denver trip",  # plain capitalised names
    "follow-up on the e-mail from last week",          # common hyphenated words
    "I don't know, e.g. the 3d printing stuff",        # apostrophe, abbreviation, unit
    "plans for the next 24h and/or 2nd week",          # units, ordinals, and/or
    "notes from 2026",                                 # a bare number
    "MIT application essay and NSF interview prep",    # short acronyms are names
    "the deal/contact brief, build-in-public posts",   # prose slash and hyphen
    "end-to-end state-of-the-art self-healing",
    "Error when starting, any Warning in the log?",   # bare words, not class names
    "",
])
def test_vague_questions_do_not_open_the_gate(query):
    assert rare_tokens(query) == []


def test_rare_tokens_dedupes_case_insensitively():
    assert rare_tokens("config.yaml vs CONFIG.YAML") == ["config.yaml"]


def test_fts_query_uses_only_rare_tokens_and_strips_syntax():
    q = fts_query(rare_tokens('what is "foo:bar (baz)" in config.yaml'))
    assert q == "foo bar baz config.yaml"
    assert "what" not in q


# ── Fusion ────────────────────────────────────────────────────────────────────

def _h(path, idx=0, score=0.5):
    return SearchHit(chunk_id=f"{path}::chunk_{idx}", rel_path=path, score=score)


def test_fusion_is_note_level_and_keeps_best_chunk():
    dense = [_h("a.md", 0, 0.9), _h("a.md", 1, 0.8), _h("a.md", 2, 0.7), _h("b.md", 0, 0.6)]
    kw = [_h("c.md", 3, 12.0), _h("b.md", 4, 9.0)]
    out = fuse_by_note(dense, kw, top_k=8)
    paths = [h.rel_path for h in out]
    assert sorted(paths) == ["a.md", "b.md", "c.md"]          # one slot per note
    assert len(paths) == len(set(paths))
    a = next(h for h in out if h.rel_path == "a.md")
    assert a.chunk_id == "a.md::chunk_0" and a.score == 0.9   # best dense chunk kept


def test_fusion_ranks_notes_in_both_lists_first():
    dense = [_h("a.md", score=0.9), _h("b.md", score=0.8)]
    kw = [_h("b.md", 5, score=3.0), _h("c.md", score=2.0)]
    out = fuse_by_note(dense, kw, top_k=3, k=60)
    assert [h.rel_path for h in out] == ["b.md", "a.md", "c.md"]
    b = out[0]
    # b ranked 2nd in dense, 1st in keyword: keyword chunk, dense cosine score.
    assert b.chunk_id == "b.md::chunk_5" and b.score == 0.8
    # Keyword-only notes sit at the lowest dense score, not the raw FTS score.
    assert out[2].score == 0.8


def test_fusion_respects_top_k_and_handles_empty_lists():
    dense = [_h(f"n{i}.md", score=1 - i / 100) for i in range(10)]
    assert len(fuse_by_note(dense, [], top_k=4)) == 4
    assert [h.rel_path for h in fuse_by_note(dense, [], top_k=4)] == ["n0.md", "n1.md", "n2.md", "n3.md"]
    assert fuse_by_note([], [], top_k=4) == []
    only_kw = fuse_by_note([], [_h("x.md", score=7.0)], top_k=4)
    assert [h.rel_path for h in only_kw] == ["x.md"] and only_kw[0].score == 0.0


# ── Store ─────────────────────────────────────────────────────────────────────

def _row(path, vec, text, rtype="note", idx=0):
    return {"chunk_id": f"{path}::chunk_{idx}", "dense": vec, "record_type": rtype,
            "name": path, "chunk_index": idx, "text": text}


def _old_table(uri, collection="t"):
    """A table in the pre-text-column schema, as live stores have today."""
    db = lancedb.connect(uri)
    schema = pa.schema([
        pa.field("id", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), DIMS)),
        pa.field("record_type", pa.string()),
        pa.field("name", pa.string()),
        pa.field("chunk_index", pa.int32()),
    ])
    db.create_table(collection, schema=schema, mode="create")


def test_new_table_has_text_column(tmp_path):
    s = LanceDBStore(str(tmp_path / "db"), collection="t", dims=DIMS)
    assert TEXT_COLUMN in s._tbl.schema.names
    assert not s.keyword_ready()          # column, but no index yet
    s.upsert_many([_row("a.md", [1, 0, 0, 0], "ALFRED_DATA_DIR here")])
    assert s.keyword_search("ALFRED_DATA_DIR") == []


def test_old_table_without_text_column_keeps_working(tmp_path):
    uri = str(tmp_path / "db")
    _old_table(uri)
    s = LanceDBStore(uri, collection="t", dims=DIMS)
    assert TEXT_COLUMN not in s._tbl.schema.names
    s.upsert_many([_row("a.md", [1, 0, 0, 0], "some text")])     # no schema mismatch
    s.upsert("b.md::chunk_0", [0, 1, 0, 0], {}, "note", "b", text="more text")
    assert s.count() == 2
    assert TEXT_COLUMN not in s._tbl.schema.names
    assert not s.keyword_ready()
    assert s.keyword_search("some") == []
    assert [h.rel_path for h in s.search([1, 0, 0, 0], {}, top_k=1)] == ["a.md"]


def _indexed_store(tmp_path):
    s = LanceDBStore(str(tmp_path / "db"), collection="t", dims=DIMS)
    s.upsert_many([
        _row("notes/env.md", [1, 0, 0, 0], "set ALFRED_DATA_DIR before start", "note"),
        _row("session/s.md", [0, 1, 0, 0], "ALFRED_DATA_DIR was wrong again", "session"),
        _row("inbox/i.md", [0, 0, 1, 0], "ALFRED_DATA_DIR inbox copy", "note"),
        _row("notes/big.md", [0, 0, 0, 1], None, "note"),        # catch-all: NULL text
    ])
    s._tbl.create_fts_index(TEXT_COLUMN)
    return s


def test_keyword_search_finds_identifier_and_filters(tmp_path):
    s = _indexed_store(tmp_path)
    assert s.keyword_ready()
    paths = {h.rel_path for h in s.keyword_search("ALFRED_DATA_DIR")}
    assert paths == {"notes/env.md", "session/s.md"}             # inbox and NULL text out
    assert {h.rel_path for h in s.keyword_search("ALFRED_DATA_DIR", include_inbox=True)} >= {"inbox/i.md"}
    only = s.keyword_search("ALFRED_DATA_DIR", record_types=["session"])
    assert [h.rel_path for h in only] == ["session/s.md"]
    with pytest.raises(ValueError):
        s.keyword_search("x", record_types=["bad type"])


def test_rows_written_after_the_index_are_still_found(tmp_path):
    s = _indexed_store(tmp_path)
    s.upsert_many([_row("notes/late.md", [1, 1, 0, 0], "late QUEUE_DEPTH_MAX note")])
    assert [h.rel_path for h in s.keyword_search("QUEUE_DEPTH_MAX")] == ["notes/late.md"]


# ── Engine ────────────────────────────────────────────────────────────────────

class _FakeStore:
    def __init__(self, ready=True, kw_hits=None, kw_raises=False):
        self.ready = ready
        self.kw_hits = kw_hits or []
        self.kw_raises = kw_raises
        self.search_calls: list[int] = []
        self.kw_calls: list[str] = []

    def search(self, dense_vec, sparse_vec, top_k, include_inbox=False):
        self.search_calls.append(top_k)
        return [_h(f"d{i}.md", score=0.9 - i / 100) for i in range(top_k)]

    def keyword_ready(self):
        return self.ready

    def keyword_search(self, query, top_k=8, include_inbox=False, record_types=None):
        self.kw_calls.append(query)
        if self.kw_raises:
            raise RuntimeError("fts down")
        return self.kw_hits

    def count(self):
        return 0


class _FakeEmbedder:
    def embed(self, text):
        return [0.1] * 768


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    vault.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr("alfred.embed.reranker.rerank", lambda q, hits, texts, top_n: hits[:top_n])

    def _make(store, **cfg_kw):
        eng = QueryEngine(AlfredConfig(vault_path=vault, data_dir=data, **cfg_kw))
        eng._store = store
        eng._embedder = _FakeEmbedder()
        return eng
    return _make


OPTS = {"top_k": 4, "use_hopfield": False, "use_graph": False,
        "use_ebbinghaus": False, "include_synthesis": False}


def test_no_rare_token_is_identical_to_dense_only(make_engine):
    gated = _FakeStore(kw_hits=[_h("kw.md", score=5.0)])
    off = _FakeStore()
    a = make_engine(gated).query("what am I working on?", QueryOptions(**OPTS))
    b = make_engine(off, keyword_search_enabled=False).query("what am I working on?", QueryOptions(**OPTS))
    assert gated.kw_calls == []
    assert gated.search_calls == off.search_calls == [4]
    assert [(h.chunk_id, h.score) for h in a.hits] == [(h.chunk_id, h.score) for h in b.hits]
    assert "keyword" not in a.elapsed


def test_rare_token_fuses_keyword_hits(make_engine):
    store = _FakeStore(kw_hits=[_h("kw.md", 2, score=5.0), _h("d1.md", 0, score=4.0)])
    res = make_engine(store).query("where is ALFRED_DATA_DIR set", QueryOptions(**OPTS))
    assert store.kw_calls == ["ALFRED_DATA_DIR"]
    assert store.search_calls == [50]                            # widened dense pool
    paths = [h.rel_path for h in res.hits]
    assert len(paths) == 4 and len(set(paths)) == 4
    assert paths[0] == "d1.md" and "kw.md" in paths
    assert "keyword" in res.elapsed


def test_gate_stays_shut_without_a_keyword_index(make_engine):
    store = _FakeStore(ready=False, kw_hits=[_h("kw.md")])
    make_engine(store).query("where is ALFRED_DATA_DIR set", QueryOptions(**OPTS))
    assert store.kw_calls == [] and store.search_calls == [4]


def test_keyword_failure_degrades_to_dense(make_engine):
    store = _FakeStore(kw_raises=True)
    res = make_engine(store).query("where is ALFRED_DATA_DIR set", QueryOptions(**OPTS))
    assert [h.rel_path for h in res.hits] == ["d0.md", "d1.md", "d2.md", "d3.md"]


# ── Surveyor write path ───────────────────────────────────────────────────────

def test_surveyor_sends_text_and_nulls_catch_all_notes(tmp_path, monkeypatch):
    import asyncio

    from alfred.daemons.surveyor import SurveyorDaemon
    from alfred.store.state import StateStore

    vault = tmp_path / "vault"
    (vault / "notes").mkdir(parents=True)
    (vault / "notes" / "small.md").write_text("---\ntype: note\n---\nALFRED_DATA_DIR lives here\n")
    big = "\n\n".join(f"## Part {i}\n" + ("filler " * 200) for i in range(6))
    (vault / "notes" / "big.md").write_text("---\ntype: note\n---\n" + big)
    cfg = AlfredConfig(vault_path=vault, data_dir=tmp_path / "data", keyword_index_max_chunks=2)
    state = StateStore(tmp_path / "state.json")
    state.load()

    class _Store:
        def __init__(self):
            self.rows = {}

        def upsert_many(self, rows):
            for r in rows:
                self.rows[r["chunk_id"]] = r

        def delete_file(self, rel_path, chunk_ids=None):
            pass

    class _Emb:
        async def embed(self, text):
            return [0.1] * DIMS

        async def close(self):
            pass

    store = _Store()
    daemon = SurveyorDaemon(cfg, state, asyncio.Queue(), store=store)
    monkeypatch.setattr(daemon, "_get_embedder", lambda: _Emb())
    monkeypatch.setattr(daemon, "_get_bm25", lambda: type("B", (), {"is_fitted": False})())
    asyncio.run(daemon._process_diff({
        "new": ["notes/small.md", "notes/big.md"], "changed": [], "deleted": [],
        "current": {"notes/small.md": "m1", "notes/big.md": "m2"},
    }))
    small = [r for cid, r in store.rows.items() if cid.startswith("notes/small.md")]
    bigs = [r for cid, r in store.rows.items() if cid.startswith("notes/big.md")]
    assert len(small) == 1 and "ALFRED_DATA_DIR" in small[0]["text"]
    assert len(bigs) > 2 and all(r["text"] is None for r in bigs)


def test_stopword_only_quoted_span_is_not_a_rare_token():
    from alfred.query.keyword import rare_tokens
    assert rare_tokens('what is "to be or not"?') == []
    assert rare_tokens('find "to be or not" in alfred_query.py') == ["alfred_query.py"]


def test_rare_token_with_no_keyword_hits_matches_dense_only(make_engine):
    gated = _FakeStore(kw_hits=[])
    off = _FakeStore()
    q = "where is NO_SUCH_IDENTIFIER set"
    a = make_engine(gated).query(q, QueryOptions(**OPTS))
    b = make_engine(off, keyword_search_enabled=False).query(q, QueryOptions(**OPTS))
    assert gated.kw_calls == ["NO_SUCH_IDENTIFIER"]
    assert [(h.chunk_id, h.score) for h in a.hits] == [(h.chunk_id, h.score) for h in b.hits]
