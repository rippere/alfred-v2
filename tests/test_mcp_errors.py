"""Per-section error shaping for vault_query, and the bounded post-query save.

A failure in one stage must say which stage failed rather than surface as an
opaque crash, a synthesis outage must not throw away the retrieval work, and a
state save stuck behind another process's lock must not hold the query.
"""
from __future__ import annotations

import asyncio
import fcntl
import os
from pathlib import Path

import fastmcp
import pytest

from alfred.config import AlfredConfig
from alfred.core import failures
from alfred.core.local_llm import LocalLLMUnavailable
from alfred.mcp.server import build_vault_server
from alfred.mcp.tools import ToolDeps, vault_query_impl
from alfred.query import engine as engine_mod
from alfred.query.engine import QueryEngine, QueryOptions, SynthesisUnavailable
from alfred.store.types import SearchHit


@pytest.fixture
def cfg(tmp_path: Path) -> AlfredConfig:
    vault = tmp_path / "vault"
    (vault / "notes").mkdir(parents=True)
    (vault / "notes" / "alpha.md").write_text("---\ntype: note\n---\nalpha body text\n")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return AlfredConfig(vault_path=vault, data_dir=data_dir)


class _Store:
    def __init__(self, hits=None, boom: Exception | None = None):
        self.hits = hits
        self.boom = boom

    def count(self):
        return 0

    def search(self, dense_vec, sparse_vec, top_k, include_inbox=False):
        if self.boom:
            raise self.boom
        return list(self.hits or [
            SearchHit(chunk_id="notes/alpha.md::chunk_00", rel_path="notes/alpha.md",
                      score=0.9, record_type="note", name="alpha"),
        ])


class _Embedder:
    def __init__(self, boom: Exception | None = None):
        self.boom = boom

    def embed(self, text):
        if self.boom:
            raise self.boom
        return [0.1] * 768


@pytest.fixture
def engine(cfg, monkeypatch):
    eng = QueryEngine(cfg)
    eng._store = _Store()
    eng._embedder = _Embedder()
    monkeypatch.setattr(
        "alfred.embed.reranker.rerank", lambda query, hits, texts, top_n: hits[:top_n]
    )
    return eng


def _query(engine, **kw):
    deps = ToolDeps(cfg=engine.cfg, state_store=object(), engine=engine)
    mcp = build_vault_server(deps, enable_tasks=False)

    async def go():
        async with fastmcp.Client(mcp) as c:
            return await c.call_tool("vault_query", {"query": "alpha", **kw})

    return asyncio.run(go()).data


def test_embed_failure_reports_the_embed_stage(engine):
    engine._embedder = _Embedder(boom=ConnectionError("ollama down"))
    out = _query(engine, synthesis=False)
    assert out == {"error": "ollama down", "stage": "embed"}


def test_search_failure_reports_the_search_stage(engine):
    engine._store = _Store(boom=OSError("lance table unreadable"))
    out = _query(engine, synthesis=False)
    assert out["stage"] == "search"
    assert "lance table unreadable" in out["error"]


def test_synthesis_outage_still_returns_sources(engine, monkeypatch):
    def _down(**kw):
        raise LocalLLMUnavailable("Ollama at http://127.0.0.1:11434 unreachable")

    monkeypatch.setattr("alfred.query.synth.synthesize", _down)
    out = _query(engine, synthesis=True)
    assert [s["path"] for s in out["sources"]] == ["notes/alpha.md"]
    assert out["answer"] == ""
    assert "unreachable" in out["synthesis_error"]


def test_engine_synthesis_outage_is_still_an_exception_for_the_cli(engine, monkeypatch):
    """The CLI treats any exception as failure; that contract is unchanged."""
    def _down(**kw):
        raise LocalLLMUnavailable("down")

    monkeypatch.setattr("alfred.query.synth.synthesize", _down)
    with pytest.raises(RuntimeError) as excinfo:
        engine.query("alpha", QueryOptions(include_synthesis=True))
    assert isinstance(excinfo.value, SynthesisUnavailable)
    assert isinstance(excinfo.value.__cause__, LocalLLMUnavailable)
    assert excinfo.value.result.hits, "partial result must carry the hits"


def test_rerank_score_zero_is_preserved_not_replaced():
    """A real 0.0 rerank score is a score; only None (unscored) falls back."""

    class _Result:
        answer = ""
        wiki_hit = None
        hits = [
            SearchHit(chunk_id="a::0", rel_path="a.md", score=0.8, rerank_score=0.0),
            SearchHit(chunk_id="b::0", rel_path="b.md", score=0.7),  # never reranked
        ]

    class _Engine:
        def query(self, q, opts):
            return _Result()

    out = vault_query_impl(_Engine(), "q", synthesis=False)
    assert [s["score"] for s in out["sources"]] == [0.0, 0.7]


def test_save_timeout_still_returns_hits_and_records_a_failure(engine, monkeypatch):
    """A save stuck behind another holder of the state lock gives up in time."""
    monkeypatch.setattr(engine_mod, "QUERY_SAVE_TIMEOUT_S", 0.2)
    failures.drain_failures()

    # Hold StateStore's cross-process lock from another fd, as a daemon
    # mid-write would. flock() arbitrates between fds even in one process.
    lock_path = engine._get_state()._lock_path
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        out = _query(engine, synthesis=False)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert [s["path"] for s in out["sources"]] == ["notes/alpha.md"]
    assert failures.peek_failures().get("query.state_save_timeout") == 1
