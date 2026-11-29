"""Final result ordering follows the cross-encoder, not the pre-rerank score.

Pre-rerank ``score`` has a different scale per retrieval source (cosine <= 1,
graph activation 30-1600), so ordering by it put every graph hit above every
vector hit regardless of relevance. These tests pin the fixed ordering in
``rank_key``, ``adjust_scores`` and ``assemble``.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from alfred.core.models import MemoryStrength, PipelineState
from alfred.query.context import assemble
from alfred.query.memory import adjust_scores
from alfred.store.types import SearchHit, display_score, rank_key


def _hit(path, score, rerank=None, chunk="chunk_00"):
    return SearchHit(chunk_id=f"{path}::{chunk}", rel_path=path, score=score,
                     name=path, rerank_score=rerank)


def _write(vault, rel, body):
    p = vault / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"---\ntype: note\n---\n{body}\n", encoding="utf-8")


def test_reranked_vector_hit_outranks_high_activation_graph_hit():
    graph = _hit("g.md", score=1432.0, rerank=0.02)   # graph activation, irrelevant
    vector = _hit("v.md", score=0.61, rerank=0.93)    # cosine, relevant
    ordered = sorted([graph, vector], key=rank_key, reverse=True)
    assert [h.rel_path for h in ordered] == ["v.md", "g.md"]


def test_unscored_hits_rank_after_every_scored_hit():
    unscored = _hit("u.md", score=900.0, rerank=None)
    scored_low = _hit("s.md", score=0.1, rerank=0.0)  # 0.0 is a real score
    ordered = sorted([unscored, scored_low], key=rank_key, reverse=True)
    assert [h.rel_path for h in ordered] == ["s.md", "u.md"]


def test_unscored_hits_keep_pre_rerank_order_among_themselves():
    hits = [_hit("a.md", 0.3), _hit("b.md", 0.9), _hit("c.md", 0.5)]
    ordered = sorted(hits, key=rank_key, reverse=True)
    assert [h.rel_path for h in ordered] == ["b.md", "c.md", "a.md"]


def test_ties_keep_input_order():
    hits = [_hit("a.md", 5.0, rerank=0.4), _hit("b.md", 0.2, rerank=0.4)]
    ordered = sorted(hits, key=rank_key, reverse=True)
    assert [h.rel_path for h in ordered] == ["a.md", "b.md"]


def test_recency_modifier_scales_rerank_score_and_records_itself():
    now = datetime.now(timezone.utc)
    fresh = MemoryStrength(rel_path="fresh.md", access_count=20,
                           last_accessed=now.isoformat(), stability=5.0)
    stale = MemoryStrength(rel_path="stale.md", access_count=1,
                           last_accessed=(now - timedelta(days=400)).isoformat(), stability=1.0)
    state = PipelineState(memory={"fresh.md": fresh, "stale.md": stale})
    a = _hit("fresh.md", score=0.5, rerank=0.50)
    b = _hit("stale.md", score=0.5, rerank=0.60)
    c = _hit("new.md", score=0.5, rerank=0.55)        # never accessed: no nudge
    adjust_scores([a, b, c], state)

    assert a.memory_modifier == 1.5 and b.memory_modifier == 0.5 and c.memory_modifier == 1.0
    assert a.score == 0.75, "pre-rerank score still carries the nudge, as before"
    assert a.rerank_score == 0.50, "the cross-encoder's own score is left as it came out"
    ordered = sorted([a, b, c], key=rank_key, reverse=True)
    assert [h.rel_path for h in ordered] == ["fresh.md", "new.md", "stale.md"]


def test_display_score_prefers_cross_encoder():
    assert display_score(_hit("a.md", 1432.0, rerank=0.12)) == 0.12
    assert display_score(_hit("a.md", 0.7)) == 0.7
    assert display_score(_hit("a.md", 0.7, rerank=0.0)) == 0.0


def test_assemble_orders_sources_by_rerank_score_across_retrieval_sources(tmp_path):
    vault = tmp_path / "vault"
    _write(vault, "g.md", "graph body")
    _write(vault, "v.md", "vector body")
    hits = [_hit("g.md", 1432.0, rerank=0.02), _hit("v.md", 0.61, rerank=0.93)]
    text, sources = assemble(hits, vault)
    assert [s.rel_path for s in sources] == ["v.md", "g.md"]
    assert text.index("vector body") < text.index("graph body")
    assert "score=0.930" in text and "score=1432" not in text


def test_assemble_dedup_keeps_best_reranked_chunk_per_file(tmp_path):
    vault = tmp_path / "vault"
    _write(vault, "a.md", "alpha body")
    lo = _hit("a.md", 900.0, rerank=0.1, chunk="chunk_00")
    hi = _hit("a.md", 0.4, rerank=0.8, chunk="chunk_00")
    _, sources = assemble([lo, hi], vault)
    assert len(sources) == 1 and sources[0].score == 0.4


def test_assemble_without_rerank_keeps_old_score_order(tmp_path):
    vault = tmp_path / "vault"
    for n in ("a", "b", "c"):
        _write(vault, f"{n}.md", f"{n} body")
    hits = [_hit("a.md", 0.2), _hit("b.md", 0.9), _hit("c.md", 0.5)]
    _, sources = assemble(hits, vault)
    assert [s.rel_path for s in sources] == ["b.md", "c.md", "a.md"]
