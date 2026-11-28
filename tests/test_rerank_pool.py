"""The rerank candidate-pool cap (query.rerank_pool) and unpadded scoring.

Two-hop graph expansion fed FlashRank a median of ~370 passages and up to
~1950 per query, and rerank cost is linear in passages, so vault_query sat at
30-200 s. The cap bounds that pool. These tests pin its contract: seeds are
never dropped, graph hits compete for the remaining slots by activation, 0/None
disables it, and whatever is dropped is reported, never silently truncated.
"""
from __future__ import annotations

import sys
import types

import pytest
import yaml
from structlog.testing import capture_logs

from alfred.config import RERANK_POOL_DEFAULT, AlfredConfig
from alfred.embed import reranker
from alfred.embed.reranker import select_rerank_pool
from alfred.query.engine import QueryEngine, QueryOptions
from alfred.store.types import SearchHit


def _seed(name: str, score: float) -> SearchHit:
    return SearchHit(chunk_id=f"{name}.md::chunk_00", rel_path=f"{name}.md",
                     score=score, record_type="note", name=name)


def _graph(name: str, activation: float) -> SearchHit:
    return SearchHit(chunk_id=f"{name}.md::chunk_00", rel_path=f"{name}.md",
                     score=activation, record_type="", name=f"{name}.md")


def _names(hits):
    return [h.name.removesuffix(".md") for h in hits]


# ── select_rerank_pool ───────────────────────────────────────────────────────

@pytest.mark.parametrize("pool", [0, None])
def test_disabled_pool_keeps_every_candidate_in_order(pool):
    hits = [_seed("s1", 0.9), _graph("g1", 5.0), _graph("g2", 50.0)]
    out = select_rerank_pool(hits, n_seeds=1, pool=pool)
    assert out.kept == hits
    assert out.dropped == []
    assert not out.capped


def test_pool_larger_than_candidates_is_a_no_op():
    hits = [_seed("s1", 0.9), _graph("g1", 1.0)]
    out = select_rerank_pool(hits, n_seeds=1, pool=10)
    assert out.kept == hits and out.dropped == []


def test_seeds_kept_in_order_then_graph_hits_by_activation():
    hits = [_seed("s1", 0.7), _seed("s2", 0.9),
            _graph("g_low", 1.0), _graph("g_high", 300.0), _graph("g_mid", 40.0)]
    out = select_rerank_pool(hits, n_seeds=2, pool=4)
    assert _names(out.kept) == ["s1", "s2", "g_high", "g_mid"]
    assert _names(out.dropped) == ["g_low"]
    assert out.capped


def test_graph_hits_compete_on_their_own_scale_and_never_displace_seeds():
    # Activation (hundreds) dwarfs cosine (<1). A mixed ranking would drop the
    # seeds; the cap must not, and must still admit the strongest graph hits.
    seeds = [_seed(f"s{i}", 0.99) for i in range(3)]
    graph = [_graph(f"g{i}", 100.0 + i) for i in range(10)]
    out = select_rerank_pool(seeds + graph, n_seeds=3, pool=6)
    assert out.kept[:3] == seeds
    assert _names(out.kept[3:]) == ["g9", "g8", "g7"]
    assert len(out.dropped) == 7
    assert all(not h.record_type for h in out.dropped), "only graph hits may be dropped"


def test_pool_below_seed_count_keeps_all_seeds_and_drops_graph():
    hits = [_seed("s1", 0.9), _seed("s2", 0.8), _seed("s3", 0.7), _graph("g1", 9.0)]
    out = select_rerank_pool(hits, n_seeds=3, pool=2)
    assert _names(out.kept) == ["s1", "s2", "s3"]
    assert _names(out.dropped) == ["g1"]


def test_tied_activations_keep_arrival_order():
    hits = [_seed("s", 0.9)] + [_graph(f"g{i}", 2.0) for i in range(5)]
    out = select_rerank_pool(hits, n_seeds=1, pool=3)
    assert _names(out.kept) == ["s", "g0", "g1"]
    assert _names(out.dropped) == ["g2", "g3", "g4"]


def test_no_graph_hits_means_nothing_to_drop():
    hits = [_seed(f"s{i}", 0.5) for i in range(8)]
    out = select_rerank_pool(hits, n_seeds=8, pool=4)
    assert out.kept == hits and out.dropped == []


def test_graph_hits_ordered_by_lexical_match_before_activation():
    hits = [_seed("s", 0.9), _graph("loud", 900.0), _graph("match", 2.0), _graph("quiet", 1.0)]
    texts = {"loud.md::chunk_00": "unrelated gardening notes",
             "match.md::chunk_00": "how lancedb compaction rewrites fragments",
             "quiet.md::chunk_00": "more unrelated text"}
    out = select_rerank_pool(hits, n_seeds=1, pool=2, query="lancedb compaction", texts=texts)
    assert _names(out.kept) == ["s", "match"]
    # No lexical signal among the rest: activation breaks the tie.
    assert _names(out.dropped) == ["loud", "quiet"]


def test_lexical_match_stems_and_reads_the_path():
    hits = [_seed("s", 0.9), _graph("other", 50.0),
            _graph("notes/compacting-tables", 1.0), _graph("x", 1.0)]
    texts = {"other.md::chunk_00": "nothing relevant",
             "notes/compacting-tables.md::chunk_00": "body without the term",
             "x.md::chunk_00": "we compacted it yesterday"}
    out = select_rerank_pool(hits, n_seeds=1, pool=3, query="compaction", texts=texts)
    assert sorted(_names(out.kept)[1:]) == ["notes/compacting-tables", "x"]
    assert _names(out.dropped) == ["other"]


def test_graph_hits_without_text_go_last():
    # rerank() never scores a text-less hit, so it must not take a slot from
    # one it could score, however strong its path match or activation.
    hits = [_seed("s", 0.9), _graph("compaction-notes", 900.0), _graph("plain", 1.0), _graph("other", 2.0)]
    texts = {"plain.md::chunk_00": "body one", "other.md::chunk_00": "body two"}
    out = select_rerank_pool(hits, n_seeds=1, pool=3, query="compaction", texts=texts)
    assert _names(out.kept) == ["s", "other", "plain"]
    assert _names(out.dropped) == ["compaction-notes"]


def test_lexical_scores_weight_rare_terms_and_handle_empty_query():
    from alfred.embed.reranker import lexical_scores

    docs = ["common rare", "common", "common", "common"]
    rare_doc, plain_doc = lexical_scores("common rare", docs)[:2]
    assert rare_doc > plain_doc > 0
    assert lexical_scores("the of and", docs) == [0.0] * 4
    assert lexical_scores("anything", []) == []


# ── engine wiring: what reaches rerank, and the dropped report ───────────────

class _FakeStore:
    def __init__(self, seeds):
        self._seeds = seeds

    def search(self, dense_vec, sparse_vec, top_k, include_inbox=False):
        return [SearchHit(**vars(h)) for h in self._seeds]

    def count(self) -> int:
        return 0


class _FakeEmbedder:
    def embed(self, text):
        return [0.1] * 768


@pytest.fixture
def vault_cfg(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    for name, body in [("s1", "seed one"), ("s2", "seed two"),
                       ("g_high", "x" * 30), ("g_mid", "y" * 20), ("g_low", "z" * 10)]:
        (vault / f"{name}.md").write_text(f"---\ntype: note\n---\n{body}\n")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return AlfredConfig(vault_path=vault, data_dir=data_dir)


@pytest.fixture
def make_engine(vault_cfg, monkeypatch):
    seen: dict = {}

    def fake_rerank(query, hits, texts, top_n):
        seen["hits"] = list(hits)
        seen["texts"] = dict(texts)
        return hits[:top_n]

    monkeypatch.setattr("alfred.embed.reranker.rerank", fake_rerank)

    def build(pool):
        vault_cfg.rerank_pool = pool
        eng = QueryEngine(vault_cfg)
        eng._store = _FakeStore([_seed("s1", 0.9), _seed("s2", 0.8)])
        eng._embedder = _FakeEmbedder()

        def spread(hits, top_k):
            return hits + [_graph("g_low", 1.0), _graph("g_high", 300.0), _graph("g_mid", 40.0)]

        eng._spread_activate = spread
        return eng

    return build, seen


def _opts():
    return QueryOptions(top_k=8, use_hopfield=False, use_ebbinghaus=False)


def test_engine_caps_pool_and_reports_dropped_count_and_chars(make_engine):
    build, seen = make_engine
    eng = build(4)
    with capture_logs() as logs:
        result = eng.query("q", _opts())

    assert _names(seen["hits"]) == ["s1", "s2", "g_high", "g_mid"]
    dropped_chars = len(seen["texts"]["g_low.md::chunk_00"])
    assert dropped_chars > 0
    pool = result.rerank_pool
    assert pool["cap"] == 4
    assert pool["in"] == 5 and pool["seeds"] == 2 and pool["kept"] == 4
    assert pool["dropped"] == 1 and pool["dropped_chars"] == dropped_chars
    assert pool["kept_chars"] == sum(len(seen["texts"][h.chunk_id]) for h in seen["hits"])
    capped = [e for e in logs if e["event"] == "query.rerank_pool_capped"]
    assert len(capped) == 1 and capped[0]["dropped"] == 1
    assert "rerank_pool" not in result.elapsed, "counts must not be mixed into the seconds dict"


@pytest.mark.parametrize("pool", [0, None])
def test_engine_disabled_cap_reranks_everything(make_engine, pool):
    build, seen = make_engine
    eng = build(pool)
    with capture_logs() as logs:
        result = eng.query("q", _opts())

    assert len(seen["hits"]) == 5
    assert result.rerank_pool["dropped"] == 0 and result.rerank_pool["dropped_chars"] == 0
    assert result.rerank_pool["cap"] == 0
    assert not [e for e in logs if e["event"] == "query.rerank_pool_capped"]


def test_engine_kept_graph_hit_can_win_a_final_slot(make_engine, monkeypatch):
    build, seen = make_engine
    eng = build(3)

    def prefer_graph(query, hits, texts, top_n):
        seen["hits"] = list(hits)
        return sorted(hits, key=lambda h: bool(h.record_type))[:top_n]

    monkeypatch.setattr("alfred.embed.reranker.rerank", prefer_graph)
    result = eng.query("q", QueryOptions(top_k=1, use_hopfield=False, use_ebbinghaus=False))
    assert _names(result.hits) == ["g_high"]


# ── config ───────────────────────────────────────────────────────────────────

def _load(tmp_path, query_block):
    (tmp_path / "vault").mkdir(exist_ok=True)
    raw = {"vault": {"path": str(tmp_path / "vault")}, "data_dir": "./data"}
    if query_block is not None:
        raw["query"] = query_block
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(raw))
    return AlfredConfig.load(p)


def test_config_default_rerank_pool(tmp_path):
    assert _load(tmp_path, None).rerank_pool == RERANK_POOL_DEFAULT
    assert RERANK_POOL_DEFAULT and RERANK_POOL_DEFAULT > 8


@pytest.mark.parametrize("value,expected", [(200, 200), (0, None), (None, None), (False, None)])
def test_config_rerank_pool_values(tmp_path, value, expected):
    assert _load(tmp_path, {"rerank_pool": value}).rerank_pool == expected


@pytest.mark.parametrize("value", [-1, "150", 1.5])
def test_config_rerank_pool_rejects_bad_values(tmp_path, value):
    with pytest.raises(ValueError):
        _load(tmp_path, {"rerank_pool": value})


def test_config_rerank_pool_is_a_consumed_key(tmp_path):
    with capture_logs() as logs:
        _load(tmp_path, {"rerank_pool": 100})
    assert not [e for e in logs if "unused" in e["event"] or "unknown" in e["event"]]


# ── scores are independent of the rest of the pool ──────────────────────────

class _PaddingSensitiveRanker:
    """Mimics the measured FlashRank behaviour: a passage's score shifts with
    the longest passage in its batch (padding). Only an unpadded, one-passage
    call returns its true score."""

    def __init__(self):
        self.batch_sizes: list[int] = []

    def rerank(self, request):
        self.batch_sizes.append(len(request.passages))
        longest = max(len(p["text"]) for p in request.passages)
        return [{"id": p["id"], "score": float(len(p["text"]) % 97) + 0.01 * (longest - len(p["text"]))}
                for p in request.passages]


@pytest.fixture
def fake_flashrank(monkeypatch):
    mod = types.ModuleType("flashrank")
    mod.RerankRequest = lambda query, passages: types.SimpleNamespace(query=query, passages=passages)
    monkeypatch.setitem(sys.modules, "flashrank", mod)


def test_each_passage_scored_alone_so_pool_composition_cannot_shift_scores(fake_flashrank, monkeypatch):
    ranker = _PaddingSensitiveRanker()
    monkeypatch.setattr(reranker, "_get_ranker", lambda: ranker)
    lengths = [(i * 37) % 200 + 1 for i in range(40)]
    hits = [_graph(f"p{i}", 1.0) for i in range(40)]
    texts = {h.chunk_id: "x" * n for h, n in zip(hits, lengths)}

    full = reranker.rerank("q", [SearchHit(**vars(h)) for h in hits], texts, top_n=40)
    assert set(ranker.batch_sizes) == {1}, "passages must not share a padded batch"
    true_score = {h.rel_path: float(n % 97) for h, n in zip(hits, lengths)}
    assert all(h.rerank_score == true_score[h.rel_path] for h in full)

    # The same passage scores the same in a much smaller pool.
    subset = [SearchHit(**vars(h)) for h in hits[:5]]
    small = reranker.rerank("q", subset, texts, top_n=5)
    assert {h.rel_path: h.rerank_score for h in small} == {h.rel_path: true_score[h.rel_path] for h in hits[:5]}


def test_rerank_ties_break_by_original_position(fake_flashrank, monkeypatch):
    class _Flat:
        def rerank(self, request):
            return [{"id": p["id"], "score": 1.0} for p in request.passages]

    monkeypatch.setattr(reranker, "_get_ranker", lambda: _Flat())
    hits = [_graph(f"p{i}", 1.0) for i in range(5)]
    texts = {h.chunk_id: "t" * (5 - i) for i, h in enumerate(hits)}
    out = reranker.rerank("q", hits, texts, top_n=5)
    assert _names(out) == ["p0", "p1", "p2", "p3", "p4"]
