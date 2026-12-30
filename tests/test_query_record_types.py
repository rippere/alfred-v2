import pytest
from alfred.config import AlfredConfig
from alfred.query.engine import QueryEngine, QueryOptions
from alfred.store.types import SearchHit


class S:
    def __init__(self):
        self.calls = []

    def search(self, dense_vec, sparse_vec, top_k, include_inbox=False, record_types=None):
        self.calls.append(record_types)
        return [SearchHit(chunk_id="notes/alpha.md::chunk_00", rel_path="notes/alpha.md", score=0.9, record_type="note", name="alpha")]

    def count(self):
        return 0


class G:
    def is_empty(self):
        return False

    def spreading_activation(self, seeds, hops=2, decay=0.5):
        return {"notes/beta.md": 0.5}


class E:
    def embed(self, text):
        return [0.1] * 768


@pytest.fixture
def eng(tmp_path, monkeypatch):
    v = tmp_path / "vault"
    (v / "notes").mkdir(parents=True)
    (v / "notes" / "alpha.md").write_text("---\ntype: note\n---\nalpha body\n")
    (v / "notes" / "beta.md").write_text("---\ntype: event\n---\nbeta body\n")
    d = tmp_path / "data"
    d.mkdir()
    e = QueryEngine(AlfredConfig(vault_path=v, data_dir=d))
    e._store, e._embedder, e._graph = S(), E(), G()
    monkeypatch.setattr("alfred.embed.reranker.rerank", lambda query, hits, texts, top_n: hits[:top_n])
    return e


def paths(r):
    return [h.rel_path for h in r.hits]


def test_default_none():
    assert QueryOptions().record_types is None


def test_filter_drops_graph_hits(eng):
    r = eng.query("alpha", QueryOptions(top_k=8, use_ebbinghaus=False, record_types=["note"]))
    assert eng._store.calls[-1] == ["note"]
    assert "notes/alpha.md" in paths(r)
    assert "notes/beta.md" not in paths(r)


def test_none_unchanged(eng):
    r = eng.query("alpha", QueryOptions(top_k=8, use_ebbinghaus=False))
    assert eng._store.calls[-1] is None
    assert "notes/alpha.md" in paths(r)
    assert "notes/beta.md" in paths(r)
