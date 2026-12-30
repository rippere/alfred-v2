import inspect
import pytest
from alfred.store.lancedb_store import LanceDBStore
Q = [1.0, 0.0, 0.0, 0.0]
def _row(cid, vec, rtype, name):
    return {"chunk_id": cid, "dense": vec, "record_type": rtype, "name": name, "chunk_index": 0}
def _store(tmp_path):
    s = LanceDBStore(str(tmp_path / "db"), collection="t", dims=4)
    rows = [_row(f"projects/p{i}.md::0", [1.0, 0.01 * i, 0.0, 0.0], "project", f"p{i}") for i in range(30)]
    rows.append(_row("people/alice.md::0", [0.0, 0.0, 1.0, 0.0], "person", "alice"))
    rows.append(_row("people/bob.md::0", [0.0, 0.0, 1.0, 0.1], "person", "bob"))
    rows.append(_row("notes/n.md::0", [0.0, 0.0, 0.0, 1.0], "learn-note", "n"))
    s.upsert_many(rows)
    return s
def test_signature_default_none():
    p = inspect.signature(LanceDBStore.search).parameters
    assert "record_types" in p and p["record_types"].default is None
def test_none_keeps_behaviour(tmp_path):
    s = _store(tmp_path)
    a = s.search(Q, {}, top_k=5)
    b = s.search(Q, {}, top_k=5, record_types=None)
    assert [h.chunk_id for h in a] == [h.chunk_id for h in b]
    assert len(a) == 5 and all(h.record_type == "project" for h in a)
def test_prefilter_single_type(tmp_path):
    s = _store(tmp_path)
    hits = s.search(Q, {}, top_k=2, record_types=["person"])
    assert sorted(h.name for h in hits) == ["alice", "bob"]
    assert all(h.record_type == "person" for h in hits)
def test_prefilter_multiple_types(tmp_path):
    s = _store(tmp_path)
    hits = s.search(Q, {}, top_k=10, record_types=["person", "learn-note"])
    assert sorted(h.name for h in hits) == ["alice", "bob", "n"]
@pytest.mark.parametrize("bad", ["Person", "person\x27", "", "1note", "-note", "learn_note", "a b", "person) OR (1=1"])
def test_invalid_type_raises(tmp_path, bad):
    s = _store(tmp_path)
    with pytest.raises(ValueError):
        s.search(Q, {}, top_k=2, record_types=["person", bad])
