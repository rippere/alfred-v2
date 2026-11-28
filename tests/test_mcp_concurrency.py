"""Thread-safety of the MCP query path (fastmcp 3.2.4 and 4.x alike).

Both fastmcp versions run tool bodies in worker threads, so the races below are
live on either. Each test makes the race window explicit with a Barrier (all
threads start together) and an Event (the first constructor parks inside the
window until every other thread has had the chance to collide with it). Before
the locks, these fail every run; with them, they pass every run.

No vault data: a tmp vault, counting stub stores, identity rerank.
"""
from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import fastmcp
import pytest

from alfred.config import AlfredConfig
from alfred.mcp import tools
from alfred.mcp.server import build_vault_server
from alfred.mcp.tools import ToolDeps
from alfred.query.engine import QueryEngine
from alfred.store.types import SearchHit

N_THREADS = 8
#: How long the parked constructor waits for colliders before it is released.
COLLISION_WINDOW_S = 0.3


@pytest.fixture
def cfg(tmp_path: Path) -> AlfredConfig:
    vault = tmp_path / "vault"
    (vault / "notes").mkdir(parents=True)
    (vault / "notes" / "alpha.md").write_text("---\ntype: note\n---\nalpha body\n")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cfg_path = tmp_path / "config-test.yaml"
    cfg_path.write_text(f"vault:\n  path: {vault}\ndata_dir: {data_dir}\n")
    return AlfredConfig.load(cfg_path)


class _Gate:
    """Counts constructions; the first one parks until release()."""

    def __init__(self) -> None:
        self.count = 0
        self._lock = threading.Lock()
        self.entered = threading.Event()
        self.release = threading.Event()

    def enter(self) -> None:
        with self._lock:
            self.count += 1
            first = self.count == 1
        if first:
            self.entered.set()
            assert self.release.wait(10), "test never released the parked constructor"


def _hammer(fn, gate: _Gate, n: int = N_THREADS) -> list:
    """Run ``fn`` on n threads started together; release the gate after the window."""
    barrier = threading.Barrier(n)
    results: list = [None] * n
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            barrier.wait(5)
            results[i] = fn()
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    assert gate.entered.wait(5), "no thread reached the constructor"
    time.sleep(COLLISION_WINDOW_S)  # every other thread is now at the getter
    gate.release.set()
    for t in threads:
        t.join(10)
    assert not errors, errors
    return results


def _counting(cls_name: str, gate: _Gate, **attrs):
    def __init__(self, *a, **kw):
        gate.enter()

    return type(cls_name, (), {"__init__": __init__, **attrs})


def test_get_milvus_builds_one_store_under_concurrency(cfg, monkeypatch):
    gate = _Gate()
    monkeypatch.setattr(
        "alfred.store.lancedb_store.LanceDBStore", _counting("FakeStore", gate)
    )
    eng = QueryEngine(cfg)
    stores = _hammer(eng._get_milvus, gate)
    assert gate.count == 1
    assert len({id(s) for s in stores}) == 1


def test_get_embedder_builds_one_embedder_under_concurrency(cfg, monkeypatch):
    gate = _Gate()
    monkeypatch.setattr("alfred.query.engine._SyncEmbedder", _counting("FakeEmbedder", gate))
    eng = QueryEngine(cfg)
    _hammer(eng._get_embedder, gate)
    assert gate.count == 1


def test_get_bm25_loads_one_index_under_concurrency(cfg, monkeypatch):
    gate = _Gate()
    monkeypatch.setattr(
        "alfred.store.bm25.BM25Store", _counting("FakeBM25", gate, load=lambda self: True)
    )
    eng = QueryEngine(cfg)
    _hammer(eng._get_bm25, gate)
    assert gate.count == 1


def test_get_state_publishes_only_after_load(cfg, monkeypatch):
    """No thread may see a StateStore whose load() hasn't finished."""
    gate = _Gate()

    class _FakeState:
        def __init__(self, path):
            self.loaded = False

        def load(self):
            gate.enter()
            self.loaded = True

    monkeypatch.setattr("alfred.store.state.StateStore", _FakeState)
    eng = QueryEngine(cfg)
    # Capture loaded-ness at return time: checked after join, a store that was
    # handed out early would look fine because its load() has finished by then.
    loaded_on_return = _hammer(lambda: eng._get_state().loaded, gate)
    assert gate.count == 1
    assert all(loaded_on_return), "a caller got the state store before load() finished"


def test_graph_publishes_only_after_load(cfg, monkeypatch):
    gate = _Gate()

    class _FakeGraph:
        def __init__(self, path):
            self.loaded = False

        def load(self):
            gate.enter()
            self.loaded = True

        def is_empty(self):
            # _spread_activate swallows exceptions, so record instead of asserting.
            if not self.loaded:
                used_unloaded.append(True)
            return True

    used_unloaded: list[bool] = []
    monkeypatch.setattr("alfred.store.graph.GraphStore", _FakeGraph)
    eng = QueryEngine(cfg)
    hits = [SearchHit(chunk_id="a::chunk_00", rel_path="a", score=1.0)]
    _hammer(lambda: eng._spread_activate(list(hits), 5), gate)
    assert gate.count == 1
    assert not used_unloaded, "graph used before load() finished"


def test_get_ranker_always_publishes_the_arena_off_session(monkeypatch):
    """A concurrent caller must never get the ranker before its session swap.

    The window used to sit between publishing the global and replacing
    FlashRank's arena-on session, so the park is in SessionOptions(), which
    runs inside exactly that window.
    """
    import sys
    import types

    from alfred.embed import reranker

    gate = _Gate()

    class _ArenaOnSession:
        _model_path = "model.onnx"

    class _ArenaOffSession:
        def __init__(self, *a, **kw):
            pass

    class _Opts:
        def __init__(self):
            gate.enter()

    class _FakeRanker:
        def __init__(self, model_name=None):
            self.session = _ArenaOnSession()

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        types.SimpleNamespace(SessionOptions=_Opts, InferenceSession=_ArenaOffSession),
    )
    monkeypatch.setattr("flashrank.Ranker", _FakeRanker)
    monkeypatch.setattr(reranker, "_ranker", None)

    # Capture the session type at return time (the swap finishes before join).
    sessions = _hammer(lambda: type(reranker._get_ranker().session), gate)
    assert gate.count == 1
    assert all(t is _ArenaOffSession for t in sessions), (
        "a caller received the ranker while it still had FlashRank's arena-on session"
    )


# ---------------------------------------------------------------------------
# Full query path through the MCP server
# ---------------------------------------------------------------------------


class _InFlight:
    def __init__(self) -> None:
        self.now = 0
        self.peak = 0
        self.lock = threading.Lock()

    def __enter__(self):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)

    def __exit__(self, *exc):
        with self.lock:
            self.now -= 1


def _real_engine(cfg, monkeypatch, *, search_delay: float = 0.0, in_flight: _InFlight | None = None):
    """A real QueryEngine whose backends are counting stubs."""
    counts = {"store": 0, "embedder": 0}

    class _Store:
        def __init__(self, *a, **kw):
            counts["store"] += 1
            time.sleep(0.02)  # widen any remaining init window

        def count(self):
            return 0

        def search(self, dense_vec, sparse_vec, top_k, include_inbox=False):
            ctx = in_flight or _InFlight()
            with ctx:
                time.sleep(search_delay)
            return [SearchHit(chunk_id="notes/alpha.md::chunk_00", rel_path="notes/alpha.md",
                              score=0.9, record_type="note", name="alpha")]

    class _Embedder:
        def __init__(self, *a, **kw):
            counts["embedder"] += 1
            time.sleep(0.02)

        def embed(self, text):
            return [0.1] * 768

    monkeypatch.setattr("alfred.store.lancedb_store.LanceDBStore", _Store)
    monkeypatch.setattr("alfred.query.engine._SyncEmbedder", _Embedder)
    monkeypatch.setattr(
        "alfred.embed.reranker.rerank", lambda query, hits, texts, top_n: hits[:top_n]
    )
    return QueryEngine(cfg), counts


def _server(cfg, engine):
    from alfred.store.state import StateStore

    deps = ToolDeps(cfg=cfg, state_store=StateStore(cfg.state_path), engine=engine)
    return build_vault_server(deps, enable_tasks=False)


async def _call_many(mcp, calls: list[tuple[str, dict]]):
    async with fastmcp.Client(mcp) as c:
        return await asyncio.gather(*[c.call_tool(name, args) for name, args in calls])


def test_overlapping_vault_queries_build_each_backend_once(cfg, monkeypatch):
    monkeypatch.setattr(tools, "QUERY_GATE", threading.BoundedSemaphore(N_THREADS))
    engine, counts = _real_engine(cfg, monkeypatch)
    mcp = _server(cfg, engine)

    results = asyncio.run(_call_many(
        mcp, [("vault_query", {"query": f"q{i}", "synthesis": False}) for i in range(N_THREADS)]
    ))

    assert [r.data["sources"][0]["path"] for r in results] == ["notes/alpha.md"] * N_THREADS
    assert counts == {"store": 1, "embedder": 1}


@pytest.mark.parametrize("slots", [1, 2])
def test_in_flight_queries_never_exceed_the_slot_count(cfg, monkeypatch, slots):
    monkeypatch.setattr(tools, "QUERY_GATE", threading.BoundedSemaphore(slots))
    in_flight = _InFlight()
    engine, _ = _real_engine(cfg, monkeypatch, search_delay=0.05, in_flight=in_flight)
    mcp = _server(cfg, engine)

    results = asyncio.run(_call_many(
        mcp, [("vault_query", {"query": "q", "synthesis": False}) for _ in range(6)]
    ))

    assert all("error" not in r.data for r in results)
    assert in_flight.peak == slots, f"peak in-flight {in_flight.peak} vs {slots} slot(s)"


def test_gate_timeout_returns_busy(cfg, monkeypatch):
    gate = threading.BoundedSemaphore(1)
    monkeypatch.setattr(tools, "QUERY_GATE", gate)
    monkeypatch.setattr(tools, "QUERY_GATE_TIMEOUT_S", 0.05)
    engine, _ = _real_engine(cfg, monkeypatch)
    mcp = _server(cfg, engine)

    assert gate.acquire(timeout=1)  # another query holds the only slot
    try:
        res = asyncio.run(_call_many(mcp, [("vault_query", {"query": "q"})]))[0]
    finally:
        gate.release()

    assert res.data["error"] == "busy"
    assert res.data["retry_after_s"] > 0
    # And the slot it never got is not leaked: the next call succeeds.
    ok = asyncio.run(_call_many(mcp, [("vault_query", {"query": "q", "synthesis": False})]))[0]
    assert "error" not in ok.data


def _tool_fns(mcp, *names):
    async def go():
        return [(await mcp.get_tool(n)).fn for n in names]

    return asyncio.run(go())


def test_feedback_interleaved_with_status_never_loses_a_mutation(cfg):
    """RACE 1, forced: feedback parks between mutate and save while others run.

    While the first vault_feedback is parked after its mutation and before its
    save, a vault_status, a vault_entity_lookup and a second vault_feedback all
    run. If status or lookup reloads the shared store (no throwaway read-only
    store), or the second feedback reloads it (no feedback lock), the parked
    mutation is dropped and its save writes state without it.
    """
    from alfred.store.state import StateStore

    shared = StateStore(cfg.state_path)
    shared.load()
    deps = ToolDeps(cfg=cfg, state_store=shared, engine=object())
    mcp = build_vault_server(deps, enable_tasks=False)
    feedback, status, lookup = _tool_fns(mcp, "vault_feedback", "vault_status", "vault_entity_lookup")

    parked = threading.Event()
    real_save = shared.save
    first = [True]

    def parking_save(*a, **kw):
        if first[0]:
            first[0] = False
            parked.set()
            time.sleep(COLLISION_WINDOW_S)  # the others collide with us here
        return real_save(*a, **kw)

    shared.save = parking_save

    errors: list[BaseException] = []

    def run(fn, **kw):
        try:
            fn(**kw)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    t1 = threading.Thread(target=run, args=(feedback,), kwargs={"path": "notes/n1.md", "signal": 1})
    t1.start()
    assert parked.wait(5), "first feedback never reached save"
    others = [
        threading.Thread(target=run, args=(status,)),
        threading.Thread(target=run, args=(lookup,), kwargs={"entity_name": "nobody"}),
        threading.Thread(target=run, args=(feedback,), kwargs={"path": "notes/n2.md", "signal": 1}),
    ]
    for t in others:
        t.start()
    for t in (t1, *others):
        t.join(10)
    assert not errors, errors

    fresh = StateStore(cfg.state_path)
    fresh.load()
    missing = [p for p in ("notes/n1.md", "notes/n2.md") if p not in fresh.state.memory]
    assert not missing, f"feedback mutations lost: {missing}"


def test_feedback_survives_the_next_query_save(cfg):
    """CONC-4: a query's record_access + save must not overwrite earlier feedback.

    vault_feedback used to write through ToolDeps.state_store while the engine
    kept its own StateStore. The engine's copy of the record went stale, and the
    three-way merge let it overwrite the feedback on the next query's save.
    """
    import json

    from alfred.store.state import StateStore

    engine = QueryEngine(cfg)
    hit = [SearchHit(chunk_id="notes/alpha.md::chunk_00", rel_path="notes/alpha.md", score=1.0)]
    engine._record_access_and_save(hit)  # an earlier query surfaced the path: count 1

    shared = StateStore(cfg.state_path)
    shared.load()
    mcp = build_vault_server(ToolDeps(cfg=cfg, state_store=shared, engine=engine), enable_tasks=False)
    results = asyncio.run(_call_many(
        mcp, [("vault_feedback", {"path": "notes/alpha.md", "signal": 1})] * 3
    ))
    assert sorted(r.data["access_count"] for r in results) == [2, 3, 4]

    engine._record_access_and_save(hit)  # the next query surfaces it again

    on_disk = json.loads(Path(cfg.state_path).read_text())["memory"]["notes/alpha.md"]
    assert on_disk["access_count"] == 5, f"feedback lost: access_count {on_disk['access_count']}"


def test_record_access_saves_never_overlap(cfg, monkeypatch):
    """TS-6: the engine's state lock serializes record_access + save.

    StateStore.save has no in-process lock, so two queries finishing together
    (ALFRED_MCP_QUERY_SLOTS > 1, or the CLI/bridge sharing an engine) would run
    their snapshot/fold steps interleaved without it.
    """
    from alfred.store.state import StateStore

    engine = QueryEngine(cfg)
    store = engine._get_state()
    real_save = StateStore.save
    in_save = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def slow_save(self, *a, **kw):
        with lock:
            in_save["now"] += 1
            in_save["peak"] = max(in_save["peak"], in_save["now"])
        try:
            time.sleep(0.1)
            return real_save(self, *a, **kw)
        finally:
            with lock:
                in_save["now"] -= 1

    monkeypatch.setattr(StateStore, "save", slow_save)
    barrier = threading.Barrier(4)

    def worker(i: int) -> None:
        barrier.wait(5)
        engine._record_access_and_save(
            [SearchHit(chunk_id=f"n{i}.md::chunk_00", rel_path=f"n{i}.md", score=1.0)]
        )

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)

    assert in_save["peak"] == 1, f"{in_save['peak']} saves of one StateStore overlapped"
    assert all(f"n{i}.md" in store.state.memory for i in range(4))
