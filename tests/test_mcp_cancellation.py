"""Cancellation and thread-limiter behaviour of the vault_query gate.

A cancelled call (client timeout, Esc, notifications/cancelled) arrives as an
anyio cancel scope around the tool handler; ``anyio.move_on_after`` reproduces
exactly that without a transport. Runs on fastmcp 3.2.4 and 4.x alike.

No vault data: stub engines only.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import anyio
import fastmcp
import pytest

from alfred.mcp import tools
from alfred.mcp.meta_server import build_meta_server
from alfred.mcp.server import build_vault_server
from alfred.mcp.tools import ToolDeps


class _BlockingEngine:
    """engine.query blocks until ``release`` is set; tracks threads in flight."""

    def __init__(self, release: threading.Event, stats: dict) -> None:
        self.release = release
        self.stats = stats

    def query(self, text, opts):
        with self.stats["lock"]:
            self.stats["now"] += 1
            self.stats["peak"] = max(self.stats["peak"], self.stats["now"])
            self.stats["calls"].append(text)
        try:
            assert self.release.wait(10), "test never released the engine"
        finally:
            with self.stats["lock"]:
                self.stats["now"] -= 1
        return SimpleNamespace(hits=[], answer="", wiki_hit=None)


def _stats() -> dict:
    return {"lock": threading.Lock(), "now": 0, "peak": 0, "calls": []}


async def _tool_fn(mcp, name):
    return (await mcp.get_tool(name)).fn


async def _wait_for(pred, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < deadline, "condition never became true"
        await anyio.sleep(0.01)


def test_cancelled_meta_fan_out_keeps_its_slot_until_its_threads_finish(monkeypatch):
    """CONC-1: cancelling mid fan-out must not free the gate under running threads.

    With asyncio.gather the cancel returned at once, the finally released the
    slot with both engine threads still running, and a second fan-out ran on
    top of them (peak 4 against the 2 one fan-out may use).
    """
    gate = threading.BoundedSemaphore(1)
    monkeypatch.setattr(tools, "QUERY_GATE", gate)
    release = threading.Event()
    stats = _stats()
    mcp = build_meta_server({}, [("a", _BlockingEngine(release, stats)),
                                 ("b", _BlockingEngine(release, stats))], [])

    observed: dict = {}

    async def main():
        fn = await _tool_fn(mcp, "vault_query")
        threading.Timer(0.6, release.set).start()
        with anyio.move_on_after(0.2):
            await fn(query="first")
        observed["in_flight_after_cancel"] = stats["now"]
        # A second call is admitted only once the first fan-out has drained.
        out = await fn(query="second")
        observed["second"] = out

    anyio.run(main)

    assert observed["in_flight_after_cancel"] == 0, "the cancel returned with engine threads still running"
    assert stats["peak"] == 2, f"two fan-outs overlapped: peak {stats['peak']} engine.query"
    assert observed["second"]["vaults_answered"] == ["a", "b"]
    assert gate.acquire(timeout=0.1), "gate slot leaked"
    gate.release()


def test_cancelled_meta_search_waits_for_its_threads(monkeypatch, tmp_path):
    """CONC-1 (search half): the search fan-out uses the same task group."""
    release = threading.Event()
    stats = _stats()

    def slow_search(cfg, **kw):
        with stats["lock"]:
            stats["now"] += 1
        try:
            release.wait(10)
        finally:
            with stats["lock"]:
                stats["now"] -= 1
        return []

    monkeypatch.setattr(tools, "vault_search_impl", slow_search)
    mcp = build_meta_server({}, [], [("a", object()), ("b", object())])
    seen: dict = {}

    async def main():
        fn = await _tool_fn(mcp, "vault_search")
        threading.Timer(0.5, release.set).start()
        with anyio.move_on_after(0.1):
            await fn(query="x")
        seen["now"] = stats["now"]

    anyio.run(main)
    assert seen["now"] == 0


def test_single_vault_query_cancelled_while_queued_never_runs(monkeypatch):
    """CONC-2: an abandoned queued call gives its slot back instead of querying."""
    monkeypatch.setattr(tools, "QUERY_GATE", threading.BoundedSemaphore(1))
    release = threading.Event()
    stats = _stats()
    mcp = build_vault_server(
        ToolDeps(cfg=None, state_store=None, engine=_BlockingEngine(release, stats)),
        enable_tasks=False,
    )

    async def main():
        fn = await _tool_fn(mcp, "vault_query")
        async with anyio.create_task_group() as tg:
            tg.start_soon(lambda: fn(query="A-live", synthesis=False))
            await _wait_for(lambda: stats["calls"] == ["A-live"])
            # B queues behind A; its caller gives up while it is still queued.
            # The handler waits for its worker thread, which acquires the slot
            # once A finishes, so the cancel scope exits only after that.
            threading.Timer(0.3, release.set).start()
            with anyio.move_on_after(0.1):
                await fn(query="B-cancelled", synthesis=False)

    anyio.run(main)
    assert stats["calls"] == ["A-live"], f"abandoned query ran: {stats['calls']}"
    assert tools.QUERY_GATE.acquire(timeout=0.1), "the abandoned call leaked its slot"
    tools.QUERY_GATE.release()


def test_query_impl_outside_an_anyio_thread_still_runs():
    """The bridge calls vault_query_impl directly: no anyio thread, no cancel check."""
    release = threading.Event()
    release.set()
    stats = _stats()
    out = tools.vault_query_impl(_BlockingEngine(release, stats), "q", synthesis=False)
    assert "error" not in out
    assert stats["calls"] == ["q"]


def test_meta_query_cancelled_while_queued_never_fans_out(monkeypatch):
    """CONC-2 (meta half): a waiter cancelled at the gate never queries a vault."""
    gate = threading.BoundedSemaphore(1)
    monkeypatch.setattr(tools, "QUERY_GATE", gate)
    release = threading.Event()
    release.set()
    stats = _stats()
    mcp = build_meta_server({}, [("a", _BlockingEngine(release, stats))], [])

    async def main():
        fn = await _tool_fn(mcp, "vault_query")
        assert gate.acquire(timeout=1)  # another query holds the only slot
        threading.Timer(0.3, gate.release).start()
        with anyio.move_on_after(0.1):
            await fn(query="cancelled")
        await anyio.sleep(0.5)  # well after the slot came free

    anyio.run(main)
    assert stats["calls"] == []
    assert gate.acquire(timeout=0.1)
    gate.release()


@pytest.mark.parametrize("n_calls", [50])
def test_meta_burst_beyond_the_thread_limiter_does_not_stall(monkeypatch, n_calls):
    """CONC-3: 40+ queued meta calls must not starve the slot holder of threads.

    Each waiter used to park a worker thread in gate.acquire(), holding one of
    anyio's 40 default limiter tokens, so at 41+ the holder could not start its
    fan-out threads and everything stalled until the gate timeouts fired.
    """
    monkeypatch.setattr(tools, "QUERY_GATE", threading.BoundedSemaphore(1))
    monkeypatch.setattr(tools, "QUERY_GATE_TIMEOUT_S", 6.0)

    class _Quick:
        def query(self, text, opts):
            time.sleep(0.005)
            return SimpleNamespace(hits=[], answer="")

    mcp = build_meta_server({}, [("a", _Quick()), ("b", _Quick())], [])
    res = {"ok": 0, "busy": 0}

    async def main():
        async with fastmcp.Client(mcp) as c:
            async def one(i):
                r = await c.call_tool("vault_query", {"query": f"q{i}"})
                res["busy" if r.data.get("error") == "busy" else "ok"] += 1

            async with anyio.create_task_group() as tg:
                for i in range(n_calls):
                    tg.start_soon(one, i)

    t0 = time.monotonic()
    anyio.run(main)
    elapsed = time.monotonic() - t0
    assert res == {"ok": n_calls, "busy": 0}, res
    assert elapsed < 5.0, f"burst took {elapsed:.1f}s: the gate holder was starved"


def test_async_gate_wait_times_out_to_busy(monkeypatch):
    gate = threading.BoundedSemaphore(1)
    assert gate.acquire(timeout=1)
    try:
        got = anyio.run(lambda: tools.acquire_slot_async(gate, timeout=0.1))
    finally:
        gate.release()
    assert got is False
    assert anyio.run(lambda: tools.acquire_slot_async(gate, timeout=0.1)) is True
    gate.release()
