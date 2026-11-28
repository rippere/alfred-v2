"""Shared MCP tool implementations for Alfred's three MCP surfaces.

``server.py`` (stdio), ``server_http.py`` (streamable-http), and
``meta_server.py`` (multi-vault fan-out) expose the same underlying vault
operations. This module holds the single implementation of each tool body,
parameterized by its dependencies (config / state store / query engine), so
the servers register the shared code instead of reimplementing it — the
byte-for-byte copy-paste across the three servers had already drifted once
(AUDIT-2026-07-13, quick win #9 / structural #5).

Two consumption patterns:

- Single-vault servers (stdio, HTTP) call ``register_tools(mcp, deps)``,
  which binds all seven tools onto a FastMCP instance. The registered
  wrappers' signatures and docstrings are part of the MCP contract —
  clients see them — so they are preserved verbatim from the originals.
- The meta server resolves dependencies per vault (its engine-resolver
  loop over config-meta.yaml) and calls the ``*_impl`` functions directly,
  layering its own fan-out / vault-tagging / re-ranking semantics on top.
  The impls therefore take their deps as explicit arguments rather than
  assuming one global engine.

Retrieval defaults (top_k, use_hopfield, ...) live in ``alfred.mcp.defaults``.

Concurrency. Both fastmcp 3.2.4 and 4.x run tool bodies in worker threads, so
every guard here is a ``threading`` primitive and none is held across an await:

- ``QUERY_GATE`` bounds concurrent vault queries per process (one query peaks
  around 1.3 GB against a 3 GB cgroup cap). A caller that can't get a slot
  within ``QUERY_GATE_TIMEOUT_S`` gets a structured ``busy`` error.
- Read-only tools (status, api_cost, entity_lookup) load a throwaway
  StateStore per call, so they never mutate the store vault_feedback writes.
- vault_feedback holds a per-ToolDeps lock across load -> mutate -> save, and
  writes through the query engine's own StateStore under the engine's state
  lock (see ``_feedback_store``), so feedback and a query's record_access never
  hold two copies of one record in one process.
- A vault_query whose caller was cancelled while it queued at the gate gives
  its slot straight back instead of running the whole query for nobody.
- Async callers wait for a slot on the event loop (``acquire_slot_async``), not
  in a worker thread: a parked thread holds one of anyio's 40 default limiter
  tokens, and enough parked waiters leave the slot holder no thread to run on.
"""
from __future__ import annotations

import contextlib
import functools
import os
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import structlog

from alfred.core.failures import record_failure
from alfred.mcp.defaults import DEFAULT_TOP_K, build_query_options, validate_result_count

log = structlog.get_logger()

QUERY_SLOTS = max(1, int(os.environ.get("ALFRED_MCP_QUERY_SLOTS", "1")))
QUERY_GATE_TIMEOUT_S = float(os.environ.get("ALFRED_MCP_QUERY_GATE_TIMEOUT_S", "240"))
#: Suggested back-off in a ``busy`` response.
BUSY_RETRY_AFTER_S = 30
QUERY_GATE = threading.BoundedSemaphore(QUERY_SLOTS)


def busy_response() -> dict[str, Any]:
    return {
        "error": "busy",
        "detail": (
            f"all {QUERY_SLOTS} vault query slot(s) stayed in use for "
            f"{QUERY_GATE_TIMEOUT_S:.0f}s; retry later"
        ),
        "retry_after_s": BUSY_RETRY_AFTER_S,
    }


@contextlib.contextmanager
def query_slot(timeout: float | None = None) -> Iterator[bool]:
    """Hold one QUERY_GATE slot for the block; yields False if none came free.

    Blocking: call it from a worker thread, never on the event loop. The gate
    is looked up at call time so tests can swap in a differently sized one.
    """
    gate = QUERY_GATE
    acquired = gate.acquire(timeout=QUERY_GATE_TIMEOUT_S if timeout is None else timeout)
    try:
        yield acquired
    finally:
        if acquired:
            gate.release()


#: How often an async waiter re-checks the gate.
GATE_POLL_S = 0.05


async def acquire_slot_async(gate: Any = None, timeout: float | None = None) -> bool:
    """Wait for a QUERY_GATE slot on the event loop; True once one is held.

    Polls a non-blocking acquire instead of parking a worker thread in
    ``gate.acquire()``. A parked thread holds a token of anyio's process-wide
    default thread limiter (40), and the slot holder needs fresh tokens for its
    own fan-out threads, so 40+ parked waiters would deadlock it until every
    waiter's timeout expired. A cancelled waiter simply stops polling, so it
    never takes a slot it no longer wants. The caller releases the slot.
    """
    import anyio

    gate = QUERY_GATE if gate is None else gate
    deadline = anyio.current_time() + (QUERY_GATE_TIMEOUT_S if timeout is None else timeout)
    while not gate.acquire(blocking=False):
        if anyio.current_time() >= deadline:
            return False
        await anyio.sleep(GATE_POLL_S)
    return True


def _caller_cancelled() -> bool:
    """True iff this is an anyio worker thread whose awaiting caller was cancelled.

    Outside an anyio worker thread (the bridge, a direct call) there is no
    caller to cancel, and this is False.
    """
    import anyio.from_thread

    try:
        anyio.from_thread.check_cancelled()
    except Exception:  # noqa: BLE001 - NoEventLoopError: not an anyio worker thread
        return False
    except BaseException:  # noqa: BLE001 - the backend's cancellation exception
        return True
    return False


@dataclass
class ToolDeps:
    """Dependencies a single-vault MCP server binds its tools to."""

    cfg: Any  # AlfredConfig
    state_store: Any  # StateStore; vault_feedback's fallback when engine has no state_for_write
    engine: Any  # QueryEngine
    #: Builds the per-call store for read-only tools. Defaults to a fresh
    #: StateStore(cfg.state_path); tests inject stubs.
    readonly_store_factory: Callable[[], Any] | None = None
    feedback_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def readonly_store(self) -> Any:
        if self.readonly_store_factory is not None:
            return self.readonly_store_factory()
        from alfred.store.state import StateStore

        return StateStore(self.cfg.state_path)


def _score(hit: Any) -> float:
    """rerank_score when the reranker scored the hit (0.0 included), else score."""
    return round(hit.rerank_score if hit.rerank_score is not None else hit.score, 4)


# ---------------------------------------------------------------------------
# Tool implementations (plain functions, explicit deps)
# ---------------------------------------------------------------------------


def vault_query_impl(
    engine: Any,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    synthesis: bool = True,
) -> dict[str, Any]:
    """Full RAG query against one vault's QueryEngine.

    Blocking (gate wait + engine work): run it in a worker thread. Invalid
    arguments raise ValueError before a slot is taken. Failures are shaped per
    section: a retrieval stage failure returns ``{error, stage}``; a synthesis
    failure still returns the sources, plus ``synthesis_error``.
    """
    from alfred.query.engine import QueryStageError, SynthesisUnavailable

    opts = build_query_options(top_k=top_k, include_synthesis=synthesis)
    with query_slot() as acquired:
        if not acquired:
            return busy_response()
        if _caller_cancelled():
            # Abandoned while queued (client timeout, Esc): give the slot back
            # rather than run a possibly minutes-long query nobody will read,
            # ahead of the live callers queued behind it.
            return {"error": "cancelled", "stage": "queued"}
        synthesis_error = None
        try:
            result = engine.query(query, opts)
        except QueryStageError as e:
            record_failure("mcp.query_stage_failed", error=e, stage=e.stage)
            return {"error": str(e.cause), "stage": e.stage}
        except SynthesisUnavailable as e:
            result = e.result
            synthesis_error = str(e)
        except Exception as e:  # noqa: BLE001 - any other stage: report, don't crash the call
            record_failure("mcp.query_failed", error=e)
            return {"error": f"{type(e).__name__}: {e}", "stage": "query"}

    sources = [
        {"path": h.rel_path, "type": h.record_type, "score": _score(h)}
        for h in result.hits
    ]
    out: dict[str, Any] = {
        "answer": result.answer or "",
        "sources": sources,
        "wiki_hit": result.wiki_hit.rel_path if result.wiki_hit else None,
    }
    if synthesis_error is not None:
        out["synthesis_error"] = synthesis_error
    return out


def vault_search_impl(
    cfg: Any,
    query: str | None = None,
    record_type: str | None = None,
    status: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Text search one vault, with optional type/status filters."""
    from alfred.core.vault_ops import vault_search as _vault_search

    validate_result_count(limit, param_name="limit")

    results = _vault_search(
        cfg.vault_path,
        grep_pattern=query,
        ignore_dirs=cfg.ignore_dirs,
    )
    if record_type:
        results = [r for r in results if r.get("type") == record_type]
    if status:
        results = [r for r in results if r.get("status") == status]
    return results[:limit]


def vault_entity_lookup_impl(
    cfg: Any,
    state_store: Any,
    entity_name: str,
) -> dict[str, Any]:
    """Look up a wiki entity page by name in one vault's state."""
    from alfred.core.vault_ops import vault_read

    state_store.load()
    state = state_store.state
    key = entity_name.lower()
    page = state.wiki_pages.get(key)
    if not page:
        return {"found": False, "entity": entity_name}

    try:
        rec = vault_read(cfg.vault_path, page.rel_path)
        body = rec["body"]
    except Exception as e:
        log.debug("mcp.entity_body_read_failed", path=page.rel_path, error=str(e))
        body = ""

    return {
        "found": True,
        "entity": page.entity_name,
        "type": page.entity_type,
        "path": page.rel_path,
        "known_facts": page.known_facts,
        "related": page.related,
        "sources": page.sources,
        "body": body[:2000],
    }


def vault_read_record_impl(cfg: Any, rel_path: str) -> dict[str, Any]:
    """Read a vault record by its relative path."""
    from alfred.core.vault_ops import vault_read

    try:
        rec = vault_read(cfg.vault_path, rel_path)
        return {
            "path": rec["path"],
            "frontmatter": rec["frontmatter"],
            "body": rec["body"][:4000],
        }
    except Exception as e:
        return {"error": str(e), "path": rel_path}


def vault_status_impl(state_store: Any) -> dict[str, Any]:
    """Return current statistics for one vault's state store."""
    state_store.load()
    return {
        "files_tracked": state_store.file_count(),
        "files_embedded": state_store.embedded_count(),
        "chunks": state_store.chunk_count(),
        "clusters": state_store.cluster_count(),
        "wiki_pages": state_store.wiki_page_count(),
    }


def vault_api_cost_impl(state_store: Any) -> dict[str, Any]:
    """Return today's API call count and estimated cost from state.json."""
    state_store.load()
    state = state_store.state
    return {
        "date": state.api_calls_date or "no calls recorded",
        "calls_today": state.api_calls_today,
        "cost_usd_today": round(state.api_cost_usd_today, 6),
    }


def vault_feedback_impl(
    cfg: Any,
    state_store: Any,
    path: str,
    signal: int,
    query: str = "",
    *,
    reload: bool = True,
    save_timeout: float | None = None,
) -> dict[str, Any]:
    """Record user feedback (+1/-1) on a retrieved vault record.

    ``reload=False`` is for the engine's long-lived store (see
    _feedback_store). A load() there would discard record_access changes whose
    bounded save timed out, which only the next save's merge persists. But the
    store is otherwise only as fresh as its last save, and the three-way merge
    lets a record "mine" changed replace "theirs" wholesale. Mutating it as-is
    would save a stale copy of ``path`` over whatever another process (the
    stdio or HTTP server, the CLI, the daemon) wrote to that record since. So
    the store is synced first with a save: it persists any pending local
    changes and folds fresher disk records into the untouched live ones.
    Only then is the record mutated and saved again.

    ``save_timeout`` bounds both saves together. The engine's store is written
    under the engine's state lock, so an unbounded save stuck behind another
    process's flock would hold every query's Ebbinghaus step (and the query
    slot) with it. If the sync save times out nothing has been mutated; if the
    final save does, the mutation is rolled back, so nothing half-applied
    reaches disk on a later save and a client retry cannot double count.
    Either way a structured ``state_save_timeout`` error is returned.
    """
    import copy
    import json
    import time
    from datetime import datetime, timezone

    from alfred.core.models import MemoryStrength
    from alfred.store.state import StateSaveTimeout

    if signal not in (1, -1):
        return {"error": "signal must be 1 (helpful) or -1 (not helpful)"}

    deadline = None if save_timeout is None else time.monotonic() + save_timeout

    def _remaining() -> float | None:
        return None if deadline is None else max(0.0, deadline - time.monotonic())

    def _timeout_error(e: Exception) -> dict[str, Any]:
        record_failure("mcp.feedback_save_timeout", error=e)
        return {
            "error": "state_save_timeout",
            "detail": f"state.json is locked by another writer; feedback not recorded ({e})",
            "path": path,
            "signal": signal,
            "recorded": False,
        }

    if reload:
        state_store.load()
    else:
        try:
            state_store.save(timeout=_remaining())
        except StateSaveTimeout as e:
            return _timeout_error(e)
    state = state_store.state

    ms = state.memory.get(path)
    before = copy.copy(ms)
    if ms is None:
        ms = MemoryStrength(rel_path=path)
        state.memory[path] = ms

    if signal == 1:
        ms.update()
    else:
        ms.stability = max(0.1, ms.stability - 0.5)

    try:
        state_store.save(timeout=_remaining())
    except StateSaveTimeout as e:
        if before is None:
            state.memory.pop(path, None)
        else:
            # In place, so every reference to the record stays live.
            for name in ("access_count", "last_accessed", "stability"):
                setattr(ms, name, getattr(before, name))
        return _timeout_error(e)

    # Append to feedback log
    try:
        log_path = cfg.data_dir / "query_log.jsonl"
        entry = {
            "type": "feedback",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "path": path,
            "signal": signal,
            "query": query,
            "stability_after": round(ms.stability, 3),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        # Feedback telemetry is best-effort, but a permanently unwritable log
        # means the memory-signal record is empty for reasons nobody can see.
        record_failure("mcp.feedback_log_write_failed", error=e)

    return {
        "path": path,
        "signal": signal,
        "stability": round(ms.stability, 3),
        "access_count": ms.access_count,
    }


# ---------------------------------------------------------------------------
# Registration for single-vault servers (stdio + HTTP)
# ---------------------------------------------------------------------------


def _shares_engine_store(deps: ToolDeps) -> bool:
    """True when vault_feedback writes through the engine's own StateStore."""
    return callable(getattr(deps.engine, "state_for_write", None))


def _feedback_store(deps: ToolDeps) -> contextlib.AbstractContextManager[Any]:
    """The StateStore vault_feedback writes through, held for the whole write.

    The query engine keeps its own long-lived StateStore and writes
    MemoryStrength through it on every query (record_access + save). A second
    store in the same process would leave the engine's copy of a record stale
    after a feedback write, and the three-way merge lets a record "mine"
    changed override "theirs" wholesale, so the next query that surfaced the
    path would save over the feedback. So when the engine offers its store,
    feedback mutates that one instance under the engine's own state lock.
    ``deps.state_store`` is the fallback for engines without one (stubs).
    """
    if _shares_engine_store(deps):
        return deps.engine.state_for_write()
    return contextlib.nullcontext(deps.state_store)



def register_tools(mcp: Any, deps: ToolDeps, *, enable_tasks: bool = False) -> list[str]:
    """Bind the seven single-vault tools onto a FastMCP instance.

    The wrappers' names, parameter names, and docstrings are the MCP contract
    that clients (and the PR #26 vault-access hook) depend on; only the bodies
    delegate. Returns the names of the tools declared task-capable.

    ``enable_tasks`` adds ``task=True`` to vault_query only. It must be False
    unless fastmcp_tasks is installed (``alfred.mcp.app.build_server`` enforces
    this), and on 3.2.4 the ``task`` keyword is never passed at all.
    """
    query_tool = mcp.tool(task=True) if enable_tasks else mcp.tool()

    @query_tool
    async def vault_query(
        query: str,
        top_k: int = 8,
        synthesis: bool = True,
    ) -> dict[str, Any]:
        """Full RAG query against the personal knowledge vault.

        Args:
            query: Natural language question or topic
            top_k: Number of chunks to retrieve (default 8)
            synthesis: Include LLM synthesis of results (default True)
        """
        import anyio

        return await anyio.to_thread.run_sync(
            functools.partial(
                vault_query_impl, deps.engine, query, top_k=top_k, synthesis=synthesis
            )
        )

    @mcp.tool()
    def vault_search(
        query: str | None = None,
        record_type: str | None = None,
        status: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Text search the vault. Can filter by type or status.

        Args:
            query: Optional text substring to search for in file content
            record_type: Optional type filter (e.g. 'person', 'project', 'note')
            status: Optional status filter (e.g. 'active', 'done')
            limit: Max results to return (default 20)
        """
        return vault_search_impl(
            deps.cfg, query=query, record_type=record_type, status=status, limit=limit
        )

    @mcp.tool()
    def vault_entity_lookup(entity_name: str) -> dict[str, Any]:
        """Look up a wiki entity page by name.

        Args:
            entity_name: Name of the entity (person, concept, project, etc.)
        """
        return vault_entity_lookup_impl(deps.cfg, deps.readonly_store(), entity_name)

    @mcp.tool()
    def vault_read_record(rel_path: str) -> dict[str, Any]:
        """Read a vault record by its relative path.

        Args:
            rel_path: Relative path within the vault (e.g. 'people/Alice.md')
        """
        return vault_read_record_impl(deps.cfg, rel_path)

    @mcp.tool()
    def vault_status() -> dict[str, Any]:
        """Return current vault statistics."""
        return vault_status_impl(deps.readonly_store())

    @mcp.tool()
    def vault_api_cost() -> dict[str, Any]:
        """Return today's LLM call count and estimated cost (legacy counters).

        Reads the daily counters persisted in state.json. Synthesis and the
        daemons now run on a local Ollama model, which costs nothing per call,
        so the cost figure only reflects any remaining metered calls.
        """
        return vault_api_cost_impl(deps.readonly_store())

    @mcp.tool()
    def vault_feedback(path: str, signal: int, query: str = "") -> dict[str, Any]:
        """Record user feedback on a retrieved vault record.

        signal: 1 = helpful/relevant, -1 = not helpful/irrelevant.
        Updates the memory strength for the record so future queries
        surface (or suppress) it accordingly.
        path: relative vault path as returned by vault_query (e.g. 'sessions/my-note.md')
        query: optional — the query that surfaced this result (for audit log)
        """
        # load -> mutate -> save on the shared store must not interleave with
        # another feedback call (each would save over the other's mutation),
        # nor with the engine's record_access + save (see _feedback_store).
        from alfred.query import engine as engine_mod

        shared = _shares_engine_store(deps)
        with deps.feedback_lock, _feedback_store(deps) as store:
            return vault_feedback_impl(
                deps.cfg, store, path, signal, query=query,
                # The engine's store carries pending in-memory changes, so it
                # is synced by a save, not a load(); a separate fallback
                # store is only current after a load().
                reload=not shared,
                # Same bound as the post-query save, covering the sync save
                # and the final one together: this runs under the engine's
                # state lock, which every query also takes.
                save_timeout=engine_mod.QUERY_SAVE_TIMEOUT_S,
            )

    return ["vault_query"] if enable_tasks else []
