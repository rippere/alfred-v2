"""Alfred Meta MCP server — fans out queries to the configured, MCP-exposed vaults.

Loads vault configs from a config-meta.yaml file, fires parallel queries
against each exposed vault's QueryEngine, merges results, re-ranks with
FlashRank, and returns the top-k across those vaults.

Each result includes a 'vault' field indicating which vault it came from.

Exposure control (enforced here, in code — not left to a skill or a prompt):

* ``mcp_exposed: false`` on a vault entry keeps that vault out of this server
  entirely. Its config is never loaded, its engine never built, and it is never
  queried, searched, looked up, or named in any tool result or error. The only
  trace is a count, ``vaults_hidden``. The default is ``not local_only``, so a
  vault marked local_only stays hidden unless it is explicitly exposed.
* ``local_only: true`` marks a vault whose inference must stay on this machine.
  If such a vault is exposed, its Ollama base_url must be a loopback IP
  literal; otherwise the vault is refused and reported in ``vaults_refused``.

Usage (stdio):
    python -m alfred.mcp.meta_server --config /path/to/config-meta.yaml
"""
from __future__ import annotations

import asyncio
import functools
import ipaddress
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

SERVER_NAME = "alfred-meta"
SKILLS_DIR = Path(__file__).parent / "skills"
META_SKILLS_ROOTS = (SKILLS_DIR / "meta", SKILLS_DIR / "common")

INSTRUCTIONS = (
    "Alfred meta server: fan-out search across the exposed vaults (tool prefix mcp__alfred__).\n"
    "Read skill://cross-vault-playbook/SKILL.md before routing a query here.\n"
    "Returns hits only: the synthesis parameter is ignored. Some vaults are hidden by policy."
)


def _load_meta_config(config_path: Path) -> dict:
    """Load and parse config-meta.yaml."""
    raw = yaml.safe_load(config_path.read_text())
    return raw


def _is_loopback_url(url: str) -> bool:
    """True iff ``url``'s host is a loopback IP literal (127.0.0.0/8 or ::1).

    Hostnames, including ``localhost``, are rejected: name resolution is
    outside this check's control, and the local_only vaults pin 127.0.0.1.
    """
    try:
        host = urlsplit(url).hostname
        return host is not None and ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _entry_exposed(entry: dict) -> bool:
    return bool(entry.get("mcp_exposed", not entry.get("local_only", False)))


@dataclass
class MetaVaults:
    """The vaults this server may touch, plus what was held back and why."""

    engines: list[tuple[str, Any]] = field(default_factory=list)  # (name, QueryEngine)
    vault_cfgs: list[tuple[str, Any]] = field(default_factory=list)  # (name, AlfredConfig)
    hidden: int = 0  # mcp_exposed: false — counted, never named
    refused: list[dict[str, str]] = field(default_factory=list)  # local_only, non-loopback
    load_failed: list[dict[str, str]] = field(default_factory=list)


def _build_engines(meta_raw: dict) -> MetaVaults:
    """Load every exposed vault's config and QueryEngine.

    Hidden vaults are skipped before any file of theirs is read. An exposed
    local_only vault whose inference base_url is not loopback is refused (no
    engine, no search) and reported.
    """
    from alfred.config import AlfredConfig
    from alfred.query.engine import QueryEngine

    out = MetaVaults()
    for vault_entry in meta_raw.get("vaults", []) or []:
        if not _entry_exposed(vault_entry):
            out.hidden += 1
            continue
        name = vault_entry["name"]
        cfg_path = Path(vault_entry["config"])
        try:
            cfg = AlfredConfig.load(cfg_path)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Could not load vault '{name}' from {cfg_path}: {e}", file=sys.stderr)
            out.load_failed.append({"vault": name, "error": f"config: {e}"})
            continue

        if vault_entry.get("local_only") and not _is_loopback_url(cfg.ollama_base_url):
            reason = (
                "local_only vault refused: its ollama base_url is not a loopback "
                "address (pin it to http://127.0.0.1:11434)"
            )
            print(f"[warn] {name}: {reason}", file=sys.stderr)
            out.refused.append({"vault": name, "reason": reason})
            continue

        out.vault_cfgs.append((name, cfg))
        try:
            out.engines.append((name, QueryEngine(cfg)))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Could not build engine for vault '{name}': {e}", file=sys.stderr)
            out.load_failed.append({"vault": name, "error": f"engine: {e}"})
    return out


def _query_one_vault(
    vault_name: str,
    engine: Any,
    query: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Run a hits-only query against a single vault engine.

    Synthesis is always off: the meta server never reads ``result.answer``,
    so generating one was minutes of local-LLM time thrown away. A failed
    query raises (the caller reports it); a malformed hit is skipped.
    """
    from alfred.mcp.defaults import build_query_options

    opts = build_query_options(top_k=top_k, include_synthesis=False)
    result = engine.query(query, opts)  # failures propagate to _parallel_query

    hits = []
    for h in result.hits:
        try:
            score = h.rerank_score if h.rerank_score is not None else h.score
            hits.append({
                "vault": vault_name,
                "path": h.rel_path,
                "type": h.record_type or "unknown",
                "score": round(score, 4),
                "chunk": getattr(h, "chunk_index", 0),
            })
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Skipping malformed hit from '{vault_name}': {e}", file=sys.stderr)
    return hits


def _dedupe_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the best-scoring hit per (vault, path), preserving first-seen order."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for h in hits:
        key = (h["vault"], h["path"])
        if key not in best or h["score"] > best[key]["score"]:
            best[key] = h
    return list(best.values())


def _rerank_combined(
    hits: list[dict[str, Any]],
    query: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Re-rank combined hits from all vaults using FlashRank, return top_k.

    Blocking (ONNX inference): call it from a worker thread. Empty input
    returns at once without touching the model. Uses the process-wide
    arena-off ranker rather than building a fresh arena-on one per call.
    """
    if not hits:
        return []
    deduped = _dedupe_hits(hits)
    try:
        from flashrank import RerankRequest

        from alfred.embed.reranker import _get_ranker

        ranker = _get_ranker()
        passages = [{"id": i, "text": f"{h['vault']}:{h['path']}"} for i, h in enumerate(deduped)]
        results = ranker.rerank(RerankRequest(query=query, passages=passages))
        reranked = sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]
        return [
            {**deduped[r["id"]], "rerank_score": round(float(r["score"]), 4)}
            for r in reranked
        ]
    except Exception:  # noqa: BLE001
        # FlashRank unavailable or failed — fall back to original scores
        return sorted(deduped, key=lambda h: h["score"], reverse=True)[:top_k]


async def _parallel_query(
    engines: list[tuple[str, Any]],
    query: str,
    top_k_per_vault: int,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, str]]]:
    """Query every engine concurrently in worker threads.

    Returns (combined hits, vaults that answered, vaults that failed). One
    vault failing never hides the others' hits.
    """
    import anyio

    async def run_one(vault_name: str, engine: Any) -> list[dict[str, Any]]:
        return await anyio.to_thread.run_sync(
            functools.partial(_query_one_vault, vault_name, engine, query, top_k_per_vault)
        )

    results = await asyncio.gather(
        *[run_one(name, eng) for name, eng in engines], return_exceptions=True
    )
    combined: list[dict[str, Any]] = []
    answered: list[str] = []
    failed: list[dict[str, str]] = []
    for (name, _), res in zip(engines, results):
        if isinstance(res, BaseException):
            if not isinstance(res, Exception):
                raise res  # cancellation etc. is not a per-vault failure
            print(f"[warn] Query failed for vault '{name}': {res}", file=sys.stderr)
            failed.append({"vault": name, "error": f"{type(res).__name__}: {res}"})
            continue
        answered.append(name)
        combined.extend(res)
    return combined, answered, failed


async def _parallel_search(
    vault_cfgs: list[tuple[str, Any]],  # (name, cfg)
    query: str | None,
    record_type: str | None,
    status: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    """Fire vault_search across the exposed vaults in parallel.

    ``limit`` applies per vault. A vault whose search failed contributes one
    ``{"vault": name, "error": ...}`` entry instead of silently contributing
    nothing.
    """
    import anyio

    from alfred.mcp.defaults import validate_result_count
    from alfred.mcp.tools import vault_search_impl

    validate_result_count(limit, param_name="limit")

    def _search(vault_name: str, cfg: Any) -> list[dict[str, Any]]:
        results = vault_search_impl(
            cfg,
            query=query,
            record_type=record_type,
            status=status,
            limit=limit,
        )
        for r in results:
            r["vault"] = vault_name
        return results

    results = await asyncio.gather(
        *[anyio.to_thread.run_sync(functools.partial(_search, name, cfg)) for name, cfg in vault_cfgs],
        return_exceptions=True,
    )
    combined: list[dict[str, Any]] = []
    for (name, _), res in zip(vault_cfgs, results):
        if isinstance(res, BaseException):
            if not isinstance(res, Exception):
                raise res
            print(f"[warn] Search failed for vault '{name}': {res}", file=sys.stderr)
            combined.append({"vault": name, "error": f"{type(res).__name__}: {res}"})
            continue
        combined.extend(res)
    return combined


def _vault_query_description(names: list[str]) -> str:
    listed = ", ".join(names) if names else "none configured"
    return f"""Full RAG query across the exposed knowledge vaults ({listed}).

        Fires parallel queries against every exposed vault, merges and re-ranks
        results using FlashRank, returns the top-k most relevant hits across them.
        Hits only: no synthesized answer is produced.

        Args:
            query: Natural language question or topic
            top_k: Total number of results to return across all vaults (default 8; 0 = server default)
            synthesis: Ignored (kept for compatibility). The meta server never synthesizes.
        """


def build_meta_server(
    meta_raw: dict,
    engines: list[tuple[str, Any]],
    vault_cfgs: list[tuple[str, Any]],
    *,
    hidden: int = 0,
    refused: list[dict[str, str]] | None = None,
    load_failed: list[dict[str, str]] | None = None,
) -> Any:
    """Construct the meta server over already-filtered vaults, without running it.

    ``engines`` / ``vault_cfgs`` must contain exposed vaults only (see
    _build_engines); ``hidden`` is just the count of the rest.
    """
    from alfred.mcp.app import build_server

    meta_cfg = meta_raw.get("meta_server", {}) or {}
    top_k_per_vault = meta_cfg.get("top_k_per_vault", 5)
    final_top_k = meta_cfg.get("final_top_k", 8)
    refused = list(refused or [])
    load_failed = list(load_failed or [])
    engine_names = [name for name, _ in engines]

    def register(mcp: Any, tasks_on: bool) -> list[str]:
        # The meta server never declares task tools: no TasksExtension, so no
        # Docket surface in the process that fans out across vaults.
        _register_meta_tools(
            mcp,
            engines=engines,
            vault_cfgs=vault_cfgs,
            engine_names=engine_names,
            top_k_per_vault=top_k_per_vault,
            final_top_k=final_top_k,
            hidden=hidden,
            refused=refused,
            load_failed=load_failed,
        )
        return []

    return build_server(
        SERVER_NAME,
        instructions=INSTRUCTIONS,
        register=register,
        skills_roots=META_SKILLS_ROOTS,
        enable_tasks=False,
    )


def _register_meta_tools(
    mcp: Any,
    *,
    engines: list[tuple[str, Any]],
    vault_cfgs: list[tuple[str, Any]],
    engine_names: list[str],
    top_k_per_vault: int,
    final_top_k: int,
    hidden: int,
    refused: list[dict[str, str]],
    load_failed: list[dict[str, str]],
) -> None:
    @mcp.tool(description=_vault_query_description(engine_names))
    async def vault_query(
        query: str,
        top_k: int = 8,
        synthesis: bool = False,
    ) -> dict[str, Any]:
        import anyio

        from alfred.mcp import tools
        from alfred.mcp.defaults import validate_result_count

        # top_k=0 is a sentinel meaning "use the server's final_top_k
        # default" (preserved pre-existing behavior); any other value is
        # validated against the shared 1-100 range before it's used to
        # slice the reranked results, so a negative value can't silently
        # mis-slice and a huge value can't blow up the rerank pass.
        effective_top_k = top_k if top_k else final_top_k
        validate_result_count(effective_top_k, param_name="top_k")

        # One gate slot for the whole fan-out (never per vault: with one slot,
        # per-vault acquisition would deadlock against itself).
        # The acquisition is recorded from inside the worker thread, so a
        # cancellation delivered as run_sync returns can't leak the slot.
        gate = tools.QUERY_GATE
        held: list[bool] = []

        def _acquire() -> None:
            if gate.acquire(timeout=tools.QUERY_GATE_TIMEOUT_S):
                held.append(True)

        try:
            await anyio.to_thread.run_sync(_acquire)
            if not held:
                return tools.busy_response()
            all_hits, answered, failed = await _parallel_query(engines, query, top_k_per_vault)
            ranked = await anyio.to_thread.run_sync(
                functools.partial(_rerank_combined, all_hits, query, effective_top_k)
            )
        finally:
            if held:
                gate.release()

        out: dict[str, Any] = {
            "hits": ranked,
            "vaults_queried": list(engine_names),
            "vaults_answered": answered,
            "vaults_failed": failed + list(load_failed),
            "total_candidates": len(all_hits),
            "vaults_hidden": hidden,
        }
        if refused:
            out["vaults_refused"] = list(refused)
        return out

    @mcp.tool()
    async def vault_search(
        query: str | None = None,
        record_type: str | None = None,
        status: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Text search across the exposed vaults. Can filter by type or status.

        Each result includes a 'vault' field indicating which vault it came from.
        A vault whose search failed appears as a single entry with an 'error' key.

        Args:
            query: Optional text substring to search for in file content
            record_type: Optional type filter (e.g. 'person', 'project', 'note')
            status: Optional status filter (e.g. 'active', 'done')
            limit: Max results per vault (default 20)
        """
        return await _parallel_search(vault_cfgs, query, record_type, status, limit)

    @mcp.tool()
    def vault_entity_lookup(entity_name: str) -> list[dict[str, Any]]:
        """Look up a wiki entity by name across the exposed vaults.

        Returns matches from every exposed vault, each tagged with its source vault.

        Args:
            entity_name: Name of the entity (person, concept, project, etc.)
        """
        from alfred.mcp.tools import vault_entity_lookup_impl
        from alfred.store.state import StateStore

        all_results = []

        for vault_name, cfg in vault_cfgs:
            try:
                res = vault_entity_lookup_impl(cfg, StateStore(cfg.state_path), entity_name)
                if not res["found"]:
                    continue
                all_results.append({"vault": vault_name, **res})
            except Exception as e:  # noqa: BLE001
                print(f"[warn] entity_lookup failed for vault '{vault_name}': {e}", file=sys.stderr)

        if not all_results:
            return [{"found": False, "entity": entity_name}]
        return all_results

    @mcp.tool()
    def vault_status() -> dict[str, Any]:
        """Return statistics for the exposed vaults."""
        from alfred.mcp.tools import vault_status_impl
        from alfred.store.state import StateStore

        per_vault = {}
        for vault_name, cfg in vault_cfgs:
            try:
                stats = vault_status_impl(StateStore(cfg.state_path))
                per_vault[vault_name] = {"vault_path": str(cfg.vault_path), **stats}
            except Exception as e:  # noqa: BLE001
                per_vault[vault_name] = {"error": str(e)}

        out: dict[str, Any] = {
            "vaults": per_vault,
            "engines_loaded": list(engine_names),
            "vaults_hidden": hidden,
        }
        if refused:
            out["vaults_refused"] = list(refused)
        if load_failed:
            out["vaults_failed"] = list(load_failed)
        return out


def create_meta_server(meta_config_path: Path) -> Any:
    """Load config-meta.yaml, filter and build the vaults, and construct the server."""
    meta_raw = _load_meta_config(meta_config_path) or {}
    vaults = _build_engines(meta_raw)
    return build_meta_server(
        meta_raw,
        vaults.engines,
        vaults.vault_cfgs,
        hidden=vaults.hidden,
        refused=vaults.refused,
        load_failed=vaults.load_failed,
    )


def run_meta_server(meta_config_path: Path) -> None:
    """Start the FastMCP meta stdio server. Blocks until EOF."""
    try:
        import fastmcp  # noqa: F401
    except ImportError:
        raise SystemExit("fastmcp not installed. Run: uv pip install fastmcp")

    from alfred.mcp.app import log_to_stderr

    log_to_stderr()  # before anything can log: stdout is the protocol stream
    mcp = create_meta_server(meta_config_path)
    mcp.run(transport="stdio")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Alfred Meta MCP server")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parents[3] / "config-meta.yaml",
        help="Path to config-meta.yaml",
    )
    args = parser.parse_args()

    if not args.config.exists():
        print(f"[error] config-meta.yaml not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    run_meta_server(args.config)


if __name__ == "__main__":
    main()
