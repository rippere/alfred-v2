"""QueryEngine — retrieval pipeline (dense vector search + graph/Hopfield/rerank stages).

Retrieval on the live LanceDB backend is dense, plus a gated full-text pass
(LanceDB's native FTS index) fused by note-level RRF when the query contains a
rare token such as an identifier or file name (see alfred.query.keyword). The
pickled BM25 corpus is used solely by the separate ``bm25_only`` offline path
(and by the legacy Milvus backend's hybrid search).
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog

from alfred.config import AlfredConfig
from alfred.core.failures import record_failure
from alfred.query.context import SourceRef, assemble, chunk_preview
from alfred.query.wiki import WikiFastPath, WikiHit
from alfred.store.types import SearchHit, rank_key

if TYPE_CHECKING:
    pass

log = structlog.get_logger()

# Bound on the post-query state save. Without one, a save stuck behind another
# process's flock (a daemon mid-write) holds the query, and the MCP slot with
# it, indefinitely. On timeout the hits are still returned and the failure is
# counted; state.json keeps its previous contents (StateStore.save contract).
QUERY_SAVE_TIMEOUT_S = float(os.environ.get("ALFRED_QUERY_SAVE_TIMEOUT_S", "60"))


class QueryStageError(RuntimeError):
    """A retrieval stage (embed, search) failed. ``stage`` names which one."""

    def __init__(self, stage: str, cause: BaseException) -> None:
        super().__init__(f"{stage} failed: {cause}")
        self.stage = stage
        self.cause = cause


def _synthesis_unavailable_type():
    from alfred.core.local_llm import LocalLLMUnavailable

    return LocalLLMUnavailable


class SynthesisUnavailable(RuntimeError):
    """Synthesis failed after retrieval succeeded. ``result`` carries the hits.

    Raised from QueryEngine.query() in place of the LocalLLMUnavailable that
    caused it (kept as ``__cause__``), so callers that can use sources without
    an answer (the MCP tools) don't lose the retrieval work, while callers that
    treat any exception as failure (the CLI) behave as before.
    """

    def __init__(self, message: str, result: "QueryResult") -> None:
        super().__init__(message)
        self.result = result


@dataclass
class QueryOptions:
    top_k: int = 8
    use_hopfield: bool = False
    use_graph: bool = True
    use_ebbinghaus: bool = True
    include_synthesis: bool = False
    include_inbox: bool = False
    # Restrict hits to these record types; None means no filter.
    record_types: list[str] | None = None


@dataclass
class QueryResult:
    query: str
    wiki_hit: WikiHit | None
    hits: list[SearchHit]
    sources: list[SourceRef]
    context: str
    answer: str = ""
    synthesis_backend: str = ""
    synthesis_model: str = ""
    elapsed: dict[str, float] = field(default_factory=dict)
    # What reached the cross-encoder: in/kept/dropped counts and chars. Kept
    # apart from ``elapsed`` (seconds only) so a capped pool is visible
    # without mixing counts into the timings.
    rerank_pool: dict[str, int] = field(default_factory=dict)
    query_id: str = field(default_factory=lambda: str(uuid.uuid4()))


class QueryEngine:
    def __init__(self, cfg: AlfredConfig) -> None:
        self.cfg = cfg
        self._store = None  # LanceDBStore or MilvusStore depending on cfg.vector_store
        self._bm25 = None
        self._embedder = None
        self._reranker_loaded = False
        self._hopfield = None
        self._graph = None
        self._wiki = WikiFastPath(cfg.vault_path, cfg.wiki_dir)
        self._state_store = None
        # MCP tools run engine.query() in worker threads, so the lazy getters
        # below can race: two first calls would each open a store or load a
        # graph. Double-checked under one re-entrant lock (re-entrant because
        # _hopfield_refine calls _get_milvus). Each attribute is published only
        # once fully built, so the lock-free fast path never sees a half-loaded
        # object. No daemon constructs a QueryEngine, so this is MCP/CLI-only.
        self._init_lock = threading.RLock()
        # Serializes the shared state between queries: the Ebbinghaus read and
        # the record_access + save write-back both touch _state_store.state.
        self._state_lock = threading.Lock()

    def _get_milvus(self):
        """Return the active vector store (LanceDB or Milvus) — named _get_milvus for back-compat."""
        if self._store is None:
            with self._init_lock:
                if self._store is None:
                    if self.cfg.vector_store == "lancedb":
                        from alfred.store.lancedb_store import LanceDBStore
                        store = LanceDBStore(
                            uri=self.cfg.lancedb_uri,
                            collection=self.cfg.milvus_collection,
                            dims=self.cfg.embed_dims,
                        )
                    else:
                        from alfred.store.milvus import MilvusStore
                        store = MilvusStore(
                            uri=self.cfg.milvus_uri,
                            embed_dims=self.cfg.embed_dims,
                            collection=self.cfg.milvus_collection,
                        )
                    self._store = store
        return self._store

    def _get_bm25(self):
        if self._bm25 is None:
            with self._init_lock:
                if self._bm25 is None:
                    from alfred.store.bm25 import BM25Store
                    store = BM25Store(self.cfg.bm25_path)
                    if not store.load():
                        raise RuntimeError(
                            f"BM25 index not found at {self.cfg.bm25_path}. "
                            "Build it from the vault corpus with BM25Store.fit_and_store() + save() "
                            "(see src/alfred/store/bm25.py), or copy bm25.pkl from an existing "
                            "deployment's data dir."
                        )
                    self._bm25 = store
        return self._bm25

    def _get_embedder(self):
        if self._embedder is None:
            with self._init_lock:
                if self._embedder is None:
                    base = self.cfg.ollama_base_url
                    first = getattr(self.cfg, "query_embed_base_url", "") or base
                    self._embedder = _SyncEmbedder(
                        url=f"{first}/api/embeddings",
                        model=self.cfg.ollama_embed_model,
                        fallback_url=f"{base}/api/embeddings" if first != base else None,
                    )
        return self._embedder

    def _get_state(self):
        if self._state_store is None:
            with self._init_lock:
                if self._state_store is None:
                    from alfred.store.state import StateStore
                    store = StateStore(self.cfg.state_path)
                    store.load()
                    self._state_store = store  # publish only after load()
        return self._state_store

    @contextlib.contextmanager
    def state_for_write(self) -> Iterator[Any]:
        """Yield this engine's StateStore, held under the engine's state lock.

        In-process writers of memory state (MCP vault_feedback) go through
        here so they share one StateStore instance and one lock with
        record_access + save. A second StateStore in the same process keeps a
        copy of each record that goes stale after the other's write, and the
        three-way merge then lets the stale copy overwrite it on disk.
        """
        store = self._get_state()
        with self._state_lock:
            yield store

    def _get_graph(self):
        if self._graph is None:
            with self._init_lock:
                if self._graph is None:
                    from alfred.store.graph import GraphStore
                    graph = GraphStore(self.cfg.graph_path)
                    graph.load()
                    self._graph = graph  # publish only after load()
        return self._graph

    def _get_hopfield(self):
        if self._hopfield is None:
            with self._init_lock:
                if self._hopfield is None:
                    from alfred.embed.hopfield import HopfieldRefiner
                    self._hopfield = HopfieldRefiner(
                        iterations=self.cfg.hopfield_iterations,
                        beta=self.cfg.hopfield_beta,
                    )
        return self._hopfield

    def query(self, text: str, opts: QueryOptions | None = None) -> QueryResult:
        if opts is None:
            opts = QueryOptions(top_k=self.cfg.default_top_k)

        if self.cfg.bm25_only:
            log.warning(
                "query.bm25_only_deprecated",
                message=(
                    "bm25_only is a deprecated/unsupported path: the BM25 corpus at "
                    "cfg.bm25_path is static and is NOT updated by the live surveyor "
                    "pipeline. It was last populated by the archived one-off script "
                    "scripts/_archive/phase4_rebuild_milvus.py and will silently drift "
                    "stale as the vault changes. Do not rely on this path for "
                    "production retrieval quality."
                ),
                bm25_path=str(self.cfg.bm25_path),
            )
            return self._query_bm25_only(text, opts)

        t = {}

        # ── Step 0: Wiki fast-path ─────────────────────────────────────────────
        t0 = time.perf_counter()
        wiki_hit = self._wiki.lookup(text)
        t["wiki"] = time.perf_counter() - t0

        # ── Step 1: Embed query ────────────────────────────────────────────────
        t0 = time.perf_counter()
        try:
            prefix = "search_query: " if getattr(self.cfg, "embed_task_prefixes", False) else ""
            dense_vec = self._get_embedder().embed(prefix + text)
        except Exception as e:
            raise QueryStageError("embed", e) from e
        t["embed"] = time.perf_counter() - t0

        # ── Step 2: BM25 sparse vector (legacy Milvus backend only) ──────────
        # LanceDBStore.search() ignores its sparse argument entirely (retrieval
        # is dense-only; BM25 serves only the separate bm25_only offline path),
        # so encoding the query here would be dead work on every call. Only the
        # legacy Milvus backend's hybrid_search still consumes a sparse vector.
        sparse_vec: dict[int, float] = {}
        if self.cfg.vector_store != "lancedb":
            t0 = time.perf_counter()
            sparse_vec = self._get_bm25().encode(text)
            t["bm25"] = time.perf_counter() - t0

        # ── Step 3: Hopfield refinement (optional) ────────────────────────────
        if opts.use_hopfield:
            t0 = time.perf_counter()
            dense_vec = self._hopfield_refine(dense_vec, opts.top_k)
            t["hopfield"] = time.perf_counter() - t0

        # ── Step 4: Vector search (dense-only on LanceDB; hybrid on legacy Milvus) ─
        # With a rare token in the query and a keyword index on the table, the
        # dense pool is widened and fused with a full-text pass (Step 4b).
        # Otherwise this is the plain dense search, unchanged.
        keyword_terms = self._keyword_terms(text)
        # Passed only when set: the legacy Milvus search() has no such argument.
        type_filter = {} if opts.record_types is None else {"record_types": opts.record_types}
        t0 = time.perf_counter()
        try:
            hits = self._get_milvus().search(
                dense_vec=dense_vec,
                sparse_vec=sparse_vec,
                top_k=max(opts.top_k, self.cfg.keyword_fusion_pool) if keyword_terms else opts.top_k,
                include_inbox=opts.include_inbox,
                **type_filter,
            )
        except Exception as e:
            raise QueryStageError("search", e) from e
        t["search"] = time.perf_counter() - t0

        # ── Step 4b: Gated keyword pass + note-level RRF fusion ───────────────
        if keyword_terms:
            t0 = time.perf_counter()
            hits = self._fuse_keyword(keyword_terms, hits, opts)
            t["keyword"] = time.perf_counter() - t0

        # ── Step 5: Graph spreading activation (optional) ─────────────────────
        n_seeds = len(hits)  # _spread_activate appends graph hits after these
        if opts.use_graph:
            t0 = time.perf_counter()
            hits = self._spread_activate(hits, opts.top_k)
            if opts.record_types is not None:
                hits = hits[:n_seeds] + self._filter_graph_hits(hits[n_seeds:], opts.record_types)
            t["graph"] = time.perf_counter() - t0

        # ── Step 6: FlashRank reranking ───────────────────────────────────────
        t0 = time.perf_counter()
        from alfred.query.context import _chunk_text
        # Shared with Step 8's assemble() below so each source file is parsed
        # at most once for this query, not once per hit plus once per assemble.
        chunk_cache: dict = {}
        texts = {h.chunk_id: (_chunk_text(self.cfg.vault_path, h.chunk_id, chunk_cache) or "") for h in hits}
        hits, pool_stats = self._cap_rerank_pool(text, hits, n_seeds, texts)
        from alfred.embed.reranker import rerank
        hits = rerank(text, hits, texts, top_n=opts.top_k)
        t["rerank"] = time.perf_counter() - t0

        # ── Step 7: Ebbinghaus late-stage reranking (optional) ────────────────
        # Applied AFTER FlashRank so recency signal only adjusts final ordering
        # among semantically relevant results, not the retrieval pool itself.
        if opts.use_ebbinghaus:
            t0 = time.perf_counter()
            state_store = self._get_state()
            from alfred.query.memory import adjust_scores
            with self._state_lock:
                adjust_scores(hits, state_store.state)
            hits.sort(key=rank_key, reverse=True)
            t["ebbinghaus"] = time.perf_counter() - t0

        # ── Step 8: Context assembly ──────────────────────────────────────────
        t0 = time.perf_counter()
        # Prepend wiki hit context if present
        context, sources = assemble(hits, self.cfg.vault_path, chunk_cache)
        if wiki_hit:
            wiki_block = f"[Wiki: {wiki_hit.rel_path}  score=0.95]\n{wiki_hit.content}"
            context = wiki_block + "\n\n---\n\n" + context if context else wiki_block
        t["assemble"] = time.perf_counter() - t0

        # ── Step 9: Synthesis (optional) ─────────────────────────────────────
        answer, backend, model = "", "", ""
        if opts.include_synthesis and context:
            t0 = time.perf_counter()
            from alfred.query.synth import synthesize
            try:
                answer, backend, model = synthesize(
                    query=text,
                    context=context,
                    ollama_base_url=self.cfg.ollama_base_url,
                    ollama_model=self.cfg.ollama_llm_model,
                    llm=self.cfg.llm,
                )
            except _synthesis_unavailable_type() as e:
                t["synth"] = time.perf_counter() - t0
                partial = QueryResult(
                    query=text, wiki_hit=wiki_hit, hits=hits, sources=sources,
                    context=context, elapsed=t, rerank_pool=pool_stats,
                )
                raise SynthesisUnavailable(str(e), partial) from e
            t["synth"] = time.perf_counter() - t0

        # Record memory access, then persist it with a bounded save.
        if opts.use_ebbinghaus and hits:
            self._record_access_and_save(hits)

        result = QueryResult(
            query=text,
            wiki_hit=wiki_hit,
            hits=hits,
            sources=sources,
            context=context,
            answer=answer,
            synthesis_backend=backend,
            synthesis_model=model,
            elapsed=t,
            rerank_pool=pool_stats,
        )
        self._log_query(result)
        return result

    def _keyword_terms(self, text: str) -> list[str]:
        """Rare tokens that open the keyword gate, or [] for the dense-only path.

        Empty unless keyword search is enabled, the query has a rare token, and
        the store has a keyword index. Any failure here degrades to dense-only.
        """
        if not self.cfg.keyword_search_enabled:
            return []
        from alfred.query.keyword import rare_tokens
        terms = rare_tokens(text)
        if not terms:
            return []
        try:
            ready = getattr(self._get_milvus(), "keyword_ready", None)
            if ready is None or not ready():
                return []
        except Exception as e:
            # A store that fails to open fails Step 4 with its own stage error.
            record_failure("query.keyword_gate_failed", error=e)
            return []
        return terms

    def _fuse_keyword(self, terms: list[str], dense: list[SearchHit], opts: QueryOptions) -> list[SearchHit]:
        """Run the full-text pass on *terms* and RRF-fuse it with *dense*.

        A failed keyword pass is counted and logged, then the dense hits are
        returned cut to top_k, so keyword search can never take a query down.
        """
        from alfred.query.keyword import fts_query, fuse_by_note
        type_filter = {} if opts.record_types is None else {"record_types": opts.record_types}
        try:
            kw = self._get_milvus().keyword_search(
                fts_query(terms),
                top_k=max(opts.top_k, self.cfg.keyword_fusion_pool),
                include_inbox=opts.include_inbox,
                **type_filter,
            )
        except Exception as e:
            record_failure("query.keyword_search_failed", error=e)
            return dense[:opts.top_k]
        if not kw:
            # Nothing matched: keep the dense-only result exactly as it was.
            return dense[:opts.top_k]
        fused = fuse_by_note(dense, kw, top_k=opts.top_k, k=self.cfg.keyword_rrf_k)
        log.debug(
            "query.keyword_fused",
            terms=len(terms), dense=len(dense), keyword=len(kw), fused=len(fused),
        )
        return fused

    def _cap_rerank_pool(
        self, text: str, hits: list[SearchHit], n_seeds: int, texts: dict[str, str],
    ) -> tuple[list[SearchHit], dict[str, int]]:
        """Apply ``cfg.rerank_pool`` to the candidates before the cross-encoder.

        Rerank cost is linear in passages, and two-hop graph expansion can hand
        it hundreds to thousands of them. Seeds are always kept and graph hits
        compete for the rest by lexical match to the query, then activation
        (see select_rerank_pool). Anything
        dropped is counted, in passages and chars, in the returned stats and
        logged, so a capped pool is never a silent truncation.
        """
        from alfred.embed.reranker import select_rerank_pool

        cap = self.cfg.rerank_pool  # read once: the logged cap is the applied cap
        pool = select_rerank_pool(hits, n_seeds, cap, query=text, texts=texts)
        kept_chars = sum(len(texts.get(h.chunk_id, "")) for h in pool.kept)
        dropped_chars = sum(len(texts.get(h.chunk_id, "")) for h in pool.dropped)
        stats = {
            "cap": int(cap or 0),
            "in": len(hits),
            "seeds": min(n_seeds, len(hits)),
            "kept": len(pool.kept),
            "kept_chars": kept_chars,
            "dropped": len(pool.dropped),
            "dropped_chars": dropped_chars,
        }
        if pool.capped:
            log.info("query.rerank_pool_capped", query_len=len(text), **stats)
        return pool.kept, stats

    def _record_access_and_save(self, hits: list[SearchHit]) -> None:
        """record_access + save, serialized per engine and bounded in time.

        Concurrent unlocked sync saves of one StateStore interleave their
        snapshot/fold steps (StateStore.save has no in-process lock), so they
        are serialized here. A save that misses its deadline leaves state.json
        untouched; the hits are still returned and the miss is counted.
        """
        from alfred.query.memory import record_access
        from alfred.store.state import StateSaveTimeout

        state_store = self._get_state()
        with self._state_lock:
            record_access(hits, state_store.state)
            try:
                state_store.save(timeout=QUERY_SAVE_TIMEOUT_S)
            except StateSaveTimeout as e:
                record_failure("query.state_save_timeout", error=e)

    def _log_query(self, result: QueryResult) -> None:
        try:
            log_path = self.cfg.data_dir / "query_log.jsonl"
            entry = {
                "query_id": result.query_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "query": result.query,
                "top_paths": [h.rel_path for h in result.hits[:5]],
                "synthesis_used": bool(result.answer),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            # Query telemetry is best-effort, but silently losing it makes the
            # query log read as "nobody queried" rather than "couldn't write".
            record_failure("query.telemetry_write_failed", error=e)

    def _query_bm25_only(self, text: str, opts: QueryOptions) -> QueryResult:
        """Lightweight query path: BM25 corpus search only, no Milvus or Ollama.

        Requires the BM25 index to have been built with BM25Store.fit_and_store()
        so the corpus matrix is stored alongside the vectorizer.
        Returns results ranked by BM25 score then reranked by FlashRank.
        """
        t = {}

        t0 = time.perf_counter()
        wiki_hit = self._wiki.lookup(text)
        t["wiki"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        bm25 = self._get_bm25()
        if not bm25.has_corpus:
            raise RuntimeError(
                "BM25-only mode requires corpus storage. "
                "Rebuild the index at cfg.bm25_path with BM25Store.fit_and_store() — "
                "not fit() — so the corpus matrix is saved (see src/alfred/store/bm25.py)."
            )
        raw_hits = bm25.search(text, top_k=opts.top_k * 3)
        t["bm25"] = time.perf_counter() - t0

        hits: list[SearchHit] = []
        seen_paths: set[str] = set()
        for chunk_id, score in raw_hits:
            rel_path = chunk_id.rsplit("::", 1)[0]
            if not opts.include_inbox and rel_path.startswith("inbox/"):
                continue
            if rel_path in seen_paths:
                continue
            seen_paths.add(rel_path)
            hits.append(SearchHit(
                chunk_id=chunk_id,
                rel_path=rel_path,
                score=score,
                record_type="",
                name=Path(rel_path).stem,
            ))

        # FlashRank reranking
        t0 = time.perf_counter()
        from alfred.query.context import _chunk_text
        from alfred.embed.reranker import rerank
        # Shared with assemble() below so each source file is parsed at most
        # once for this query, not once per hit plus once per assemble.
        chunk_cache: dict = {}
        texts = {h.chunk_id: (_chunk_text(self.cfg.vault_path, h.chunk_id, chunk_cache) or "") for h in hits}
        hits = rerank(text, hits, texts, top_n=opts.top_k)
        t["rerank"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        context, sources = assemble(hits, self.cfg.vault_path, chunk_cache)
        if wiki_hit:
            wiki_block = f"[Wiki: {wiki_hit.rel_path}  score=0.95]\n{wiki_hit.content}"
            context = wiki_block + "\n\n---\n\n" + context if context else wiki_block
        t["assemble"] = time.perf_counter() - t0

        answer, backend, model = "", "", ""
        if opts.include_synthesis and context:
            t0 = time.perf_counter()
            from alfred.query.synth import synthesize
            answer, backend, model = synthesize(
                query=text,
                context=context,
                ollama_base_url=self.cfg.ollama_base_url,
                ollama_model=self.cfg.ollama_llm_model,
                llm=self.cfg.llm,
            )
            t["synth"] = time.perf_counter() - t0

        return QueryResult(
            query=text,
            wiki_hit=wiki_hit,
            hits=hits,
            sources=sources,
            context=context,
            answer=answer,
            synthesis_backend=backend,
            synthesis_model=model,
            elapsed=t,
        )

    def _hopfield_refine(self, dense_vec: list[float], top_k: int) -> list[float]:
        """First-pass retrieval → Hopfield refinement → return refined vector."""
        try:
            import numpy as np

            hopfield = self._get_hopfield()
            store = self._get_milvus()
            limit = min(100, store.count())
            if limit == 0:
                return dense_vec

            # Retrieve top candidates with their raw embeddings.
            # LanceDBStore exposes this via its search() + query_all() API;
            # MilvusStore exposes it via the internal _client.search() call.
            if self.cfg.vector_store == "lancedb":
                from alfred.store.lancedb_store import (
                    SEARCH_NPROBES,
                    SEARCH_REFINE_FACTOR,
                    LanceDBStore,
                )
                assert isinstance(store, LanceDBStore)
                rows = (
                    store._tbl
                    .search(dense_vec, vector_column_name="vector")
                    .metric("cosine")
                    .nprobes(SEARCH_NPROBES)
                    .refine_factor(SEARCH_REFINE_FACTOR)
                    .limit(limit)
                    .select(["vector", "_distance"])
                    .to_list()
                )
                if not rows:
                    return dense_vec
                raw_embs = np.array([r["vector"] for r in rows], dtype=np.float32)
            else:
                candidates = store._client.search(
                    collection_name=self.cfg.milvus_collection,
                    data=[dense_vec],
                    anns_field="embedding",
                    limit=limit,
                    search_params={"metric_type": "COSINE", "params": {}},
                    output_fields=["embedding"],
                )
                if not candidates or not candidates[0]:
                    return dense_vec
                raw_embs = np.array([r["entity"]["embedding"] for r in candidates[0]], dtype=np.float32)

            refined = hopfield.refine(np.array(dense_vec, dtype=np.float32), raw_embs)
            return refined.tolist()
        except Exception as e:
            log.warning("engine.hopfield_skip", error=str(e))
            return dense_vec

    def _spread_activate(self, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        """Spread activation through NetworkX graph to surface associated nodes."""
        try:
            graph = self._get_graph()

            if graph.is_empty():
                return hits

            seed_paths = [h.rel_path for h in hits]
            activated = graph.spreading_activation(
                seed_paths,
                hops=self.cfg.graph_hops,
                decay=self.cfg.graph_decay,
            )

            existing = {h.rel_path for h in hits}
            for rel_path, score in activated.items():
                if rel_path not in existing:
                    hits.append(SearchHit(
                        chunk_id=f"{rel_path}::chunk_00",
                        rel_path=rel_path,
                        score=score,
                        record_type="",
                        name=rel_path,
                    ))
            return hits
        except Exception as e:
            log.warning("engine.graph_skip", error=str(e))
            return hits

    def _filter_graph_hits(self, hits: list[SearchHit], record_types: list[str]) -> list[SearchHit]:
        """Keep graph hits whose note's frontmatter type is in *record_types*.

        Graph nodes carry no type, so it is read from the vault and set on the
        hit. A node whose note is missing or unreadable has no type: dropped.
        """
        from alfred.core.vault import parse_file

        kept: list[SearchHit] = []
        for h in hits:
            try:
                h.record_type = parse_file(self.cfg.vault_path, h.rel_path).record_type
            except Exception as e:
                log.debug("engine.graph_type_unresolved", rel_path=h.rel_path, error=str(e))
                continue
            if h.record_type in record_types:
                kept.append(h)
        return kept


class _SyncEmbedder:
    """Synchronous Ollama embed wrapper for use in the query CLI."""
    def __init__(self, url: str, model: str, fallback_url: str | None = None) -> None:
        self.url = url
        self.model = model
        self.fallback_url = fallback_url

    def embed(self, text: str) -> list[float]:
        import httpx

        if self.fallback_url is None:
            return self._embed(self.url, text, timeout=30.0)
        try:
            return self._embed(self.url, text, timeout=10.0)
        except httpx.HTTPError as e:
            log.warning("query.embed_fallback", url=self.url, error=str(e) or type(e).__name__)
            return self._embed(self.fallback_url, text, timeout=30.0)

    def _embed(self, url: str, text: str, timeout: float) -> list[float]:
        import httpx

        from alfred.core import llm_meter

        with llm_meter.Call(
            kind="embed", model=self.model, endpoint=url,
            caller=llm_meter.caller(3), prompt_chars=len(text),
        ) as call:
            resp = httpx.post(url, json={"model": self.model, "prompt": text}, timeout=timeout)
            resp.raise_for_status()
            vec = resp.json()["embedding"]
            call.ok()
            return vec
