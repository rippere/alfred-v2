"""FlashRank CPU cross-encoder reranker."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import structlog
from alfred.store.types import SearchHit

log = structlog.get_logger()

_ranker = None
_ranker_lock = threading.Lock()
_RERANK_BATCH = 16


def _get_ranker():
    """Return the process-wide arena-off FlashRank ranker, building it once.

    Double-checked under a lock, and the global is published only after the
    arena-off session has replaced FlashRank's default one. MCP tools rerank
    from worker threads, so publishing first (as this used to) let a second
    thread pick up the ranker while it still carried the arena-on session.
    """
    global _ranker
    if _ranker is None:
        with _ranker_lock:
            if _ranker is None:
                import onnxruntime as ort
                from flashrank import Ranker
                # ms-marco-MiniLM-L-12-v2 (~34MB) — meaningfully better than the 4MB default
                ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
                # FlashRank builds its InferenceSession with ORT defaults: a CPU memory
                # arena that grows to fit every new (batch, seq_len) shape and never
                # shrinks. With one MCP server per Claude session, that retained ~1.6 GB
                # per process and drove global OOM / desktop freezes. Arena-off keeps
                # rerank RSS flat (~200 MB) at a small latency cost.
                opts = ort.SessionOptions()
                opts.enable_cpu_mem_arena = False
                opts.enable_mem_pattern = False
                opts.intra_op_num_threads = 4
                ranker.session = ort.InferenceSession(
                    ranker.session._model_path, opts, providers=["CPUExecutionProvider"]
                )
                _ranker = ranker
    return _ranker


@dataclass
class RerankPool:
    """Which candidates go to the cross-encoder, and what the cap dropped."""

    kept: list[SearchHit]
    dropped: list[SearchHit] = field(default_factory=list)

    @property
    def capped(self) -> bool:
        return bool(self.dropped)


def select_rerank_pool(hits: list[SearchHit], n_seeds: int, pool: int | None) -> RerankPool:
    """Bound the candidates that reach the reranker to ``pool``.

    ``hits[:n_seeds]`` are the vector-search hits; everything after them was
    added by graph spreading activation. The two scores are on different
    scales (cosine similarity vs summed activation), so they are not ranked
    against each other: the seeds (at most top_k) are always kept, and the
    remaining slots go to graph hits by activation, highest first. Graph hits
    that make the cut are scored by the cross-encoder like any other and can
    take any final slot. Ties keep their original order (stable sort), so the
    selection is deterministic.

    ``pool`` of 0 or None disables the cap. A pool smaller than the seed count
    still keeps every seed: the cap only ever trims graph hits.
    """
    if not pool or pool <= 0 or len(hits) <= pool:
        return RerankPool(kept=list(hits))
    n_seeds = max(0, min(n_seeds, len(hits)))
    seeds, graph = hits[:n_seeds], hits[n_seeds:]
    room = max(0, pool - len(seeds))
    ranked = sorted(graph, key=lambda h: h.score, reverse=True)
    return RerankPool(kept=seeds + ranked[:room], dropped=ranked[room:])


def rerank(query: str, hits: list[SearchHit], texts: dict[str, str], top_n: int) -> list[SearchHit]:
    """Rerank hits using FlashRank cross-encoder. Returns top_n hits in new order.

    texts: {chunk_id: text} — must be pre-fetched by the caller.
    Hits with no text entry are passed through with their original score.
    """
    if not hits:
        return hits

    ranker = _get_ranker()
    from flashrank import RerankRequest

    passages = []
    has_text: list[int] = []
    no_text: list[SearchHit] = []

    for i, h in enumerate(hits):
        text = texts.get(h.chunk_id, "")
        if text:
            passages.append({"id": i, "text": text, "meta": {"chunk_id": h.chunk_id}})
            has_text.append(i)
        else:
            no_text.append(h)

    if not passages:
        return hits

    # Score in small batches: graph expansion can hand us hundreds of passages,
    # and a single ONNX batch padded to 512 tokens peaks at 1.5-2+ GB transient.
    # FlashRank pads each batch to its longest passage, so in arrival order one
    # long passage (about a fifth of them hit the 512-token truncation) pads
    # all 15 neighbours to 512 too. Batching by length keeps short passages
    # together. Each (query, passage) score is independent of its batch, so
    # neither the batching nor its order changes the scores.
    by_length = sorted(passages, key=lambda p: len(p["text"]))
    reranked = []
    for start in range(0, len(by_length), _RERANK_BATCH):
        batch = by_length[start:start + _RERANK_BATCH]
        reranked.extend(ranker.rerank(RerankRequest(query=query, passages=batch)))
    # Ties broken by original position, so the order never depends on batching.
    reranked.sort(key=lambda r: (-r["score"], r["id"]))

    # Build reranked list using returned scores
    idx_to_hit = {i: hits[i] for i in has_text}
    result: list[SearchHit] = []
    for r in reranked:
        original_idx = r["id"]
        hit = idx_to_hit[original_idx]
        hit.rerank_score = float(r["score"])
        result.append(hit)

    # Append no-text hits at the end (lower priority)
    result.extend(no_text)
    return result[:top_n]
