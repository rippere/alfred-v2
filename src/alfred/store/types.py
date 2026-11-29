"""Backend-neutral store types shared across stores, query, and daemons."""
from __future__ import annotations

import sys
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass
class SearchHit:
    chunk_id: str
    rel_path: str
    score: float
    record_type: str = ""
    name: str = ""
    # None = never scored by the cross-encoder (no text, graph-activated, or
    # rerank skipped). A real score can be 0.0, so 0.0 must not double as
    # "unscored": display code falls back to ``score`` only on None.
    rerank_score: float | None = None
    # Ebbinghaus recency nudge in [0.5, 1.5] applied to this hit (1.0 = none).
    # ``score`` already has it folded in; ``rank_key`` applies it to
    # ``rerank_score`` too, so recency adjusts the cross-encoder's order.
    memory_modifier: float = 1.0


def rank_key(hit: SearchHit) -> tuple[int, float]:
    """Final-ordering key for query results (sort descending).

    Hits the cross-encoder scored come first, ordered by that score times the
    recency nudge. Unscored hits (no text, or rerank skipped) follow, ordered
    by their pre-rerank ``score``. The two groups never share a scale: graph
    activation runs 30-1600 and cosine similarity tops out at 1, so ordering
    by pre-rerank ``score`` put every graph hit above every vector hit
    whatever the cross-encoder said. When nothing was reranked every key is
    ``(0, score)``, which is the old ordering.
    """
    if hit.rerank_score is not None:
        return (1, hit.rerank_score * hit.memory_modifier)
    return (0, hit.score)


def display_score(hit: SearchHit) -> float:
    """The score to show a reader: the cross-encoder's when it ran."""
    return hit.rerank_score if hit.rerank_score is not None else hit.score


def representative_chunks(
    rows: Iterable[tuple[str, int | None]],
) -> dict[str, tuple[int, str]]:
    """Pick one chunk per file from ``(chunk_id, chunk_index)`` pairs.

    Chunk ids are ``<rel_path>::<suffix>``.  The representative is the row with
    the lowest ``chunk_index`` (normally chunk 0, the file's opening — title,
    frontmatter summary, first section); a null index sorts last, and ties keep
    the first row seen.  Returns ``{rel_path: (chunk_index, chunk_id)}``.
    """
    best: dict[str, tuple[int, str]] = {}
    for chunk_id, idx in rows:
        rel_path = chunk_id.rsplit("::", 1)[0]
        key = idx if idx is not None else sys.maxsize
        cur = best.get(rel_path)
        if cur is None or key < cur[0]:
            best[rel_path] = (key, chunk_id)
    return best
