"""FlashRank CPU cross-encoder reranker."""
from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field

import structlog
from alfred.store.types import SearchHit

log = structlog.get_logger()

_ranker = None
_ranker_lock = threading.Lock()
_RERANK_BATCH = 1  # see rerank(): padding changes this model's scores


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


_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by do does for from how in is it of on or the this that to what why with".split()
)
_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ions", "ion",
             "ers", "er", "ies", "ed", "es", "s", "al", "ly")


def _stem(token: str) -> str:
    """Strip one common English suffix, keeping a stem of at least 4 chars."""
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def _terms(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def lexical_scores(query: str, docs: list[str], k1: float = 1.2, b: float = 0.75) -> list[float]:
    """BM25 of ``query`` against each of ``docs``, with IDF taken over ``docs``.

    A cheap prefilter for the cross-encoder, not a retriever: it only orders
    one query's candidate pool, so the pool itself is the corpus.
    """
    q_terms = set(_terms(query))
    if not q_terms or not docs:
        return [0.0] * len(docs)
    tfs = [Counter(t for t in _terms(d)) for d in docs]
    lengths = [sum(tf.values()) for tf in tfs]
    avg_len = (sum(lengths) / len(lengths)) or 1.0
    n = len(docs)
    df = Counter(t for tf in tfs for t in q_terms if tf[t])
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in q_terms}
    scores = []
    for tf, length in zip(tfs, lengths):
        norm = k1 * (1 - b + b * length / avg_len)
        scores.append(sum(idf[t] * tf[t] * (k1 + 1) / (tf[t] + norm) for t in q_terms if tf[t]))
    return scores


def select_rerank_pool(
    hits: list[SearchHit],
    n_seeds: int,
    pool: int | None,
    query: str = "",
    texts: dict[str, str] | None = None,
) -> RerankPool:
    """Bound the candidates that reach the reranker to ``pool``.

    ``hits[:n_seeds]`` are the vector-search hits; everything after them was
    added by graph spreading activation. The seeds (at most top_k) are always
    kept. Graph hits compete for the remaining slots, ordered by a BM25 match
    of the query against their text and path (``lexical_scores``), then by
    activation, then by arrival, so the selection is deterministic. Graph
    hits with no text go last: rerank() cannot score them, so a slot spent
    on one would be a slot taken from a candidate it could score.

    Why lexical and not activation: over 16 test queries on the main vault,
    the cross-encoder's winners among graph hits sat as deep as rank ~470 of
    570 by activation, so even a pool of 300 cut by activation kept as few
    as 2 of the 8 on some queries; ordered by BM25, every winner the cross-encoder
    scored >= 0.1 survived a pool of 50. Activation and cosine are on
    different scales, which is why seeds are not ranked against graph hits.

    ``pool`` of 0 or None disables the cap. A pool smaller than the seed count
    still keeps every seed: the cap only ever trims graph hits.
    """
    if not pool or pool <= 0 or len(hits) <= pool:
        return RerankPool(kept=list(hits))
    n_seeds = max(0, min(n_seeds, len(hits)))
    seeds, graph = hits[:n_seeds], hits[n_seeds:]
    room = max(0, pool - len(seeds))
    texts = texts or {}
    docs = [f"{texts.get(h.chunk_id, '')} {h.rel_path.replace('/', ' ').replace('-', ' ')}" for h in graph]
    lex = lexical_scores(query, docs)
    order = sorted(
        range(len(graph)),
        key=lambda i: (not texts.get(graph[i].chunk_id), -lex[i], -graph[i].score, i),
    )
    return RerankPool(
        kept=seeds + [graph[i] for i in order[:room]],
        dropped=[graph[i] for i in order[room:]],
    )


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

    # Score one passage per call. FlashRank pads a batch to its longest
    # passage, and this ONNX export does not score padded inputs the same as
    # unpadded ones (measured: up to 0.13 between scoring a passage alone and
    # in a batch, and up to 0.08 on real vault pools between two batch
    # orders), so a passage's score depended on which neighbours shared its
    # batch, and any change to the candidate pool reshuffled results. Unbatched, a score
    # depends only on (query, passage). It is also faster: no compute goes
    # to pad tokens (about a fifth of vault passages hit the 512-token
    # truncation, so nearly every 16-passage batch was padded to 512), and it
    # keeps the transient ONNX allocation to one sequence.
    reranked = []
    for start in range(0, len(passages), _RERANK_BATCH):
        batch = passages[start:start + _RERANK_BATCH]
        reranked.extend(ranker.rerank(RerankRequest(query=query, passages=batch)))
    # Ties broken by position in ``hits`` (for the engine, the post-cap pool
    # order), so equal scores always come out in the same order.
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
