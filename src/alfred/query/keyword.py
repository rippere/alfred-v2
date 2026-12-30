"""Gated keyword retrieval: rare-token detection and note-level RRF fusion.

Dense retrieval misses exact strings: file names, identifiers, env vars, error
text. A full-text pass finds them, but on vague conversational questions it
matches common words and drags in noise. So the keyword pass is *gated*: it
runs only when the query contains a token dense search is known to miss, and
its query is built from those tokens alone, never from the whole question.

Plain capitalised words (people, places, product names) do not open the gate:
dense search already finds distinctive names.

Everything here is pure (no store, no I/O) so the gate and the fusion are
testable on their own.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from alfred.store.types import SearchHit

# Quoted spans: "...", '...', `...`. Apostrophes inside words ("don't") are
# not quotes: the opening quote must not follow a word character.
_QUOTED_RE = re.compile(r"""(?<!\w)(["'`])([^"'`\n]{2,80}?)\1(?!\w)""")

# Candidate tokens: runs of word chars joined by . _ / - , optionally with a
# leading "--" (CLI flag) or "." (dotfile), or a trailing "()" (call syntax).
_TOKEN_RE = re.compile(r"(?:--|\.)?\w+(?:[._/\-]\w+)*(?:\(\))?")

# "1st", "24h", "3d", "10x", "500ms", "16gb": units and ordinals, not identifiers.
_UNIT_RE = re.compile(
    r"\d+(?:st|nd|rd|th|s|m|h|d|w|y|k|x|am|pm|ms|kb|mb|gb|tb|px|hz|fps)",
    re.IGNORECASE,
)
# A file name: stem + extension of 1-5 alphanumerics with at least one letter.
_FILE_RE = re.compile(r"[\w\-]{2,}\.(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{1,5}")
# Pure-letter ALL_CAPS words of 6+ letters (ENOENT, EACCES). Shorter ones are
# acronyms (MIT, NSF, LLC, HTTP): names, which dense search already handles.
_ALL_CAPS_RE = re.compile(r"[A-Z]{6,}")
# A class-like name ending in Error/Exception/Warning; bare "Error" is prose.
_ERROR_RE = re.compile(r"\w+(?:Error|Exception|Warning)")
# English stopwords the FTS tokenizer drops; a quoted span made only of these
# would reach lance as an empty query.
_STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)
_HAS_LETTER = re.compile(r"[A-Za-z]")
_HAS_DIGIT = re.compile(r"\d")
# Characters the FTS tokenizer would split on anyway; replacing them keeps
# the query string free of anything a query parser could read as syntax.
_FTS_UNSAFE = re.compile(r"[^\w./\-]+")


def _is_rare(tok: str) -> bool:
    bare = tok.removesuffix("()")
    if tok.endswith("()") and len(bare) >= 2:
        return True                                   # call syntax: foo()
    if bare.startswith("--") and len(bare) > 3:
        return True                                   # CLI flag: --dry-run
    if bare.startswith(".") and len(bare) > 2 and "." not in bare[1:]:
        return True                                   # dotfile: .env, .bashrc
    bare = bare.lstrip(".-")
    if len(bare) < 3:
        return False
    if "_" in bare.strip("_"):
        return True                                   # snake_case / ENV_VAR
    if _FILE_RE.fullmatch(bare):
        stem = bare.rsplit(".", 1)[0]
        # "e.g", "i.e", "a.m": single-letter stems are abbreviations
        return len(stem.replace("-", "")) >= 2
    if "/" in bare:
        parts = [p for p in bare.split("/") if p]
        # src/alfred/query, docs/x.md; not prose pairs like "and/or",
        # "deal/contact".
        return len(parts) >= 3 or (len(parts) == 2 and bool(_FILE_RE.fullmatch(parts[-1])))
    if "." in bare:
        parts = bare.split(".")
        # dotted names: alfred.query.engine, v0.5.2
        return len(parts) >= 3 or bool(_HAS_DIGIT.search(bare) and _HAS_LETTER.search(bare))
    if "-" in bare:
        parts = bare.split("-")
        if _HAS_DIGIT.search(bare) and _HAS_LETTER.search(bare):
            return True                               # rtx-4090, covid-19
        # gpu-fabric-sim; not "follow-up", "end-to-end", "build-in-public"
        return len(parts) >= 3 and all(len(p) >= 3 for p in parts)
    if _ALL_CAPS_RE.fullmatch(bare):
        return True                                   # ENOENT, EACCES
    if _ERROR_RE.fullmatch(bare) and bare[0].isupper():
        return True                                   # ModuleNotFoundError
    if _HAS_DIGIT.search(bare) and _HAS_LETTER.search(bare):
        return not _UNIT_RE.fullmatch(bare)           # esp32, rtx4090, bm25
    return False


def rare_tokens(text: str) -> list[str]:
    """Return the query's rare tokens, in order, deduplicated.

    Rare = a token shape dense retrieval is known to miss: quoted strings,
    identifiers with ``_ . / -`` between word characters, file names, env-var
    shapes, ALL_CAPS words of 6+ letters, error class names, CLI flags, call
    syntax, and mixed letter-digit tokens. Short acronyms and capitalised
    names do not count. An empty list means "no keyword pass".
    """
    if not text:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            out.append(tok)

    for m in _QUOTED_RE.finditer(text):
        inner = m.group(2).strip()
        # A span of only stopwords ("to be or not") is empty to the FTS
        # tokenizer, and lance raises on it once unindexed rows exist.
        if inner and any(w.lower() not in _STOPWORDS for w in re.findall(r"\w+", inner)):
            _add(inner)
    rest = _QUOTED_RE.sub(" ", text)
    for m in _TOKEN_RE.finditer(rest):
        tok = m.group(0).rstrip(".-/")
        if _is_rare(tok):
            _add(tok)
    return out


def fts_query(tokens: Sequence[str]) -> str:
    """Build the full-text query string from rare tokens only."""
    parts = (_FTS_UNSAFE.sub(" ", t).strip() for t in tokens)
    return " ".join(p for p in parts if p)


def fuse_by_note(
    dense: Sequence[SearchHit],
    keyword: Sequence[SearchHit],
    top_k: int,
    k: int = 60,
) -> list[SearchHit]:
    """Reciprocal-rank fusion of two ranked hit lists, at the NOTE level.

    Each list is first collapsed to one entry per note (``rel_path``), keeping
    the note's best-ranked chunk, so one long note cannot take several slots.
    A note scores ``sum(1 / (k + rank))`` over the lists it appears in (rank
    from 1). The returned hit for a note is its chunk from the list where the
    note ranked best (dense wins ties), so a dense hit keeps its cosine score.
    Keyword-only notes get the lowest dense score in the output, which keeps
    them on the same scale as the vector seeds for the later stages.
    """
    if top_k <= 0:
        return []

    def _collapse(hits: Sequence[SearchHit]) -> dict[str, tuple[int, SearchHit]]:
        best: dict[str, tuple[int, SearchHit]] = {}
        rank = 0
        for h in hits:
            if h.rel_path in best:
                continue
            rank += 1
            best[h.rel_path] = (rank, h)
        return best

    d = _collapse(dense)
    kw = _collapse(keyword)
    scored: list[tuple[float, int, str]] = []
    for order, path in enumerate(list(d) + [p for p in kw if p not in d]):
        s = 0.0
        if path in d:
            s += 1.0 / (k + d[path][0])
        if path in kw:
            s += 1.0 / (k + kw[path][0])
        scored.append((s, order, path))
    # Highest fused score first; first-seen order (dense first) breaks ties.
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = scored[:top_k]

    dense_scores = [d[p][1].score for _, _, p in chosen if p in d]
    floor = min(dense_scores) if dense_scores else 0.0
    out: list[SearchHit] = []
    for _, _, path in chosen:
        if path in d and (path not in kw or d[path][0] <= kw[path][0]):
            out.append(d[path][1])
        elif path in d:
            # Keyword ranked this note higher: use its chunk, keep dense score.
            out.append(replace(kw[path][1], score=d[path][1].score))
        else:
            out.append(replace(kw[path][1], score=floor))
    return out
