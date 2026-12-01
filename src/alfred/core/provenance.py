"""Provenance predicate — the "never re-ingest daemon output" invariant.

Daemon-generated content (distiller learn entries, consolidator syntheses,
topic pages) must never feed back into ingestion, distillation, or synthesis:
re-processing LLM output produces compounding noise, not knowledge.

This module is the single source of truth for that invariant.  It replaces
four independent implementations that previously lived in curator/distiller
(record-type check + path-prefix/`generated_by`-field checks), consolidator
(a local `daemon_prefixes` tuple), and surveyor (a raw byte-grep on the diff
scan's hot path).  A schema change (new output directory, new record type,
new marker) now needs exactly one edit here.
"""
from __future__ import annotations

# Vault directories whose contents are produced by daemons.
DAEMON_OUTPUT_PREFIXES: tuple[str, ...] = ("learn/", "topic/", "synthesis/")

# Record types produced by daemons.
DAEMON_OUTPUT_TYPES: frozenset[str] = frozenset({"learn", "topic", "synthesis"})

# `generated_by` frontmatter value stamped on LLM output by vault_ops.
LLM_MARKER = "llm"

# Raw byte signatures of the LLM marker, for the pre-parse fast check used on
# the surveyor's filesystem diff scan (avoids frontmatter parsing per file).
_RAW_MARKERS: tuple[bytes, ...] = (
    b"generated_by: llm",
    b'generated_by: "llm"',
)


# Twin/employment provenance (Ben's rule, 2026-09-24): text from work in the
# twin repo, the IT review or the employment vault stays on benderman. These
# are the paths and repo names that mark it, matched case-insensitively. The
# word "Betson" alone is deliberately absent: a note that merely mentions
# Betson is not proprietary.
TWIN_PROVENANCE_MARKERS: tuple[str, ...] = (
    "/mnt/external/employment",
    "vault-employment",
    "betson-gameroom-twin",
    "betson-it-review",
)


def has_twin_provenance(*texts: str | None) -> bool:
    """True if any text names a twin/employment path or repo.

    The distiller uses it to keep learnings from twin work out of the main
    vault's shared topic/ notes. A worktree of the twin repo in a neutral
    directory (~/.cache/fleet-worktrees/<run>/<task>) is only caught when the
    record also names the repo.
    """
    return any(
        marker in text.lower()
        for text in texts
        if text
        for marker in TWIN_PROVENANCE_MARKERS
    )


# Text that must never reach the Spark, in any vault (Ben's rule, 2026-09-24;
# the 2026-11-30 exception lets the employment *vault* use the Spark, but not
# twin data or sessions from /mnt/external/Employment). Unlike
# TWIN_PROVENANCE_MARKERS, "vault-employment" is absent: that vault may opt in.
# Matched case-insensitively against the prompt and any provenance the caller
# hands local_llm (file path, frontmatter). Fails closed: the airgap-appliance
# exception under /mnt/external/Employment is kept local too.
SPARK_DENY_MARKERS: tuple[str, ...] = (
    "/mnt/external/employment",
    "betson-gameroom-twin",
    "betson_gameroom_twin",
    "betson-it-review",
)


def must_stay_off_spark(*texts: str | None) -> bool:
    """True if any text names twin data or a /mnt/external/Employment path."""
    return any(
        marker in text.lower()
        for text in texts
        if text
        for marker in SPARK_DENY_MARKERS
    )


def is_daemon_generated(
    rel_path: str | None = None,
    *,
    record_type: str | None = None,
    generated_by: str | None = None,
) -> bool:
    """Return True if any provided signal marks the record as daemon output.

    Callers pass whichever signals they have; unsupplied signals are skipped:

    - ``rel_path``: vault-relative path — matches ``DAEMON_OUTPUT_PREFIXES``.
    - ``record_type``: frontmatter ``type`` — matches ``DAEMON_OUTPUT_TYPES``.
    - ``generated_by``: frontmatter ``generated_by`` — matches ``LLM_MARKER``.
    """
    if rel_path is not None and rel_path.startswith(DAEMON_OUTPUT_PREFIXES):
        return True
    if record_type is not None and record_type in DAEMON_OUTPUT_TYPES:
        return True
    if generated_by is not None and generated_by == LLM_MARKER:
        return True
    return False


def is_daemon_generated_raw(raw: bytes) -> bool:
    """Fast pre-parse check on raw file bytes (surveyor's diff-scan hot path).

    Greps for the ``generated_by: llm`` marker without parsing frontmatter —
    the byte-level equivalent of ``is_daemon_generated(generated_by="llm")``.
    """
    return any(marker in raw for marker in _RAW_MARKERS)
