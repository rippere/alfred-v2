"""One-off (idempotent) backfill of the keyword-text column + FTS index.

Tables created before the ``text`` column existed hold only vectors and
metadata. This re-chunks each note from the vault exactly as the surveyor does
and writes the chunk text into ``text``:

* column absent  -> added in place with a Lance merge (join on ``id``). That
  writes new column files only: existing vectors and the IVF_PQ index are not
  rewritten.
* column present -> only rows whose text is NULL are filled (``refill=True``
  recomputes every row, e.g. after changing ``keyword_index_max_chunks``).

Then the FTS index is created, or folded forward if it already exists.

Notes with more chunks than ``max_chunks`` get NULL text (left out of the
keyword index), as do rows whose chunk id no longer matches the note's current
chunking (the surveyor re-embeds those on the next md5 change anyway).

Rollback: :func:`drop_keyword_index` drops the index and the column; dense
retrieval never reads either.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import structlog

from alfred.core.failures import record_failure
from alfred.core.vault import chunk_record, parse_file
from alfred.store.lancedb_store import TEXT_COLUMN, TEXT_INDEX

log = structlog.get_logger()

# Rows per merge_insert commit on the fill path (column already present).
FILL_BATCH = 5000


@dataclass
class BackfillReport:
    rows: int = 0                 # rows in the table
    notes: int = 0                # distinct notes (rel_paths)
    had_column: bool = False
    had_index: bool = False
    to_write: int = 0             # rows whose text this run sets (or would set)
    with_text: int = 0            # of those, rows that get non-NULL text
    excluded_notes: int = 0       # notes over max_chunks (NULL text)
    excluded_rows: int = 0
    unmatched_rows: int = 0       # chunk id not in the note's current chunking
    unreadable_notes: int = 0     # note missing or failed to parse
    applied: bool = False
    index_action: str = ""        # "created" | "optimized" | ""
    sample_unreadable: list[str] = field(default_factory=list)


def _note_texts(vault_path: Path, rel_path: str) -> list[tuple[str, str]] | None:
    """(sanitised chunk_id, text) pairs for a note, as the surveyor builds them."""
    if not (vault_path / rel_path).exists():
        return None
    try:
        record = parse_file(vault_path, rel_path)
        # Same apostrophe sanitisation as Surveyor._process_diff.
        return [(cid.replace("'", "’"), text) for cid, text in chunk_record(record)]
    except Exception as e:
        record_failure("fts_backfill.parse_failed", error=e)
        return None


def _scan(tbl, has_column: bool) -> tuple[list[str], set[str]]:
    """All row ids, and the ids whose text is already set (if the column exists)."""
    cols = ["id", TEXT_COLUMN] if has_column else ["id"]
    arrow = tbl.search().select(cols).limit(None).to_arrow()
    ids = arrow.column("id").to_pylist()
    filled: set[str] = set()
    if has_column:
        for cid, text in zip(ids, arrow.column(TEXT_COLUMN).to_pylist()):
            if text is not None:
                filled.add(cid)
    return ids, filled


def backfill(
    store,
    vault_path: Path,
    max_chunks: int,
    apply: bool = False,
    refill: bool = False,
) -> BackfillReport:
    """Plan (``apply=False``) or run the backfill on ``store``'s open table."""
    import pyarrow as pa

    tbl = store._tbl
    rep = BackfillReport()
    rep.had_column = store._has_text_column()
    rep.had_index = store.keyword_ready()

    ids, filled = _scan(tbl, rep.had_column)
    rep.rows = len(ids)
    by_note: dict[str, list[str]] = defaultdict(list)
    for cid in ids:
        by_note[cid.rsplit("::", 1)[0]].append(cid)
    rep.notes = len(by_note)

    out_ids: list[str] = []
    out_text: list[str | None] = []
    for rel_path, note_ids in by_note.items():
        targets = note_ids if (refill or not rep.had_column) else [c for c in note_ids if c not in filled]
        if not targets:
            continue
        chunks = _note_texts(vault_path, rel_path)
        if chunks is None:
            rep.unreadable_notes += 1
            if len(rep.sample_unreadable) < 5:
                rep.sample_unreadable.append(rel_path)
            texts: dict[str, str] = {}
            excluded = False
        else:
            excluded = len(chunks) > max_chunks
            texts = {} if excluded else dict(chunks)
            if excluded:
                rep.excluded_notes += 1
        for cid in targets:
            text = texts.get(cid)
            if excluded:
                rep.excluded_rows += 1
            elif chunks is not None and text is None:
                rep.unmatched_rows += 1
            if text is None and rep.had_column and not refill:
                continue  # already NULL; writing NULL again is a no-op
            out_ids.append(cid)
            out_text.append(text)
    rep.to_write = len(out_ids)
    rep.with_text = sum(1 for t in out_text if t is not None)

    if not apply:
        return rep

    if not rep.had_column:
        # Join-add the column: rows absent from the right side (written since
        # the scan) get NULL and are filled by the next run.
        tbl.merge(
            pa.table({"id": out_ids, TEXT_COLUMN: pa.array(out_text, type=pa.string())}),
            left_on="id",
        )
    else:
        for i in range(0, len(out_ids), FILL_BATCH):
            batch = pa.table({
                "id": out_ids[i:i + FILL_BATCH],
                TEXT_COLUMN: pa.array(out_text[i:i + FILL_BATCH], type=pa.string()),
            })
            tbl.merge_insert("id").when_matched_update_all().execute(batch)

    if store.keyword_ready():
        tbl.to_lance().optimize.optimize_indices(index_names=[TEXT_INDEX])
        rep.index_action = "optimized"
    else:
        tbl.create_fts_index(TEXT_COLUMN, replace=True)
        rep.index_action = "created"
    tbl.checkout_latest()
    rep.applied = True
    log.info(
        "fts_backfill.applied",
        rows=rep.rows, written=rep.to_write, with_text=rep.with_text,
        excluded_notes=rep.excluded_notes, index=rep.index_action,
    )
    return rep


def drop_keyword_index(store) -> bool:
    """Remove the FTS index and the text column. Returns False if neither existed."""
    tbl = store._tbl
    changed = False
    for idx in tbl.list_indices():
        if TEXT_COLUMN in getattr(idx, "columns", []):
            tbl.drop_index(idx.name)
            changed = True
    if store._has_text_column():
        tbl.drop_columns([TEXT_COLUMN])
        changed = True
    return changed
