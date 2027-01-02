"""SurveyorDaemon — watch → embed → cluster → graph → update state."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from alfred.core.failures import record_failure
from alfred.core.provenance import is_daemon_generated_raw
from alfred.embed.ollama import EmbeddingBackendUnavailable
from alfred.core.vault import VaultRecord, chunk_record, is_sync_conflict, parse_file
from alfred.daemons.base import BaseDaemon, DaemonEvent

if TYPE_CHECKING:
    from alfred.config import AlfredConfig
    from alfred.store.lancedb_store import LanceDBStore
    from alfred.store.state import StateStore

WATCH_INTERVAL = 60.0      # seconds between filesystem polls

# Files embedded between state.json persists inside one diff. Vectors commit
# per file, so this bounds how many committed-but-unrecorded files a crash can
# strand as orphans. Small enough to keep the window tight, large enough that
# a 7,000-file catch-up doesn't rewrite state.json once per file.
STATE_SAVE_EVERY = 25


def cluster_labels(vectors, min_cluster_size: int, min_samples: int):
    """HDBSCAN labels (``-1`` = noise) for one embedding per row of *vectors*.

    Clusters by cosine distance without an n x n distance matrix.  sklearn's
    HDBSCAN has no tree algorithm for ``metric="cosine"``, so it fell back to
    brute force and materialised every pairwise distance — measured on the
    live store (21,415 files, 2026-11-16) at ~8.5 GB over its input, growing
    quadratically with vault size; that is what held alfred.service at its
    MemoryHigh.  This path peaked at ~0.2 GB over its input.  On unit vectors
    ``||a - b||^2 = 2 * (1 - cos(a, b))``, so Euclidean distance orders every
    pair exactly as cosine distance does, and Euclidean gets the KD-tree +
    Prim's path: O(n * min_samples) memory, the MST built from the data matrix.

    The single-linkage hierarchy is unchanged by that monotone transform, but
    HDBSCAN's excess-of-mass selection scores clusters by ``1/distance``
    *values*, so a few borderline clusters can be selected differently than
    they would be under cosine.

    Rows that are all-zero or non-finite (cosine is undefined for them) are
    labelled noise without being clustered.  *vectors* is not modified.
    """
    import numpy as np
    from sklearn.cluster import HDBSCAN

    x = np.array(vectors, dtype=np.float32, order="C", copy=True)
    labels = np.full(len(x), -1, dtype=np.intp)
    if len(x) == 0:
        return labels
    norms = np.linalg.norm(x, axis=1)
    ok = np.isfinite(norms) & (norms > 0)
    n_ok = int(ok.sum())
    if n_ok < max(min_cluster_size, min_samples, 2):
        return labels
    x = x[ok] if n_ok != len(x) else x
    x /= norms[ok][:, None]
    labels[ok] = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        # Pin current (False) behaviour; the default flips to True in
        # sklearn 1.10 and otherwise emits a FutureWarning every cluster.
        copy=False,
    ).fit_predict(x)
    return labels


def _cluster_fingerprint(
    paths: list[str], vectors, min_cluster_size: int, min_samples: int
) -> str:
    """Digest of everything the HDBSCAN labels depend on, row order included."""
    import numpy as np

    x = np.ascontiguousarray(vectors)
    header = json.dumps([paths, x.shape, x.dtype.str, min_cluster_size, min_samples])
    h = hashlib.sha256(header.encode())
    h.update(x)  # buffer protocol: no copy of the matrix
    return h.hexdigest()


def _cluster_child(conn, vectors, min_cluster_size: int, min_samples: int) -> None:
    """Subprocess entry point: send ``("ok", labels)`` or ``("err", message)``."""
    try:
        conn.send(("ok", cluster_labels(vectors, min_cluster_size, min_samples)))
    except BaseException as e:  # report everything; the parent decides
        conn.send(("err", f"{type(e).__name__}: {e}"))
    finally:
        conn.close()


def cluster_labels_isolated(
    vectors, min_cluster_size: int, min_samples: int, timeout_s: float = 900.0,
):
    """``cluster_labels`` in a short-lived spawned subprocess, with a deadline.

    The tree path's MST step (sklearn ``mst_from_data_matrix``) holds the GIL
    for its whole O(n^2) run — measured 140 s at 21k files — so running it
    via ``asyncio.to_thread`` froze every other daemon's event loop for that
    long.  A child process keeps the GIL free (measured max loop lag 2 ms),
    and its heap goes back to the OS when it exits instead of staying in the
    daemon's glibc arenas.

    It is NOT an OOM firewall: the child shares alfred.service's cgroup, and
    the unit runs with ``OOMPolicy=stop``, so a child OOM kill still stops the
    whole service.

    Raises ``TimeoutError`` if no result arrives within *timeout_s* (the child
    is terminated first), or ``RuntimeError`` if the child fails or dies.
    ``spawn`` rather than ``fork``: the daemon is multi-threaded.  Blocking —
    call it from a worker thread.
    """
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_cluster_child,
        args=(send, vectors, min_cluster_size, min_samples),
        name="alfred-hdbscan",
        daemon=True,  # never outlive the daemon
    )
    proc.start()
    send.close()  # parent keeps only the read end, so child death reads as EOF
    try:
        # poll() also returns True on EOF (child died), so recv() decides.
        if not recv.poll(timeout_s):
            raise TimeoutError(
                f"HDBSCAN subprocess gave no result within {timeout_s:.0f}s; killed"
            )
        try:
            status, payload = recv.recv()
        except EOFError:
            proc.join(5)
            raise RuntimeError(
                f"HDBSCAN subprocess died without a result (exitcode {proc.exitcode})"
            ) from None
        if status != "ok":
            raise RuntimeError(f"HDBSCAN subprocess failed: {payload}")
        return payload
    finally:
        recv.close()
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
            if proc.is_alive():
                proc.kill()
        proc.join()


# Where the janitor moves absorbed sessions (JanitorDaemon._archive_sessions).
ARCHIVED_SESSIONS = "_archived/session/"

# A note modified this recently is not cached: a second write inside the same
# filesystem timestamp tick would leave its stat unchanged. 2 s is the coarsest
# tick in common use (FAT).
RACY_WINDOW_NS = 2_000_000_000


def _stat_signature(st: os.stat_result) -> tuple[int, ...]:
    """What must be unchanged for a note's cached hash to be reused. ctime
    catches the tools that restore mtime after writing."""
    return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino, st.st_dev)


def _iter_notes(
    vault_path: Path, ignore: set[str], archived_ok: bool
) -> Iterator[tuple[str, os.DirEntry]]:
    """Yield ``(rel_path, entry)`` for every note the surveyor looks at.

    Same entries in the same order as filtering ``vault_path.rglob("*.md")``
    on Python 3.12: hidden files and directories named ``*.md`` included,
    symlinked directories not entered, unlistable directories skipped. Unlike
    rglob it does not walk ignored directories, and builds no Path per file.
    """
    # Each stack item is one directory's subdirectories: rglob lists all
    # siblings before it descends into the first of them.
    stack = [[(str(vault_path), "", False)]] if vault_path.is_dir() else []
    while stack:
        children = []
        for path, prefix, in_ignored in stack.pop():
            try:
                it = os.scandir(path)
            except OSError:
                continue
            with it:
                entries = list(it)
            subdirs = []
            for entry in entries:
                name = entry.name
                rel = prefix + name.replace("\\", "/")
                ignored = in_ignored or name in ignore
                if (
                    name.endswith(".md")
                    and (not ignored or (archived_ok and rel.startswith(ARCHIVED_SESSIONS)))
                    and not is_sync_conflict(name)
                ):
                    yield rel, entry
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                rel += "/"
                # An ignored directory is still entered on the way to, or
                # inside, the archived sessions.
                if not ignored or (archived_ok and (
                    rel.startswith(ARCHIVED_SESSIONS) or ARCHIVED_SESSIONS.startswith(rel)
                )):
                    subdirs.append((entry.path, rel, ignored))
            children.append(subdirs)
        stack.extend(reversed(children))


class SurveyorDaemon(BaseDaemon):
    name = "surveyor"

    # (input fingerprint, labels) of the last successful HDBSCAN run.
    _last_labels: tuple[str, list[int]] | None = None

    def __init__(self, cfg, state, events, store: LanceDBStore) -> None:
        super().__init__(cfg, state, events)
        self.store = store
        self._embedder = None
        self._bm25 = None
        # rel_path -> (stat signature, md5), md5 None for daemon-generated notes.
        self._scan_cache: dict[str, tuple[tuple[int, ...], str | None]] = {}
        self._last_full_scan: float | None = None  # time.monotonic()

    def _get_embedder(self):
        if self._embedder is None:
            from alfred.embed.ollama import OllamaEmbedder
            # embed_base_url re-checks a local-only vault's loopback pin;
            # local_only also asks Ollama, before each send, that the embed
            # model runs here. Embeddings never follow llm: to the Spark.
            self._embedder = OllamaEmbedder(
                self.cfg.embed_base_url,
                self.cfg.ollama_embed_model,
                local_only=getattr(self.cfg, "local_only", False),
            )
        return self._embedder

    def _get_bm25(self):
        if self._bm25 is None:
            from alfred.store.bm25 import BM25Store
            store = BM25Store(self.cfg.bm25_path)
            store.load()
            self._bm25 = store
        return self._bm25

    async def run(self) -> None:
        self.log.info("surveyor.start")
        try:
            while not self._stop.is_set():
                await self._tick()
                await asyncio.sleep(WATCH_INTERVAL)
        finally:
            if self._embedder:
                await self._embedder.close()
            await self.save_state()
            self.log.info("surveyor.stopped")

    async def tick(self) -> None:
        """One-shot poll — called by APScheduler every WATCH_INTERVAL seconds."""
        try:
            await self._tick()
        except Exception as e:
            self.log.error("surveyor.tick_error", error=str(e))

    async def recluster(self) -> None:
        """One-shot recluster — the sole trigger for `_recluster()`, called by
        the dedicated `surveyor.recluster` APScheduler job (see runner.py)."""
        try:
            await self._recluster()
        except Exception as e:
            self.log.error("surveyor.recluster_error", error=str(e))

    async def teardown(self, save: bool = True) -> None:
        """Clean shutdown: flush embedder and (unless the caller just did a
        bounded final save itself, as the runner does) save state."""
        if self._embedder:
            await self._embedder.close()
        if save:
            await self.save_state()

    async def _tick(self) -> None:
        diff = self._compute_diff()
        if diff["new"] or diff["changed"] or diff["deleted"]:
            await self._process_diff(diff)
            await self.save_state()

    def _compute_diff(self) -> dict[str, list[str]]:
        """Scan vault for new/changed/deleted files.

        Reads and hashes only notes whose stat changed since the last scan,
        except every ``full_scan_interval_s``, when it reads them all.
        """
        ignore = set(self.cfg.ignore_dirs)
        archived_ok = getattr(self.cfg, "index_archived_sessions", False)
        current: dict[str, str] = {}

        started = time.monotonic()
        full = (
            self._last_full_scan is None
            or started - self._last_full_scan >= self.cfg.full_scan_interval_s
        )
        cached = {} if full else self._scan_cache
        # Rebuilt each scan, so notes that vanished or failed to read drop out.
        cache: dict[str, tuple[tuple[int, ...], str | None]] = {}
        racy_after = time.time_ns() - RACY_WINDOW_NS

        for rel_str, entry in _iter_notes(self.cfg.vault_path, ignore, archived_ok):
            try:
                sig = _stat_signature(entry.stat())
                hit = cached.get(rel_str)
                keep = hit is not None and hit[0] == sig
                if not keep:
                    with open(entry.path, "rb") as f:
                        raw = f.read()
                        sig_after = _stat_signature(os.fstat(f.fileno()))
                    # Skip LLM-generated files — they must not feed back into the index
                    md5 = None if is_daemon_generated_raw(raw) else hashlib.md5(raw).hexdigest()
                    hit = (sig, md5)
                    # Changed mid-read or too fresh to trust: read it again next scan.
                    keep = sig_after == sig and max(sig[0], sig[1]) < racy_after
            except OSError as e:
                # An unreadable file drops silently out of `current`, which the
                # caller reads as "this file no longer exists" — a transient
                # read error is indistinguishable from a deletion.
                record_failure("surveyor.file_read_failed", error=e, path=rel_str)
                continue
            if keep:
                cache[rel_str] = hit
            if hit[1] is not None:
                current[rel_str] = hit[1]

        self._scan_cache = cache
        if full:
            self._last_full_scan = started

        known = self.state.state.files
        new = [r for r in current if r not in known]
        changed = [r for r in current if r in known and current[r] != known[r].md5]
        deleted = [r for r in known if r not in current]
        return {"new": new, "changed": changed, "deleted": deleted, "current": current}

    async def _process_diff(self, diff: dict) -> None:
        current = diff["current"]
        bm25 = self._get_bm25()
        embedder = self._get_embedder()
        state = self.state.state
        # Vectors are committed to the store per file (upsert_many, below), but
        # state was persisted only once, after the entire diff. Any death in
        # between — OOM, SIGKILL, power loss — left committed vectors with no
        # state.files entry, and nothing can find them again: janitor's ghost
        # sweep iterates state.files, not the store, so an orphan whose
        # rel_path never reached state is invisible to every existing sweep.
        # Persisting in bounded batches makes that window STATE_SAVE_EVERY
        # files instead of the whole diff.
        since_save = 0

        # Delete removed files
        for rel_path in diff["deleted"]:
            fs = state.files.get(rel_path)
            chunk_ids = fs.chunk_ids if fs else None
            try:
                self.store.delete_file(rel_path, chunk_ids)
            except Exception as e:
                # Keep the state entry. Popping it after a FAILED delete is how
                # a transient store error becomes a permanent orphan: the
                # vectors are still in the store, but the only record of their
                # chunk_ids is gone, and janitor's ghost sweep iterates
                # state.files — so nothing can ever enumerate them again.
                # Retaining the entry means the next tick retries the delete.
                self.log.warning("surveyor.delete_failed", path=rel_path, error=str(e))
                continue
            state.files.pop(rel_path, None)
            self.log.info("surveyor.deleted", path=rel_path)

        # Embed new + changed
        from alfred.core.models import FileState
        from alfred.store.graph import build_wikilink_index
        from datetime import datetime, timezone

        # Built once per tick (not per file) from every currently-known vault
        # file, so wikilink targets resolve to the same rel_path used as the
        # node identity for their source file — see build_wikilink_index.
        link_index = build_wikilink_index(current.keys())

        for rel_path in diff["new"] + diff["changed"]:
            vault_file = self.cfg.vault_path / rel_path
            if not vault_file.exists():
                continue
            try:
                record = parse_file(self.cfg.vault_path, rel_path)
                chunks = chunk_record(record)
            except Exception as e:
                self.log.warning("surveyor.parse_failed", path=rel_path, error=str(e))
                continue

            chunk_ids: list[str] = []
            rows: list[dict] = []
            prefix = "search_document: " if getattr(self.cfg, "embed_task_prefixes", False) else ""
            # Catch-all notes stay out of the keyword index (text NULL): a note
            # this long matches almost any term. Same rule as fts-backfill.
            keyword_indexed = len(chunks) <= getattr(self.cfg, "keyword_index_max_chunks", 500)
            try:
                for chunk_id, text in chunks:
                    # Sanitize chunk_id to avoid Milvus apostrophe bug
                    safe_id = chunk_id.replace("'", "’")
                    dense = await embedder.embed(prefix + text)
                    if dense is None:
                        continue
                    sparse = bm25.encode(text) if bm25.is_fitted else {}
                    rows.append({
                        "chunk_id": safe_id,
                        "dense": dense,
                        "sparse": sparse,
                        "record_type": record.record_type,
                        "name": record.frontmatter.get("name", rel_path),
                        "chunk_index": len(chunk_ids),
                        "text": text if keyword_indexed else None,
                    })
                    chunk_ids.append(safe_id)
            except EmbeddingBackendUnavailable as e:
                # Abandon the whole tick before the delete-and-record block
                # below. Falling through would read an empty `rows` as "this
                # file has no embeddable content", delete its existing vectors
                # as stale, and write FileState(md5=current, chunk_ids=[]) —
                # after which the md5 matches and _compute_diff never revisits
                # it. That is silent, permanent removal from search.
                #
                # Returning (not continuing) leaves every file this tick has
                # not reached untouched in state, so the next tick redoes the
                # remainder. Files already committed above keep their state:
                # _tick still saves.
                self.log.warning(
                    "surveyor.embedder_unavailable",
                    error=str(e),
                    deferred_from=rel_path,
                    indexed_before_stop=len(state.files),
                )
                return
            # One batched commit per file instead of one per chunk — collapses
            # ~N manifest writes into a single Lance commit, shrinking the
            # interrupted-write corruption window that crash-looped the daemon.
            if rows:
                try:
                    self.store.upsert_many(rows)
                except Exception as e:
                    self.log.warning(
                        "surveyor.upsert_failed",
                        path=rel_path, count=len(rows), error=str(e),
                    )
                    # Leave state.files[rel_path] (and its chunk_ids) untouched
                    # so the old md5 is preserved and the file is retried next
                    # tick.  Deleting the old chunks is deferred until *after*
                    # a successful upsert (below) specifically so this failure
                    # path never leaves state pointing at chunk_ids that have
                    # already been removed from the vector store — recording
                    # md5=current here, or deleting the old chunks up front,
                    # would silently drop the file from search while state
                    # still reports it as indexed.
                    continue
            # (rows empty → file has no embeddable content; fall through and
            # record state so we don't retry an empty file forever.)

            # Only remove chunks from the *previous* version of this file once
            # the new ones are confirmed written (or confirmed unnecessary,
            # for the empty-rows case above) — never before, so a failed
            # upsert can't leave state referencing chunk_ids that no longer
            # exist in the store. chunk_ids are deterministic per index
            # (rel_path::chunk_NN), so any id shared with the just-written
            # `chunk_ids` was already refreshed by upsert_many's merge_insert
            # — only the leftover ids (e.g. the file got shorter) are stale
            # and need an explicit delete.
            if rel_path in diff["changed"]:
                old_fs = state.files.get(rel_path)
                if old_fs:
                    stale_ids = [cid for cid in old_fs.chunk_ids if cid not in chunk_ids]
                    if stale_ids:
                        try:
                            self.store.delete_file(rel_path, stale_ids)
                        except Exception as e:
                            self.log.warning(
                                "surveyor.delete_failed", path=rel_path, error=str(e),
                            )

            now = datetime.now(timezone.utc).isoformat()
            state.files[rel_path] = FileState(
                md5=current[rel_path],
                last_embedded=now,
                chunk_ids=chunk_ids,
                semantic_cluster_id=state.files.get(rel_path, FileState(md5="")).semantic_cluster_id,
            )
            # Update graph edges
            try:
                from alfred.store.graph import GraphStore
                graph = GraphStore(self.cfg.graph_path)
                with graph.transaction():
                    graph.load()
                    graph.add_edges_from_wikilinks(rel_path, record.wikilinks, link_index=link_index)
                    graph.save()
            except Exception as e:
                # The file stays indexed but its wikilinks never reach the
                # graph, so related-note lookups quietly degrade with nothing
                # anywhere indicating why.
                record_failure("surveyor.graph_update_failed", error=e, path=rel_path)

            self.log.info("surveyor.embedded", path=rel_path, chunks=len(chunk_ids))

            # Bound the vectors-committed-but-state-unsaved window. Ordering
            # matters: this runs AFTER state.files[rel_path] is assigned, so a
            # save here always covers every file whose vectors are already in
            # the store.
            since_save += 1
            if since_save >= STATE_SAVE_EVERY:
                await self.save_state()
                since_save = 0

        if since_save:
            await self.save_state()

        self.emit("files_embedded", paths=diff["new"] + diff["changed"])

    async def _recluster(self) -> None:
        """HDBSCAN clustering over current embeddings.

        The vector load runs in a worker thread and HDBSCAN in a spawned
        subprocess (see ``cluster_labels_isolated``) so the event loop stays
        responsive for other daemons.
        """
        try:
            import numpy  # noqa: F401
            from sklearn.cluster import HDBSCAN  # noqa: F401
        except ImportError as e:
            self.log.warning("surveyor.cluster_skip", reason=str(e))
            return

        min_cluster_size = self.cfg.hdbscan_min_cluster_size
        min_samples = self.cfg.hdbscan_min_samples
        timeout_s = self.cfg.recluster_timeout_s
        store = self.store

        def _compute() -> tuple[dict[int, list[str]], list[tuple[str, int]]] | None:
            paths, vectors = store.file_vectors()
            # Archived sessions are searchable but already summarized; in a
            # cluster they would trigger new summaries of old material.
            keep = [i for i, p in enumerate(paths) if not p.startswith(ARCHIVED_SESSIONS)]
            if len(keep) != len(paths):
                paths, vectors = [paths[i] for i in keep], vectors[keep]
            if len(paths) < min_cluster_size:
                return None

            fingerprint = _cluster_fingerprint(
                paths, vectors, min_cluster_size, min_samples
            )
            if self._last_labels is not None and self._last_labels[0] == fingerprint:
                labels = self._last_labels[1]
            else:
                labels = [int(c) for c in cluster_labels_isolated(
                    vectors, min_cluster_size, min_samples, timeout_s=timeout_s
                )]
                self._last_labels = (fingerprint, labels)

            cluster_members: dict[int, list[str]] = {}
            path_labels: list[tuple[str, int]] = []
            for path, cid in zip(paths, labels):
                cid_int = int(cid)
                path_labels.append((path, cid_int))
                if cid_int != -1:
                    cluster_members.setdefault(cid_int, []).append(path)

            return cluster_members, path_labels

        try:
            result = await asyncio.to_thread(_compute)
            if result is None:
                return
            cluster_members, path_labels = result
        except Exception as e:
            self.log.error("surveyor.cluster_failed", error=str(e))
            return

        state = self.state.state
        from alfred.core.models import ClusterState

        for path, cid_int in path_labels:
            if path in state.files:
                state.files[path].semantic_cluster_id = cid_int

        for cid, members in cluster_members.items():
            key = f"semantic_{cid}"
            existing = state.clusters.get(key)
            if existing is None:
                state.clusters[key] = ClusterState(
                    cluster_id=cid,
                    cluster_type="semantic",
                    member_files=members,
                )
            else:
                # In place: the label/synthesis bookkeeping rides along, and a
                # consolidator pass holding this object keeps writing to the
                # one that gets saved.
                existing.cluster_id = cid
                existing.cluster_type = "semantic"
                existing.member_files = members

        # Drop semantic clusters this pass no longer produced. Left in place
        # they keep stale members forever: labeled once, synthesized into
        # overlapping pages, and taking synthesis batch slots by graph degree.
        # A consolidator pass holding one finds its members by fingerprint
        # under the new key, or skips it (_live_cluster).
        live_keys = {f"semantic_{cid}" for cid in cluster_members}
        stale = [k for k in state.clusters
                 if k.startswith("semantic_") and k not in live_keys]
        # An empty or all-noise result (embedder hiccup, degenerate vectors)
        # would otherwise delete every cluster with its labels and synthesis
        # pointers. Measure a mass drop only against clusters that already
        # carry labeled_members: the first pass after the label-churn migration
        # legitimately drops hundreds of never-labeled, overlapping clusters.
        labeled_stale = [k for k in stale if state.clusters[k].labeled_members]
        labeled_total = sum(
            1 for k, c in state.clusters.items()
            if k.startswith("semantic_") and c.labeled_members
        )
        if not cluster_members:
            if stale:
                self.log.warning("surveyor.clusters_drop_skipped",
                                 reason="empty_clustering", existing=len(stale))
            stale = []
        elif labeled_total and len(labeled_stale) > labeled_total * 0.5:
            self.log.warning("surveyor.clusters_drop_skipped",
                             reason="mass_drop", dropping=len(labeled_stale),
                             labeled=labeled_total)
            stale = []
        for k in stale:
            del state.clusters[k]
        if stale:
            self.log.info("surveyor.clusters_dropped", count=len(stale))

        try:
            from alfred.store.graph import GraphStore
            graph = GraphStore(self.cfg.graph_path)
            with graph.transaction():
                graph.load()
                cleared = graph.clear_cluster_edges()
                self.log.debug("surveyor.cluster_edges_cleared", count=cleared)
                for members in cluster_members.values():
                    graph.add_cluster_edges(members)
                graph.save()
        except Exception as e:
            self.log.warning("surveyor.graph_update_failed", error=str(e))

        self.emit("clusters_updated", cluster_count=len(cluster_members))
        self.log.info("surveyor.clustered", clusters=len(cluster_members), files=len(path_labels))
