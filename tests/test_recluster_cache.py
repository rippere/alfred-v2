"""_recluster() must not re-run HDBSCAN when its input is unchanged, and must
still do the rest of the pass (per-file ids, clusters, graph edges)."""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

import alfred.daemons.surveyor as surveyor_mod
from alfred.config import AlfredConfig
from alfred.core.models import FileState
from alfred.store.state import StateStore


class _Store:
    def __init__(self) -> None:
        self.vecs = {f"{n}.md": [float(i + 1), 1.0] for i, n in enumerate("abcd")}

    def file_vectors(self):
        paths = sorted(self.vecs)
        return paths, np.array([self.vecs[p] for p in paths], dtype=np.float32)


@pytest.fixture
def env(tmp_path, monkeypatch):
    (tmp_path / "vault").mkdir()
    (tmp_path / "data").mkdir()
    cfg = AlfredConfig(vault_path=tmp_path / "vault", data_dir=tmp_path / "data")
    cfg.hdbscan_min_cluster_size = 2
    state = StateStore(tmp_path / "state.json")
    state.load()
    for n in "abcd":
        state.state.files[f"{n}.md"] = FileState(md5=n, chunk_ids=[f"{n}.md::chunk_00"])
    calls: list[int] = []

    def fake(vectors, *a, **k):
        calls.append(len(vectors))
        if fail:
            raise RuntimeError("boom")
        return np.array([i // 2 for i in range(len(vectors))])

    fail: list[int] = []
    monkeypatch.setattr(surveyor_mod, "cluster_labels_isolated", fake)
    daemon = surveyor_mod.SurveyorDaemon(cfg, state, asyncio.Queue(), store=_Store())
    return daemon, calls, fail


def _run(daemon) -> None:
    asyncio.run(daemon._recluster())


def test_unchanged_vectors_skip_hdbscan(env):
    daemon, calls, _ = env
    for _i in range(3):
        _run(daemon)
    assert calls == [4]


def test_skipped_pass_still_refreshes_state(env):
    daemon, calls, _ = env
    _run(daemon)
    files, clusters = daemon.state.state.files, daemon.state.state.clusters
    want = {k: sorted(c.member_files) for k, c in clusters.items()}
    assert want
    ids = {p: f.semantic_cluster_id for p, f in files.items()}
    files["c.md"] = FileState(md5="c2", chunk_ids=["c.md::chunk_00"])  # re-embedded, same vector
    clusters.clear()
    _run(daemon)
    assert calls == [4]
    assert {p: f.semantic_cluster_id for p, f in files.items()} == ids
    assert {k: sorted(c.member_files) for k, c in clusters.items()} == want


@pytest.mark.parametrize("change", ["edit", "add", "delete", "rename"])
def test_any_change_reruns_hdbscan(env, change):
    daemon, calls, _ = env
    _run(daemon)
    v = daemon.store.vecs
    if change == "edit":
        v["b.md"] = [2.0, 1.0001]
    elif change == "add":
        v["e.md"] = [9.0, 1.0]
    elif change == "delete":
        del v["d.md"]
    else:
        v["z.md"] = v.pop("d.md")
    _run(daemon)
    assert len(calls) == 2


def test_parameter_change_reruns_hdbscan(env):
    daemon, calls, _ = env
    _run(daemon)
    daemon.cfg.hdbscan_min_samples += 1
    _run(daemon)
    daemon.cfg.hdbscan_min_cluster_size += 1
    _run(daemon)
    assert len(calls) == 3


def test_failed_run_is_not_cached(env):
    daemon, calls, fail = env
    fail.append(1)
    _run(daemon)
    fail.clear()
    _run(daemon)
    _run(daemon)
    assert calls == [4, 4]
    assert daemon.state.state.clusters


def test_failure_after_a_change_does_not_reuse_old_labels(env):
    daemon, calls, fail = env
    _run(daemon)
    daemon.store.vecs["b.md"] = [7.0, 7.0]
    fail.append(1)
    _run(daemon)
    fail.clear()
    _run(daemon)
    assert calls == [4, 4, 4]
