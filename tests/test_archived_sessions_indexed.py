"""Sessions the janitor archives stay searchable, without rejoining clusters."""
import asyncio
from types import SimpleNamespace as NS

import numpy as np
import pytest

import alfred.daemons.surveyor as surveyor
from alfred.config import AlfredConfig
from alfred.store.state import StateStore


def _daemon(tmp_path, flag, store=None):
    vault = tmp_path / "v"
    for rel in ("session/live.md", "_archived/session/old.md", "_archived/dedup/session/dupe.md"):
        (vault / rel).parent.mkdir(parents=True, exist_ok=True)
        (vault / rel).write_text("---\ntype: session\n---\nBody text.\n")
    (vault / "_archived/session/summary.md").write_text(
        "---\ntype: session\ngenerated_by: llm\n---\nBody text.\n")
    conf = tmp_path / "c.yaml"
    text = f"vault:\n  path: {vault}\n  ignore_dirs: [_archived]\n"
    if flag is not None:
        text += f"surveyor:\n  index_archived_sessions: {flag}\n"
    conf.write_text(text)
    state = StateStore(tmp_path / "state.json")
    state.load()
    return surveyor.SurveyorDaemon(AlfredConfig.load(conf), state, asyncio.Queue(), store or NS())


@pytest.mark.parametrize("flag,expected", [
    (None, {"session/live.md"}),
    (False, {"session/live.md"}),
    (True, {"session/live.md", "_archived/session/old.md"}),
])
def test_only_archived_sessions_are_let_through(tmp_path, flag, expected):
    assert set(_daemon(tmp_path, flag)._compute_diff()["new"]) == expected


def test_archived_sessions_are_not_clustered(tmp_path, monkeypatch):
    paths = ["_archived/session/old.md", "session/a.md", "session/b.md"]
    vectors = np.array([[9, 9], [1, 0], [0, 1]], dtype="float32")
    seen = []

    def fake_labels(v, *a, **k):
        seen.append(v.tolist())
        return [0] * len(v)

    monkeypatch.setattr(surveyor, "cluster_labels_isolated", fake_labels)
    d = _daemon(tmp_path, True, NS(file_vectors=lambda: (paths, vectors)))
    asyncio.run(d._recluster())
    assert seen == [[[1, 0], [0, 1]]]
    assert d.state.state.clusters["semantic_0"].member_files == ["session/a.md", "session/b.md"]
