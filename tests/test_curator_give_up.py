import asyncio

import pytest
from structlog.testing import capture_logs

import alfred.daemons.curator as cur
from alfred.config import AlfredConfig
from alfred.core.local_llm import LocalLLMUnavailable
from alfred.store.state import StateStore


class FakeLLM:
    def __init__(self):
        self.calls = 0
        self.mode = "none"

    def __call__(self, *a, **k):
        self.calls += 1
        if self.mode == "down":
            raise LocalLLMUnavailable("ollama down")
        if self.mode == "unknown":
            return {"type": "zzqxv-notatype", "name": "x"}
        return {}


def _drive(tmp_path, monkeypatch, modes):
    vault = tmp_path / "vault"
    (vault / "inbox").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    cfg = AlfredConfig(vault_path=vault, data_dir=tmp_path / "data")
    note = vault / "inbox" / "mystery.md"
    original = b"just some words with no frontmatter\n"
    note.write_bytes(original)
    fake = FakeLLM()
    monkeypatch.setattr(cur, "complete_json", fake)
    seen = []

    async def main():
        st = StateStore(cfg.state_path, cfg)
        st.load()
        d = cur.CuratorDaemon(cfg, st, asyncio.Queue(maxsize=1000))
        for m in modes:
            fake.mode = m
            await d._process_inbox()
            seen.append((fake.calls, note.exists()))

    with capture_logs() as logs:
        asyncio.run(main())
    unc = vault / "inbox" / "unclassified"
    moved = [p for p in unc.glob("*.md") if p.read_bytes() == original] if unc.is_dir() else []
    gave_up = [e for e in logs if e.get("event") == "curator.gave_up"]
    return seen, moved, gave_up


@pytest.mark.parametrize("mode", ["none", "unknown"])
def test_gives_up_on_third_failure(tmp_path, monkeypatch, mode):
    seen, moved, gave_up = _drive(tmp_path, monkeypatch, [mode] * 6)
    assert [s[1] for s in seen] == [True, True, False, False, False, False]
    assert [s[0] for s in seen] == [1, 2, 3, 3, 3, 3]
    assert len(moved) == 1
    assert len(gave_up) == 1


def test_backend_unavailable_does_not_count(tmp_path, monkeypatch):
    seen, moved, gave_up = _drive(tmp_path, monkeypatch, ["down"] * 4 + ["none"] * 4)
    assert [s[1] for s in seen] == [True] * 6 + [False, False]
    assert [s[0] for s in seen] == [1, 2, 3, 4, 5, 6, 7, 7]
    assert len(moved) == 1
    assert len(gave_up) == 1
