import asyncio
from pathlib import Path
from types import SimpleNamespace
import pytest
from alfred.config import AlfredConfig
from alfred.daemons import curator as cur
DEFAULT = ["alfred_watchdog", "lancedb_quarantine"]
FM = "---\ntype: event\nname: alert\n---\n"
def test_default_config():
    cfg = AlfredConfig(vault_path=Path("/tmp/v"), data_dir=Path("/tmp/d"))
    assert list(cfg.curator_transient_sources) == DEFAULT
def _run(tmp_path, monkeypatch, text, sources=None):
    vault = tmp_path / "vault"
    inbox = vault / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "alert.md").write_text(text)
    calls = {"classify": 0, "create": 0}
    def fake_create(*a, **k):
        calls["create"] += 1
        return {"path": "event/alert.md"}
    monkeypatch.setattr(cur, "vault_create", fake_create)
    monkeypatch.setattr(cur, "_link_session_to_project", lambda *a, **k: None)
    async def main():
        cfg = AlfredConfig(vault_path=vault, data_dir=tmp_path / "data")
        if sources is not None:
            cfg.curator_transient_sources = sources
        state = SimpleNamespace(state=SimpleNamespace(curator_processed={}))
        d = cur.CuratorDaemon(cfg, state, asyncio.Queue())
        async def fake_classify(content):
            calls["classify"] += 1
            return {"type": "event", "name": "alert"}
        d._classify = fake_classify
        await d._process_inbox()
        return state.state.curator_processed
    processed = asyncio.run(main())
    return inbox, calls, processed
@pytest.mark.parametrize("tag", DEFAULT)
@pytest.mark.parametrize("fm", [FM, ""])
def test_transient_archived_without_classify_or_create(tmp_path, monkeypatch, tag, fm):
    text = fm + "<!-- alfred:source " + tag + " -->\n# Alert\nsomething broke\n"
    inbox, calls, processed = _run(tmp_path, monkeypatch, text)
    assert calls == {"classify": 0, "create": 0}
    assert not (inbox / "alert.md").exists()
    assert (inbox / "processed" / "alert.md").exists()
    assert len(processed) == 1 and next(iter(processed)).startswith("inbox/alert.md#")
def test_unlisted_tag_still_ingested(tmp_path, monkeypatch):
    inbox, calls, processed = _run(tmp_path, monkeypatch, "<!-- alfred:source scribe -->\n# Meeting\nnotes\n")
    assert calls["classify"] + calls["create"] >= 1
def test_untagged_still_ingested(tmp_path, monkeypatch):
    inbox, calls, processed = _run(tmp_path, monkeypatch, "# Alert\nalfred_watchdog mentioned but not tagged\n")
    assert calls["classify"] + calls["create"] >= 1
def test_sources_configurable(tmp_path, monkeypatch):
    inbox, calls, processed = _run(tmp_path, monkeypatch, "<!-- alfred:source custom_feed -->\n# X\nbody\n", sources=["custom_feed"])
    assert calls == {"classify": 0, "create": 0}
    assert (inbox / "processed" / "alert.md").exists()
    assert len(processed) == 1
def test_overridden_sources_replace_defaults(tmp_path, monkeypatch):
    inbox, calls, processed = _run(tmp_path, monkeypatch, "<!-- alfred:source alfred_watchdog -->\n# X\nbody\n", sources=["custom_feed"])
    assert calls["classify"] + calls["create"] >= 1
