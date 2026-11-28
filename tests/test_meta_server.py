"""Meta server numeric-bounds validation (P1-05).

The meta server's ``vault_query`` tool derives an effective top_k (falling
back to the configured ``final_top_k`` when the caller passes 0) and uses
it directly to slice the reranked results — a path that does not go
through ``build_query_options``, so it needs its own guard. This proves
that guard rejects out-of-range input instead of silently mis-slicing.
"""
from __future__ import annotations

import asyncio

import fastmcp
import pytest
import yaml

from alfred.mcp.meta_server import run_meta_server


def _register_meta_mcp(tmp_path, monkeypatch) -> fastmcp.FastMCP:
    """Run run_meta_server() with mcp.run() stubbed out, capturing the built app.

    Zero vaults configured — engines/vault_cfgs are both empty lists — so
    registration doesn't need any real vault data on disk; the guard we're
    testing fires before any vault is touched.
    """
    config_path = tmp_path / "config-meta.yaml"
    config_path.write_text(
        yaml.safe_dump({"vaults": [], "meta_server": {"top_k_per_vault": 5, "final_top_k": 8}})
    )

    captured: dict[str, fastmcp.FastMCP] = {}

    def fake_run(self, *args, **kwargs):
        captured["mcp"] = self

    monkeypatch.setattr(fastmcp.FastMCP, "run", fake_run)
    run_meta_server(config_path)
    return captured["mcp"]


def test_meta_vault_query_rejects_negative_top_k(tmp_path, monkeypatch):
    mcp = _register_meta_mcp(tmp_path, monkeypatch)
    tool = asyncio.run(mcp.get_tool("vault_query"))
    with pytest.raises(ValueError, match="top_k"):
        asyncio.run(tool.fn(query="hello", top_k=-5))


def test_meta_vault_query_rejects_excessive_top_k(tmp_path, monkeypatch):
    mcp = _register_meta_mcp(tmp_path, monkeypatch)
    tool = asyncio.run(mcp.get_tool("vault_query"))
    with pytest.raises(ValueError, match="top_k"):
        asyncio.run(tool.fn(query="hello", top_k=10_000))


def test_meta_vault_query_normal_top_k_passes_through(tmp_path, monkeypatch):
    mcp = _register_meta_mcp(tmp_path, monkeypatch)
    tool = asyncio.run(mcp.get_tool("vault_query"))
    result = asyncio.run(tool.fn(query="hello", top_k=5))
    assert result["hits"] == []
    assert result["vaults_queried"] == []


# ---------------------------------------------------------------------------
# Fan-out behaviour, failure reporting and exposure control (build_meta_server)
# ---------------------------------------------------------------------------

import json  # noqa: E402
import threading  # noqa: E402
from pathlib import Path  # noqa: E402

from alfred.config import AlfredConfig  # noqa: E402
from alfred.mcp import meta_server  # noqa: E402
from alfred.mcp.meta_server import build_meta_server, create_meta_server  # noqa: E402
from alfred.store.types import SearchHit  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
HIDDEN_MARKER = "HIDDEN-VAULT-MARKER-7f3a"


class _Result:
    def __init__(self, hits):
        self.hits = hits
        self.answer = "should never be read"
        self.wiki_hit = None


class _StubEngine:
    """Records every QueryOptions it receives; returns canned hits or raises."""

    def __init__(self, paths=(), boom: Exception | None = None, cfg=None):
        self.paths = list(paths)
        self.boom = boom
        self.cfg = cfg
        self.opts_seen = []

    def query(self, text, opts):
        self.opts_seen.append(opts)
        if self.boom:
            raise self.boom
        return _Result([
            SearchHit(chunk_id=f"{p}::chunk_00", rel_path=p, score=0.5 + i / 100, record_type="note")
            for i, p in enumerate(self.paths)
        ])


def _call(mcp, name, args=None):
    async def go():
        async with fastmcp.Client(mcp) as c:
            return (await c.call_tool(name, args or {})).data

    return asyncio.run(go())


def _no_rerank_model(monkeypatch):
    """Any attempt to load FlashRank fails the test (no network, no /tmp model)."""
    from alfred.embed import reranker

    def _boom(*a, **kw):
        raise AssertionError("FlashRank model was loaded")

    monkeypatch.setattr(reranker, "_get_ranker", _boom)
    monkeypatch.setattr("flashrank.Ranker", _boom)


def test_one_vault_failing_still_returns_the_others(monkeypatch):
    _no_rerank_model(monkeypatch)  # rerank falls back to score order
    good = _StubEngine(paths=["notes/a.md"])
    bad = _StubEngine(boom=RuntimeError("lance gone"))
    mcp = build_meta_server({}, [("good", good), ("bad", bad)], [])

    out = _call(mcp, "vault_query", {"query": "q"})

    assert [h["path"] for h in out["hits"]] == ["notes/a.md"]
    assert out["vaults_queried"] == ["good", "bad"]
    assert out["vaults_answered"] == ["good"]
    assert out["vaults_failed"] == [{"vault": "bad", "error": "RuntimeError: lance gone"}]


def test_engines_always_get_synthesis_off(monkeypatch):
    _no_rerank_model(monkeypatch)
    a, b = _StubEngine(paths=["x.md"]), _StubEngine(paths=["y.md"])
    mcp = build_meta_server({}, [("a", a), ("b", b)], [])

    _call(mcp, "vault_query", {"query": "q", "synthesis": True})

    for eng in (a, b):
        assert [o.include_synthesis for o in eng.opts_seen] == [False]


def test_empty_hits_never_touch_the_rerank_model(monkeypatch):
    _no_rerank_model(monkeypatch)
    mcp = build_meta_server({}, [("a", _StubEngine(paths=[]))], [])
    out = _call(mcp, "vault_query", {"query": "q"})
    assert out["hits"] == []
    assert out["total_candidates"] == 0


def test_rerank_dedupes_on_vault_and_path(monkeypatch):
    from alfred.embed import reranker

    class _Ranker:
        def rerank(self, request):
            return [{"id": p["id"], "score": 1.0 - p["id"] / 10} for p in request.passages]

    monkeypatch.setattr(reranker, "_get_ranker", lambda: _Ranker())
    hits = [
        {"vault": "a", "path": "same.md", "score": 0.2},
        {"vault": "a", "path": "same.md", "score": 0.9},
        {"vault": "b", "path": "same.md", "score": 0.1},
    ]
    out = meta_server._rerank_combined(hits, "q", 10)
    assert sorted((h["vault"], h["path"]) for h in out) == [("a", "same.md"), ("b", "same.md")]
    assert next(h for h in out if h["vault"] == "a")["score"] == 0.9


def test_meta_query_holds_one_gate_slot_for_the_whole_fan_out(monkeypatch):
    """A 1-slot gate must not deadlock against a multi-vault fan-out."""
    from alfred.mcp import tools

    _no_rerank_model(monkeypatch)
    monkeypatch.setattr(tools, "QUERY_GATE", threading.BoundedSemaphore(1))
    engines = [(f"v{i}", _StubEngine(paths=[f"n{i}.md"])) for i in range(4)]
    out = _call(build_meta_server({}, engines, []), "vault_query", {"query": "q"})
    assert len(out["vaults_answered"]) == 4
    assert tools.QUERY_GATE.acquire(timeout=0.1), "the fan-out leaked its gate slot"
    tools.QUERY_GATE.release()


def _vault(root: Path, name: str, files: dict[str, str]) -> Path:
    vault = root / name
    vault.mkdir(parents=True)
    for rel, body in files.items():
        (vault / rel).write_text(f"---\ntype: note\n---\n{body}\n")
    return vault


def _cfg(root: Path, name: str, vault: Path, base_url: str | None = None) -> AlfredConfig:
    data = root / f"data-{name}"
    data.mkdir()
    path = root / f"config-{name}.yaml"
    text = f"vault:\n  path: {vault}\ndata_dir: {data}\n"
    if base_url:
        text += f"ollama:\n  base_url: {base_url}\n"
    path.write_text(text)
    return path


def test_search_limit_applies_per_vault(tmp_path):
    cfgs = []
    for name in ("one", "two"):
        vault = _vault(tmp_path, name, {f"n{i}.md": "needle" for i in range(3)})
        cfgs.append((name, AlfredConfig.load(_cfg(tmp_path, name, vault))))
    mcp = build_meta_server({}, [], cfgs)

    out = _call(mcp, "vault_search", {"query": "needle", "limit": 2})

    assert sorted(r["vault"] for r in out) == ["one", "one", "two", "two"]


def test_search_failure_is_reported_per_vault(tmp_path, monkeypatch):
    vault = _vault(tmp_path, "ok", {"n.md": "needle"})
    good = AlfredConfig.load(_cfg(tmp_path, "ok", vault))

    class _BadCfg:
        vault_path = tmp_path / "does-not-exist"
        ignore_dirs: list = []

    real = meta_server.__dict__  # noqa: F841 - keep module import explicit
    from alfred.mcp import tools as tools_mod

    real_impl = tools_mod.vault_search_impl

    def flaky(cfg, **kw):
        if isinstance(cfg, _BadCfg):
            raise OSError("disk gone")
        return real_impl(cfg, **kw)

    monkeypatch.setattr(tools_mod, "vault_search_impl", flaky)
    out = _call(build_meta_server({}, [], [("ok", good), ("bad", _BadCfg())]), "vault_search",
                {"query": "needle"})
    assert {"vault": "bad", "error": "OSError: disk gone"} in out
    assert any(r.get("vault") == "ok" and "error" not in r for r in out)


#: Looked up by name in every vault; it exists only in the hidden one.
PLANTED_ENTITY = "planted entity"


def _plant_entity(state_path: Path, marker: str) -> None:
    """Give the hidden vault a wiki entity whose page would leak the marker."""
    from alfred.core.models import WikiPage
    from alfred.store.state import StateStore

    store = StateStore(state_path)
    store.load()
    store.state.wiki_pages[PLANTED_ENTITY] = WikiPage(
        entity_name=PLANTED_ENTITY, entity_type="concept", rel_path=f"{marker}.md",
        created="2026-01-01", updated="2026-01-01", known_facts=[marker],
    )
    store.save()


def _meta_fixture(root: Path, monkeypatch, hidden_entry: dict) -> tuple[Path, dict]:
    """Two vaults on disk: 'ai-systems' (exposed) and 'employment' (per hidden_entry).

    Both contain the search needle; the hidden one also carries HIDDEN_MARKER in
    its file names and bodies. QueryEngine is stubbed so hits name the files.
    """
    exposed_vault = _vault(root, "main-vault", {"shared.md": "needle"})
    hidden_vault = _vault(root, "hv", {f"{HIDDEN_MARKER}.md": f"needle {HIDDEN_MARKER}"})
    exposed_cfg = _cfg(root, "main", exposed_vault)
    hidden_cfg = _cfg(root, "hv", hidden_vault, base_url="http://127.0.0.1:11434")
    _plant_entity(root / "data-hv" / "state.json", HIDDEN_MARKER)

    loaded: list[str] = []
    built: list[str] = []
    real_load = AlfredConfig.load.__func__

    def spy_load(cls, path="config.yaml"):
        loaded.append(str(path))
        return real_load(cls, path)

    class _Engine(_StubEngine):
        def __init__(self, cfg):
            built.append(str(cfg.vault_path))
            files = sorted(p.name for p in Path(cfg.vault_path).glob("*.md"))
            super().__init__(paths=files, cfg=cfg)

    monkeypatch.setattr(AlfredConfig, "load", classmethod(spy_load))
    monkeypatch.setattr("alfred.query.engine.QueryEngine", _Engine)
    _no_rerank_model(monkeypatch)

    meta = {
        "vaults": [
            {"name": "ai-systems", "config": str(exposed_cfg)},
            {"name": "employment", "config": str(hidden_cfg), **hidden_entry},
        ],
        "meta_server": {"top_k_per_vault": 5, "final_top_k": 8},
    }
    meta_path = root / "config-meta.yaml"
    meta_path.write_text(yaml.safe_dump(meta))
    return meta_path, {"loaded": loaded, "built": built, "hidden_cfg": str(hidden_cfg),
                       "hidden_vault": str(hidden_vault)}


def _everything_a_client_can_see(mcp) -> str:
    async def go():
        async with fastmcp.Client(mcp) as c:
            seen = []
            init = getattr(c, "initialize_result", None)
            seen.append(getattr(c, "instructions", None) or getattr(init, "instructions", None))
            for t in await c.list_tools():
                seen.append(t.description)
            # Inputs never contain the marker: a not-found reply echoes the
            # caller's own entity_name, which would be a false positive.
            for name, args in [
                ("vault_query", {"query": "needle", "synthesis": True}),
                ("vault_query", {"query": "needle", "top_k": 0}),
                ("vault_search", {"query": "needle"}),
                ("vault_search", {}),
                ("vault_entity_lookup", {"entity_name": PLANTED_ENTITY}),
                ("vault_status", {}),
            ]:
                res = await c.call_tool(name, args, raise_on_error=False)
                seen.append(res.data if res.data is not None else [getattr(x, "text", "") for x in res.content])
            return json.dumps(seen, default=str)

    return asyncio.run(go())


#: Non-bool values a hand edit can produce. Each must fail closed (hidden).
NON_BOOL_ENTRIES = [
    {"mcp_exposed": "false", "local_only": True},  # quoted: a non-empty str
    {"mcp_exposed": "False", "local_only": True},
    {"mcp_exposed": "no", "local_only": True},
    {"mcp_exposed": "0", "local_only": True},
    {"mcp_exposed": 1, "local_only": True},
    {"mcp_exposed": "no"},
    {"mcp_exposed": "true"},                       # even a truthy-looking string
    {"local_only": "yes"},
    {"local_only": "false"},
    {"mcp_exposed": True, "local_only": "true"},
]


@pytest.mark.parametrize("hidden_entry", [
    {"mcp_exposed": False, "local_only": True},  # the shipped config-meta.yaml shape
    {"local_only": True},                         # mcp_exposed defaults to not local_only
    {"mcp_exposed": False},
    *NON_BOOL_ENTRIES,
], ids=repr)
def test_hidden_vault_never_appears_in_any_meta_output(tmp_path, monkeypatch, hidden_entry):
    meta_path, seen = _meta_fixture(tmp_path, monkeypatch, hidden_entry)

    mcp = create_meta_server(meta_path)
    blob = _everything_a_client_can_see(mcp)

    # Never loaded or built: no file of the hidden vault was read to start the server.
    assert seen["hidden_cfg"] not in seen["loaded"]
    assert seen["hidden_vault"] not in seen["built"]
    # Never named, never surfaced, in any tool, description, instruction or error.
    lowered = blob.lower()
    assert "employment" not in lowered
    assert HIDDEN_MARKER.lower() not in lowered
    assert seen["hidden_vault"].lower() not in lowered
    # Only a count is reported.
    status = _call(mcp, "vault_status")
    assert status["vaults_hidden"] == 1
    assert list(status["vaults"]) == ["ai-systems"]
    assert "shared.md" in blob  # the exposed vault really was served


@pytest.mark.parametrize("text", [
    'mcp_exposed: "false"\nlocal_only: true',
    "mcp_exposed: 'no'\nlocal_only: true",
    'mcp_exposed: "False"',
    "mcp_exposed: 1",
    'local_only: "true"',
])
def test_entry_exposed_fails_closed_on_quoted_yaml(text, capsys):
    """A quoted value in config-meta.yaml loads as a str; it must hide, not expose."""
    entry = yaml.safe_load(f"name: employment\nconfig: x.yaml\n{text}\n")
    assert meta_server._entry_exposed(entry) is False
    err = capsys.readouterr().err
    assert "non-boolean" in err
    assert "employment" not in err.lower(), "the warning named the hidden vault"


@pytest.mark.parametrize("entry,exposed", [
    ({}, True),
    ({"local_only": False}, True),
    ({"local_only": True}, False),
    ({"mcp_exposed": True}, True),
    ({"mcp_exposed": True, "local_only": True}, True),
    ({"mcp_exposed": False}, False),
    ({"mcp_exposed": False, "local_only": False}, False),
])
def test_entry_exposed_on_real_booleans(entry, exposed):
    assert meta_server._entry_exposed({"name": "v", **entry}) is exposed


def test_hidden_vault_probe_would_catch_a_leak(tmp_path, monkeypatch):
    """Control: with the vault exposed, the same probe does see the marker."""
    meta_path, _ = _meta_fixture(tmp_path, monkeypatch, {"mcp_exposed": True, "local_only": True})
    blob = _everything_a_client_can_see(create_meta_server(meta_path)).lower()
    assert HIDDEN_MARKER.lower() in blob
    assert "employment" in blob


def test_exposed_local_only_vault_with_non_loopback_inference_is_refused(tmp_path, monkeypatch):
    meta_path, seen = _meta_fixture(tmp_path, monkeypatch, {"mcp_exposed": True, "local_only": True})
    # Re-point the local_only vault's inference off-box.
    Path(seen["hidden_cfg"]).write_text(
        Path(seen["hidden_cfg"]).read_text().replace("http://127.0.0.1:11434", "http://100.64.0.9:11434")
    )

    mcp = create_meta_server(meta_path)
    status = _call(mcp, "vault_status")
    query = _call(mcp, "vault_query", {"query": "needle"})
    search = _call(mcp, "vault_search", {"query": "needle"})

    assert [r["vault"] for r in status["vaults_refused"]] == ["employment"]
    assert "loopback" in status["vaults_refused"][0]["reason"]
    assert "employment" not in status["vaults"]
    assert query["vaults_queried"] == ["ai-systems"]
    assert query["vaults_refused"][0]["vault"] == "employment"
    assert all(HIDDEN_MARKER not in json.dumps(h) for h in query["hits"])
    assert [r["vault"] for r in search] == ["ai-systems"]
    assert seen["hidden_vault"] not in seen["built"]


@pytest.mark.parametrize("url,ok", [
    ("http://127.0.0.1:11434", True),
    ("http://127.8.0.1:11434", True),
    ("http://[::1]:11434", True),
    ("http://localhost:11434", False),
    ("http://100.80.167.1:11434", False),
    ("https://spark.example.ts.net:8000/v1", False),
    ("not a url", False),
])
def test_loopback_check(url, ok):
    assert meta_server._is_loopback_url(url) is ok


def test_shipped_meta_config_hides_employment_and_pins_loopback():
    meta = yaml.safe_load((REPO_ROOT / "config-meta.yaml").read_text())
    entry = next(v for v in meta["vaults"] if v["name"] == "employment")
    assert entry["mcp_exposed"] is False
    assert entry["local_only"] is True
    assert not meta_server._entry_exposed(entry)
    others = [v for v in meta["vaults"] if v["name"] != "employment"]
    assert all(meta_server._entry_exposed(v) for v in others)
    # Even if it were ever exposed, its inference would pass the loopback check.
    cfg = AlfredConfig.load(REPO_ROOT / "config-employment.yaml")
    assert meta_server._is_loopback_url(cfg.ollama_base_url)


def test_default_config_path_is_the_repo_root():
    import inspect

    src = inspect.getsource(meta_server.main)
    assert "parents[3]" in src
    assert (Path(meta_server.__file__).parents[3] / "config-meta.yaml").exists()
