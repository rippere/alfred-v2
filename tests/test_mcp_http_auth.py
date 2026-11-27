"""MCP HTTP Bearer-auth enforcement (regression: inert auth middleware).

The original code reached for the raw ASGI app via ``mcp.app`` / ``mcp._app``.
On fastmcp 3.2.4 FastMCP has neither (only ``.http_app``), so the getattr chain
returned None, ``add_middleware`` was silently skipped, and no exception fired —
setting ALFRED_HTTP_TOKEN was a no-op and the server ran UNAUTHENTICATED while
every config- and grep-level check passed.

These tests drive run_server() itself (with uvicorn.run patched out so nothing
binds a port) and assert on the app it actually hands to the server, so they
cover the real wiring rather than a reimplementation of it.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient

from alfred.config import AlfredConfig
from alfred.mcp import server_http

TOKEN = "test-secret-token"

INIT_BODY = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "regression-probe", "version": "1"},
    },
}
INIT_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    """Minimal on-disk config; run_server() loads via AlfredConfig.load()."""
    vault = tmp_path / "vault"
    vault.mkdir()
    (tmp_path / "data").mkdir()  # AlfredConfig.load() creates this in production
    cfg_path = tmp_path / "config-test.yaml"
    cfg_path.write_text(
        "vault:\n"
        f"  path: {vault}\n"
        f"data_dir: {tmp_path / 'data'}\n"
    )
    AlfredConfig.load(cfg_path)  # fail fast here if the fixture config is bad
    return cfg_path


#: Never the production port. alfred-mcp-http.service owns 127.0.0.1:8765 and is a
#: live dependency of Ben's MCP clients. These tests bind nothing (uvicorn.run is
#: patched out), but an explicit off-production port is passed anyway so that no
#: bug in the code under test can ever reach for 8765 via run_server's default.
SAFE_PORT = 8799


@pytest.fixture
def served_app(monkeypatch, config_path):
    """Run run_server() up to the point of binding; return the app it built.

    uvicorn.run is patched to capture-and-return instead of blocking, so no port
    is ever bound. Belt-and-braces: fastmcp's own serving paths are stubbed too,
    so a regression that goes back to mcp.run() fails loudly here instead of
    quietly binding a real socket.
    """

    def _serve(config_path_arg=config_path, port=SAFE_PORT, **kwargs):
        captured = {}

        import fastmcp
        import uvicorn

        def fake_run(app, **run_kwargs):
            captured["app"] = app
            captured["kwargs"] = run_kwargs

        def _no_bind(*a, **kw):
            raise AssertionError(
                "run_server() tried to serve via FastMCP.run()/run_async() instead of "
                "handing an explicitly-built app to uvicorn.run(). That path binds a "
                "real socket and cannot carry verified auth middleware."
            )

        monkeypatch.setattr(uvicorn, "run", fake_run)
        monkeypatch.setattr(fastmcp.FastMCP, "run", _no_bind)
        monkeypatch.setattr(fastmcp.FastMCP, "run_http_async", _no_bind)

        server_http.run_server(config_path_arg, port=port, **kwargs)
        assert "app" in captured, (
            "run_server() never handed an app to uvicorn.run — the auth "
            "middleware cannot have been attached to the served app."
        )
        assert captured["kwargs"].get("port") == port, (
            f"run_server(port={port}) served on {captured['kwargs'].get('port')!r}; "
            "the port argument is being ignored."
        )
        return captured["app"]

    return _serve


def test_wrong_bearer_token_is_rejected(monkeypatch, served_app):
    """The regression: a wrong token must 401, not sail through to the MCP handler."""
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", TOKEN)
    app = served_app()

    with TestClient(app) as client:
        resp = client.post(
            "/mcp",
            json=INIT_BODY,
            headers={**INIT_HEADERS, "Authorization": "Bearer WRONG-TOKEN"},
        )

    assert resp.status_code == 401, (
        f"expected 401 for a wrong Bearer token, got {resp.status_code}. "
        "ALFRED_HTTP_TOKEN is set but not enforced — the server is unauthenticated."
    )


def test_missing_auth_header_is_rejected(monkeypatch, served_app):
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", TOKEN)
    app = served_app()

    with TestClient(app) as client:
        resp = client.post("/mcp", json=INIT_BODY, headers=INIT_HEADERS)

    assert resp.status_code == 401


def test_correct_bearer_token_is_accepted(monkeypatch, served_app):
    """Auth must not be so eager it locks out legitimate callers."""
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", TOKEN)
    app = served_app()

    with TestClient(app) as client:
        resp = client.post(
            "/mcp",
            json=INIT_BODY,
            headers={**INIT_HEADERS, "Authorization": f"Bearer {TOKEN}"},
        )

    assert resp.status_code == 200, f"correct token was rejected: {resp.status_code}"
    assert '"serverInfo"' in resp.text


def test_auth_middleware_is_actually_in_the_asgi_stack(monkeypatch, served_app):
    """Guard the specific failure mode: the middleware silently never attaching."""
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", TOKEN)
    app = served_app()

    names = [mw.cls.__name__ for mw in app.user_middleware]
    assert "BearerAuthMiddleware" in names, (
        f"BearerAuthMiddleware missing from the ASGI stack: {names}"
    )


def test_no_token_configured_leaves_server_open(monkeypatch, served_app):
    """Unset token preserves the documented unauthenticated local-only behaviour."""
    monkeypatch.delenv("ALFRED_HTTP_TOKEN", raising=False)
    app = served_app()

    names = [mw.cls.__name__ for mw in app.user_middleware]
    assert "BearerAuthMiddleware" not in names

    with TestClient(app) as client:
        resp = client.post("/mcp", json=INIT_BODY, headers=INIT_HEADERS)
    assert resp.status_code == 200


def test_unattachable_middleware_is_fatal_not_silent(monkeypatch, config_path):
    """The lesson of the bug: a token that cannot be enforced must kill startup.

    Simulates add_middleware() being a no-op (exactly what the old getattr-chain
    bug amounted to) and asserts we exit rather than serve unauthenticated.
    """
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", TOKEN)

    class _NoOpApp:
        user_middleware: list = []

        def add_middleware(self, cls, **kwargs):
            pass  # silently does nothing, like the old code path

    with pytest.raises(SystemExit) as excinfo:
        server_http._attach_auth_middleware(_NoOpApp(), TOKEN)

    assert "Refusing to start an unauthenticated server" in str(excinfo.value)


def test_add_middleware_raising_is_fatal_not_silent(monkeypatch):
    """The old code caught this and started anyway with only a warning."""

    class _BoomApp:
        user_middleware: list = []

        def add_middleware(self, cls, **kwargs):
            raise RuntimeError("cannot add middleware after startup")

    with pytest.raises(SystemExit) as excinfo:
        server_http._attach_auth_middleware(_BoomApp(), TOKEN)

    assert "Refusing to start an unauthenticated server" in str(excinfo.value)


def test_set_but_empty_token_is_fatal_not_open(monkeypatch, served_app):
    """A configured-but-blank token must never degrade to an open server.

    Environment="ALFRED_HTTP_TOKEN=${SECRET}" with SECRET unset expands to "".
    A truthiness check treats that as "no auth configured" and serves wide open
    while every config-level check reports auth is on — the same class of silent
    false guarantee this module exists to prevent.
    """
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", "")
    with pytest.raises(SystemExit) as excinfo:
        served_app()
    assert "empty" in str(excinfo.value).lower()


def test_whitespace_only_token_is_fatal_not_open(monkeypatch, served_app):
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", "   ")
    with pytest.raises(SystemExit) as excinfo:
        served_app()
    assert "empty" in str(excinfo.value).lower()


def test_token_comparison_is_constant_time(monkeypatch, served_app):
    """Guards against a regression back to `==`, which leaks the token via timing."""
    import inspect

    src = inspect.getsource(server_http._make_auth_middleware)
    assert "compare_digest" in src, "Bearer comparison must be constant-time"

    # And it must still actually work.
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", TOKEN)
    with TestClient(served_app()) as client:
        ok = client.post(
            "/mcp", json=INIT_BODY, headers={**INIT_HEADERS, "Authorization": f"Bearer {TOKEN}"}
        )
        bad = client.post(
            "/mcp", json=INIT_BODY, headers={**INIT_HEADERS, "Authorization": "Bearer wrong"}
        )
    assert ok.status_code == 200
    assert bad.status_code == 401


# ---------------------------------------------------------------------------
# RFC 6750 challenge, the 2026-07-28 discover path, a real client over loopback,
# and the version-gated http_app options. Run on fastmcp 3.2.4 and 4.x alike.
# ---------------------------------------------------------------------------

import asyncio  # noqa: E402
import socket  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from alfred.mcp import compat  # noqa: E402

DISCOVER_BODY = {
    "jsonrpc": "2.0",
    "id": 2,
    "method": "server/discover",
    "params": {"protocolVersion": "2026-07-28"},
}


def test_missing_token_gets_bearer_challenge(monkeypatch, served_app):
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", TOKEN)
    with TestClient(served_app()) as client:
        resp = client.post("/mcp", json=INIT_BODY, headers=INIT_HEADERS)
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == 'Bearer realm="alfred"'


def test_wrong_token_gets_invalid_token_challenge(monkeypatch, served_app):
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", TOKEN)
    with TestClient(served_app()) as client:
        resp = client.post(
            "/mcp", json=INIT_BODY, headers={**INIT_HEADERS, "Authorization": "Bearer nope"}
        )
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == 'Bearer realm="alfred", error="invalid_token"'
    assert TOKEN not in resp.text and TOKEN not in resp.headers["www-authenticate"]


def test_2026_07_28_discover_without_token_is_rejected(monkeypatch, served_app):
    """The new protocol's first request must hit the same wall as initialize."""
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", TOKEN)
    with TestClient(served_app()) as client:
        resp = client.post("/mcp", json=DISCOVER_BODY, headers=INIT_HEADERS)
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"].startswith("Bearer ")


def test_no_tasks_and_no_skills_on_http(monkeypatch, served_app):
    monkeypatch.delenv("ALFRED_HTTP_TOKEN", raising=False)
    app = served_app()
    mcp = app.state.fastmcp_server
    assert "io.modelcontextprotocol/tasks" not in set(getattr(mcp, "_extensions", {}) or {})
    tools = asyncio.run(mcp.list_tools())
    assert len(tools) == 7

    resources = asyncio.run(mcp.list_resources())
    assert not [r for r in resources if str(r.uri).startswith("skill://")]


def _free_port(start: int = 18765) -> int:
    """First free loopback port at or above ``start`` (never the live 8765)."""
    for port in range(start, start + 200):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port >= 18765")


@pytest.fixture
def live_server(monkeypatch, served_app):
    """Serve the run_server()-built app (auth attached) on 127.0.0.1:<free port>."""
    import uvicorn

    real_server_cls = uvicorn.Server  # captured before served_app patches uvicorn.run
    monkeypatch.setenv("ALFRED_HTTP_TOKEN", TOKEN)
    app = served_app()
    port = _free_port()
    assert port != 8765 and port >= 18765

    server = real_server_cls(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.025)
    assert server.started, "uvicorn did not start"
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.should_exit = True
        thread.join(10)


def _client_call(url: str, token: str):
    import fastmcp
    from fastmcp.client.transports import StreamableHttpTransport

    async def go():
        client = fastmcp.Client(
            StreamableHttpTransport(url, headers={"Authorization": f"Bearer {token}"})
        )
        async with client:
            tools = await client.list_tools()
            status = (await client.call_tool("vault_status", {})).data
            return sorted(t.name for t in tools), status

    return asyncio.run(go())


def test_401_401_200_through_a_real_client(live_server):
    import httpx

    no_header = httpx.post(live_server, json=INIT_BODY, headers=INIT_HEADERS)
    wrong = httpx.post(
        live_server, json=INIT_BODY, headers={**INIT_HEADERS, "Authorization": "Bearer nope"}
    )
    assert (no_header.status_code, wrong.status_code) == (401, 401)
    assert "www-authenticate" in no_header.headers and "www-authenticate" in wrong.headers

    names, status = _client_call(live_server, TOKEN)
    assert len(names) == 7 and "vault_query" in names
    assert status["files_tracked"] == 0

    with pytest.raises(Exception) as excinfo:
        _client_call(live_server, "wrong-token")
    # 3.x surfaces the transport's HTTPStatusError (401); 4.x wraps the rejected
    # response in an MCPError. Either way the call never reached a tool.
    err = excinfo.value
    if compat.fastmcp_major() >= 4:
        assert type(err).__name__ == "MCPError", repr(err)
    else:
        assert "401" in str(err), repr(err)


def _session_manager(app):
    route = next(r for r in app.routes if getattr(r, "path", "") == "/mcp")
    return route.app.session_manager


def test_gated_http_app_options_snapshot(monkeypatch, served_app):
    """4.x: no Host/Origin guard (Bearer is the gate) and no idle expiry, like 3.x."""
    monkeypatch.delenv("ALFRED_HTTP_TOKEN", raising=False)
    app = served_app()
    with TestClient(app):
        sm = _session_manager(app)
        if compat.fastmcp_major() >= 4:
            assert sm.session_idle_timeout is None
            assert sm.security_settings.enable_dns_rebinding_protection is False
        else:
            assert getattr(sm, "session_idle_timeout", None) is None

    if compat.fastmcp_major() >= 4:
        import fastmcp

        # The override is scoped to app construction and restored afterwards.
        assert fastmcp.settings.http_session_idle_timeout == "auto"


@pytest.mark.skipif(compat.fastmcp_major() < 4, reason="4.x default differs; 3.x has none")
def test_without_the_override_4x_would_expire_idle_sessions(monkeypatch, served_app):
    """Control for the snapshot: plain http_app(None) means the 1800 s default."""
    monkeypatch.delenv("ALFRED_HTTP_TOKEN", raising=False)
    mcp = served_app().state.fastmcp_server
    plain = mcp.http_app(transport="streamable-http", session_idle_timeout=None)
    with TestClient(plain):
        assert _session_manager(plain).session_idle_timeout == 1800


def test_repo_unit_file_matches_the_deployed_shape():
    unit = (Path(__file__).resolve().parents[1] / "deploy/systemd/alfred-mcp-http.service").read_text()
    assert "EnvironmentFile=/home/rippere/.config/alfred/http-token.env" in unit
    assert 'ALFRED_HTTP_HOST="$(tailscale ip -4)"' in unit
    assert "ExecStartPre=" in unit
    assert 'Environment="MALLOC_ARENA_MAX=2"' in unit
    assert "MemoryMax=3G" in unit and "MemoryHigh=2G" in unit and "MemorySwapMax=512M" in unit
    assert "localhost only" not in unit
    directives = [ln for ln in unit.splitlines() if ln and not ln.lstrip().startswith("#")]
    assert not [ln for ln in directives if "0.0.0.0" in ln]
