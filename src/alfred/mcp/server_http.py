"""Alfred MCP HTTP server — streamable-http transport for Claude Code clients.

This module exposes the same vault tools as server.py but over HTTP, by default
on 127.0.0.1:8765.  ALFRED_HTTP_HOST/ALFRED_HTTP_PORT override that; the default
stays loopback so widening the bind is always a deliberate act, and a
non-loopback host without ALFRED_HTTP_TOKEN is refused outright.

The deployed unit binds the Tailscale interface address specifically (never
0.0.0.0) so the vault is reachable from the tailnet but not from the LAN.

The app is mounted at /mcp (fastmcp's streamable-http default). There is no
/query route and none is planned: the two callers that used to expect one
(RUNBOOK.md, scripts/content-brief.sh) now use the `alfred query --json` CLI,
which runs on the same host as the vault and needs no HTTP, auth or network.

Optional auth: set ALFRED_HTTP_TOKEN in the environment to require a Bearer
token in the Authorization header.  When the variable is unset the server
allows unauthenticated connections (preserving local-only behaviour).

If the token IS set, enforcement is all-or-nothing: the server verifies the
auth middleware is really in the ASGI stack and exits rather than serve
unauthenticated.  A configured-but-unenforced token is a false safety
guarantee — it passes every config-level check while the door stands open.

The stdio server (server.py) for the desktop remains unchanged.

No tasks and no skills here, on any fastmcp version: tasks would die on every
watchdog/deploy restart and land in an anonymous Docket keyspace behind the
custom middleware, and a malformed SKILL.md raises at startup, which would
crash-loop a network unit under Restart=on-failure. The server gets
``instructions=`` only. On fastmcp 4.x the http_app is built with Host/Origin
protection off (the Bearer middleware is the gate) and no session idle expiry,
matching 3.x behaviour.

Tool bodies live in alfred.mcp.tools (shared with the stdio and meta
servers); this module only owns the HTTP transport + Bearer-auth specifics.
"""
from __future__ import annotations

import contextlib
import hmac
import os
from pathlib import Path

import structlog

log = structlog.get_logger()

SERVER_NAME = "alfred"
AUTH_REALM = "alfred"

INSTRUCTIONS = (
    "Alfred vault over HTTP: the MAIN knowledge vault only; a Bearer token is required.\n"
    "On the vault host itself, use the stdio server instead.\n"
    "Synthesis is local and slow; pass synthesis=False when you only need sources."
)


def _make_auth_middleware(token: str | None):
    """Return a Starlette middleware class that validates the Bearer token.

    When *token* is None, the middleware is a transparent pass-through so
    that existing unauthenticated callers keep working.
    """
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import Response

    class BearerAuthMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            if token is None:
                return await call_next(request)
            auth_header = request.headers.get("Authorization", "")
            # Constant-time: a short-circuiting == leaks the token byte-by-byte via timing.
            if hmac.compare_digest(auth_header, f"Bearer {token}"):
                return await call_next(request)
            # RFC 6750: say which scheme is expected; flag a presented-but-bad
            # credential as invalid_token (a missing one gets no error code).
            challenge = f'Bearer realm="{AUTH_REALM}"'
            if auth_header:
                challenge += ', error="invalid_token"'
            return Response(
                "Unauthorized", status_code=401, headers={"WWW-Authenticate": challenge}
            )

    return BearerAuthMiddleware


def _attach_auth_middleware(app, token: str) -> None:
    """Attach Bearer auth to *app*, or refuse to start.

    A token that is configured but not enforced is worse than no token at all:
    every config- and grep-level check passes while the server stays wide open.
    So this does not treat "no exception was raised" as proof of attachment —
    it reads the ASGI stack back and confirms the middleware actually landed.
    Any failure is fatal by design.
    """
    AuthMiddleware = _make_auth_middleware(token)
    try:
        app.add_middleware(AuthMiddleware)
    except Exception as e:  # noqa: BLE001 — any failure here must be fatal
        raise SystemExit(
            "ALFRED_HTTP_TOKEN is set but the Bearer-auth middleware could not be "
            f"attached ({e!r}). Refusing to start an unauthenticated server."
        ) from e

    attached = [mw.cls for mw in getattr(app, "user_middleware", [])]
    if AuthMiddleware not in attached:
        raise SystemExit(
            "ALFRED_HTTP_TOKEN is set but the Bearer-auth middleware is absent from "
            f"the ASGI stack after add_middleware() (stack: {[c.__name__ for c in attached]}). "
            "Refusing to start an unauthenticated server."
        )


@contextlib.contextmanager
def _no_session_idle_expiry():
    """Disable 4.x's streamable-HTTP session idle expiry while the app is built.

    ``http_app(session_idle_timeout=None)`` does NOT mean "never": None falls
    back to ``fastmcp.settings.http_session_idle_timeout`` ("auto", the SDK's
    1800 s). The only way to get 3.x's no-expiry behaviour is a None setting,
    which is read once, at app construction, so it is set for that call only.
    """
    import fastmcp

    settings = fastmcp.settings
    if not hasattr(settings, "http_session_idle_timeout"):
        yield
        return
    previous = settings.http_session_idle_timeout
    settings.http_session_idle_timeout = None
    try:
        yield
    finally:
        settings.http_session_idle_timeout = previous


def build_http_app(mcp) -> object:
    """Build the streamable-http ASGI app, with 4.x-only options behind a gate."""
    from alfred.mcp import compat

    if compat.http_app_accepts("host_origin_protection", "session_idle_timeout"):
        with _no_session_idle_expiry():
            return mcp.http_app(transport="streamable-http", host_origin_protection=False)
    return mcp.http_app(transport="streamable-http")


def build_http_server(deps) -> object:
    """Construct the HTTP vault server (no tasks, no skills) without serving it."""
    from alfred.mcp.app import build_server
    from alfred.mcp.tools import register_tools

    return build_server(
        SERVER_NAME,
        instructions=INSTRUCTIONS,
        register=lambda mcp, tasks_on: register_tools(mcp, deps, enable_tasks=False),
        enable_tasks=False,
    )


def run_server(config_path: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the FastMCP HTTP/SSE server. Blocks until interrupted."""
    try:
        import fastmcp  # noqa: F401
        import uvicorn
    except ImportError:
        raise SystemExit("fastmcp not installed. Run: uv pip install fastmcp")

    from alfred.config import AlfredConfig
    from alfred.mcp import compat
    from alfred.mcp.server import deps_from_config

    compat.warn_if_worktree_install()
    cfg = AlfredConfig.load(config_path)
    from alfred.core import llm_meter
    llm_meter.configure("mcp-" + llm_meter.instance_from_config(config_path))
    mcp = build_http_server(deps_from_config(cfg))

    # Build the ASGI app explicitly rather than letting mcp.run() own it, so the
    # auth middleware can be attached to a real app and verified before we bind.
    app = build_http_app(mcp)

    # Optional Bearer-token authentication. Unset -> open (documented mode). But SET is
    # all-or-nothing: a set-but-empty token must never degrade to open, because that is
    # exactly how it happens in practice — Environment="ALFRED_HTTP_TOKEN=${SECRET}" with
    # SECRET unset expands to "" and the operator believes the door is locked.
    http_token = os.environ.get("ALFRED_HTTP_TOKEN")
    if http_token is not None and not http_token.strip():
        raise SystemExit(
            "ALFRED_HTTP_TOKEN is set but empty/whitespace. Refusing to start: a "
            "configured-but-blank token reads as 'auth on' to every config check while "
            "serving unauthenticated. Unset it to run open, or give it a real value."
        )
    if http_token:
        _attach_auth_middleware(app, http_token)  # fatal if it cannot be enforced
        log.info("mcp.auth_enabled", host=host, port=port)
    else:
        log.warning("mcp.auth_disabled", host=host, port=port)

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    _config = os.environ.get("ALFRED_CONFIG") or str(Path(__file__).parents[3] / "config.yaml")
    # Host/port are overridable so the unit can bind the tailnet interface for
    # laptop access. Defaults stay loopback: widening the bind has to be a
    # deliberate act, and it must be paired with ALFRED_HTTP_TOKEN — otherwise
    # the vault's whole query surface is served to the network unauthenticated.
    _host = os.environ.get("ALFRED_HTTP_HOST", "127.0.0.1")
    _port = int(os.environ.get("ALFRED_HTTP_PORT", "8765"))
    if _host != "127.0.0.1" and not os.environ.get("ALFRED_HTTP_TOKEN"):
        raise SystemExit(
            f"ALFRED_HTTP_HOST={_host} is non-loopback but ALFRED_HTTP_TOKEN is unset. "
            "Refusing to serve the vault to the network without auth."
        )
    run_server(Path(_config), host=_host, port=_port)
