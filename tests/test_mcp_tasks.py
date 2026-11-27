"""SEP-2663 background tasks on vault_query: gated, off by default.

fastmcp 4.x (fastmcp_tasks) only; skipped on 3.2.4. ALFRED_MCP_TASKS=1 is set
inside individual tests via monkeypatch and never leaks out of them.
"""
from __future__ import annotations

import asyncio

import fastmcp
import pytest

from alfred.mcp import app, compat
from alfred.mcp.meta_server import build_meta_server
from alfred.mcp.server import build_vault_server
from alfred.mcp.server_http import build_http_app, build_http_server
from alfred.mcp.tools import ToolDeps, register_tools

pytestmark = pytest.mark.skipif(not compat.tasks_available(), reason="fastmcp_tasks (4.x) only")

TASKS_EXTENSION = "io.modelcontextprotocol/tasks"


class _Result:
    hits: list = []
    answer = "stub answer"
    wiki_hit = None


class _Engine:
    def query(self, text, opts):
        return _Result()


class _Store:
    class state:
        memory: dict = {}

    def load(self):
        return self.state

    def save(self, **kw):
        pass


def _deps() -> ToolDeps:
    return ToolDeps(cfg=object(), state_store=_Store(), engine=_Engine())


def _extensions(mcp) -> set[str]:
    return set(getattr(mcp, "_extensions", {}) or {})


def test_tasks_are_off_by_default(monkeypatch):
    monkeypatch.delenv("ALFRED_MCP_TASKS", raising=False)
    mcp = build_vault_server(_deps())
    assert TASKS_EXTENSION not in _extensions(mcp)

    async def go():
        async with fastmcp.Client(mcp) as c:
            return c.server_capabilities

    caps = asyncio.run(go())
    assert TASKS_EXTENSION not in (caps.extensions or {})


def test_env_flag_enables_task_on_vault_query_only(monkeypatch):
    from fastmcp_tasks import call_tool_task
    from fastmcp.exceptions import ToolError

    monkeypatch.setenv("ALFRED_MCP_TASKS", "1")
    mcp = build_vault_server(_deps())
    assert TASKS_EXTENSION in _extensions(mcp)

    async def go():
        async with fastmcp.Client(mcp) as c:
            proto = c.protocol_version
            caps = c.server_capabilities
            task = await call_tool_task(c, "vault_query", {"query": "q", "synthesis": False})
            tasked = (await task.result()).data
            inline = (await c.call_tool("vault_query", {"query": "q"})).data
            with pytest.raises(ToolError):
                await call_tool_task(c, "vault_feedback", {"path": "a.md", "signal": 0})
            return proto, caps, task.task_id, tasked, inline

    proto, caps, task_id, tasked, inline = asyncio.run(go())
    assert proto == "2026-07-28"
    assert TASKS_EXTENSION in (caps.extensions or {})
    assert task_id
    expected = {"answer": "stub answer", "sources": [], "wiki_hit": None}
    assert tasked == expected
    assert inline == expected, "foreground call_tool must still return inline"


def test_flag_values_other_than_1_leave_tasks_off(monkeypatch):
    for value in ("0", "true", "yes", ""):
        monkeypatch.setenv("ALFRED_MCP_TASKS", value)
        assert TASKS_EXTENSION not in _extensions(build_vault_server(_deps()))


def test_tasks_extension_is_pinned_to_memory_docket(monkeypatch):
    monkeypatch.delenv("FASTMCP_DOCKET_URL", raising=False)
    ext = app.make_tasks_extension()
    assert ext.docket_settings.url == "memory://"
    assert ext.docket_settings.concurrency == 1
    assert ext.docket_settings.redelivery_timeout == app.TASKS_REDELIVERY_TIMEOUT


def test_factory_refuses_a_non_memory_docket_url(monkeypatch):
    monkeypatch.setenv("FASTMCP_DOCKET_URL", "redis://user:secret@example.invalid:6379/0")
    with pytest.raises(app.TaskConfigError) as excinfo:
        build_vault_server(_deps(), enable_tasks=True)
    assert "secret" not in str(excinfo.value), "the configured URL must not be echoed"


def test_factory_refuses_a_task_tool_when_tasks_are_disabled():
    """HTTP/meta can never declare task=True and crash-loop in the lifespan."""
    def register(mcp, tasks_on):
        return register_tools(mcp, _deps(), enable_tasks=True)  # ignores tasks_on

    with pytest.raises(app.TaskConfigError):
        app.build_server("alfred", register=register, enable_tasks=False)


@pytest.mark.parametrize("build", ["vault", "meta", "http"])
def test_servers_without_tasks_start_cleanly(build, monkeypatch):
    """No task tool means no TasksExtension and a clean lifespan start."""
    monkeypatch.delenv("ALFRED_MCP_TASKS", raising=False)
    if build == "vault":
        mcp = build_vault_server(_deps(), enable_tasks=False)
    elif build == "meta":
        mcp = build_meta_server({}, [], [])
    else:
        mcp = build_http_server(_deps())
    assert TASKS_EXTENSION not in _extensions(mcp)

    from starlette.testclient import TestClient

    with TestClient(build_http_app(mcp)) as client:  # runs the full lifespan
        resp = client.get("/mcp")
    assert resp.status_code < 500
