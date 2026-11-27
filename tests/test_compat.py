"""Version gates: the same src/ runs on fastmcp 3.2.4 (.venv) and 4.x (.venv-mcp).

The daemons' .venv carries an orphaned fastmcp.utilities.tasks from
fastmcp-slim 3.3.1, so a probe on that module would report tasks available on a
stack that cannot run them. These tests pin the probes to the right modules
and prove the 3.2.4 build path never reaches a 4.x-only API.
"""
from __future__ import annotations

import asyncio
import importlib.util

import fastmcp
import pytest

from alfred.mcp import compat
from alfred.mcp.server import build_vault_server
from alfred.mcp.tools import ToolDeps

IS_V3 = compat.fastmcp_major() == 3
IS_V4 = compat.fastmcp_major() >= 4


def _spec(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ImportError:
        return False


def test_probes_track_the_feature_modules_not_their_neighbours():
    assert compat.tasks_available() == _spec("fastmcp_tasks")
    assert compat.skills_available() == _spec("fastmcp.skills.provider")


@pytest.mark.skipif(not IS_V3, reason="fastmcp 3.x stack only")
def test_v3_reports_no_tasks_or_skills_even_with_orphaned_utilities_tasks():
    assert not compat.tasks_available()
    assert not compat.skills_available()
    # The trap the gate avoids: on the live .venv this neighbour resolves.
    if _spec("fastmcp.utilities.tasks"):
        assert not compat.tasks_available()


@pytest.mark.skipif(not IS_V4, reason="fastmcp 4.x stack only")
def test_v4_reports_tasks_and_skills():
    assert compat.tasks_available()
    assert compat.skills_available()


def test_missing_parent_package_counts_as_absent():
    assert compat._module_resolves("alfred_no_such_pkg.sub.mod") is False


def test_http_app_kwarg_gate_matches_the_installed_signature():
    expected = IS_V4
    assert compat.http_app_accepts("host_origin_protection", "session_idle_timeout") is expected


@pytest.mark.skipif(not IS_V3, reason="fastmcp 3.x stack only")
def test_v3_build_with_tasks_requested_degrades_to_plain_tools(monkeypatch):
    """ALFRED_MCP_TASKS=1 on 3.2.4 must not pass task= or need add_extension."""
    monkeypatch.setenv("ALFRED_MCP_TASKS", "1")
    assert not hasattr(fastmcp.FastMCP, "add_extension")

    seen_task_kwargs = []
    real_tool = fastmcp.FastMCP.tool

    def spy(self, *a, **kw):
        if "task" in kw:
            seen_task_kwargs.append(kw["task"])
        return real_tool(self, *a, **kw)

    monkeypatch.setattr(fastmcp.FastMCP, "tool", spy)
    mcp = build_vault_server(ToolDeps(cfg=object(), state_store=object(), engine=object()))

    assert seen_task_kwargs == [], "task= reached fastmcp 3.2.4"
    tools = asyncio.run(mcp.list_tools())
    assert len(tools) == 7


def test_server_modules_import_without_4x_only_modules_on_3x():
    """Importing the server modules must not import a 4.x-only package."""
    import sys

    for mod in ("alfred.mcp.server", "alfred.mcp.meta_server", "alfred.mcp.server_http",
                "alfred.mcp.app", "alfred.mcp.compat", "alfred.mcp.tools"):
        importlib.import_module(mod)
    if IS_V3:
        assert "fastmcp_tasks" not in sys.modules
        assert "fastmcp.skills" not in sys.modules
