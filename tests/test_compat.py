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


# ---------------------------------------------------------------------------
# Instructions only name resources that are actually served (compat-2 / TS-3)
# ---------------------------------------------------------------------------


def _servers():
    from alfred.mcp.meta_server import build_meta_server
    from alfred.mcp.server_http import build_http_server

    deps = ToolDeps(cfg=object(), state_store=object(), engine=object())
    return {
        "vault": build_vault_server(deps, enable_tasks=False),
        "meta": build_meta_server({}, [], []),
        "http": build_http_server(deps),
    }


@pytest.mark.parametrize("which", ["vault", "meta", "http"])
def test_instructions_never_name_a_resource_the_server_does_not_serve(which):
    import re

    mcp = _servers()[which]

    async def go():
        async with fastmcp.Client(mcp) as c:
            return {str(r.uri) for r in await c.list_resources()}

    served = asyncio.run(go())
    named = set(re.findall(r"skill://[^\s)]+", mcp.instructions or ""))
    assert named <= served, f"{which}: instructions name unserved {sorted(named - served)}"
    if which in ("vault", "meta") and compat.skills_available():
        assert named, f"{which}: skills are served but the instructions don't point at them"
    if not compat.skills_available():
        assert not named


def test_skills_hint_is_only_added_with_the_provider(monkeypatch):
    from alfred.mcp import server

    monkeypatch.setattr(compat, "skills_available", lambda: False)
    mcp = build_vault_server(ToolDeps(cfg=object(), state_store=object(), engine=object()),
                             enable_tasks=False)
    assert mcp.instructions == server.INSTRUCTIONS
    assert "skill://" not in mcp.instructions


# ---------------------------------------------------------------------------
# A tasks request that can't be honoured is logged (compat-3)
# ---------------------------------------------------------------------------


def test_tasks_requested_without_fastmcp_tasks_logs_a_warning(monkeypatch):
    """ALFRED_MCP_TASKS=1 on a stack without fastmcp_tasks must not be silent."""
    import structlog

    monkeypatch.setenv("ALFRED_MCP_TASKS", "1")
    monkeypatch.setattr(compat, "tasks_available", lambda: False)
    with structlog.testing.capture_logs() as logs:
        mcp = build_vault_server(ToolDeps(cfg=object(), state_store=object(), engine=object()))
    assert [e for e in logs if e["event"] == "mcp.tasks_unavailable"], logs
    assert len(asyncio.run(mcp.list_tools())) == 7


# ---------------------------------------------------------------------------
# Install-location precheck before a live repoint (compat-1 / http-ops-1)
# ---------------------------------------------------------------------------


def test_install_problem_accepts_the_checkout_it_runs_from(tmp_path):
    assert compat.install_problem(tmp_path, package_dir=tmp_path / "src" / "alfred") is None


def test_install_problem_flags_a_worktree_editable_install(tmp_path):
    wt = tmp_path / ".claude" / "worktrees" / "feat" / "src" / "alfred"
    problem = compat.install_problem(tmp_path, package_dir=wt)
    assert problem is not None
    assert "worktree" in problem
    assert f"--no-deps -e {tmp_path.resolve()}" in problem


def test_install_check_cli_exits_nonzero_when_alfred_is_elsewhere(tmp_path, capsys):
    assert compat.main([str(tmp_path)]) == 1
    assert "[fail]" in capsys.readouterr().err


def test_install_check_cli_passes_for_the_imported_checkout(capsys):
    root = compat.alfred_package_dir().parents[1]
    assert compat.main([str(root)]) == 0


def test_server_start_warns_when_running_worktree_code(monkeypatch, tmp_path):
    import structlog

    monkeypatch.setattr(compat, "alfred_package_dir",
                        lambda: tmp_path / ".claude" / "worktrees" / "x" / "src" / "alfred")
    with structlog.testing.capture_logs() as logs:
        compat.warn_if_worktree_install()
    assert [e for e in logs if e["event"] == "mcp.alfred_from_worktree"]


def test_rollout_runbook_reinstalls_before_any_repoint():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "deploy" / "MCP-ROLLOUT.md").read_text()
    gate0 = text.index("Gate 0")
    assert text.index("--no-deps -e /home/rippere/alfred-v2") > gate0
    assert text.index("python -m alfred.mcp.compat") < text.index("## Repoint order")
