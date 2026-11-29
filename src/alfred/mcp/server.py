"""Alfred MCP stdio server — exposes vault tools to Claude Code and other MCP clients.

Tool bodies live in alfred.mcp.tools (shared with the HTTP and meta servers);
this module only owns the stdio transport specifics.

Version notes (see alfred.mcp.compat): the same code runs on fastmcp 3.2.4 and
4.x. On 4.x it also serves skills (skill://vault-playbook/SKILL.md and
skill://inbox-drop/SKILL.md) and, only when ALFRED_MCP_TASKS=1, offers
vault_query as a SEP-2663 background task. Tasks are OFF by default.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import structlog

log = structlog.get_logger()

SERVER_NAME = "alfred"
SKILLS_DIR = Path(__file__).parent / "skills"
VAULT_SKILLS_ROOTS = (SKILLS_DIR / "vault", SKILLS_DIR / "common")

# Sent in the initialize result, so it reaches clients that ignore the skills
# extension too. Keep it short: it lands in every session's context.
INSTRUCTIONS = (
    "Alfred vault server: the MAIN knowledge vault only (not the satellite vaults).\n"
    "Synthesis is local and slow; pass synthesis=False when you only need sources."
)
#: Appended to INSTRUCTIONS only when the skills provider is actually served (4.x).
SKILLS_HINT = "Read skill://vault-playbook/SKILL.md for the tool ladder before heavy use."

TASKS_ENV = "ALFRED_MCP_TASKS"


def tasks_requested() -> bool:
    """ALFRED_MCP_TASKS=1 opts vault_query into background tasks. Default OFF."""
    return os.environ.get(TASKS_ENV) == "1"


def deps_from_config(cfg: Any) -> Any:
    """Build the ToolDeps a single-vault server binds to."""
    from alfred.mcp.tools import ToolDeps
    from alfred.query.engine import QueryEngine
    from alfred.store.state import StateStore

    state_store = StateStore(cfg.state_path)
    state_store.load()
    return ToolDeps(cfg=cfg, state_store=state_store, engine=QueryEngine(cfg))


def build_vault_server(deps: Any, *, enable_tasks: bool | None = None) -> Any:
    """Construct the stdio vault server over ``deps`` without running it.

    ``enable_tasks=None`` reads ALFRED_MCP_TASKS; tasks additionally require
    fastmcp_tasks to be installed (4.x), and are never enabled on 3.2.4. The
    raw request goes to build_server, which is the one gate: it decides, and
    logs ``mcp.tasks_unavailable`` when a request can't be honoured.
    """
    from alfred.mcp.app import build_server
    from alfred.mcp.tools import register_tools

    want_tasks = tasks_requested() if enable_tasks is None else enable_tasks

    return build_server(
        SERVER_NAME,
        instructions=INSTRUCTIONS,
        skills_hint=SKILLS_HINT,
        register=lambda mcp, tasks_on: register_tools(mcp, deps, enable_tasks=tasks_on),
        skills_roots=VAULT_SKILLS_ROOTS,
        enable_tasks=want_tasks,
    )


def run_server(config_path: Path) -> None:
    """Start the FastMCP stdio server. Blocks until EOF."""
    try:
        import fastmcp  # noqa: F401
    except ImportError:
        raise SystemExit("fastmcp not installed. Run: uv pip install fastmcp")

    from alfred.config import AlfredConfig
    from alfred.mcp import compat
    from alfred.mcp.app import log_to_stderr

    log_to_stderr()  # before anything can log: stdout is the protocol stream
    compat.warn_if_worktree_install()
    cfg = AlfredConfig.load(config_path)
    from alfred.core import llm_meter
    llm_meter.configure("mcp-" + llm_meter.instance_from_config(config_path))
    mcp = build_vault_server(deps_from_config(cfg))
    mcp.run(transport="stdio")


if __name__ == "__main__":
    _config = os.environ.get("ALFRED_CONFIG") or str(Path(__file__).parents[3] / "config.yaml")
    run_server(Path(_config))
