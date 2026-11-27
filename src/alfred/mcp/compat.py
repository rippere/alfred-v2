"""Feature probes that let one MCP codebase run on fastmcp 3.2.4 and 4.x.

``src/`` is installed editable into BOTH the daemons' ``.venv`` (fastmcp 3.2.4)
and the MCP-only ``.venv-mcp`` (fastmcp 4.x). Any 4.x-only import that escapes
these gates breaks the 3.2.4 servers, so every 4.x feature is reached through a
probe here and imported lazily behind it.

Probe the exact modules the feature needs, never a neighbour. In particular
``fastmcp.utilities.tasks`` already resolves in the 3.2.4 ``.venv`` (an orphaned
file left by fastmcp-slim 3.3.1), so probing it would report tasks available on
a stack that cannot run them.
"""
from __future__ import annotations

import importlib.util
import inspect
from functools import lru_cache

# Modules whose presence means the feature can actually run.
TASKS_MODULE = "fastmcp_tasks"
SKILLS_MODULE = "fastmcp.skills.provider"


def _module_resolves(name: str) -> bool:
    """True iff ``name`` is importable. A missing parent package counts as absent.

    ``find_spec("a.b.c")`` imports ``a.b`` first and raises ModuleNotFoundError
    when it is missing (e.g. ``fastmcp.skills`` on 3.2.4), so that is treated the
    same as the module itself being missing.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def tasks_available() -> bool:
    """SEP-2663 background tasks need the ``fastmcp_tasks`` package (fastmcp[tasks] 4.x)."""
    return _module_resolves(TASKS_MODULE)


def skills_available() -> bool:
    """SEP-2640 skills need ``fastmcp.skills.provider`` (fastmcp 4.x)."""
    return _module_resolves(SKILLS_MODULE)


@lru_cache(maxsize=1)
def fastmcp_major() -> int:
    """Major version of the installed fastmcp, or 0 when it can't be read."""
    try:
        from importlib.metadata import version

        return int(version("fastmcp").split(".", 1)[0])
    except Exception:  # noqa: BLE001 - an unreadable version is "unknown", not fatal
        return 0


def http_app_accepts(*kwargs: str) -> bool:
    """True iff ``FastMCP.http_app`` takes every keyword in ``kwargs``.

    ``host_origin_protection`` and ``session_idle_timeout`` exist from 4.x on;
    3.2.4's http_app rejects them with TypeError.
    """
    import fastmcp

    params = inspect.signature(fastmcp.FastMCP.http_app).parameters
    return all(k in params for k in kwargs)
