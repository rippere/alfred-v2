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
import sys
from functools import lru_cache
from pathlib import Path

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


# ---------------------------------------------------------------------------
# Install-location precheck (run before repointing a live server at a venv)
# ---------------------------------------------------------------------------

#: Where git worktrees of this repo live. Code imported from here is a feature
#: branch that a ``git worktree remove`` deletes out from under the process.
WORKTREE_MARKER = "/.claude/worktrees/"


def alfred_package_dir() -> Path:
    """Directory of the ``alfred`` package this interpreter actually imports."""
    import alfred

    return Path(alfred.__file__).resolve().parent


def install_problem(expected_root: Path | str | None = None, package_dir: Path | None = None) -> str | None:
    """Why the imported ``alfred`` is not the checkout a live server should run, or None.

    ``expected_root`` is the repo checkout the server runs from (its systemd
    WorkingDirectory; default: the current directory). The package must be
    ``<expected_root>/src/alfred``. A venv whose editable install still points
    at a feature worktree fails here: it would serve frozen branch code and die
    with ModuleNotFoundError once the worktree is removed.
    """
    root = Path(expected_root if expected_root is not None else Path.cwd()).resolve()
    pkg = (package_dir or alfred_package_dir()).resolve()
    want = root / "src" / "alfred"
    if pkg == want:
        return None
    hint = (
        f"alfred is imported from {pkg}, not {want}. Re-point the editable install: "
        f"uv pip install --python {sys.executable} --no-deps -e {root}"
    )
    if WORKTREE_MARKER in pkg.as_posix():
        hint += " (it points at a git worktree, which disappears on `git worktree remove`)"
    return hint


def warn_if_worktree_install() -> None:
    """Log a warning at server startup when ``alfred`` comes from a git worktree."""
    pkg = alfred_package_dir()
    if WORKTREE_MARKER in pkg.as_posix():
        import structlog

        structlog.get_logger().warning("mcp.alfred_from_worktree", package_dir=str(pkg))


def main(argv: list[str] | None = None) -> int:
    """``python -m alfred.mcp.compat [ROOT]``: exit 1 unless alfred is ROOT/src/alfred."""
    args = sys.argv[1:] if argv is None else argv
    problem = install_problem(args[0] if args else None)
    if problem:
        print(f"[fail] {problem}", file=sys.stderr)
        return 1
    print(f"[ok] alfred imported from {alfred_package_dir()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
