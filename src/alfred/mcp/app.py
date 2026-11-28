"""The single place a FastMCP server is constructed for Alfred.

Every Alfred MCP surface (stdio vault server, meta fan-out, HTTP) builds its
server through :func:`build_server`, which owns the version-sensitive wiring:

* **Tasks (SEP-2663, fastmcp 4.x only).** A tool declared ``task=True`` with no
  tasks extension registered makes the 4.x lifespan raise RuntimeError at
  startup, which under ``Restart=on-failure`` is a crash loop. So the factory
  adds ``TasksExtension`` exactly when a registered tool is task-enabled, and
  refuses a task tool outright when tasks were not enabled for this server.
* **Docket backend.** Tasks only ever run on the in-process ``memory://``
  backend. A ``FASTMCP_DOCKET_URL`` from the environment (or a ``.env`` in the
  CWD, which fastmcp_tasks reads) pointing anywhere else is refused at startup
  instead of silently shipping tool arguments to an external queue.
* **Skills (SEP-2640, fastmcp 4.x only).** ``SkillsDirectoryProvider`` is added
  only when the 4.x skills module resolves; on 3.2.4 the skill folders are inert.
  A server's ``skills_hint`` (the instruction line naming its skill:// URI) is
  appended to the instructions only when the provider really is added, so a
  3.2.4 server never points clients at a resource it does not serve.

Everything 4.x-only is imported lazily behind :mod:`alfred.mcp.compat` probes.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import structlog

from alfred.mcp import compat

log = structlog.get_logger()

MEMORY_DOCKET_URL = "memory://"

#: One task at a time, matching the QUERY_GATE's default of one slot, so queued
#: work waits in Docket rather than as parked worker threads.
TASKS_CONCURRENCY = 1

#: Docket redelivers a task whose worker went quiet for this long. It must sit
#: above the worst-case vault_query (240 s gate wait + 180 s synthesis + 60 s
#: save), or a slow but healthy query would be run a second time.
TASKS_REDELIVERY_TIMEOUT = timedelta(minutes=15)

#: ``register(mcp, enable_tasks)`` binds tools and returns the names of the tools
#: it declared ``task=True`` (empty when none).
Register = Callable[[Any, bool], Iterable[str] | None]


class TaskConfigError(RuntimeError):
    """A server's task wiring is unsafe to start with."""


def log_to_stderr() -> None:
    """Send structlog output to stderr. Call first thing in a stdio server.

    Nothing configures structlog in this codebase, so it prints to stdout by
    default, and on a stdio MCP server stdout IS the JSON-RPC stream: any log
    line (a startup notice, a record_failure() inside a tool body) arrives at
    the client as an unparseable frame. stderr goes to the client's log.
    """
    import sys

    structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))


def make_tasks_extension() -> Any:
    """Build the TasksExtension, pinned to the in-memory Docket backend.

    Refuses to start if the environment configures a different backend: the
    explicit ``url=`` below would override it anyway, but a configured Redis URL
    means someone expects tasks to be shared or persisted, and they are not.
    The configured URL is never echoed (it can carry credentials).
    """
    from fastmcp_tasks import TasksExtension
    from fastmcp_tasks.settings import DocketSettings

    configured = DocketSettings().url
    if configured != MEMORY_DOCKET_URL:
        raise TaskConfigError(
            "FASTMCP_DOCKET_URL (environment or .env) names a non-memory Docket "
            "backend. Alfred runs MCP tasks in-process only; unset it, or set "
            f"FASTMCP_ENV_FILE to a file without it. Expected {MEMORY_DOCKET_URL!r}."
        )

    ext = TasksExtension(
        url=MEMORY_DOCKET_URL,
        concurrency=TASKS_CONCURRENCY,
        redelivery_timeout=TASKS_REDELIVERY_TIMEOUT,
    )
    if ext.docket_settings.url != MEMORY_DOCKET_URL:  # belt and braces
        raise TaskConfigError("TasksExtension did not resolve to the memory:// backend")
    return ext


def build_server(
    name: str,
    *,
    register: Register,
    instructions: str | None = None,
    skills_hint: str | None = None,
    skills_roots: Sequence[Path] = (),
    enable_tasks: bool = False,
) -> Any:
    """Construct a FastMCP server, register its tools, and wire tasks/skills.

    ``enable_tasks`` is a request, honoured only when fastmcp_tasks is
    installed. ``register`` receives the effective value and must declare no
    task tool when it is False; if it does anyway, startup is refused here
    rather than crash-looping in the 4.x lifespan.

    ``skills_hint`` is appended to ``instructions`` only when skills are served.
    """
    import fastmcp

    tasks_on = bool(enable_tasks) and compat.tasks_available()
    if enable_tasks and not tasks_on:
        log.warning("mcp.tasks_unavailable", server=name, hint="fastmcp_tasks not installed")

    roots = [Path(r) for r in skills_roots]
    skills_on = bool(roots) and compat.skills_available()
    if skills_on and skills_hint:
        instructions = f"{instructions}\n{skills_hint}" if instructions else skills_hint

    mcp = fastmcp.FastMCP(name, instructions=instructions)
    task_tools = sorted(register(mcp, tasks_on) or ())

    if task_tools:
        if not tasks_on:
            raise TaskConfigError(
                f"{name}: tools {task_tools} are task-enabled but tasks are disabled "
                "for this server. Refusing to start (it would crash-loop in the lifespan)."
            )
        mcp.add_extension(make_tasks_extension())
        log.info("mcp.tasks_enabled", server=name, tools=task_tools)

    if skills_on:
        from fastmcp.skills.provider import SkillsDirectoryProvider

        mcp.add_provider(SkillsDirectoryProvider(roots))

    return mcp
