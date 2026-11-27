"""stdio servers keep stdout for JSON-RPC only.

structlog is never configured in this codebase, so it prints to stdout by
default. On a stdio MCP server that is the protocol stream: a single log line
(a startup notice, a record_failure() inside a tool body) reaches the client as
an unparseable frame. Observed before the fix: with ALFRED_MCP_TASKS=1 the
startup "mcp.tasks_enabled" line made the 4.x client raise a JSON-RPC
ValidationError. The stdio entrypoints now send structlog to stderr first.
"""
from __future__ import annotations

from pathlib import Path

import fastmcp
import pytest
import structlog
import yaml

from alfred.mcp import meta_server, server


@pytest.fixture
def restore_structlog():
    saved = structlog.get_config()
    yield
    structlog.configure(**saved)


def _probe_run(self, *args, **kwargs):
    """Stands in for FastMCP.run: logs the way a tool body would."""
    structlog.get_logger().warning("stdio.probe_line")
    from alfred.core.failures import record_failure

    record_failure("stdio.probe_failure", error="boom")


def _cfg(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    vault.mkdir()
    (tmp_path / "data").mkdir()
    path = tmp_path / "config-test.yaml"
    path.write_text(f"vault:\n  path: {vault}\ndata_dir: {tmp_path / 'data'}\n")
    return path


def test_vault_stdio_server_logs_to_stderr(tmp_path, monkeypatch, capsys, restore_structlog):
    monkeypatch.setattr(fastmcp.FastMCP, "run", _probe_run)
    server.run_server(_cfg(tmp_path))
    out, err = capsys.readouterr()
    assert "stdio.probe" not in out, f"log output on the protocol stream: {out!r}"
    assert "stdio.probe_line" in err and "stdio.probe_failure" in err


def test_meta_stdio_server_logs_to_stderr(tmp_path, monkeypatch, capsys, restore_structlog):
    meta = tmp_path / "config-meta.yaml"
    meta.write_text(yaml.safe_dump({"vaults": [{"name": "v", "config": str(_cfg(tmp_path))}]}))
    monkeypatch.setattr(fastmcp.FastMCP, "run", _probe_run)
    meta_server.run_meta_server(meta)
    out, err = capsys.readouterr()
    assert "stdio.probe" not in out, f"log output on the protocol stream: {out!r}"
    assert "stdio.probe_line" in err
