"""Test bootstrap: make src/ importable without requiring an editable install."""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pytest


@pytest.fixture(autouse=True)
def _fresh_ollama_guard():
    """Each test starts with no cached "this model runs locally" answers."""
    from alfred.core import ollama_guard

    ollama_guard.reset()
    yield
    ollama_guard.reset()


@pytest.fixture(autouse=True)
def _no_machine_spark_env(tmp_path, monkeypatch):
    """No test reads this machine's ~/.config/spark/env or SPARK_* variables, so a
    local run behaves like CI. A test that loads a Spark vault sets SPARK_BASE_URL."""
    for name in ("SPARK_API_KEY", "SPARK_BASE_URL", "SPARK_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("alfred.config.SPARK_ENV_PATH", tmp_path / "no-spark-env")


@pytest.fixture(autouse=True)
def _fresh_spark_breaker():
    from alfred.core import local_llm

    local_llm.reset_spark_breaker()
    yield
    local_llm.reset_spark_breaker()


class FakeOllama:
    """A real HTTP server on 127.0.0.1 that answers like Ollama.

    Records every request as (path, json body). The path is whatever the
    client sent on the request line, so a request that came through it as a
    proxy shows up with an absolute URI ("http://127.0.0.1:N/api/chat").
    """

    def __init__(self) -> None:
        import json as _json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from urllib.parse import urlsplit

        self.requests: list[tuple[str, dict]] = []
        self.show_status = 200
        self.show_reply: dict = {"details": {"format": "gguf"}, "capabilities": ["completion"]}
        fake = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = _json.loads(raw or b"{}")
                except ValueError:
                    body = {}
                fake.requests.append((self.path, body))
                route = urlsplit(self.path).path
                status, reply = 200, {}
                if route == "/api/show":
                    status, reply = fake.show_status, fake.show_reply
                elif route == "/api/chat":
                    reply = {"message": {"role": "assistant", "content": "ok"}}
                elif route == "/api/embeddings":
                    reply = {"embedding": [0.1, 0.2, 0.3]}
                else:
                    status, reply = 404, {"error": "not found"}
                data = _json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True,
        )
        self._thread.start()

    @property
    def paths(self) -> list[str]:
        return [path for path, _ in self.requests]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def fake_ollama():
    """Factory: each call starts another FakeOllama; all are stopped after the test."""
    servers: list[FakeOllama] = []

    def _start() -> FakeOllama:
        server = FakeOllama()
        servers.append(server)
        return server

    yield _start
    for server in servers:
        server.close()


@pytest.fixture(autouse=True)
def _no_live_vault_corruption_alerts(tmp_path, monkeypatch):
    """Keep LanceDBStore's quarantine alert out of the real vault inbox.

    The quarantine tests trigger a genuine auto-quarantine, and the alert path
    used to be the live /mnt/external/obsidian-vault/inbox — so every test run
    left a fake "LanceDB corruption" note that the curator then ingested.
    Point it at a per-test directory that does not exist (the alert is a no-op
    when its inbox is missing).
    """
    from alfred.store import lancedb_store

    monkeypatch.setattr(
        lancedb_store, "CORRUPTION_ALERT_INBOX", tmp_path / "no-live-inbox", raising=True
    )


@pytest.fixture(autouse=True)
def _no_live_llm_meter(tmp_path, monkeypatch):
    """Keep test calls out of the real per-call model meter (~/.local/share/alfred/llm-usage)."""
    monkeypatch.setenv("ALFRED_LLM_METER_DIR", str(tmp_path / "llm-meter"))
