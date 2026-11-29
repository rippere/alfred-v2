"""Async Ollama embedding client with connection pooling and retry."""
from __future__ import annotations

import asyncio

import httpx
import structlog

from alfred.core import llm_meter

log = structlog.get_logger()

MAX_RETRIES = 5
RETRY_BASE = 2.0
THROTTLE = 0.15   # seconds between sequential embed calls


class EmbeddingBackendUnavailable(RuntimeError):
    """The embedding backend could not be reached.

    Distinct from embed() returning None, which means "skip this one chunk, the
    text is too long" — a permanent property of the input. Callers must treat
    this as "the work is undone" and leave their state untouched, exactly as
    alfred.core.local_llm.LocalLLMUnavailable does for completions.
    """


class OllamaEmbedder:
    def __init__(self, base_url: str, model: str) -> None:
        self.url = f"{base_url}/api/embeddings"
        self.model = model
        self._http: httpx.AsyncClient | None = None

    async def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=60.0)
        return self._http

    async def close(self) -> None:
        if self._http and not self._http.is_closed:
            await self._http.aclose()

    async def embed(self, text: str) -> list[float] | None:
        client = await self._client()
        last_error = "no attempt made"
        with llm_meter.Call(
            kind="embed", model=self.model, endpoint=self.url,
            caller=llm_meter.caller(2), prompt_chars=len(text),
        ) as call:
            for attempt in range(MAX_RETRIES):
                call.attempt()
                try:
                    resp = await client.post(self.url, json={"model": self.model, "prompt": text})
                    resp.raise_for_status()
                    vec = resp.json()["embedding"]
                    call.ok()
                    return vec
                except httpx.HTTPStatusError as e:
                    detail = e.response.text[:200]
                    if "input length exceeds" in detail:
                        log.warning("ollama.embed_skip_too_long", chars=len(text))
                        call.fail("input too long")
                        return None
                    last_error = f"http {e.response.status_code}"
                    delay = RETRY_BASE * (2 ** attempt)
                    log.warning("ollama.embed_retry", attempt=attempt + 1, error=str(e), delay=delay)
                    await asyncio.sleep(delay)
                except (httpx.ConnectError, httpx.TimeoutException) as e:
                    last_error = type(e).__name__
                    delay = RETRY_BASE * (2 ** attempt)
                    log.warning("ollama.embed_retry", attempt=attempt + 1, error=str(e), delay=delay)
                    await asyncio.sleep(delay)
            log.error("ollama.embed_failed", retries=MAX_RETRIES)
            call.fail(f"gave up: {last_error}")
            # Raise rather than return None. None already means "skip this chunk,
            # it is too long" — a legitimate, permanent property of the text. A
            # dead backend is neither, and conflating the two let the surveyor
            # treat an outage as "this file has no embeddable content": it deleted
            # the file's existing vectors as stale, wrote FileState(chunk_ids=[]),
            # and because the md5 then matched, _compute_diff never looked at the
            # file again. Silent, permanent loss of that file from search.
            raise EmbeddingBackendUnavailable(
                f"Ollama embeddings at {self.url} unreachable after {MAX_RETRIES} retries"
            )

    async def embed_batch(self, texts: list[str]) -> list[list[float] | None]:
        results = []
        for text in texts:
            vec = await self.embed(text)
            results.append(vec)
            await asyncio.sleep(THROTTLE)
        return results
