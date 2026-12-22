"""Local LLM backend — the single completion path for every daemon.

Two wire formats sit behind it, chosen by the config's `llm.api`: Ollama's
native /api/chat (the default, and what every call used before) and an
OpenAI-compatible /chat/completions (the DGX Spark). Callers pass
`**cfg.llm` and never branch on which one answered.

The Spark path is opt-in per vault and never the only path: any Spark failure
or timeout falls back to the local Ollama (`fallback_base_url` /
`fallback_model`, which cfg.llm fills from the ollama: block), and text with
twin or /mnt/external/Employment provenance goes straight to that fallback
without touching the Spark (alfred.core.provenance.must_stay_off_spark).
Every attempt, Spark or Ollama, is one line in the llm_meter JSONL with its
own endpoint and model, so `alfred llm-usage --by endpoint` shows the split.

This replaces the former Anthropic → OpenRouter → Ollama chain. That chain
failed in the worst possible way: Anthropic returned 400 ("credit balance is
too low"), OpenRouter returned 404 (deprecated model slug), and every caller
caught the exception and returned None. Callers then read None as "nothing to
classify" rather than "the backend is gone", so the curator stalled its whole
inbox while every request still reported success.

Hence the one rule this module exists to enforce:

    a backend that cannot be reached raises LocalLLMUnavailable.
    It never returns an empty result that a caller can mistake for an answer.

`alfred.core.anthropic_client` is retained only for callers that still want a
cloud path explicitly; nothing in the daemon fleet uses it.
"""
from __future__ import annotations

import json as _json
import re
import threading
import time
from collections.abc import Iterable

import httpx
import structlog

from alfred.config import LocalOnlyViolation, require_https_llm_url, spark_env
from alfred.core import llm_meter
from alfred.core.failures import record_failure
from alfred.core.ollama_guard import ModelCheckFailed, check_model_runs_here
from alfred.core.provenance import must_stay_off_spark

log = structlog.get_logger()


# Spark circuit breaker: after this many consecutive Spark failures/timeouts,
# skip the Spark (straight to Ollama) for the cool-off. complete() runs in
# to_thread, so state is lock-guarded. _clock is the test seam.
SPARK_BREAKER_THRESHOLD = 3
SPARK_BREAKER_COOLOFF_S = 600.0
_clock = time.monotonic
_breaker_lock = threading.Lock()
_breaker_failures = 0
_breaker_open_until = 0.0


def reset_spark_breaker() -> None:
    global _breaker_failures, _breaker_open_until
    with _breaker_lock:
        _breaker_failures = 0
        _breaker_open_until = 0.0


def _spark_circuit_open() -> bool:
    global _breaker_failures, _breaker_open_until
    with _breaker_lock:
        if not _breaker_open_until:
            return False
        if _clock() < _breaker_open_until:
            return True
        # Cool-off over: half-open. One more failure re-trips immediately.
        _breaker_open_until = 0.0
        _breaker_failures = SPARK_BREAKER_THRESHOLD - 1
        return False


def _spark_succeeded() -> None:
    global _breaker_failures
    with _breaker_lock:
        _breaker_failures = 0


def _spark_failed() -> None:
    global _breaker_failures, _breaker_open_until
    with _breaker_lock:
        _breaker_failures += 1
        if _breaker_failures >= SPARK_BREAKER_THRESHOLD:
            _breaker_open_until = _clock() + SPARK_BREAKER_COOLOFF_S


class LocalLLMUnavailable(RuntimeError):
    """The local backend could not be reached, or returned an unusable response.

    Callers MUST treat this as "the work is undone", not "the work produced
    nothing". Anything that consumes a completion (classify, distill,
    consolidate, summarise) has to leave its input in place and retry later.
    """


class LocalLLMBadRequest(LocalLLMUnavailable):
    """The OpenAI-compatible server answered 400 for a reason other than size.

    A rejected response_format or json_schema, an unsupported
    chat_template_kwargs, a malformed request: the setup is at fault, not this
    input, so it would fail for every input alike. It IS a LocalLLMUnavailable,
    so the call falls back to the local Ollama, and a caller that sees it
    treats it as "retry later". Logged at error level and counted in
    error_counts (local_llm.bad_request), so a broken Spark setup is loud.
    """


class LocalLLMRemoteModel(LocalLLMUnavailable, LocalOnlyViolation):
    """A local-only call named a model the local Ollama would run remotely.

    Nothing was sent. It is a LocalLLMUnavailable, so callers leave the work
    undone and retry later, and a LocalOnlyViolation, so code that asks "is
    this the carve-out refusing?" can tell. Logged at error level and counted
    (local_llm.remote_model_refused) every time, so a stalled vault is loud.
    """


class LocalLLMRequestTooLarge(RuntimeError):
    """The backend refused or cut this request because of its size.

    HTTP 400 from the OpenAI-compatible path when the server says the prompt
    plus max_tokens is over the context window (Ollama silently truncates
    instead); the server's message is kept. Other 400s are LocalLLMBadRequest.
    finish_reason "length" is the subclass LocalLLMOutputTruncated.

    Deliberately NOT a LocalLLMUnavailable, and not sent on to the fallback:
    the Spark's window is the larger one, and sending the same request again
    gets the same answer, so a caller that deferred on it would defer forever.
    Callers skip the item (or shrink it and try once more) and log it.
    """


class LocalLLMOutputTruncated(LocalLLMRequestTooLarge):
    """finish_reason "length": the answer ran out of max_tokens and is cut off.

    A LocalLLMRequestTooLarge, so callers that skip on that keep doing so. A
    caller whose answer is short and bounded can tell it apart: a sampled
    answer that ran long once need not run long again.
    """


# What vLLM (and OpenAI) say when prompt + max_tokens is over the window:
#   "This model's maximum context length is 32768 tokens. However, you requested ..."
#   "'max_tokens' ... is too large: ... This model's maximum context length is ..."
#   "The prompt (40014 tokens) is longer than the model's context length ..."
#   "Input prompt (N tokens) is too long and exceeds limit of M" / max_model_len
#   "The decoder prompt (length N) is longer than the maximum model length of M"
#     (vLLM V1's input processor)
#   code "context_length_exceeded"
# Deliberately narrow: a schema complaint about a `maxLength` keyword must not
# read as "too large", or it would skip every input for good.
_CONTEXT_LENGTH_RE = re.compile(
    r"maximum context length|maximum model length|context[ _]length|max_model_len"
    r"|\b(?:prompt|input)\b[^.]{0,60}\btoo long",
    re.IGNORECASE,
)


def _is_context_length_error(e) -> bool:
    return bool(_CONTEXT_LENGTH_RE.search(f"{getattr(e, 'message', '')} {getattr(e, 'body', '')}"))


# Qwen3 reasons inside <think> when the server has no reasoning parser, so any
# reasoning lands in the content. An unclosed tag means it ran out mid-way.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def complete(
    system: str,
    user: str,
    *,
    base_url: str,
    model: str,
    api: str = "ollama",
    api_key_env: str | None = None,
    json_mode: bool = False,
    schema: dict | None = None,
    max_tokens: int = 2048,
    timeout: float = 180.0,
    local_only: bool = False,
    allow_spark: bool = False,
    spark_timeout: float | None = None,
    fallback_base_url: str | None = None,
    fallback_model: str | None = None,
    ollama_system_prefix: str = "",
    ollama_extra_tokens: int = 0,
    provenance: Iterable[str | None] = (),
) -> str:
    """Run one completion and return the assistant's text.

    json_mode asks the backend to constrain decoding to valid JSON, which is
    what the classifier paths want — it removes the need to strip ``` fences
    off a model's prose and then hope json.loads survives it. schema narrows
    that to an exact shape on the OpenAI path; Ollama keeps format=json, so its
    requests are byte-for-byte what they were before the flag existed.

    api="openai" sends to the Spark first. Any LocalLLMUnavailable from it
    (unreachable, timeout after min(timeout, spark_timeout), 401/5xx, a
    setup 400, an unparseable reply) falls back to the local Ollama at
    fallback_base_url / fallback_model. So does text with twin or
    /mnt/external/Employment provenance, in the prompt or in `provenance`
    (paths, frontmatter the caller knows the prompt came from), and that text
    never reaches the Spark at all. With no fallback configured, the Spark's
    error propagates.

    local_only (a local-only vault's cfg.llm sets it) asks the local Ollama,
    before each Ollama send, whether the model runs there; see
    alfred.core.ollama_guard. A local-only call may use the Spark only with
    allow_spark (the vault file's llm.allow_spark).

    Raises LocalLLMUnavailable when no backend answered; LocalLLMRemoteModel
    (a LocalLLMUnavailable) when local_only and the Ollama model would run
    remotely; LocalLLMRequestTooLarge / LocalLLMOutputTruncated from the
    Spark as described there. Never returns "" to signal failure.
    """
    who = _who()
    # Ollama gets exactly the messages it always has; the Spark path drops an
    # empty system prompt.
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    phash = llm_meter.prompt_hash(model, system, user)
    prompt_chars = len(system) + len(user)

    if api == "ollama":
        if local_only:
            _ensure_model_runs_here(base_url, model)
        return _complete_ollama(
            messages, base_url=base_url, model=model, json_mode=json_mode,
            max_tokens=max_tokens, timeout=timeout, who=who, phash=phash,
            prompt_chars=prompt_chars, system_prefix=ollama_system_prefix,
            extra_tokens=ollama_extra_tokens,
        )
    if api != "openai":
        raise ValueError(f"unknown llm api {api!r}")
    if local_only and not allow_spark:
        raise LocalOnlyViolation(f"a local-only call asked for llm api {api!r} without allow_spark")

    has_fallback = bool(fallback_base_url and fallback_model)

    def _fallback(route: str) -> str:
        if local_only:
            _ensure_model_runs_here(fallback_base_url, fallback_model)
        return _complete_ollama(
            messages, base_url=fallback_base_url, model=fallback_model,
            json_mode=json_mode, max_tokens=max_tokens, timeout=timeout, who=who,
            phash=llm_meter.prompt_hash(fallback_model, system, user),
            prompt_chars=prompt_chars, route=route,
            system_prefix=ollama_system_prefix, extra_tokens=ollama_extra_tokens,
        )

    if must_stay_off_spark(system, user, *provenance):
        if not has_fallback:
            # Never the Spark, and nowhere else to go: the work stays undone.
            raise LocalLLMUnavailable(
                "twin/Employment-provenance text never goes to the Spark, and no "
                "local Ollama fallback is configured"
            )
        log.info("local_llm.kept_off_spark", caller=who)
        return _fallback("ollama-guard")

    if has_fallback and _spark_circuit_open():
        log.info("local_llm.spark_circuit_open", caller=who)
        return _fallback("spark-open-circuit")

    try:
        result = _complete_openai(
            messages if system else messages[1:],
            base_url=base_url, model=model, api_key_env=api_key_env,
            json_mode=json_mode, schema=schema, max_tokens=max_tokens,
            timeout=min(timeout, spark_timeout) if spark_timeout else timeout,
            who=who, phash=phash, prompt_chars=prompt_chars,
        )
        _spark_succeeded()
        return result
    except LocalLLMUnavailable as e:
        _spark_failed()
        if not has_fallback:
            raise
        log.warning("local_llm.spark_fallback", caller=who, error=str(e)[:300])
        return _fallback("ollama-fallback")


def _who() -> str:
    """The code that asked for this completion, skipping complete_json's own frame."""
    who = llm_meter.caller(3)  # 0 caller(), 1 _who, 2 complete, 3 complete's caller
    if who.startswith(f"{__name__}:"):
        who = llm_meter.caller(4)
    return who


def _complete_ollama(
    messages: list[dict],
    *,
    base_url: str,
    model: str,
    json_mode: bool,
    max_tokens: int,
    timeout: float,
    who: str,
    phash: str,
    prompt_chars: int,
    route: str | None = None,
    system_prefix: str = "",
    extra_tokens: int = 0,
) -> str:
    """One /api/chat call, metered. route marks a call the Spark path sent here.

    system_prefix / extra_tokens: see AlfredConfig.ollama_llm_system_prefix.
    """
    if system_prefix:
        messages = [
            {**m, "content": f"{system_prefix}\n\n{m['content']}" if m["content"] else system_prefix}
            if m["role"] == "system" else m
            for m in messages
        ]
    max_tokens += extra_tokens
    payload: dict = {
        "model": model,
        "stream": False,
        # Qwen3.x is a thinking model; suppress reasoning tokens so structured
        # extraction stays clean and fast. Harmless no-op for non-thinking models.
        "think": False,
        "messages": messages,
        "options": {"num_predict": max_tokens},
    }
    if json_mode:
        payload["format"] = "json"

    extra = {"route": route} if route else {}
    with llm_meter.Call(
        kind="chat",
        model=model,
        endpoint=f"{base_url}/api/chat",
        caller=who,
        prompt_chars=prompt_chars,
        phash=phash,
        **extra,
    ) as call:
        try:
            # trust_env=False: Ollama is on loopback, and an HTTP(S)_PROXY or
            # ALL_PROXY in the environment must not carry vault text elsewhere.
            resp = httpx.post(
                f"{base_url}/api/chat", json=payload, timeout=timeout, trust_env=False,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            call.fail(f"http {e.response.status_code}")
            raise LocalLLMUnavailable(
                f"Ollama at {base_url} returned {e.response.status_code} for model {model!r}"
            ) from e
        except httpx.HTTPError as e:
            # Connection refused is the common one: ollama-game-guard stops the
            # service while a game is running. That is a pause, not a failure to
            # classify, and callers must be able to tell the difference.
            call.fail(type(e).__name__)
            raise LocalLLMUnavailable(f"Ollama at {base_url} unreachable: {e}") from e

        try:
            body = resp.json()
            content = body["message"]["content"]
        except (ValueError, KeyError, TypeError) as e:
            call.fail("unparseable response")
            raise LocalLLMUnavailable(
                f"Ollama at {base_url} returned an unparseable response: {e}"
            ) from e

        call.ok(**llm_meter.ollama_counts(body))
        return content or ""


def _ensure_model_runs_here(base_url: str, model: str) -> None:
    """Refuse, before anything is sent, a model the local Ollama runs remotely."""
    try:
        check_model_runs_here(base_url, model)
    except LocalOnlyViolation as e:
        log.error("local_llm.remote_model_refused", base_url=base_url, model=model, error=str(e))
        record_failure("local_llm.remote_model_refused")
        raise LocalLLMRemoteModel(str(e)) from e
    except ModelCheckFailed as e:
        raise LocalLLMUnavailable(str(e)) from e


def _openai_client(base_url: str, api_key: str, timeout: float):
    """One OpenAI SDK client per call, closed after it. The seam tests replace."""
    import openai  # only the Spark path needs the SDK

    # No SDK retries: the local Ollama fallback is the retry, and a retried
    # timeout would double the wait before it. trust_env=False: an
    # HTTP(S)_PROXY / ALL_PROXY in the environment must not carry vault text
    # (or the Bearer key) anywhere but the configured Spark host.
    return openai.OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        max_retries=0,
        http_client=openai.DefaultHttpxClient(trust_env=False, timeout=timeout),
    )


def _openai_counts(resp) -> dict:
    usage = getattr(resp, "usage", None)
    out = {}
    for key in ("prompt_tokens", "completion_tokens"):
        v = getattr(usage, key, None)
        if isinstance(v, int) and not isinstance(v, bool):
            out[key] = v
    return out


def _complete_openai(
    messages: list[dict],
    *,
    base_url: str,
    model: str,
    api_key_env: str | None,
    json_mode: bool,
    schema: dict | None,
    max_tokens: int,
    timeout: float,
    who: str = "unknown",
    phash: str | None = None,
    prompt_chars: int = 0,
) -> str:
    """One metered completion against an OpenAI-compatible server (the Spark)."""
    import openai

    with llm_meter.Call(
        kind="chat",
        model=model,
        endpoint=f"{base_url}/chat/completions",
        caller=who,
        prompt_chars=prompt_chars,
        phash=phash,
        route="spark",
    ) as call:
        # Config load already enforces this; re-check before the key is read,
        # so a base_url handed in directly never sends the key or text in clear.
        try:
            require_https_llm_url(base_url, source="local_llm")
        except ValueError as e:
            log.error("local_llm.insecure_base_url", error=str(e))
            record_failure("local_llm.insecure_base_url")
            call.fail("insecure base_url")
            raise LocalLLMUnavailable(str(e)) from e

        # Read per call, so a rotated key needs no restart. "dummy" is what an
        # unauthenticated server accepts; once it has a key, a missing one is a 401.
        api_key = (spark_env(api_key_env) if api_key_env else None) or "dummy"
        request: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            # Without this Qwen3 spends the budget reasoning in the content.
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        if schema is not None:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema},
            }
        elif json_mode:
            request["response_format"] = {"type": "json_object"}

        try:
            with _openai_client(base_url, api_key, timeout) as client:
                resp = client.chat.completions.create(**request)
        except openai.BadRequestError as e:
            if _is_context_length_error(e):
                call.fail("http 400 context length")
                raise LocalLLMRequestTooLarge(
                    f"{base_url} rejected the request for model {model!r} (400): {e.message}"
                ) from e
            # Not about size, so not this input's fault: fall back, loudly.
            call.fail("http 400")
            log.error(
                "local_llm.bad_request",
                base_url=base_url,
                model=model,
                response_format=(request.get("response_format") or {}).get("type"),
                error=e.message,
            )
            record_failure("local_llm.bad_request")
            raise LocalLLMBadRequest(
                f"{base_url} rejected the request for model {model!r} (400, not a size "
                f"error): {e.message}"
            ) from e
        except openai.APIStatusError as e:
            # 401/403 (key missing or wrong), 404 (model or path), 429, 5xx: the
            # server or its setup is at fault, not this request.
            call.fail(f"http {e.status_code}")
            raise LocalLLMUnavailable(
                f"{base_url} returned {e.status_code} for model {model!r}"
            ) from e
        except openai.APIConnectionError as e:  # includes APITimeoutError
            call.fail(type(e).__name__)
            raise LocalLLMUnavailable(f"{base_url} unreachable: {e}") from e
        except openai.OpenAIError as e:
            call.fail(type(e).__name__)
            raise LocalLLMUnavailable(f"{base_url} returned an unusable response: {e}") from e

        counts = _openai_counts(resp)
        try:
            choice = resp.choices[0]
            finish_reason = choice.finish_reason
            content = choice.message.content or ""
        except (IndexError, AttributeError, TypeError) as e:
            call.fail("unparseable response", **counts)
            raise LocalLLMUnavailable(
                f"{base_url} returned an unparseable response: {e}"
            ) from e

        if finish_reason == "length":
            call.fail("finish_reason length", **counts)
            raise LocalLLMOutputTruncated(
                f"{base_url}: the answer hit max_tokens={max_tokens} for model {model!r} and is cut off"
            )
        if finish_reason != "stop":
            # "abort" is the server dropping the request (a restart, say).
            call.fail(f"finish_reason {finish_reason}", **counts)
            raise LocalLLMUnavailable(
                f"{base_url}: finish_reason={finish_reason!r} for model {model!r}"
            )

        call.ok(**counts)
        content = _THINK_RE.sub("", content)
        return content.split("<think>", 1)[0].strip()


def complete_json(
    system: str,
    user: str,
    *,
    base_url: str,
    model: str,
    max_tokens: int = 1024,
    timeout: float = 180.0,
    **backend,
) -> dict:
    """complete() in JSON mode, parsed to a dict.

    `backend` is the rest of cfg.llm (api, fallback_*, local_only, ...) plus
    schema / provenance; see complete().

    Returns {} when the model emitted syntactically valid but non-object JSON,
    or JSON that will not parse. That is a genuine "the model had nothing
    useful to say" and is distinct from LocalLLMUnavailable, which still
    propagates — the caller needs those two outcomes separated.
    """
    raw = complete(
        system, user,
        base_url=base_url, model=model,
        json_mode=True, max_tokens=max_tokens, timeout=timeout,
        **backend,
    ).strip()

    # Belt and braces: format=json should make fences impossible, but a model
    # that ignores it should degrade to "no classification", never to a crash.
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    try:
        parsed = _json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
