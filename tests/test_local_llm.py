"""local_llm's two wire formats, behind cfg.llm.

Flag off (llm.api: ollama, the default) must send Ollama exactly the request it
got before the flag existed. Flag on (llm.api: openai) must send the contract's
request (integration-contract.md §2-4) and map failures so a daemon can tell
"try later" (LocalLLMUnavailable) from "this request can never succeed"
(LocalLLMRequestTooLarge) — vLLM answers 400 where Ollama silently truncated.

The OpenAI path runs the real SDK against httpx.MockTransport, so the body
and headers asserted here are the bytes that would go on the wire.
"""
from __future__ import annotations

import json

import httpx
import openai
import pytest

from alfred.config import AlfredConfig
from alfred.core import local_llm
from alfred.core.local_llm import (
    LocalLLMBadRequest,
    LocalLLMOutputTruncated,
    LocalLLMRequestTooLarge,
    LocalLLMUnavailable,
    complete,
    complete_json,
)

SPARK = "https://spark.test:8000/v1"


def _chat_response(content, finish_reason="stop", status=200):
    return httpx.Response(status, json={
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "qwen3-30b",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish_reason,
        }],
    })


def _fake_openai_server(monkeypatch, respond):
    """Route the SDK through `respond(request) -> httpx.Response`; return the
    list of requests it saw. No retries, so each call is one request."""
    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return respond(request)

    def _client(base_url, api_key, timeout):
        return openai.OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        )

    monkeypatch.setattr(local_llm, "_openai_client", _client)
    return seen


@pytest.fixture(autouse=True)
def _no_real_spark_env(tmp_path, monkeypatch):
    """Keep the machine's real ~/.config/spark/env and SPARK_* out of every test."""
    for name in ("SPARK_API_KEY", "SPARK_BASE_URL", "SPARK_MODEL", "TEST_SPARK_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("alfred.config.SPARK_ENV_PATH", tmp_path / "no-spark-env")


def _capture_ollama(monkeypatch, content="ok"):
    seen: list[dict] = []

    def _post(url, json=None, timeout=None, trust_env=True):
        seen.append({"url": url, "json": json, "timeout": timeout, "trust_env": trust_env})
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": content}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", _post)
    return seen


# ── Flag off: Ollama, byte-for-byte as before ────────────────────────────────


def test_default_config_selects_todays_ollama_backend(tmp_path):
    cfg = AlfredConfig(vault_path=tmp_path, data_dir=tmp_path / "data")

    assert cfg.llm == {
        "api": "ollama",
        "base_url": cfg.ollama_base_url,
        "model": cfg.ollama_llm_model,
        "local_only": False,
        "ollama_system_prefix": "",
        "ollama_extra_tokens": 0,
    }


def test_ollama_request_is_unchanged(monkeypatch):
    """The exact payload complete() sent before the flag existed (200cf02)."""
    seen = _capture_ollama(monkeypatch, content='{"type": "note"}')

    out = complete(
        "SYS", "USER",
        base_url="http://localhost:11434", model="m:latest",
        json_mode=True, max_tokens=256,
    )

    assert out == '{"type": "note"}'
    assert seen == [{
        "url": "http://localhost:11434/api/chat",
        "json": {
            "model": "m:latest",
            "stream": False,
            "think": False,
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "USER"},
            ],
            "options": {"num_predict": 256},
            "format": "json",
        },
        "timeout": 180.0,
        # The payload is byte-identical; only proxy variables are ignored now.
        "trust_env": False,
    }]


def test_ollama_ignores_schema_and_keeps_format_json(monkeypatch):
    seen = _capture_ollama(monkeypatch, content='{"type": "note"}')

    parsed = complete_json(
        "SYS", "USER", base_url="http://localhost:11434", model="m",
        schema={"type": "object"},
    )

    assert parsed == {"type": "note"}
    assert seen[0]["json"]["format"] == "json"


def test_empty_system_is_still_sent_to_ollama(monkeypatch):
    """The Ollama request is exactly what master sent: system then user."""
    seen = _capture_ollama(monkeypatch)

    complete("", "PROMPT", base_url="http://localhost:11434", model="m")

    assert seen[0]["json"]["messages"] == [
        {"role": "system", "content": ""}, {"role": "user", "content": "PROMPT"},
    ]


def test_ollama_400_still_means_unavailable(monkeypatch):
    """Only the OpenAI path gets the new 400 mapping; Ollama never 400s on size."""
    monkeypatch.setattr(
        httpx, "post",
        lambda url, json=None, timeout=None, trust_env=True: httpx.Response(
            400, text="bad", request=httpx.Request("POST", url)
        ),
    )

    with pytest.raises(LocalLLMUnavailable):
        complete("s", "u", base_url="http://localhost:11434", model="m")


def test_unknown_api_is_an_error_not_a_fallback(monkeypatch):
    _capture_ollama(monkeypatch)
    with pytest.raises(ValueError, match="unknown llm api"):
        complete("s", "u", base_url="http://x", model="m", api="anthropic")


# ── Flag on: the OpenAI-compatible request ───────────────────────────────────


def test_openai_request_body_follows_the_contract(monkeypatch):
    monkeypatch.setenv("TEST_SPARK_KEY", "sk-test")
    seen = _fake_openai_server(monkeypatch, lambda r: _chat_response("hello"))

    out = complete(
        "SYS", "USER", api="openai", base_url=SPARK, model="qwen3-30b",
        api_key_env="TEST_SPARK_KEY", max_tokens=300,
    )

    assert out == "hello"
    (request,) = seen
    assert request.method == "POST"
    assert str(request.url) == f"{SPARK}/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-test"
    body = json.loads(request.content)
    assert body == {
        "model": "qwen3-30b",
        "messages": [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "USER"},
        ],
        "max_tokens": 300,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_openai_json_mode_asks_for_a_json_object(monkeypatch):
    seen = _fake_openai_server(monkeypatch, lambda r: _chat_response('{"a": 1}'))

    parsed = complete_json("s", "u", api="openai", base_url=SPARK, model="m")

    assert parsed == {"a": 1}
    assert json.loads(seen[0].content)["response_format"] == {"type": "json_object"}


def test_openai_schema_becomes_a_json_schema_response_format(monkeypatch):
    schema = {"type": "object", "properties": {"type": {"enum": ["note", "task"]}}}
    seen = _fake_openai_server(monkeypatch, lambda r: _chat_response('{"type": "task"}'))

    parsed = complete_json("s", "u", api="openai", base_url=SPARK, model="m", schema=schema)

    assert parsed == {"type": "task"}
    assert json.loads(seen[0].content)["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "reply", "schema": schema},
    }


def test_openai_key_falls_back_to_the_spark_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / "spark-env"
    env_file.write_text(
        "# spark\nSPARK_BASE_URL=https://ignored/v1\nexport SPARK_API_KEY='sk-from-file'\n"
    )
    monkeypatch.setattr("alfred.config.SPARK_ENV_PATH", env_file)
    seen = _fake_openai_server(monkeypatch, lambda r: _chat_response("ok"))

    complete("s", "u", api="openai", base_url=SPARK, model="m", api_key_env="SPARK_API_KEY")

    assert seen[0].headers["authorization"] == "Bearer sk-from-file"


def test_openai_environment_wins_over_the_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / "spark-env"
    env_file.write_text("SPARK_API_KEY=sk-from-file\n")
    monkeypatch.setattr("alfred.config.SPARK_ENV_PATH", env_file)
    monkeypatch.setenv("SPARK_API_KEY", "sk-from-env")
    seen = _fake_openai_server(monkeypatch, lambda r: _chat_response("ok"))

    complete("s", "u", api="openai", base_url=SPARK, model="m", api_key_env="SPARK_API_KEY")

    assert seen[0].headers["authorization"] == "Bearer sk-from-env"


def test_openai_without_any_key_sends_the_contracts_dummy(monkeypatch):
    seen = _fake_openai_server(monkeypatch, lambda r: _chat_response("ok"))

    complete("s", "u", api="openai", base_url=SPARK, model="m", api_key_env="SPARK_API_KEY")

    assert seen[0].headers["authorization"] == "Bearer dummy"


def test_real_client_has_a_timeout_and_no_sdk_retry():
    """The local Ollama fallback is the retry; an SDK retry would double a timeout."""
    with local_llm._openai_client(SPARK, "k", 42.0) as client:
        assert client.max_retries == 0
        assert client.timeout == 42.0
        assert str(client.base_url).rstrip("/") == SPARK


@pytest.mark.parametrize("content, expected", [
    ("<think>\nplanning\n</think>\n\nThe answer.", "The answer."),
    ("<think></think>LABEL: x", "LABEL: x"),
    ("Partial <think>ran out of budget", "Partial"),
    ("<think>never closed", ""),
    ("plain", "plain"),
])
def test_openai_strips_think_blocks(monkeypatch, content, expected):
    _fake_openai_server(monkeypatch, lambda r: _chat_response(content))

    assert complete("s", "u", api="openai", base_url=SPARK, model="m") == expected


# ── Flag on: error mapping ───────────────────────────────────────────────────


def _raises(exc):
    def _respond(request):
        raise exc
    return _respond


@pytest.mark.parametrize("respond", [
    _raises(httpx.ConnectError("connection refused")),
    _raises(httpx.ReadTimeout("slow")),
    lambda r: httpx.Response(500, json={"error": {"message": "boom"}}),
    lambda r: httpx.Response(503, text="unavailable"),
    lambda r: httpx.Response(401, json={"error": "Unauthorized"}),
    lambda r: httpx.Response(404, json={"error": {"message": "model not found"}}),
    lambda r: httpx.Response(429, text="slow down"),
    lambda r: _chat_response("half", finish_reason="abort"),
    lambda r: httpx.Response(200, json={"choices": []}),
], ids=[
    "connect", "timeout", "500", "503", "401", "404", "429", "finish-abort", "no-choices",
])
def test_openai_failures_that_should_defer_raise_unavailable(monkeypatch, respond):
    _fake_openai_server(monkeypatch, respond)

    with pytest.raises(LocalLLMUnavailable):
        complete("s", "u", api="openai", base_url=SPARK, model="m")


def test_openai_400_raises_request_too_large_with_the_servers_reason(monkeypatch):
    reason = (
        "This model's maximum context length is 32768 tokens. However, you "
        "requested 33012 tokens (31000 in the messages, 2012 in the completion)."
    )
    _fake_openai_server(
        monkeypatch,
        lambda r: httpx.Response(400, json={"error": {"message": reason, "code": 400}}),
    )

    with pytest.raises(LocalLLMRequestTooLarge, match="maximum context length"):
        complete("s", "u" * 10, api="openai", base_url=SPARK, model="m")


def test_openai_400_is_not_a_kind_of_unavailable():
    """Every daemon defers on LocalLLMUnavailable. If a 400 were one, the same
    oversized request would be deferred and re-sent forever."""
    assert not issubclass(LocalLLMRequestTooLarge, LocalLLMUnavailable)


def test_openai_truncated_answer_raises_request_too_large(monkeypatch):
    """Contract §2: finish_reason must be "stop"; never ship half an answer.
    It is the OutputTruncated kind of RequestTooLarge, so the curator can
    retry it later while every other caller keeps skipping it."""
    _fake_openai_server(monkeypatch, lambda r: _chat_response('{"items": [', finish_reason="length"))

    with pytest.raises(LocalLLMOutputTruncated, match="max_tokens=64"):
        complete_json("s", "u", api="openai", base_url=SPARK, model="m", max_tokens=64)
    assert issubclass(LocalLLMOutputTruncated, LocalLLMRequestTooLarge)


@pytest.mark.parametrize("reason", [
    (
        "This model's maximum context length is 32768 tokens. However, you requested "
        "40014 tokens (38002 in the messages, 2012 in the completion)."
    ),
    (
        "'max_tokens' or 'max_completion_tokens' is too large: 2048. This model's maximum "
        "context length is 32768 tokens and your request has 31000 input tokens."
    ),
    "The prompt (40014 tokens) is longer than the model's context length (32768).",
    "Input prompt (40014 tokens) is too long and exceeds limit of 32768",
    "Request exceeds max_model_len 32768",
    # vLLM V1's input processor, without the max_model_len hint it sometimes adds.
    "The decoder prompt (length 40014) is longer than the maximum model length of 32768.",
], ids=["vllm-classic", "vllm-max-tokens", "prompt-longer", "input-too-long", "max-model-len",
        "vllm-v1-decoder-prompt"])
def test_openai_context_length_400_is_request_too_large(monkeypatch, reason):
    _fake_openai_server(
        monkeypatch,
        lambda r: httpx.Response(400, json={"error": {"message": reason, "code": 400}}),
    )

    with pytest.raises(LocalLLMRequestTooLarge) as info:
        complete("s", "u", api="openai", base_url=SPARK, model="m")
    assert not isinstance(info.value, LocalLLMUnavailable)
    assert not isinstance(info.value, LocalLLMOutputTruncated)


def test_openai_context_length_error_code_alone_is_request_too_large(monkeypatch):
    """OpenAI's own shape: the code says it, the message may not."""
    _fake_openai_server(monkeypatch, lambda r: httpx.Response(400, json={"error": {
        "message": "Please reduce the length of the messages.", "code": "context_length_exceeded",
    }}))

    with pytest.raises(LocalLLMRequestTooLarge):
        complete("s", "u", api="openai", base_url=SPARK, model="m")


@pytest.mark.parametrize("reason", [
    "The provided JSON schema contains features not supported by xgrammar.",
    "Invalid JSON schema: maxLength is not supported",
    "chat_template_kwargs is not a valid argument",
    "response_format.type must be one of json_object, json_schema, text",
    "[{'type': 'missing', 'loc': ('body', 'messages'), 'msg': 'Field required'}]",
], ids=["xgrammar", "maxLength", "template-kwargs", "response-format", "validation"])
def test_openai_other_400_is_a_loud_retry_later(monkeypatch, reason):
    """A 400 caused by the setup (a rejected schema, kwarg or format) would
    fail every input alike. Reading it as "too large" made callers mark each
    input done: the whole inbox silently skipped. It must be a retry-later
    (a LocalLLMUnavailable), logged at error and counted."""
    from structlog.testing import capture_logs

    from alfred.core.failures import drain_failures

    _fake_openai_server(
        monkeypatch,
        lambda r: httpx.Response(400, json={"error": {"message": reason, "code": 400}}),
    )
    drain_failures()

    with capture_logs() as logs, pytest.raises(LocalLLMBadRequest) as info:
        complete("s", "u", api="openai", base_url=SPARK, model="m", schema={"type": "object"})

    assert isinstance(info.value, LocalLLMUnavailable)
    assert not isinstance(info.value, LocalLLMRequestTooLarge)
    (event,) = [e for e in logs if e.get("event") == "local_llm.bad_request"
                and e.get("log_level") == "error"]
    assert event["response_format"] == "json_schema"
    assert reason in event["error"]
    assert drain_failures().get("local_llm.bad_request") == 1


def test_real_client_ignores_proxy_environment(monkeypatch):
    """A proxy env var must not carry vault text or the key off the Spark path."""
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:3128")
    with local_llm._openai_client(SPARK, "k", 42.0) as client:
        http = client._client
        assert http.trust_env is False
        assert not http._mounts  # no proxy transports picked up from env


@pytest.mark.parametrize("url", ["http://spark.test:8000/v1", "file:///tmp/x", "https:///v1"])
def test_openai_path_refuses_non_https_before_sending(monkeypatch, url):
    def _never(*a, **k):
        raise AssertionError("no client may be built for a non-https base_url")

    monkeypatch.setattr(local_llm, "_openai_client", _never)
    monkeypatch.setattr(local_llm, "spark_env", _never)  # the key is never read

    with pytest.raises(LocalLLMUnavailable, match="https"):
        complete("s", "u", api="openai", base_url=url, model="m", api_key_env="SPARK_API_KEY")


# ── Spark -> local Ollama fallback, provenance guard, metering ──────────────

FALLBACK = {"fallback_base_url": "http://127.0.0.1:11434", "fallback_model": "qwen-local"}


def _meter_lines(tmp_path_factory=None):
    from alfred.core import llm_meter

    return llm_meter.read_records(days=1)


def test_spark_answer_is_metered_with_its_endpoint_and_model(monkeypatch):
    _fake_openai_server(monkeypatch, lambda req: _chat_response("SPARK"))
    seen = _capture_ollama(monkeypatch)

    out = complete("s", "u", base_url=SPARK, model="spark-m", api="openai", **FALLBACK)

    assert out == "SPARK"
    assert seen == []  # the Ollama fallback was not touched
    recs = _meter_lines()
    assert len(recs) == 1
    assert recs[0]["endpoint"] == f"{SPARK}/chat/completions"
    assert recs[0]["model"] == "spark-m"
    assert recs[0]["route"] == "spark"
    assert recs[0]["ok"] is True


@pytest.mark.parametrize("respond", [
    pytest.param(lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused")), id="down"),
    pytest.param(lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("slow")), id="timeout"),
    pytest.param(lambda req: httpx.Response(503, json={"error": "busy"}), id="503"),
    pytest.param(lambda req: _chat_response("x", finish_reason="abort"), id="abort"),
])
def test_spark_failure_or_timeout_falls_back_to_local_ollama(monkeypatch, respond):
    _fake_openai_server(monkeypatch, respond)
    seen = _capture_ollama(monkeypatch, content="LOCAL")

    out = complete("s", "u", base_url=SPARK, model="spark-m", api="openai", **FALLBACK)

    assert out == "LOCAL"
    assert seen[0]["url"] == "http://127.0.0.1:11434/api/chat"
    assert seen[0]["json"]["model"] == "qwen-local"
    recs = _meter_lines()
    assert [(r["route"], r["ok"]) for r in recs] == [("spark", False), ("ollama-fallback", True)]
    assert recs[1]["endpoint"] == "http://127.0.0.1:11434/api/chat"


# ── ollama_system_prefix / ollama_extra_tokens (Muse Glimmer) ───────────────

MUSE = {"ollama_system_prefix": "Reasoning strength: 8.", "ollama_extra_tokens": 512}


def test_ollama_prefix_goes_before_the_system_prompt_and_extra_tokens_on_the_budget(monkeypatch):
    seen = _capture_ollama(monkeypatch)

    complete("SYS", "USER", base_url="http://localhost:11434", model="m",
             max_tokens=256, **MUSE)

    body = seen[0]["json"]
    assert body["messages"] == [
        {"role": "system", "content": "Reasoning strength: 8.\n\nSYS"},
        {"role": "user", "content": "USER"},  # the user turn is untouched
    ]
    assert body["options"] == {"num_predict": 256 + 512}


def test_ollama_prefix_with_an_empty_system_prompt_is_the_whole_system_message(monkeypatch):
    seen = _capture_ollama(monkeypatch)

    complete("", "PROMPT", base_url="http://localhost:11434", model="m", **MUSE)

    assert seen[0]["json"]["messages"] == [
        {"role": "system", "content": "Reasoning strength: 8."},
        {"role": "user", "content": "PROMPT"},
    ]
    assert seen[0]["json"]["options"] == {"num_predict": 2048 + 512}


def test_ollama_extra_tokens_alone_leaves_the_messages_alone(monkeypatch):
    seen = _capture_ollama(monkeypatch)

    complete("SYS", "USER", base_url="http://localhost:11434", model="m",
             max_tokens=100, ollama_extra_tokens=50)

    assert seen[0]["json"]["messages"][0] == {"role": "system", "content": "SYS"}
    assert seen[0]["json"]["options"] == {"num_predict": 150}


def test_spark_fallback_gets_the_prefix_and_extra_tokens_but_the_spark_does_not(monkeypatch):
    spark_seen = _fake_openai_server(monkeypatch, lambda req: httpx.Response(503, json={}))
    seen = _capture_ollama(monkeypatch, content="LOCAL")

    out = complete("SYS", "USER", base_url=SPARK, model="spark-m", api="openai",
                   max_tokens=300, **FALLBACK, **MUSE)

    assert out == "LOCAL"
    spark_body = json.loads(spark_seen[0].content)
    assert spark_body["messages"] == [
        {"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"},
    ]
    assert spark_body["max_tokens"] == 300
    assert seen[0]["url"] == "http://127.0.0.1:11434/api/chat"
    assert seen[0]["json"]["model"] == "qwen-local"
    assert seen[0]["json"]["messages"] == [
        {"role": "system", "content": "Reasoning strength: 8.\n\nSYS"},
        {"role": "user", "content": "USER"},
    ]
    assert seen[0]["json"]["options"] == {"num_predict": 300 + 512}


def test_guarded_text_sent_to_the_fallback_gets_the_prefix_too(monkeypatch):
    monkeypatch.setattr(local_llm, "_openai_client",
                        lambda *a: (_ for _ in ()).throw(AssertionError("sent")))
    seen = _capture_ollama(monkeypatch, content="LOCAL")

    complete("SYS", "betson-gameroom-twin", base_url=SPARK, model="m", api="openai",
             max_tokens=100, **FALLBACK, **MUSE)

    assert seen[0]["json"]["messages"][0]["content"] == "Reasoning strength: 8.\n\nSYS"
    assert seen[0]["json"]["options"] == {"num_predict": 612}


def test_cfg_llm_carries_the_prefix_into_complete(tmp_path, monkeypatch):
    """cfg.llm is splatted into complete(): the new keys must be accepted and used."""
    seen = _capture_ollama(monkeypatch)
    cfg = AlfredConfig(vault_path=tmp_path, data_dir=tmp_path / "data",
                       ollama_llm_system_prefix="P.", ollama_llm_extra_tokens=7)

    complete("SYS", "USER", max_tokens=10, **cfg.llm)

    assert seen[0]["json"]["messages"][0]["content"] == "P.\n\nSYS"
    assert seen[0]["json"]["options"] == {"num_predict": 17}


def test_spark_failure_without_a_fallback_still_raises(monkeypatch):
    _fake_openai_server(monkeypatch, lambda req: httpx.Response(503, json={}))
    with pytest.raises(LocalLLMUnavailable):
        complete("s", "u", base_url=SPARK, model="m", api="openai")


def test_both_backends_down_raises_unavailable(monkeypatch):
    _fake_openai_server(monkeypatch, lambda req: httpx.Response(503, json={}))

    def _down(url, json=None, timeout=None, **_kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", _down)
    with pytest.raises(LocalLLMUnavailable):
        complete("s", "u", base_url=SPARK, model="m", api="openai", **FALLBACK)


def test_request_too_large_is_not_sent_to_the_fallback(monkeypatch):
    _fake_openai_server(monkeypatch, lambda req: _chat_response("cut", finish_reason="length"))
    seen = _capture_ollama(monkeypatch)
    with pytest.raises(LocalLLMRequestTooLarge):
        complete("s", "u", base_url=SPARK, model="m", api="openai", **FALLBACK)
    assert seen == []


def test_spark_timeout_caps_the_callers_timeout(monkeypatch):
    got = {}

    def _client(base_url, api_key, timeout):
        got["timeout"] = timeout
        raise openai.APIConnectionError(request=httpx.Request("POST", base_url))

    monkeypatch.setattr(local_llm, "_openai_client", _client)
    _capture_ollama(monkeypatch)
    complete("s", "u", base_url=SPARK, model="m", api="openai", timeout=180.0,
             spark_timeout=30.0, **FALLBACK)
    assert got["timeout"] == 30.0


@pytest.mark.parametrize("where, text", [
    ("user", "notes from /mnt/external/Employment/Betson/x/session.md"),
    ("user", "worked on betson-gameroom-twin today"),
    ("system", "context: /MNT/EXTERNAL/EMPLOYMENT/foo"),
    ("provenance", "/mnt/external/Employment/Betson/betson-gameroom-twin/README.md"),
])
def test_twin_and_employment_text_never_reaches_the_spark(monkeypatch, where, text):
    def _never(*a, **k):
        raise AssertionError("twin/Employment text was sent to the Spark")

    monkeypatch.setattr(local_llm, "_openai_client", _never)
    seen = _capture_ollama(monkeypatch, content="LOCAL")
    system, user, prov = "s", "u", ()
    if where == "user":
        user = text
    elif where == "system":
        system = text
    else:
        prov = (text,)

    out = complete(system, user, base_url=SPARK, model="m", api="openai",
                   provenance=prov, **FALLBACK)

    assert out == "LOCAL"
    assert seen[0]["url"] == "http://127.0.0.1:11434/api/chat"
    assert [r["route"] for r in _meter_lines()] == ["ollama-guard"]


def test_twin_text_with_no_fallback_is_refused_not_sent(monkeypatch):
    monkeypatch.setattr(local_llm, "_openai_client",
                        lambda *a: (_ for _ in ()).throw(AssertionError("sent")))
    with pytest.raises(LocalLLMUnavailable):
        complete("s", "betson-gameroom-twin", base_url=SPARK, model="m", api="openai")


def test_the_employment_vault_name_alone_does_not_block_the_spark(monkeypatch):
    """The 2026-11-30 exception: the employment vault may use the Spark."""
    _fake_openai_server(monkeypatch, lambda req: _chat_response("SPARK"))
    out = complete("s", "a note in vault-employment about planning", base_url=SPARK,
                   model="m", api="openai", **FALLBACK)
    assert out == "SPARK"


def test_local_only_spark_opt_in_checks_the_fallback_model(monkeypatch):
    """A local-only vault on the Spark still asks Ollama before a fallback send."""
    _fake_openai_server(monkeypatch, lambda req: httpx.Response(503, json={}))
    calls = []
    monkeypatch.setattr(local_llm, "check_model_runs_here",
                        lambda url, model: calls.append((url, model)))
    _capture_ollama(monkeypatch, content="LOCAL")

    out = complete("s", "u", base_url=SPARK, model="m", api="openai", local_only=True,
                   allow_spark=True, **FALLBACK)

    assert out == "LOCAL"
    assert calls == [("http://127.0.0.1:11434", "qwen-local")]


def test_default_ollama_record_has_no_route_field(monkeypatch):
    """Today's path writes exactly the meter record it always did."""
    _capture_ollama(monkeypatch)
    complete("s", "u", base_url="http://localhost:11434", model="m")
    (rec,) = _meter_lines()
    assert "route" not in rec
    assert rec["endpoint"] == "http://localhost:11434/api/chat"



# --- Spark circuit breaker ----------------------------------------------------
class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(local_llm, "_clock", c)
    return c


def _call():
    return complete("s", "u", base_url=SPARK, model="m", api="openai", **FALLBACK)


def test_circuit_opens_after_three_failures_and_skips_the_spark(monkeypatch, clock):
    seen = _fake_openai_server(monkeypatch, lambda req: httpx.Response(503, json={}))
    _capture_ollama(monkeypatch, content="LOCAL")
    for _ in range(3):
        assert _call() == "LOCAL"
    assert len(seen) == 3
    assert _call() == "LOCAL"
    assert len(seen) == 3  # skipped, Spark not contacted
    assert [r["route"] for r in _meter_lines()][-2:] == ["ollama-fallback", "spark-open-circuit"]


def test_circuit_closes_after_ten_minutes_and_success_resets(monkeypatch, clock):
    state = {"ok": False}
    seen = _fake_openai_server(
        monkeypatch,
        lambda req: _chat_response("SPARK") if state["ok"] else httpx.Response(503, json={}))
    _capture_ollama(monkeypatch, content="LOCAL")
    for _ in range(3):
        _call()
    clock.t += 599
    assert _call() == "LOCAL" and len(seen) == 3
    clock.t += 2  # past 600s
    state["ok"] = True
    assert _call() == "SPARK" and len(seen) == 4
    # a success reset the count: two more failures do not reopen it
    state["ok"] = False
    _call(); _call()
    state["ok"] = True
    assert _call() == "SPARK"


def test_half_open_failure_reopens_immediately(monkeypatch, clock):
    seen = _fake_openai_server(monkeypatch, lambda req: httpx.Response(503, json={}))
    _capture_ollama(monkeypatch)
    for _ in range(3):
        _call()
    clock.t += 601
    _call()  # probe fails
    assert len(seen) == 4
    _call()
    assert len(seen) == 4  # open again


def test_success_between_failures_keeps_the_circuit_closed(monkeypatch, clock):
    answers = iter([False, False, True, False, False])
    seen = _fake_openai_server(
        monkeypatch,
        lambda req: httpx.Response(503, json={}) if not next(answers) else _chat_response("S"))
    _capture_ollama(monkeypatch)
    for _ in range(5):
        _call()
    assert len(seen) == 5


def test_open_circuit_without_a_fallback_still_tries_the_spark(monkeypatch, clock):
    seen = _fake_openai_server(monkeypatch, lambda req: httpx.Response(503, json={}))
    _capture_ollama(monkeypatch)
    for _ in range(3):
        _call()
    with pytest.raises(LocalLLMUnavailable):
        complete("s", "u", base_url=SPARK, model="m", api="openai")
    assert len(seen) == 4


def test_circuit_is_thread_safe(monkeypatch, clock):
    import threading

    for _ in range(300):
        local_llm._spark_failed()
    assert local_llm._spark_circuit_open()
    local_llm.reset_spark_breaker()
    ts = [threading.Thread(target=local_llm._spark_failed) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert local_llm._spark_circuit_open()
