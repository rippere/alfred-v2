"""Per-call model metering: records written, caller attributed, never breaks a call."""
from __future__ import annotations

import json
import time

import httpx
import pytest

from alfred.core import llm_meter, local_llm


@pytest.fixture
def meter(tmp_path, monkeypatch):
    monkeypatch.setenv("ALFRED_LLM_METER_DIR", str(tmp_path / "meter"))
    monkeypatch.delenv("ALFRED_LLM_METER", raising=False)
    llm_meter.configure("test")
    return tmp_path / "meter"


def _records(d):
    return [json.loads(line) for p in sorted(d.glob("*.jsonl")) for line in p.read_text().splitlines()]


def _ollama_ok(monkeypatch, body):
    def fake_post(url, json=None, timeout=None, **_kw):
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))
    monkeypatch.setattr(local_llm.httpx, "post", fake_post)


def _a_daemon_function():
    return local_llm.complete("sys", "user text", base_url="http://x:11434", model="m")


def test_complete_records_tokens_timings_and_caller(meter, monkeypatch):
    _ollama_ok(monkeypatch, {
        "message": {"content": "hi"}, "prompt_eval_count": 120, "eval_count": 7,
        "load_duration": 2_500_000_000, "prompt_eval_duration": 40_000_000, "eval_duration": 90_000_000,
    })
    assert _a_daemon_function() == "hi"
    (rec,) = _records(meter)
    assert rec["instance"] == "test" and rec["kind"] == "chat" and rec["ok"] is True
    assert rec["caller"] == f"{__name__}:_a_daemon_function"
    assert rec["prompt_tokens"] == 120 and rec["completion_tokens"] == 7
    assert rec["load_ms"] == 2500 and rec["prompt_chars"] == len("sys") + len("user text")
    assert rec["endpoint"] == "http://x:11434/api/chat" and len(rec["phash"]) == 16


def test_complete_json_attributes_the_real_caller(meter, monkeypatch):
    _ollama_ok(monkeypatch, {"message": {"content": '{"a": 1}'}})

    def classify():
        return local_llm.complete_json("s", "u", base_url="http://x", model="m")

    assert classify() == {"a": 1}
    (rec,) = _records(meter)
    assert rec["caller"].endswith(".<locals>.classify")


def test_unreachable_backend_is_recorded_and_still_raises(meter, monkeypatch):
    def refuse(url, json=None, timeout=None, **_kw):
        raise httpx.ConnectError("refused", request=httpx.Request("POST", url))
    monkeypatch.setattr(local_llm.httpx, "post", refuse)
    with pytest.raises(local_llm.LocalLLMUnavailable):
        _a_daemon_function()
    (rec,) = _records(meter)
    assert rec["ok"] is False and rec["error"] == "ConnectError"


def test_meter_write_failure_never_breaks_the_call(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    monkeypatch.setenv("ALFRED_LLM_METER_DIR", str(blocker / "meter"))
    _ollama_ok(monkeypatch, {"message": {"content": "still works"}})
    assert _a_daemon_function() == "still works"


def test_disabled_meter_writes_nothing(meter, monkeypatch):
    monkeypatch.setenv("ALFRED_LLM_METER", "0")
    _ollama_ok(monkeypatch, {"message": {"content": "x"}})
    _a_daemon_function()
    assert not meter.exists()


def test_same_prompt_counts_as_a_repeat(meter, monkeypatch):
    _ollama_ok(monkeypatch, {"message": {"content": "x"}, "prompt_eval_count": 10})
    for _ in range(3):
        _a_daemon_function()
    (row,) = llm_meter.summarize(llm_meter.read_records(days=1))
    assert row["calls"] == 3 and row["repeats"] == 2 and row["prompt_tokens"] == 30


def test_summarize_groups_and_counts_loads_and_failures():
    now = time.time()
    recs = [
        {"ts": now, "instance": "a", "kind": "chat", "caller": "c1", "ok": True, "latency_ms": 100, "load_ms": 3000},
        {"ts": now, "instance": "a", "kind": "chat", "caller": "c1", "ok": False, "latency_ms": 300},
        {"ts": now, "instance": "b", "kind": "embed", "caller": "c2", "ok": True, "latency_ms": 10, "load_ms": 5},
    ]
    rows = {(r["instance"], r["caller"]): r for r in llm_meter.summarize(recs)}
    a = rows[("a", "c1")]
    assert a["calls"] == 2 and a["failed"] == 1 and a["loads"] == 1 and a["busy_s"] == 0.4
    assert rows[("b", "c2")]["loads"] == 0


def test_read_records_respects_the_window(meter):
    meter.mkdir(parents=True)
    now = time.time()
    old, new = {"ts": now - 3 * 86400, "kind": "chat"}, {"ts": now - 60, "kind": "chat"}
    (meter / time.strftime("%Y-%m-%d.jsonl", time.localtime(old["ts"]))).write_text(json.dumps(old) + "\n")
    today = meter / time.strftime("%Y-%m-%d.jsonl", time.localtime(new["ts"]))
    with open(today, "a") as fh:
        fh.write(json.dumps(new) + "\n{torn line\n")
    assert [r["ts"] for r in llm_meter.read_records(days=1)] == [new["ts"]]


@pytest.mark.parametrize("name,expected", [
    ("config.yaml", "main"), ("config-finance.yaml", "finance"), ("config-employment.yaml", "employment"),
])
def test_instance_from_config(name, expected):
    assert llm_meter.instance_from_config(name) == expected


def test_closure_run_in_a_thread_is_named_after_its_method(meter, monkeypatch):
    import asyncio

    _ollama_ok(monkeypatch, {"message": {"content": "x"}})

    class Janitor:
        async def rewrite_note(self):
            def _call():
                return local_llm.complete("s", "u", base_url="http://x", model="m")
            return await asyncio.to_thread(_call)

    asyncio.run(Janitor().rewrite_note())
    (rec,) = _records(meter)
    assert "Janitor.rewrite_note.<locals>._call" in rec["caller"]


def test_call_records_exactly_once_on_cancellation(meter):
    with pytest.raises(KeyboardInterrupt), \
            llm_meter.Call(kind="chat", model="m", endpoint="e", caller="c", prompt_chars=1):
        raise KeyboardInterrupt
    with llm_meter.Call(kind="chat", model="m", endpoint="e", caller="c", prompt_chars=1) as call:
        call.ok()
        call.fail("late")  # ignored: outcome already recorded
    recs = _records(meter)
    assert [(r["ok"], r.get("error")) for r in recs] == [(False, "KeyboardInterrupt"), (True, None)]


def test_retry_latency_is_final_attempt_and_waits_are_separate(meter, monkeypatch):
    t = [100.0]
    monkeypatch.setattr(llm_meter.time, "monotonic", lambda: t[0])
    with llm_meter.Call(kind="embed", model="m", endpoint="e", caller="c", prompt_chars=1) as call:
        call.attempt(); t[0] += 2.0          # first attempt fails, then backoff
        t[0] += 4.0
        call.attempt(); t[0] += 0.05         # second attempt succeeds
        call.ok()
    (rec,) = _records(meter)
    assert rec["latency_ms"] == 50 and rec["attempts"] == 2 and rec["wait_ms"] == 6000


def test_embedder_records_one_line_per_embed(meter, monkeypatch):
    import asyncio

    from alfred.embed.ollama import OllamaEmbedder

    class FakeClient:
        is_closed = False
        async def post(self, url, json=None):
            return httpx.Response(200, json={"embedding": [0.1]}, request=httpx.Request("POST", url))

    emb = OllamaEmbedder("http://x:11434", "nomic")
    emb._http = FakeClient()
    assert asyncio.run(emb.embed("hello")) == [0.1]
    (rec,) = _records(meter)
    assert rec["kind"] == "embed" and rec["ok"] is True and rec["prompt_chars"] == 5


def test_bad_ollama_numbers_do_not_break_counts():
    assert llm_meter.ollama_counts({"load_duration": float("nan"), "eval_count": True})["load_ms"] is None
    assert llm_meter.ollama_counts({"eval_count": True})["completion_tokens"] is None
