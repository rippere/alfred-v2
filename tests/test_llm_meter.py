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
    def fake_post(url, json=None, timeout=None):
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
    assert rec["caller"].endswith(":classify")


def test_unreachable_backend_is_recorded_and_still_raises(meter, monkeypatch):
    def refuse(url, json=None, timeout=None):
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
