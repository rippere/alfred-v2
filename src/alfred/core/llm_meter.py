"""Per-call metering for every model call Alfred makes (completions and embeddings).

One JSON line per call, appended to ``<meter dir>/YYYY-MM-DD.jsonl``. The point is
to answer, from data rather than guesses: which daemon calls which model, how
often, with how many prompt tokens, how long it takes, how often the model had
to be (re)loaded, and how often the *same* prompt is sent again. That last one
is what makes waste visible (a cluster relabelled every pass, a synthesis
repeated 45 times a day).

The meter dir is shared by every instance (main, employment, finance, ...);
each line carries ``instance`` so one rollup covers the whole fleet. Override
it with ``ALFRED_LLM_METER_DIR``; set ``ALFRED_LLM_METER=0`` to turn metering off.

Metering is observability, not part of the call: ``record`` never raises. A
write failure is logged once per process and the call carries on.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import structlog

log = structlog.get_logger()

DEFAULT_DIR = Path.home() / ".local" / "share" / "alfred" / "llm-usage"

_instance: str = os.environ.get("ALFRED_INSTANCE", "adhoc")
_write_lock = threading.Lock()
_failures = 0


def configure(instance: str) -> None:
    """Name this process's instance (``main``, ``finance``, ...). Call once at startup."""
    global _instance
    _instance = instance


def instance_from_config(config_path: Path) -> str:
    """``config.yaml`` -> ``main``; ``config-finance.yaml`` -> ``finance``."""
    stem = Path(config_path).stem
    if stem.startswith("config-"):
        return stem[len("config-"):] or "main"
    return "main" if stem == "config" else stem


def meter_dir() -> Path:
    return Path(os.environ.get("ALFRED_LLM_METER_DIR") or DEFAULT_DIR)


def enabled() -> bool:
    return os.environ.get("ALFRED_LLM_METER", "1") != "0"


def prompt_hash(*parts: str) -> str:
    """Short stable hash of the prompt (model + system + user) for repeat detection."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def caller(depth: int = 2) -> str:
    """``module:function`` of the frame ``depth`` levels above this call."""
    try:
        f = sys._getframe(depth)
        code = f.f_code
        # co_qualname (3.11+) keeps the enclosing method for closures, e.g.
        # Janitor._rewrite_note.<locals>._call instead of a bare _call.
        return f"{f.f_globals.get('__name__', '?')}:{getattr(code, 'co_qualname', code.co_name)}"
    except Exception:  # noqa: BLE001 - metering must never raise into a caller
        return "unknown"


def ollama_counts(body: Mapping[str, Any] | None) -> dict[str, Any]:
    """Token counts and timings from an Ollama /api/chat or /api/generate body.

    Ollama reports durations in nanoseconds; ``load_ms`` > 0 means the model had
    to be loaded for this call, which is the cost the game-guard pauses cause.
    """
    if not isinstance(body, Mapping):
        return {}

    def _int(key: str, scale: int = 1) -> int | None:
        v = body.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        try:
            return int(v / scale)
        except (ValueError, OverflowError):  # NaN / Infinity
            return None

    return {
        "prompt_tokens": _int("prompt_eval_count"),
        "completion_tokens": _int("eval_count"),
        "load_ms": _int("load_duration", 1_000_000),
        "prompt_ms": _int("prompt_eval_duration", 1_000_000),
        "gen_ms": _int("eval_duration", 1_000_000),
    }


def record(
    *,
    kind: str,
    model: str,
    endpoint: str,
    caller: str,
    started: float,
    ok: bool,
    prompt_chars: int,
    phash: str | None = None,
    error: str | None = None,
    **counts: Any,
) -> None:
    """Append one call record. ``started`` is a ``time.monotonic()`` taken before the call."""
    try:
        _record(kind=kind, model=model, endpoint=endpoint, caller=caller, started=started, ok=ok,
                prompt_chars=prompt_chars, phash=phash, error=error, **counts)
    except Exception:  # noqa: BLE001 - metering must never raise into a caller
        _note_failure("unexpected error building the record")


def _note_failure(why: str) -> None:
    """Log a meter failure: the first one, then every 1000th, so a full disk stays visible."""
    global _failures
    _failures += 1
    if _failures == 1 or _failures % 1000 == 0:
        log.warning("llm_meter.write_failed", error=why, failures=_failures, dir=str(meter_dir()))


def _record(
    *,
    kind: str,
    model: str,
    endpoint: str,
    caller: str,
    started: float,
    ok: bool,
    prompt_chars: int,
    phash: str | None,
    error: str | None,
    **counts: Any,
) -> None:
    if not enabled():
        return
    now = time.time()
    rec: dict[str, Any] = {
        "ts": round(now, 3),
        "instance": _instance,
        "kind": kind,
        "caller": caller,
        "model": model,
        "endpoint": endpoint,
        "ok": ok,
        "latency_ms": round((time.monotonic() - started) * 1000),
        "prompt_chars": prompt_chars,
    }
    if phash:
        rec["phash"] = phash
    if error:
        rec["error"] = error[:200]
    rec.update({k: v for k, v in counts.items() if v is not None})
    try:
        d = meter_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / time.strftime("%Y-%m-%d.jsonl", time.localtime(now))
        line = json.dumps(rec, separators=(",", ":")) + "\n"
        with _write_lock, open(path, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError as e:
        _note_failure(str(e))


class Call:
    """Exactly one record per model call, whatever happens inside the block.

        with llm_meter.Call(kind="chat", model=m, endpoint=url, caller=who, prompt_chars=n) as call:
            body = post(...)
            text = parse(body)
            call.ok(**llm_meter.ollama_counts(body))

    ``ok()`` / ``fail()`` record explicitly; an exception (including
    CancelledError) or leaving the block without either records a failure
    named after the exception. ``attempt()`` restarts the latency clock for a
    retry, so ``latency_ms`` is the final attempt only and backoff waits go to
    ``wait_ms``.
    """

    def __init__(self, **meta: Any) -> None:
        self.meta = meta
        self._t0 = time.monotonic()
        self.meta.setdefault("started", self._t0)
        self.attempts = 0
        self.done = False

    def attempt(self) -> None:
        self.attempts += 1
        self.meta["started"] = time.monotonic()

    def _extra(self) -> dict[str, Any]:
        if self.attempts <= 1:
            return {}
        return {"attempts": self.attempts,
                "wait_ms": round((self.meta["started"] - self._t0) * 1000)}

    def ok(self, **counts: Any) -> None:
        if not self.done:
            self.done = True
            record(ok=True, **self.meta, **self._extra(), **counts)

    def fail(self, error: str, **counts: Any) -> None:
        if not self.done:
            self.done = True
            record(ok=False, error=error, **self.meta, **self._extra(), **counts)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, et, ev, tb) -> bool:
        if not self.done:
            self.fail(et.__name__ if et else "no outcome recorded")
        return False


# ── Rollup ────────────────────────────────────────────────────────────────────

LOAD_THRESHOLD_MS = 500  # load_duration above this means the model was actually (re)loaded


def read_records(days: int = 1, now: float | None = None) -> list[dict[str, Any]]:
    """Records from the last ``days`` days (by record timestamp, not file name)."""
    now = time.time() if now is None else now
    cutoff = now - days * 86400
    d = meter_dir()
    if not d.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(d.glob("*.jsonl")):
        # Skip whole files that end before the cutoff (file = one local day).
        try:
            day_end = time.mktime(time.strptime(path.stem, "%Y-%m-%d")) + 86400
        except ValueError:
            continue
        if day_end < cutoff:
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue  # a torn last line from a crash; skip it
                if isinstance(rec, dict) and rec.get("ts", 0) >= cutoff:
                    out.append(rec)
    return out


def summarize(records: list[dict[str, Any]], by: tuple[str, ...] = ("instance", "kind", "caller")) -> list[dict[str, Any]]:
    """One row per group: calls, failures, tokens, latency, model loads, repeated prompts."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(tuple(r.get(k, "?") for k in by), []).append(r)
    rows = []
    for key, recs in groups.items():
        lat = sorted(r.get("latency_ms", 0) for r in recs)
        hashes = [r["phash"] for r in recs if r.get("phash")]
        rows.append({
            **dict(zip(by, key)),
            "calls": len(recs),
            "failed": sum(1 for r in recs if not r.get("ok")),
            "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in recs),
            "completion_tokens": sum(r.get("completion_tokens") or 0 for r in recs),
            "prompt_chars": sum(r.get("prompt_chars") or 0 for r in recs),
            "p50_ms": lat[len(lat) // 2],
            "p95_ms": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
            "busy_s": round(sum(lat) / 1000, 1),
            "loads": sum(1 for r in recs if (r.get("load_ms") or 0) > LOAD_THRESHOLD_MS),
            "repeats": len(hashes) - len(set(hashes)),
        })
    rows.sort(key=lambda r: r["busy_s"], reverse=True)
    return rows
