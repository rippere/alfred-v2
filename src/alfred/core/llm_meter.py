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
from typing import Any

import structlog

log = structlog.get_logger()

DEFAULT_DIR = Path.home() / ".local" / "share" / "alfred" / "llm-usage"

_instance: str = os.environ.get("ALFRED_INSTANCE", "adhoc")
_write_lock = threading.Lock()
_warned = False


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
    except ValueError:
        return "unknown"
    return f"{f.f_globals.get('__name__', '?')}:{f.f_code.co_name}"


def ollama_counts(body: Mapping[str, Any] | None) -> dict[str, Any]:
    """Token counts and timings from an Ollama /api/chat or /api/generate body.

    Ollama reports durations in nanoseconds; ``load_ms`` > 0 means the model had
    to be loaded for this call, which is the cost the game-guard pauses cause.
    """
    if not isinstance(body, Mapping):
        return {}

    def _ms(key: str) -> int | None:
        v = body.get(key)
        return int(v / 1_000_000) if isinstance(v, (int, float)) else None

    return {
        "prompt_tokens": body.get("prompt_eval_count"),
        "completion_tokens": body.get("eval_count"),
        "load_ms": _ms("load_duration"),
        "prompt_ms": _ms("prompt_eval_duration"),
        "gen_ms": _ms("eval_duration"),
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
    global _warned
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
        "latency_ms": int((time.monotonic() - started) * 1000),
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
        if not _warned:
            _warned = True
            log.warning("llm_meter.write_failed", error=str(e), dir=str(meter_dir()))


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
