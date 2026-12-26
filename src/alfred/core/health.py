"""Pipeline health snapshot: cheap filesystem checks, no daemons or stores opened.

collect_health(cfg, now) -> {check_name: {"value": ..., "level": Level}}

Thresholds come only from the ``health_*`` AlfredConfig dataclass defaults;
they are deliberately not YAML-configurable.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from alfred.config import AlfredConfig


class Level(str, Enum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"
    UNKNOWN = "UNKNOWN"


def _grade(value: float, yellow: float, red: float) -> Level:
    if value >= red:
        return Level.RED
    if value >= yellow:
        return Level.YELLOW
    return Level.GREEN


def _check(value: Any, level: Level) -> dict[str, Any]:
    return {"value": value, "level": level}


def _lancedb_versions(cfg: AlfredConfig) -> dict[str, Any]:
    """Highest manifest count across tables' _versions dirs (uncompacted history)."""
    root = cfg.data_dir / "lancedb"
    try:
        counts = [
            sum(1 for p in vdir.iterdir() if p.suffix == ".manifest")
            for vdir in root.glob("*.lance/_versions")
            if vdir.is_dir()
        ]
    except OSError:
        return _check(None, Level.UNKNOWN)
    if not counts:
        return _check(None, Level.UNKNOWN)
    worst = max(counts)
    return _check(
        worst, _grade(worst, cfg.health_lancedb_versions_yellow, cfg.health_lancedb_versions_red)
    )


def _log_size(cfg: AlfredConfig) -> dict[str, Any]:
    try:
        size = (cfg.data_dir / "alfred.log").stat().st_size
    except OSError:
        return _check(None, Level.UNKNOWN)
    return _check(size, _grade(size, cfg.health_log_bytes_yellow, cfg.health_log_bytes_red))


def _janitor_sweep_age(cfg: AlfredConfig, now: datetime) -> dict[str, Any]:
    """Hours since the newest janitor sweep recorded in state.json."""
    try:
        raw = json.loads(cfg.state_path.read_text())
        stamps = []
        for sweep in raw.get("janitor_sweeps") or []:
            ts = datetime.fromisoformat(sweep["timestamp"])
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            stamps.append(ts)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return _check(None, Level.UNKNOWN)
    if not stamps:
        return _check(None, Level.UNKNOWN)
    age_h = round((now - max(stamps)).total_seconds() / 3600, 2)
    if age_h > cfg.health_janitor_age_h_red:
        level = Level.RED
    elif age_h > cfg.health_janitor_age_h_yellow:
        level = Level.YELLOW
    else:
        level = Level.GREEN
    return _check(age_h, level)


def _inbox_backlog(cfg: AlfredConfig) -> dict[str, Any]:
    """Unprocessed markdown files sitting directly in vault/inbox."""
    inbox = cfg.vault_path / "inbox"
    try:
        n = sum(1 for p in inbox.iterdir() if p.is_file() and p.suffix == ".md")
    except OSError:
        return _check(None, Level.UNKNOWN)
    return _check(n, _grade(n, cfg.health_inbox_backlog_yellow, cfg.health_inbox_backlog_red))


def collect_health(cfg: AlfredConfig, now: datetime) -> dict[str, dict[str, Any]]:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("collect_health requires a timezone-aware datetime")
    return {
        "lancedb_versions": _lancedb_versions(cfg),
        "log_size_bytes": _log_size(cfg),
        "janitor_sweep_age_h": _janitor_sweep_age(cfg, now),
        "inbox_backlog": _inbox_backlog(cfg),
    }
